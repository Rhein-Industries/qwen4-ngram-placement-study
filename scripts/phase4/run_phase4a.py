#!/usr/bin/env python3
"""Phase 4A (Node 1, 96 GB Blackwell):
  1. Cross-task Phase 1 Probes: Multimodal Vision (with live model.model.visual),
     Style Rephrasing (business<->casual), and Minimal-Edit Code Repair.
  2. Depth-Surgical Ablations (D1 Mid-QSA 4L, D2 Mid-QSA+Late-Shared, D3 Anti-Peak Control)
     matched identically to Phase 2 A0-A7 (250 steps x bs 16).
  3. Cross-Task Placement Verification Mini-Arms (X_A0, X_A3 QSA, X_A4 DeltaNet, X_A5 Shared)
     on Style + Code Repair (150 steps x bs 16).
  4. Guarded DPO on live RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA (P2)
     with exact zero-extra-VRAM adapter-toggle reference logprobs + full public test eval.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.common import metrics as study_metrics
from scripts.study.qwen4_probe_and_train import (
    LoRALinear,
    _attach_input_require_grads,
    _set_use_cache,
    build_prompt_ids,
    collate_sft_batch,
    compute_eval_nll,
    encode_sft_example,
    generate_batched,
    get_parent_and_attr,
    install_lora_modules,
    load_jsonl,
    load_qwen4_model,
    maybe_upload_file,
    measure_gradient_heatmap,
    measure_ple_gate_profile,
    run_unified_eval,
    unwrap_lora_modules,
)
from scripts.prod.recipes import (
    FULL_ATTN_LAYERS,
    PROD_RECIPES,
    export_peft_adapter,
    select_recipe_modules,
)
from scripts.prod.train_qwen4_prod import (
    _forward_backward_oom_safe,
    run_full_prod_eval,
    upload_folder_to_stage,
)

# Depth-surgical layer sets directly derived from Phase 1 gradient heatmaps
MID_QSA_LAYERS = [11, 15, 19, 23]         # 4 peak QSA layers (L19 = global peak!)
LATE_SHARED_LAYERS = list(range(28, 40))  # 12 late layers where Shared Expert ramps up
EARLY_QSA_LAYERS = [3, 7]                 # 2 early QSA layers (anti-peak control)
EARLY_SHARED_LAYERS = list(range(0, 12))  # 12 early Shared layers (anti-peak control)


def select_depth_surgical_modules(model: nn.Module, arm: str) -> tuple[list[str], list[str]]:
    """Return (lora_module_names, full_module_names) for D1, D2, D3, X_A3, X_A4, X_A5."""
    lora_names: list[str] = []
    full_names: list[str] = []
    qsa_leafs = {"q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"}
    delta_leafs = {"in_proj_qkv", "in_proj_z", "out_proj"}
    shared_leafs = {"gate_proj", "up_proj", "down_proj"}

    for name, mod in model.named_modules():
        if ".visual." in name or name.startswith("model.visual"):
            continue
        m_layer = re.search(r"\.language_model\.layers\.(\d+)\.", name)
        if not m_layer:
            continue
        li = int(m_layer.group(1))
        leaf = name.rsplit(".", 1)[-1]

        if arm == "D1":
            # ONLY 4 Mid-QSA layers {11, 15, 19, 23} (~1.55M params!)
            if li in MID_QSA_LAYERS and ".self_attn." in name and leaf in qsa_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
        elif arm == "D2":
            # Mid-QSA {11,15,19,23} + Late-Shared {28..39} + Late-Router {28..39}
            if li in MID_QSA_LAYERS and ".self_attn." in name and leaf in qsa_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
            elif li in LATE_SHARED_LAYERS and ".mlp.shared_expert." in name and leaf in shared_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
            elif li in LATE_SHARED_LAYERS and (name.endswith(".mlp.gate") or name.endswith(".mlp.shared_expert_gate")):
                full_names.append(name)
        elif arm == "D3":
            # Anti-peak causal control: Early-QSA {3,7} + Early-Shared {0..11} + Early-Router {0..11}
            if li in EARLY_QSA_LAYERS and ".self_attn." in name and leaf in qsa_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
            elif li in EARLY_SHARED_LAYERS and ".mlp.shared_expert." in name and leaf in shared_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
            elif li in EARLY_SHARED_LAYERS and (name.endswith(".mlp.gate") or name.endswith(".mlp.shared_expert_gate")):
                full_names.append(name)
        elif arm == "X_A3":
            if li in FULL_ATTN_LAYERS and ".self_attn." in name and leaf in qsa_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
        elif arm == "X_A4":
            if ".linear_attn." in name and leaf in delta_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
        elif arm == "X_A5":
            if ".mlp.shared_expert." in name and leaf in shared_leafs and isinstance(mod, nn.Linear):
                lora_names.append(name)
            elif name.endswith(".mlp.gate") or name.endswith(".mlp.shared_expert_gate"):
                full_names.append(name)
        else:
            raise ValueError(f"Unknown arm: {arm}")
    return sorted(lora_names), sorted(full_names)


def load_qwen4_with_vision(model_id: str):
    """Load Qwen4-35B-A3B keeping model.model.visual alive on cuda:0 and 20.5B N-gram table on CPU."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    print(f"[load_vision] Loading processor & BF16 model (WITH vision) {model_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tok = processor.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    ngram_ref = ple_emb.ngram_embedding
    ple_emb._modules["ngram_embedding"] = None
    model.to("cuda:0")
    ple_emb._modules["ngram_embedding"] = ngram_ref
    for p in ngram_ref.parameters():
        p.requires_grad = False
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[load_vision] Ready in {time.time()-t0:.1f}s | GPU={vram_gb:.2f} GB (visual LIVE) | N-gram on CPU", flush=True)
    return model, processor, tok


def synthesize_vision_probes(n: int = 16) -> list[dict]:
    """Generate crisp deterministic vision-language test cases (charts, receipts, typo cards)."""
    from PIL import Image, ImageDraw

    cases = []
    cities = ["Berlin", "Zurich", "Paris", "Madrid", "Vienna", "Prague", "Milan", "Stockholm"]
    products = ["Sensor X1", "Motor K4", "Valve R9", "Relay T2", "Filter P7", "Switch M3", "Pump D5", "Cable C8"]
    for i in range(n):
        img = Image.new("RGB", (448, 448), (248, 250, 252))
        draw = ImageDraw.Draw(img)
        if i % 2 == 0:
            # Bar chart / numeric metric card
            city = cities[i % len(cities)]
            vals = [24 + (i * 7) % 60, 42 + (i * 11) % 50, 18 + (i * 13) % 70]
            draw.rectangle([20, 20, 428, 70], fill=(15, 23, 42))
            draw.text((36, 36), f"QUARTERLY REPORT: {city.upper()}", fill=(255, 255, 255))
            colors = [(37, 99, 235), (16, 185, 129), (245, 158, 11)]
            labels = ["Q1", "Q2", "Q3"]
            for j, (lbl, v, col) in enumerate(zip(labels, vals, colors)):
                x0 = 60 + j * 120
                h = int(v * 2.4)
                draw.rectangle([x0, 360 - h, x0 + 70, 360], fill=col)
                draw.text((x0 + 20, 372), f"{lbl}: {v}", fill=(15, 23, 42))
            prompt = "Read the chart title and list the Q1, Q2, and Q3 numeric values concisely."
            target = f"{city}: Q1={vals[0]}, Q2={vals[1]}, Q3={vals[2]}."
        else:
            # Structured invoice / inspection card with deliberate OCR & typo check
            prod = products[i % len(products)]
            qty = 3 + (i % 7)
            price = 120 + i * 15
            total = qty * price
            draw.rectangle([24, 24, 424, 424], outline=(30, 41, 59), width=3)
            draw.rectangle([24, 24, 424, 82], fill=(30, 64, 175))
            draw.text((40, 44), f"INVOICE #{1040 + i}", fill=(255, 255, 255))
            draw.text((44, 120), f"Item: {prod}", fill=(15, 23, 42))
            draw.text((44, 165), f"Quantity: {qty} units", fill=(15, 23, 42))
            draw.text((44, 210), f"Unit Price: EUR {price}", fill=(15, 23, 42))
            draw.text((44, 255), f"Total Due: EUR {total}", fill=(185, 28, 28))
            prompt = "Extract the invoice number, item name, quantity, and total due in EUR."
            target = f"Invoice #{1040 + i}: {prod}, quantity {qty}, total EUR {total}."
        cases.append({"id": f"vis_{i:02d}", "image": img, "prompt": prompt, "target": target})
    return cases


def run_vision_and_cross_probes(model, processor, tok, v2_dir: Path) -> dict:
    """Measure Layer-1 PLE 4-stream gates & 40-layer BF16 gradients on Vision, Style, and Code."""
    print("[probes] Running Vision + Style + Code PLE gate & gradient probes ...", flush=True)
    vision_cases = synthesize_vision_probes(16)

    # --- 1. Vision PLE 4-stream gate profile (separating image placeholder tokens vs text tokens!) ---
    ple_mod = model.model.language_model.layers[1].ple
    vision_stats = {"vision_tok": [], "text_prompt_tok": [], "answer_tok": []}

    img_token_id = getattr(model.config, "image_token_id", None)
    captured = {}

    def _hook(module, args, kwargs, output):
        with torch.no_grad():
            hidden_states = args[0]
            input_ids = args[1] if len(args) > 1 else kwargs.get("input_ids")
            if input_ids is None:
                return
            embeddings = module.ple_embedding(input_ids, None)
            key_normed = module.norm_key(module.key_proj(embeddings)).unflatten(-1, (module.hc_count, module.hidden_size))
            query_normed = module.norm_query(hidden_states).unflatten(-1, (module.hc_count, module.hidden_size))
            raw_gate = (key_normed * query_normed).sum(dim=-1) / math.sqrt(module.hidden_size)
            sg = raw_gate.abs().clamp_min(1e-6).sqrt() * raw_gate.sign()
            captured["alpha"] = torch.sigmoid(sg).float().cpu()  # [B, T, 4]

    h = ple_mod.register_forward_hook(_hook, with_kwargs=True)
    try:
        for vc in vision_cases:
            msgs = [
                {"role": "user", "content": [{"type": "image", "image": vc["image"]}, {"type": "text", "text": vc["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": vc["target"]}]},
            ]
            full_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = processor.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[full_text], images=[vc["image"]], return_tensors="pt")
            p_inputs = processor(text=[prompt_text], images=[vc["image"]], return_tensors="pt")
            prompt_len = int(p_inputs["input_ids"].shape[1])
            inputs = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            captured.clear()
            with torch.no_grad():
                _ = model(**inputs, use_cache=False)
            if "alpha" in captured:
                a = captured["alpha"][0]  # [T, 4]
                ids = inputs["input_ids"][0].cpu()
                T = min(a.shape[0], ids.shape[0])
                for t in range(T):
                    row = a[t].tolist()
                    if t >= prompt_len:
                        vision_stats["answer_tok"].append(row)
                    elif img_token_id is not None and int(ids[t]) == int(img_token_id):
                        vision_stats["vision_tok"].append(row)
                    else:
                        vision_stats["text_prompt_tok"].append(row)
    finally:
        h.remove()

    def _agg_streams(rows: list[list[float]]) -> dict:
        if not rows:
            return {"count": 0, "mean": 0.0, "streams": [0.0, 0.0, 0.0, 0.0]}
        t = torch.tensor(rows, dtype=torch.float32)
        s = t.mean(dim=0).tolist()
        return {"count": len(rows), "mean": round(float(t.mean()), 5), "streams": [round(x, 5) for x in s]}

    vision_ple = {k: _agg_streams(v) for k, v in vision_stats.items()}
    print("[probes] Vision PLE gates:", json.dumps(vision_ple), flush=True)

    # --- 2. OOM-Safe Per-Subsystem & 40-Layer Gradient Sensitivity using post_accumulate_grad_hook ---
    def _measure_grads_hooked(batches_iter, include_visual: bool) -> dict:
        _set_use_cache(model, False)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        req_h = _attach_input_require_grads(model)
        sub_sq = defaultdict(float)
        sub_cnt = defaultdict(int)
        layer_qsa_sq = defaultdict(float)
        layer_qsa_cnt = defaultdict(int)
        layer_sh_sq = defaultdict(float)
        layer_sh_cnt = defaultdict(int)
        handles = []

        def _make_hook(sub: str, li: int | None):
            def _h(param):
                if param.grad is None:
                    return
                with torch.no_grad():
                    sq = float(param.grad.detach().float().pow(2).sum().item())
                    ne = int(param.numel())
                    sub_sq[sub] += sq
                    sub_cnt[sub] += ne
                    if sub == "full_qsa_attn" and li is not None:
                        layer_qsa_sq[li] += sq
                        layer_qsa_cnt[li] += ne
                    elif sub == "shared_expert" and li is not None:
                        layer_sh_sq[li] += sq
                        layer_sh_cnt[li] += ne
                param.grad = None
            return _h

        for n, p in model.named_parameters():
            sub, li = _classify_param(n)
            if "ngram_embedding" in n or (not include_visual and sub == "vision_encoder"):
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            handles.append(p.register_post_accumulate_grad_hook(_make_hook(sub, li)))

        model.train()
        try:
            for fwd_kwargs in batches_iter:
                out = model(**fwd_kwargs, use_cache=False)
                out.loss.backward()
        finally:
            for hh in handles:
                hh.remove()
            if req_h is not None:
                req_h.remove()
            for p in model.parameters():
                p.grad = None
                p.requires_grad_(False)
            model.eval()
            torch.cuda.empty_cache()

        return {
            "by_subsystem_rms": {
                k: round(math.sqrt(sub_sq[k] / max(1, sub_cnt[k])), 7)
                for k in sorted(sub_sq)
            },
            "full_qsa_by_layer": {
                str(li): round(math.sqrt(layer_qsa_sq[li] / max(1, layer_qsa_cnt[li])), 7)
                for li in sorted(layer_qsa_sq)
            },
            "shared_expert_by_layer": {
                str(li): round(math.sqrt(layer_sh_sq[li] / max(1, layer_sh_cnt[li])), 7)
                for li in sorted(layer_sh_sq)
            },
        }

    def _classify_param(name: str) -> tuple[str, int | None]:
        if ".visual." in name or name.startswith("model.visual"):
            return "vision_encoder", None
        m = re.search(r"\.language_model\.layers\.(\d+)\.", name)
        li = int(m.group(1)) if m else None
        if ".ple." in name:
            return ("ple_ngram_table" if "ngram_embedding" in name else "ple_gate_conv"), li
        if ".self_attn." in name:
            return "full_qsa_attn", li
        if ".linear_attn." in name:
            return "linear_attn", li
        if ".mlp.shared_expert" in name:
            return "shared_expert", li
        if name.endswith(".mlp.gate.weight") or ".mlp.gate." in name:
            return "router_gate", li
        if ".mlp.experts." in name:
            return "routed_experts", li
        if "hyper_connection" in name:
            return "hyper_conn", li
        if "embed_tokens" in name or "lm_head" in name:
            return "embed_lm_head", li
        return "other", li

    def _iter_vision_batches():
        for vc in vision_cases[:12]:
            msgs = [
                {"role": "user", "content": [{"type": "image", "image": vc["image"]}, {"type": "text", "text": vc["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": vc["target"]}]},
            ]
            full_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = processor.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[full_text], images=[vc["image"]], return_tensors="pt")
            p_inputs = processor(text=[prompt_text], images=[vc["image"]], return_tensors="pt")
            plen = int(p_inputs["input_ids"].shape[1])
            labels = inputs["input_ids"].clone()
            labels[:, :plen] = -100
            kw = {k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            kw["labels"] = labels.to("cuda:0")
            yield kw

    vision_grads = _measure_grads_hooked(_iter_vision_batches(), include_visual=True)
    print("[probes] Vision subsystem RMS grads:", json.dumps(vision_grads["by_subsystem_rms"]), flush=True)

    # --- 3. Free vision encoder cleanly, then run Style & Code PLE + Gradient probes ---
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual = None
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[probes] Freed visual encoder | GPU={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    probe_rows = load_jsonl(v2_dir / "probe_cross_task.jsonl")
    cross_ple = measure_ple_gate_profile(model, tok, probe_rows)

    def _iter_text_batches(rows: list[dict]):
        for r in rows:
            ids, lbls = encode_sft_example(tok, r, max_len=384)
            yield {
                "input_ids": torch.tensor([ids], dtype=torch.long, device="cuda:0"),
                "labels": torch.tensor([lbls], dtype=torch.long, device="cuda:0"),
            }

    style_rows = load_jsonl(v2_dir / "train_cross_style.jsonl")[:24]
    code_rows = load_jsonl(v2_dir / "train_cross_code.jsonl")[:24]
    cross_grads = {
        "style": _measure_grads_hooked(_iter_text_batches(style_rows), include_visual=False),
        "code": _measure_grads_hooked(_iter_text_batches(code_rows), include_visual=False),
    }
    print("[probes] Style grads:", json.dumps(cross_grads["style"]["by_subsystem_rms"]), flush=True)
    print("[probes] Code grads:", json.dumps(cross_grads["code"]["by_subsystem_rms"]), flush=True)

    return {
        "vision_ple": vision_ple,
        "vision_grads": vision_grads,
        "cross_text_ple": cross_ple,
        "cross_text_grads": cross_grads,
    }


def score_cross_style(rows: list[dict], preds: list[str]) -> dict:
    srcs = [r["source"] for r in rows]
    tgts = [r["target"] for r in rows]
    gec = study_metrics.score_gec(srcs, tgts, preds)
    chrf = study_metrics.corpus_chrfpp(preds, tgts)
    clean_idx = [i for i, r in enumerate(rows) if r["is_clean"]]
    clean_keep = sum(1 for i in clean_idx if preds[i].strip() == srcs[i].strip()) / max(1, len(clean_idx))
    changed_idx = [i for i, r in enumerate(rows) if not r["is_clean"]]
    did_change = sum(1 for i in changed_idx if preds[i].strip() != srcs[i].strip()) / max(1, len(changed_idx))
    return {
        "n": len(rows),
        "chrfpp": round(chrf, 2),
        "f05": round(gec["f05"], 4),
        "over_edit_rate": round(gec["over_edit_rate"], 4),
        "clean_keep_rate": round(clean_keep, 4),
        "style_rewrite_rate": round(did_change, 4),
    }


def score_cross_code(rows: list[dict], preds: list[str]) -> dict:
    srcs = [r["source"] for r in rows]
    tgts = [r["target"] for r in rows]

    def _strip_fence(s: str) -> str:
        s = s.strip()
        s = re.sub(r"^```[a-zA-Z0-9_+-]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
        return s.strip()

    clean_preds = [_strip_fence(p) for p in preds]
    bug_idx = [i for i, r in enumerate(rows) if not r["is_clean"]]
    clean_idx = [i for i, r in enumerate(rows) if r["is_clean"]]

    bug_exact = sum(1 for i in bug_idx if clean_preds[i] == tgts[i].strip()) / max(1, len(bug_idx))
    clean_oe = sum(1 for i in clean_idx if clean_preds[i] != srcs[i].strip()) / max(1, len(clean_idx))
    gec = study_metrics.score_gec(srcs, tgts, clean_preds)
    return {
        "n": len(rows),
        "bug_exact_fix": round(bug_exact, 4),
        "clean_code_oe": round(clean_oe, 4),
        "code_f05": round(gec["f05"], 4),
        "exact_all": round(sum(1 for p, t in zip(clean_preds, tgts) if p == t.strip()) / max(1, len(rows)), 4),
    }


def train_and_eval_surgical_arm(
    model: nn.Module,
    tok,
    arm: str,
    train_rows: list[dict],
    steps: int,
    eval_fn,
    *,
    micro_bs: int = 4,
    grad_accum: int = 4,
    lr_lora: float = 1.5e-4,
    lr_router: float = 2.0e-5,
    max_len: int = 384,
    export_dir: Path | None = None,
) -> dict:
    """Train one clean isolated arm with exact pristine base restoration afterward."""
    t0 = time.time()
    lora_names, full_names = select_depth_surgical_modules(model, arm)
    installed = install_lora_modules(model, lora_names, r=16, alpha=32.0)

    # Backup full-trained weights so base is restored bit-identically after arm finishes
    backups: dict[str, dict[str, torch.Tensor]] = {}
    for p in model.parameters():
        p.requires_grad = False

    lora_params, router_params = [], []
    for name in installed:
        parent, attr = get_parent_and_attr(model, name)
        lw = getattr(parent, attr)
        lw.lora_A.requires_grad = True
        lw.lora_B.requires_grad = True
        lora_params.extend([lw.lora_A, lw.lora_B])

    for name in full_names:
        parent, attr = get_parent_and_attr(model, name)
        mod = getattr(parent, attr)
        backups[name] = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        for p in mod.parameters():
            p.requires_grad = True
            router_params.append(p)

    trainable_n = sum(p.numel() for p in lora_params) + sum(p.numel() for p in router_params)
    print(f"[{arm}] lora={len(installed)} full={len(full_names)} trainable={trainable_n/1e6:.2f}M steps={steps}", flush=True)

    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 0.01})
    if router_params:
        groups.append({"params": router_params, "lr": lr_router, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    warmup = max(10, int(steps * 0.08))
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    encoded = [encode_sft_example(tok, r, max_len=max_len) for r in train_rows]
    rng = random.Random(42)
    order = list(range(len(encoded)))
    rng.shuffle(order)

    _set_use_cache(model, False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _attach_input_require_grads(model)
    model.train()

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eff_bs = micro_bs * grad_accum
    cursor = 0
    losses = []

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_pairs = []
            for _ in range(micro_bs):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch_pairs.append(encoded[order[cursor]])
                cursor += 1
            step_loss += _forward_backward_oom_safe(model, batch_pairs, pad_id, 1.0 / grad_accum)
        torch.nn.utils.clip_grad_norm_(lora_params + router_params, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 50 == 0 or step == steps:
            print(f"[{arm}] step {step}/{steps} | loss={sum(losses[-20:])/min(20,len(losses)):.4f} | {time.time()-t0:.0f}s", flush=True)

    train_s = round(time.time() - t0, 1)
    model.eval()
    _set_use_cache(model, True)

    if export_dir is not None:
        # Export D2 adapter cleanly in safetensors format
        from safetensors.torch import save_file
        export_dir.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name in installed:
            parent, attr = get_parent_and_attr(model, name)
            lw = getattr(parent, attr)
            tensors[f"base_model.model.{name}.lora_A.weight"] = lw.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
            tensors[f"base_model.model.{name}.lora_B.weight"] = lw.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        for name in full_names:
            parent, attr = get_parent_and_attr(model, name)
            mod = getattr(parent, attr)
            for pk, pv in mod.named_parameters(recurse=False):
                tensors[f"base_model.model.{name}.{pk}"] = pv.detach().to(torch.bfloat16).cpu().contiguous()
        save_file(tensors, str(export_dir / "adapter_model.safetensors"))
        (export_dir / "meta.json").write_text(json.dumps({
            "arm": arm, "trainable_params": trainable_n, "lora_modules": installed, "full_modules": full_names
        }, indent=2))

    eval_res = eval_fn(model, tok)

    # Restore exact pristine base weights!
    unwrap_lora_modules(model, installed)
    for name, sd in backups.items():
        parent, attr = get_parent_and_attr(model, name)
        mod = getattr(parent, attr)
        mod.load_state_dict({k: v.to(device=next(mod.parameters()).device, dtype=next(mod.parameters()).dtype) for k, v in sd.items()})
    del opt, sched, backups
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "trainable_params": trainable_n,
        "lora_modules": len(installed),
        "full_modules": len(full_names),
        "train_time_s": train_s,
        "final_train_loss": round(sum(losses[-20:]) / max(1, min(20, len(losses))), 4),
        "eval": eval_res,
    }


def _seq_logprob(model: nn.Module, prompt_ids: list[int], resp_ids: list[int]) -> torch.Tensor:
    """Compute sum & mean log-prob of resp_ids given prompt_ids (with gradients when enabled)."""
    full = prompt_ids + resp_ids
    ids = torch.tensor([full], dtype=torch.long, device="cuda:0")
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()  # [1, L-1, V]
    targets = ids[:, 1:]                    # [1, L-1]
    start = max(0, len(prompt_ids) - 1)
    r_logits = logits[:, start:, :]
    r_targets = targets[:, start:]
    logp = F.log_softmax(r_logits, dim=-1)
    tok_logp = logp.gather(-1, r_targets.unsqueeze(-1)).squeeze(-1)  # [1, R]
    return tok_logp.sum(), tok_logp.mean()


def run_guarded_dpo_on_p2(
    model: nn.Module,
    tok,
    v2_dir: Path,
    prod_dir: Path,
    out_dir: Path,
    *,
    p2_repo: str = "RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA",
    steps: int = 200,
    pairs_per_step: int = 8,
    beta: float = 0.10,
    nll_alpha: float = 0.25,
) -> dict:
    """Load live P2 LoRA adapter, run Guarded DPO (with zero-extra-VRAM ref logprobs), eval & export P2-DPO."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    t0 = time.time()
    print(f"[P2-DPO] Downloading live P2 adapter from {p2_repo} ...", flush=True)
    sf_path = hf_hub_download(p2_repo, "adapter_model.safetensors")
    sd = load_file(sf_path)

    lin_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    all_names = [n for n, _ in model.named_modules()]
    lora_names, full_names = select_recipe_modules(lin_names, all_names, "P2")
    assert not full_names
    installed = install_lora_modules(model, lora_names, r=16, alpha=32.0)

    # Load P2 weights cleanly into LoRALinear modules + keep immutable reference copies (delta = P2_init)
    loaded = 0
    ref_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name in installed:
        parent, attr = get_parent_and_attr(model, name)
        lw = getattr(parent, attr)
        ka = f"base_model.model.{name}.lora_A.weight"
        kb = f"base_model.model.{name}.lora_B.weight"
        assert ka in sd and kb in sd, f"Missing {ka} or {kb} in P2 safetensors!"
        with torch.no_grad():
            lw.lora_A.copy_(sd[ka].to(device=lw.lora_A.device, dtype=lw.lora_A.dtype))
            lw.lora_B.copy_(sd[kb].to(device=lw.lora_B.device, dtype=lw.lora_B.dtype))
        ref_ab[name] = (sd[ka].clone(), sd[kb].clone())
        loaded += 1
    print(f"[P2-DPO] Loaded {loaded} P2 LoRA modules!", flush=True)

    # Load DPO pairs & precompute exact P2-initial reference logprobs (zero extra GPU VRAM!)
    pairs = load_jsonl(v2_dir / "dpo_gec_pairs.jsonl")
    model.eval()
    _set_use_cache(model, False)
    prepared: list[dict] = []
    print(f"[P2-DPO] Precomputing exact P2-init reference log-probs for {len(pairs)} pairs ...", flush=True)
    with torch.no_grad():
        for idx, r in enumerate(pairs):
            p_ids = build_prompt_ids(tok, r["system"], r["user"])
            c_ids = tok.encode(r["chosen"] + tok.eos_token, add_special_tokens=False)[:220]
            j_ids = tok.encode(r["rejected"] + tok.eos_token, add_special_tokens=False)[:220]
            if not c_ids or not j_ids or len(p_ids) + max(len(c_ids), len(j_ids)) > 512:
                continue
            rc_sum, _ = _seq_logprob(model, p_ids, c_ids)
            rj_sum, _ = _seq_logprob(model, p_ids, j_ids)
            prepared.append({
                "p_ids": p_ids,
                "c_ids": c_ids,
                "j_ids": j_ids,
                "ref_c": float(rc_sum.item()),
                "ref_j": float(rj_sum.item()),
                "kind": r["kind"],
            })
            if (idx + 1) % 400 == 0:
                print(f"[P2-DPO] ref logprobs {idx+1}/{len(pairs)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[P2-DPO] Prepared {len(prepared)} DPO pairs in {time.time()-t0:.0f}s", flush=True)

    # Configure optimizer (gentle DPO LR: 1.5e-5 QSA/Shared, 5e-6 DeltaNet)
    for p in model.parameters():
        p.requires_grad = False
    main_p, delta_p = [], []
    for name in installed:
        parent, attr = get_parent_and_attr(model, name)
        lw = getattr(parent, attr)
        lw.lora_A.requires_grad = True
        lw.lora_B.requires_grad = True
        if ".linear_attn." in name:
            delta_p.extend([lw.lora_A, lw.lora_B])
        else:
            main_p.extend([lw.lora_A, lw.lora_B])

    opt = torch.optim.AdamW(
        [
            {"params": main_p, "lr": 1.5e-5, "weight_decay": 0.01},
            {"params": delta_p, "lr": 5.0e-6, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    warmup = max(10, int(steps * 0.1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, steps - warmup)))),
    )

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _attach_input_require_grads(model)
    model.train()

    rng = random.Random(2026)
    order = list(range(len(prepared)))
    rng.shuffle(order)
    cursor = 0
    dpo_losses, margins = [], []

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        st_loss = 0.0
        st_margin = 0.0
        for _ in range(pairs_per_step):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            ex = prepared[order[cursor]]
            cursor += 1
            pi_c, pi_c_mean = _seq_logprob(model, ex["p_ids"], ex["c_ids"])
            pi_j, _ = _seq_logprob(model, ex["p_ids"], ex["j_ids"])
            adv = (pi_c - ex["ref_c"]) - (pi_j - ex["ref_j"])
            loss_dpo = -F.logsigmoid(beta * adv)
            loss_sft = -pi_c_mean
            loss = (loss_dpo + nll_alpha * loss_sft) / pairs_per_step
            loss.backward()
            st_loss += float(loss_dpo.item()) / pairs_per_step
            st_margin += float((beta * adv).item()) / pairs_per_step
        torch.nn.utils.clip_grad_norm_(main_p + delta_p, 1.0)
        opt.step()
        sched.step()
        dpo_losses.append(st_loss)
        margins.append(st_margin)
        if step % 40 == 0 or step == steps:
            print(
                f"[P2-DPO] step {step}/{steps} | dpo_loss={sum(dpo_losses[-20:])/min(20,len(dpo_losses)):.4f} "
                f"| margin={sum(margins[-20:])/min(20,len(margins)):+.3f} | {time.time()-t0:.0f}s",
                flush=True,
            )

    train_s = round(time.time() - t0, 1)
    model.eval()
    _set_use_cache(model, True)

    dpo_adapter_dir = out_dir / "adapter_P2_DPO"
    export_meta = export_peft_adapter(model, installed, [], "P2", dpo_adapter_dir)
    print(f"[P2-DPO] Exported adapter ({export_meta['size_mb']} MB), running full public test eval ...", flush=True)

    full_eval = run_full_prod_eval(model, tok, prod_dir, eval_bs=16)

    unwrap_lora_modules(model, installed)
    del opt, sched, ref_ab, prepared
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "base_adapter": p2_repo,
        "steps": steps,
        "pairs_per_step": pairs_per_step,
        "beta": beta,
        "nll_alpha": nll_alpha,
        "train_time_s": train_s,
        "final_dpo_loss": round(sum(dpo_losses[-20:]) / max(1, min(20, len(dpo_losses))), 4),
        "final_margin": round(sum(margins[-20:]) / max(1, min(20, len(margins))), 4),
        "export_meta": export_meta,
        "public_test_eval": full_eval,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--study-dir", default="data/qwen4_study")
    ap.add_argument("--prod-dir", default="data/qwen4_prod")
    ap.add_argument("--v2-dir", default="data/qwen4_v2")
    ap.add_argument("--out-dir", default="results/qwen4_v2/node1_phase4a")
    ap.add_argument("--stage-repo", default="")
    ap.add_argument("--stage-prefix", default="study_qwen4_v2/node1_phase4a")
    ap.add_argument("--eval-bs", type=int, default=16)
    args = ap.parse_args()

    study_dir = Path(args.study_dir)
    prod_dir = Path(args.prod_dir)
    v2_dir = Path(args.v2_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p_path = out_dir / "phase4a_cross_vision_probes.json"
    if p_path.exists():
        print("[resume] Reusing existing phase4a_cross_vision_probes.json -> loading text-only BF16 model", flush=True)
        model, tok = load_qwen4_model(args.model_id)
    else:
        model, processor, tok = load_qwen4_with_vision(args.model_id)
        probes = run_vision_and_cross_probes(model, processor, tok, v2_dir)
        p_path.write_text(json.dumps(probes, indent=2), encoding="utf-8")
        maybe_upload_file(args.stage_repo, p_path, f"{args.stage_prefix}/phase4a_cross_vision_probes.json")

    # 2. Depth-Surgical Ablations (D1 Mid-QSA 4L, D2 Mid-QSA+Late-Shared, D3 Anti-Peak Control)
    study_train = load_jsonl(study_dir / "train.jsonl")
    depth_results = {}
    for arm in ["D1", "D2", "D3"]:
        d_path = out_dir / f"phase4a_depth_{arm}.json"
        if d_path.exists():
            print(f"[resume] Reusing existing {d_path.name}", flush=True)
            depth_results[arm] = json.loads(d_path.read_text(encoding="utf-8"))
            continue
        res = train_and_eval_surgical_arm(
            model,
            tok,
            arm,
            study_train,
            steps=250,
            eval_fn=lambda m, t: run_unified_eval(m, t, study_dir, eval_bs=args.eval_bs),
            export_dir=(out_dir / f"adapter_{arm}") if arm in ("D1", "D2") else None,
        )
        depth_results[arm] = res
        d_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        maybe_upload_file(args.stage_repo, d_path, f"{args.stage_prefix}/phase4a_depth_{arm}.json")
        if arm in ("D1", "D2"):
            upload_folder_to_stage(args.stage_repo, out_dir / f"adapter_{arm}", f"{args.stage_prefix}/adapter_{arm}")

    # 3. Cross-Task Placement Verification Mini-Arms (Style + Code Repair)
    ev_style = load_jsonl(v2_dir / "eval_cross_style.jsonl")
    ev_code = load_jsonl(v2_dir / "eval_cross_code.jsonl")
    ev_ret = load_jsonl(study_dir / "eval_retention.jsonl")
    cross_train = load_jsonl(v2_dir / "train_cross_mix.jsonl")

    def eval_cross_tasks(m, t) -> dict:
        s_preds = generate_batched(m, t, ev_style, batch_size=args.eval_bs, max_new_tokens=112)
        c_preds = generate_batched(m, t, ev_code, batch_size=args.eval_bs, max_new_tokens=160)
        r_preds = generate_batched(m, t, ev_ret, batch_size=args.eval_bs, max_new_tokens=48)
        return {
            "style": score_cross_style(ev_style, s_preds),
            "code": score_cross_code(ev_code, c_preds),
            "retention": study_metrics.score_retention(ev_ret, r_preds),
            "style_nll": round(compute_eval_nll(m, t, ev_style[:80]), 4),
            "code_nll": round(compute_eval_nll(m, t, ev_code[:80]), 4),
        }

    cross_results = {"X_A0": {"arm": "X_A0", "trainable_params": 0, "eval": eval_cross_tasks(model, tok)}}
    (out_dir / "phase4a_cross_X_A0.json").write_text(json.dumps(cross_results["X_A0"], indent=2))
    maybe_upload_file(args.stage_repo, out_dir / "phase4a_cross_X_A0.json", f"{args.stage_prefix}/phase4a_cross_X_A0.json")

    for arm in ["X_A3", "X_A4", "X_A5"]:
        res = train_and_eval_surgical_arm(
            model, tok, arm, cross_train, steps=150, eval_fn=eval_cross_tasks
        )
        cross_results[arm] = res
        c_path = out_dir / f"phase4a_cross_{arm}.json"
        c_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        maybe_upload_file(args.stage_repo, c_path, f"{args.stage_prefix}/phase4a_cross_{arm}.json")

    # 4. Guarded DPO on live P2 (EuroPolyglot-LoRA)
    dpo_res = run_guarded_dpo_on_p2(model, tok, v2_dir, prod_dir, out_dir, steps=200, pairs_per_step=8)
    dpo_path = out_dir / "phase4a_P2_DPO.json"
    dpo_path.write_text(json.dumps(dpo_res, indent=2), encoding="utf-8")
    maybe_upload_file(args.stage_repo, dpo_path, f"{args.stage_prefix}/phase4a_P2_DPO.json")
    upload_folder_to_stage(args.stage_repo, out_dir / "adapter_P2_DPO", f"{args.stage_prefix}/adapter_P2_DPO")

    summary = {
        "depth_surgical": {k: v["eval"] for k, v in depth_results.items()},
        "cross_task": {k: v["eval"] for k, v in cross_results.items()},
        "p2_dpo": dpo_res["public_test_eval"],
    }
    (out_dir / "phase4a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    maybe_upload_file(args.stage_repo, out_dir / "phase4a_summary.json", f"{args.stage_prefix}/phase4a_summary.json")
    print("PHASE4A_COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
