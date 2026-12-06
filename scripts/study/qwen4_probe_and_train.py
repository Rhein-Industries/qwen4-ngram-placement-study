#!/usr/bin/env python3
"""Qwen4-35B-A3B N-gram PLE & Component-Placement Reactivity Study Engine.

Supports:
  --phase probe             : Phase 1 zero-training diagnostic (4-stream PLE gate profile across error/clean/MT
                              tokens & 8 languages, PLE scaling/knockout sweep, and full 40-layer x 10-subsystem
                              gradient sensitivity heatmap with 2-gram vs 3-gram breakdown).
  --phase arms --arms ...   : Phase 2 controlled matched-compute ablation arms (A0, A1a, A1b, A2..A7),
                              reusing one BF16 model load per worker with exact weight restoration between arms.

Designed for 1x 96 GB RTX PRO 6000 Blackwell + 128 GB Host RAM:
  - Text backbone (~70 GB BF16) on cuda:0
  - 20.5B Layer-1 N-gram PLE table (~41 GB BF16) CPU-resident in Host RAM (native Qwen4Moe design)
  - Zero dense 41 GB grad allocations (sparse exact hooks for both Phase 1 probe and Arm A1b!)
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.common import metrics as SM  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight, exact, zero-dependency LoRALinear wrapper (100% clean unwrap)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def get_parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def install_lora_modules(model: nn.Module, module_names: list[str], r: int = 16, alpha: float = 32.0) -> list[str]:
    installed: list[str] = []
    for name in module_names:
        parent, attr = get_parent_and_attr(model, name)
        orig = getattr(parent, attr)
        if isinstance(orig, nn.Linear):
            setattr(parent, attr, LoRALinear(orig, r=r, alpha=alpha))
            installed.append(name)
    return installed


def unwrap_lora_modules(model: nn.Module, installed: list[str]) -> None:
    for name in installed:
        parent, attr = get_parent_and_attr(model, name)
        wrapped = getattr(parent, attr)
        if isinstance(wrapped, LoRALinear):
            setattr(parent, attr, wrapped.base)


# ---------------------------------------------------------------------------
# Exact Qwen4 N-gram hash ID recomputation + sparse CPU AdamW updater (Arm A1b)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ngram_ids(ple_emb: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Reproduce Qwen4MoeTextNGramEmbedding hash indices: (B, L, 16) where [0:8]=2-gram, [8:16]=3-gram."""
    ids = input_ids.long()
    prev = ids.new_full((ids.shape[0], ple_emb.context_len), ple_emb.eos_token_id)
    hist = torch.cat([prev, ids], dim=-1)
    shifted = [ple_emb._shift_right_ignore_eos(hist, shift) for shift in range(ple_emb.ngram_size)]
    blocks = []
    for ngram in range(2, ple_emb.ngram_size + 1):
        start_idx = (ngram - 2) * ple_emb.heads_per_ngram
        end_idx = start_idx + ple_emb.heads_per_ngram
        mixed = shifted[0] * ple_emb.layer_multipliers[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * ple_emb.layer_multipliers[pos])
        vs = ple_emb.ngram_heads_vocab_sizes[start_idx:end_idx]
        off = ple_emb.ngram_heads_offsets[start_idx:end_idx]
        blocks.append(torch.remainder(mixed.unsqueeze(-1), vs.view(1, 1, -1)) + off.view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -ids.shape[1] :]


class SparseNGramAdamW:
    """Exact sparse AdamW on CPU-resident 20.5B ngram_embedding without allocating 41GB dense grads or 164GB states."""

    def __init__(self, ple_emb: nn.Module, lr: float = 5e-4, weight_decay: float = 0.01, betas=(0.9, 0.999), eps: float = 1e-8):
        self.ple_emb = ple_emb
        self.weight = ple_emb.ngram_embedding.weight
        self.head_dim = self.weight.shape[1]
        self.bigram_limit = int(ple_emb.ngram_heads_offsets[ple_emb.heads_per_ngram].item())
        self.lr = lr
        self.wd = weight_decay
        self.b1, self.b2 = betas
        self.eps = eps
        self.step_num = 0
        self.m: dict[int, torch.Tensor] = {}
        self.v: dict[int, torch.Tensor] = {}
        self.orig_backup: dict[int, torch.Tensor] = {}
        self.acc_grad: dict[int, torch.Tensor] = {}
        self._hook_handle = None
        self.total_grad_sq_bigram = 0.0
        self.total_grad_sq_trigram = 0.0

    def attach(self) -> None:
        self.weight.requires_grad_(False)

        def fwd_hook(mod, args, output):
            if not torch.is_grad_enabled():
                return output
            input_ids = args[0]
            ngram_ids = compute_ngram_ids(mod, input_ids).detach().cpu()  # (B, L, 16)
            out = output.detach().requires_grad_(True)

            def bwd_hook(grad: torch.Tensor):
                # grad: (B, L, 16 * head_dim)
                g_cpu = grad.detach().float().view(-1, self.head_dim).cpu()
                ids_flat = ngram_ids.reshape(-1)
                uniq, inv = torch.unique(ids_flat, return_inverse=True)
                summed = torch.zeros((uniq.shape[0], self.head_dim), dtype=torch.float32)
                summed.index_add_(0, inv, g_cpu)
                for i in range(uniq.shape[0]):
                    rid = int(uniq[i].item())
                    gv = summed[i]
                    sq = float(gv.pow(2).sum().item())
                    if rid < self.bigram_limit:
                        self.total_grad_sq_bigram += sq
                    else:
                        self.total_grad_sq_trigram += sq
                    if rid in self.acc_grad:
                        self.acc_grad[rid].add_(gv)
                    else:
                        self.acc_grad[rid] = gv.clone()
                return grad

            out.register_hook(bwd_hook)
            return out

        self._hook_handle = self.ple_emb.register_forward_hook(fwd_hook)

    def detach(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0, grad_scale: float = 1.0) -> None:
        if not self.acc_grad:
            return
        self.step_num += 1
        eff_lr = self.lr * lr_scale
        bc1 = 1.0 - (self.b1 ** self.step_num)
        bc2 = 1.0 - (self.b2 ** self.step_num)
        for rid, g in self.acc_grad.items():
            g = g * grad_scale
            if rid not in self.orig_backup:
                self.orig_backup[rid] = self.weight.data[rid].detach().clone()
            w = self.weight.data[rid].float()
            m = self.m.get(rid)
            v = self.v.get(rid)
            if m is None:
                m = torch.zeros_like(w)
                v = torch.zeros_like(w)
            m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            self.m[rid] = m
            self.v[rid] = v
            if self.wd > 0:
                w.mul_(1.0 - eff_lr * self.wd)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
            w.addcdiv_(m, denom, value=-eff_lr / bc1)
            self.weight.data[rid].copy_(w.to(self.weight.dtype))
        self.acc_grad.clear()

    @torch.no_grad()
    def stats_and_restore(self, restore: bool = True) -> dict:
        n_tot = len(self.orig_backup)
        n_bi = sum(1 for r in self.orig_backup if r < self.bigram_limit)
        n_tri = n_tot - n_bi
        deltas = []
        for rid, orig in self.orig_backup.items():
            cur = self.weight.data[rid].float()
            deltas.append(float((cur - orig.float()).norm().item()))
            if restore:
                self.weight.data[rid].copy_(orig)
        return {
            "unique_buckets_updated": n_tot,
            "bigram_buckets_updated": n_bi,
            "trigram_buckets_updated": n_tri,
            "mean_bucket_delta_l2": round(sum(deltas) / max(1, len(deltas)), 6),
            "max_bucket_delta_l2": round(max(deltas) if deltas else 0.0, 6),
            "total_grad_rms_bigram": round(math.sqrt(self.total_grad_sq_bigram / max(1, n_bi * self.head_dim)), 6),
            "total_grad_rms_trigram": round(math.sqrt(self.total_grad_sq_trigram / max(1, n_tri * self.head_dim)), 6),
        }


# ---------------------------------------------------------------------------
# Prompt formatting & tokenization helpers (non-thinking Qwen4 chat template)
# ---------------------------------------------------------------------------
def build_prompt_ids(tokenizer, system: str, user: str) -> list[int]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        out = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    return list(out)


def encode_sft_example(tokenizer, row: dict, max_len: int = 384) -> tuple[list[int], list[int]]:
    prompt_ids = build_prompt_ids(tokenizer, row["system"], row["user"])
    ans_ids = tokenizer.encode(row["assistant"], add_special_tokens=False) + [tokenizer.eos_token_id]
    full_ids = (prompt_ids + ans_ids)[:max_len]
    prompt_cut = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_cut + full_ids[prompt_cut:]
    return full_ids, labels


def collate_sft_batch(
    pairs: list[tuple[list[int], list[int]]], pad_id: int, device: str | torch.device = "cuda:0"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad micro-batch to longest sequence in batch (mask=0, labels=-100 on pad tokens)."""
    max_l = max(len(ids) for ids, _ in pairs)
    inp_list, mask_list, lab_list = [], [], []
    for ids, labs in pairs:
        pad = max_l - len(ids)
        inp_list.append(ids + [pad_id] * pad)
        mask_list.append([1] * len(ids) + [0] * pad)
        lab_list.append(labs + [-100] * pad)
    return (
        torch.tensor(inp_list, dtype=torch.long, device=device),
        torch.tensor(mask_list, dtype=torch.long, device=device),
        torch.tensor(lab_list, dtype=torch.long, device=device),
    )


def _set_use_cache(model, enabled: bool) -> None:
    model.config.use_cache = enabled
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = enabled


def _attach_input_require_grads(model):
    """Attach a removable forward hook so input embeddings require grad during gradient checkpointing."""
    def _make_req_grad(_mod, _inp, out):
        if isinstance(out, torch.Tensor) and torch.is_grad_enabled() and not out.requires_grad:
            out.requires_grad_(True)
    return model.get_input_embeddings().register_forward_hook(_make_req_grad)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# Model loader (100% pure BF16 backbone on 96GB Blackwell + CPU-resident 20.5B N-gram table)
# ---------------------------------------------------------------------------
def load_qwen4_model(model_id: str):
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    print(f"Loading tokenizer & BF16 model: {model_id} ...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load cleanly onto CPU first (zero accelerate offload hooks, zero meta tensors!), drop vision tower,
    # then place the entire ~70 GB BF16 text backbone on cuda:0 while keeping the 41 GB 20.5B ngram_embedding
    # strictly CPU-resident (Qwen4MoeTextNGramEmbedding.forward natively gathers on CPU and moves lookup to cuda:0).
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    ngram_emb = ple_emb.ngram_embedding
    ple_emb.ngram_embedding = None
    model.to("cuda:0")
    ple_emb.ngram_embedding = ngram_emb
    gc.collect()
    torch.cuda.empty_cache()

    # Verify zero meta tensors, full backbone on cuda:0, and 20.5B ngram table on CPU!
    bad_devs = [
        (n, str(p.device))
        for n, p in model.named_parameters()
        if ("ngram_embedding" not in n and p.device.type != "cuda")
        or ("ngram_embedding" in n and p.device.type != "cpu")
    ]
    assert not bad_devs, f"Unexpected parameter device placement: {bad_devs[:5]}"
    ple_dev = ngram_emb.weight.device
    gpu_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded in {time.time()-t0:.1f}s | GPU allocated={gpu_gb:.2f} GB | ngram_embedding device={ple_dev}", flush=True)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Phase 1A: Exact 4-Stream N-gram PLE Gate Measurement (also run after every arm!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def measure_ple_gate_profile(model, tokenizer, probe_rows: list[dict]) -> dict:
    """Measure exact 4-stream PLE gate activations sigmoid(signed_sqrt(<q,k>/sqrt(d))) across token types & langs."""
    ple = model.model.language_model.layers[1].ple
    model.eval()
    _set_use_cache(model, False)

    captured: dict[str, torch.Tensor] = {}

    def ple_hook(mod, args, kwargs, output):
        with torch.no_grad():
            hidden_states = args[0]
            input_ids = args[1] if len(args) > 1 else kwargs["input_ids"]
            embeddings = mod.ple_embedding(input_ids, None)
            key_normed = mod.norm_key(mod.key_proj(embeddings)).unflatten(-1, (mod.hc_count, mod.hidden_size))
            query_normed = mod.norm_query(hidden_states).unflatten(-1, (mod.hc_count, mod.hidden_size))
            raw_gate = (key_normed * query_normed).sum(dim=-1) / math.sqrt(mod.hidden_size)
            sg = raw_gate.abs().clamp_min(1e-6).sqrt() * raw_gate.sign()
            alpha = torch.sigmoid(sg).float().cpu()  # (B, L, 4)
            out_norm = output.float().norm(dim=-1).cpu()  # (B, L)
            captured["alpha"] = alpha
            captured["out_norm"] = out_norm

    handle = ple.register_forward_hook(ple_hook, with_kwargs=True)
    group_streams: dict[str, list[list[float]]] = collections.defaultdict(list)
    group_norms: dict[str, list[float]] = collections.defaultdict(list)
    lang_streams: dict[str, list[list[float]]] = collections.defaultdict(list)
    span_streams: dict[str, list[list[float]]] = collections.defaultdict(list)

    try:
        for row in probe_rows:
            prompt_ids = build_prompt_ids(tokenizer, row["system"], row["user"])
            ans_ids = tokenizer.encode(row["assistant"], add_special_tokens=False)
            full_ids = (prompt_ids + ans_ids)[:384]
            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            captured.clear()
            _ = model(input_ids=inp, use_cache=False)
            alpha = captured["alpha"][0]  # (L, 4)
            out_norm = captured["out_norm"][0]  # (L,)
            p_len = min(len(prompt_ids), alpha.shape[0])
            grp = row["diag_group"]
            lang = row.get("lang", "unk")

            # Source text region (last portion of prompt) vs assistant completion region
            if p_len > 10:
                src_slice = alpha[max(0, p_len - 48) : p_len]
                group_streams[f"{grp}_source"].append(src_slice.mean(dim=0).tolist())
                group_norms[f"{grp}_source"].append(float(out_norm[max(0, p_len - 48) : p_len].mean().item()))
                lang_streams[lang].append(src_slice.mean(dim=0).tolist())
            if alpha.shape[0] > p_len:
                ans_slice = alpha[p_len:]
                group_streams[f"{grp}_target"].append(ans_slice.mean(dim=0).tolist())
                group_norms[f"{grp}_target"].append(float(out_norm[p_len:].mean().item()))

            # Fine-grained error-span vs clean-token comparison INSIDE the exact same GEC error sentence!
            if grp == "gec_err" and row.get("edits"):
                wrong_toks = set()
                for e in row["edits"]:
                    w = (e.get("wrong") or "").strip()
                    if w:
                        wrong_toks.update(tokenizer.encode(w, add_special_tokens=False))
                        wrong_toks.update(tokenizer.encode(" " + w, add_special_tokens=False))
                src_tok_ids = tokenizer.encode(row["source"], add_special_tokens=False)
                # Locate source tokens inside prompt
                src_start = max(0, p_len - len(src_tok_ids) - 4)
                for pos in range(src_start, p_len):
                    tid = full_ids[pos]
                    bucket = "error_span_tok" if tid in wrong_toks else "context_clean_tok"
                    span_streams[bucket].append(alpha[pos].tolist())
    finally:
        handle.remove()

    def _agg(vecs: list[list[float]]) -> dict:
        if not vecs:
            return {"n": 0, "mean_all": 0.0, "per_stream": [0.0, 0.0, 0.0, 0.0]}
        t = torch.tensor(vecs, dtype=torch.float32)
        ps = t.mean(dim=0).tolist()
        return {
            "n": len(vecs),
            "mean_all": round(float(t.mean().item()), 4),
            "per_stream": [round(x, 4) for x in ps],
        }

    return {
        "by_group": {k: {**_agg(v), "mean_out_norm": round(sum(group_norms[k]) / max(1, len(group_norms[k])), 3)} for k, v in sorted(group_streams.items())},
        "by_lang": {k: _agg(v) for k, v in sorted(lang_streams.items())},
        "error_vs_clean_tokens_in_same_sentence": {k: _agg(v) for k, v in sorted(span_streams.items())},
    }


# ---------------------------------------------------------------------------
# Phase 1B: Full 40-Layer x 10-Subsystem Exact Gradient Sensitivity Heatmap
# ---------------------------------------------------------------------------
def measure_gradient_heatmap(model, tokenizer, train_rows: list[dict], samples_per_task: int = 24) -> dict:
    """Compute exact per-layer x per-subsystem gradient norms & relative sensitivity across GEC, MT, and Explained GEC.

    Uses register_post_accumulate_grad_hook to immediately free each param's .grad on GPU, keeping extra VRAM < 2 GB
    even while measuring exact gradients across ALL 35B parameters (including all 256 routed experts!).
    """
    model.train()
    _set_use_cache(model, False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    req_grad_h = _attach_input_require_grads(model)

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    head_dim = ple_emb.ngram_embedding.weight.shape[1]
    n_heads_per = ple_emb.heads_per_ngram  # 8

    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in train_rows:
        by_task[r["task"]].append(r)

    task_reports: dict[str, dict] = {}
    param_meta: dict[str, tuple[str, int | None, int, float]] = {}
    try:
        for pname, p in model.named_parameters():
            sub, lidx = SM.classify_param_subsystem(pname)
            if sub in ("vision", "mtp", "ple_ngram_table"):
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            with torch.no_grad():
                wnorm_sq = float(p.detach().float().pow(2).sum().item())
            param_meta[pname] = (sub, lidx, p.numel(), wnorm_sq)

        for task_name in ("gec", "mt", "gec_explained"):
            subset = by_task[task_name][:samples_per_task]
            n_samp = max(1, len(subset))
            grad_sq: dict[str, float] = collections.defaultdict(float)
            ngram_bi_sq = 0.0
            ngram_tri_sq = 0.0
            ngram_tok_cnt = 0

            handles = []
            for pname, p in model.named_parameters():
                if pname not in param_meta:
                    continue

                def _make_cb(nm: str):
                    def _cb(param):
                        if param.grad is not None:
                            grad_sq[nm] += float(param.grad.detach().float().pow(2).sum().item())
                            param.grad = None
                    return _cb

                handles.append(p.register_post_accumulate_grad_hook(_make_cb(pname)))

            def _ple_fwd_hook(mod, args, output):
                if not torch.is_grad_enabled():
                    return output
                out = output.detach().requires_grad_(True)

                def _ple_bwd(grad: torch.Tensor):
                    nonlocal ngram_bi_sq, ngram_tri_sq, ngram_tok_cnt
                    # grad: (B, L, 16 * head_dim) -> [:, :, :8*d] = bigrams, [:, :, 8*d:] = trigrams
                    g = grad.detach().float()
                    split_pt = n_heads_per * head_dim
                    ngram_bi_sq += float(g[..., :split_pt].pow(2).sum().item())
                    ngram_tri_sq += float(g[..., split_pt:].pow(2).sum().item())
                    ngram_tok_cnt += g.shape[0] * g.shape[1]
                    return grad

                out.register_hook(_ple_bwd)
                return out

            ple_h = ple_emb.register_forward_hook(_ple_fwd_hook)
            tot_loss = 0.0
            try:
                for row in subset:
                    ids, labels = encode_sft_example(tokenizer, row, max_len=320)
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    lab = torch.tensor([labels], dtype=torch.long, device="cuda:0")
                    out = model(input_ids=inp, labels=lab, use_cache=False)
                    tot_loss += float(out.loss.detach().item())
                    out.loss.backward()
            finally:
                ple_h.remove()
                for h in handles:
                    h.remove()

            # Aggregate expected per-sample gradient energy (invariant to samples_per_task!)
            sub_agg: dict[str, dict] = collections.defaultdict(lambda: {"g_sq": 0.0, "w_sq": 0.0, "numel": 0})
            layer_agg: dict[str, dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
            layer_numel: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
            depth_agg: dict[str, dict] = collections.defaultdict(lambda: {"g_sq": 0.0, "w_sq": 0.0, "numel": 0})

            for pname, (sub, lidx, numel, w_sq) in param_meta.items():
                gs = grad_sq.get(pname, 0.0) / n_samp
                sub_agg[sub]["g_sq"] += gs
                sub_agg[sub]["w_sq"] += w_sq
                sub_agg[sub]["numel"] += numel
                if lidx is not None:
                    layer_agg[str(lidx)][sub] += gs
                    layer_numel[str(lidx)][sub] += numel
                    band = "early_0_12" if lidx <= 12 else ("mid_13_27" if lidx <= 27 else "late_28_39")
                    depth_agg[band]["g_sq"] += gs
                    depth_agg[band]["w_sq"] += w_sq
                    depth_agg[band]["numel"] += numel

            sub_summary = {}
            for sub, d in sub_agg.items():
                gnorm = math.sqrt(d["g_sq"])
                wnorm = math.sqrt(max(1e-12, d["w_sq"]))
                rms = math.sqrt(d["g_sq"] / max(1, d["numel"]))
                sub_summary[sub] = {
                    "numel": d["numel"],
                    "grad_l2": round(gnorm, 5),
                    "rel_grad_to_weight": round(gnorm / wnorm, 7),
                    "grad_rms_per_param": round(rms, 8),
                }

            # Add exact bigram vs trigram active-slice gradient RMS (per active token element)
            bi_elems = max(1, ngram_tok_cnt * n_heads_per * head_dim)
            sub_summary["ple_ngram_active_bigram"] = {
                "active_elems": bi_elems,
                "grad_l2": round(math.sqrt(ngram_bi_sq / n_samp), 5),
                "grad_rms_per_active_elem": round(math.sqrt(ngram_bi_sq / bi_elems), 8),
            }
            sub_summary["ple_ngram_active_trigram"] = {
                "active_elems": bi_elems,
                "grad_l2": round(math.sqrt(ngram_tri_sq / n_samp), 5),
                "grad_rms_per_active_elem": round(math.sqrt(ngram_tri_sq / bi_elems), 8),
            }

            layer_rms = {}
            for lk in sorted(layer_agg.keys(), key=int):
                layer_rms[lk] = {
                    sub: round(math.sqrt(gs / max(1, layer_numel[lk][sub])), 8)
                    for sub, gs in layer_agg[lk].items()
                }

            depth_summary = {
                b: {
                    "grad_l2": round(math.sqrt(d["g_sq"]), 5),
                    "rel_grad_to_weight": round(math.sqrt(d["g_sq"]) / math.sqrt(max(1e-12, d["w_sq"])), 7),
                    "grad_rms_per_param": round(math.sqrt(d["g_sq"] / max(1, d["numel"])), 8),
                }
                for b, d in depth_agg.items()
            }

            task_reports[task_name] = {
                "n_samples": len(subset),
                "mean_loss": round(tot_loss / n_samp, 4),
                "by_subsystem": sub_summary,
                "by_depth_band": depth_summary,
                "by_layer_rms": layer_rms,
            }
            print(f"[GradHeatmap:{task_name}] loss={task_reports[task_name]['mean_loss']} | PLE_bi_rms={sub_summary['ple_ngram_active_bigram']['grad_rms_per_active_elem']:.2e} | PLE_tri_rms={sub_summary['ple_ngram_active_trigram']['grad_rms_per_active_elem']:.2e} | PLE_gate_rms={sub_summary['ple_gate_conv']['grad_rms_per_param']:.2e}", flush=True)
    finally:
        req_grad_h.remove()
        model.gradient_checkpointing_disable()
        # Refreeze everything cleanly
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
    return task_reports


# ---------------------------------------------------------------------------
# Unified Evaluation Suite (fast teacher-forcing NLL + batched greedy generation)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_eval_nll(model, tokenizer, rows: list[dict], max_len: int = 384) -> float:
    model.eval()
    _set_use_cache(model, False)
    tot_nll = 0.0
    tot_tok = 0
    for r in rows:
        ids, labels = encode_sft_example(tokenizer, r, max_len=max_len)
        n_ans = sum(1 for x in labels if x != -100)
        if n_ans <= 0:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        lab = torch.tensor([labels], dtype=torch.long, device="cuda:0")
        out = model(input_ids=inp, labels=lab, use_cache=False)
        tot_nll += float(out.loss.item()) * n_ans
        tot_tok += n_ans
    return round(tot_nll / max(1, tot_tok), 4)


@torch.no_grad()
def generate_batched(model, tokenizer, rows: list[dict], batch_size: int = 16, max_new_tokens: int = 112) -> list[str]:
    model.eval()
    _set_use_cache(model, True)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    preds: list[str] = [""] * len(rows)

    # Ensure deterministic greedy decoding with zero sampling-flag warnings
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    # Sort by prompt length for minimal left-padding waste
    indexed = [(i, build_prompt_ids(tokenizer, r["system"], r["user"])) for i, r in enumerate(rows)]
    indexed.sort(key=lambda x: len(x[1]))

    try:
        for start in range(0, len(indexed), batch_size):
            chunk = indexed[start : start + batch_size]
            max_l = max(len(ids) for _, ids in chunk)
            pad_id = tokenizer.pad_token_id
            inp_list = [[pad_id] * (max_l - len(ids)) + ids for _, ids in chunk]
            mask_list = [[0] * (max_l - len(ids)) + [1] * len(ids) for _, ids in chunk]
            inp = torch.tensor(inp_list, dtype=torch.long, device="cuda:0")
            mask = torch.tensor(mask_list, dtype=torch.long, device="cuda:0")
            gen = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for b_idx, (orig_i, _) in enumerate(chunk):
                new_toks = gen[b_idx, max_l:]
                text = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
                # Strip any stray think tags defensively
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                preds[orig_i] = text
    finally:
        tokenizer.padding_side = orig_side
    return preds


def run_unified_eval(model, tokenizer, data_dir: Path, eval_bs: int = 16, quick_nll_only: bool = False) -> dict:
    t0 = time.time()
    gec_primary = load_jsonl(data_dir / "eval_gec_12l.jsonl")
    gec_multi = load_jsonl(data_dir / "eval_gec_multi.jsonl")
    mt_eval = load_jsonl(data_dir / "eval_mt.jsonl")
    ret_eval = load_jsonl(data_dir / "eval_retention.jsonl")

    nll = {
        "gec_primary_nll": compute_eval_nll(model, tokenizer, gec_primary[:80]),
        "gec_multi_nll": compute_eval_nll(model, tokenizer, gec_multi[:80]),
        "mt_nll": compute_eval_nll(model, tokenizer, mt_eval[:80]),
        "retention_nll": compute_eval_nll(model, tokenizer, ret_eval),
    }
    if quick_nll_only:
        return {"nll": nll, "eval_sec": round(time.time() - t0, 1)}

    preds_ende = generate_batched(model, tokenizer, gec_primary, batch_size=eval_bs, max_new_tokens=112)
    preds_multi = generate_batched(model, tokenizer, gec_multi, batch_size=eval_bs, max_new_tokens=112)
    preds_mt = generate_batched(model, tokenizer, mt_eval, batch_size=eval_bs, max_new_tokens=112)
    preds_ret = generate_batched(model, tokenizer, ret_eval, batch_size=eval_bs, max_new_tokens=32)

    en_idx = [i for i, r in enumerate(gec_primary) if r["lang"] == "en"]
    de_idx = [i for i, r in enumerate(gec_primary) if r["lang"] == "de"]
    xy_idx = [i for i, r in enumerate(mt_eval) if r["is_direct_xy"]]
    enx_idx = [i for i, r in enumerate(mt_eval) if not r["is_direct_xy"]]

    res = {
        "nll": nll,
        "gec_primary_all": SM.score_gec_predictions(gec_primary, preds_ende),
        "gec_en": SM.score_gec_predictions([gec_primary[i] for i in en_idx], [preds_ende[i] for i in en_idx]),
        "gec_de": SM.score_gec_predictions([gec_primary[i] for i in de_idx], [preds_ende[i] for i in de_idx]),
        "gec_multi_10l": SM.score_gec_predictions(gec_multi, preds_multi),
        "mt_all_chrfpp": round(SM.corpus_chrfpp(preds_mt, [r["reference"] for r in mt_eval]), 2),
        "mt_direct_xy_chrfpp": round(SM.corpus_chrfpp([preds_mt[i] for i in xy_idx], [mt_eval[i]["reference"] for i in xy_idx]), 2),
        "mt_enx_chrfpp": round(SM.corpus_chrfpp([preds_mt[i] for i in enx_idx], [mt_eval[i]["reference"] for i in enx_idx]), 2),
        "retention": SM.score_retention(ret_eval, preds_ret),
        "eval_sec": round(time.time() - t0, 1),
    }
    return res


# ---------------------------------------------------------------------------
# Phase 1C: N-gram PLE Scaling / Knockout Sweep (0.0x, 0.5x, 1.0x, 1.5x)
# ---------------------------------------------------------------------------
def run_ple_knockout_sweep(model, tokenizer, data_dir: Path, eval_bs: int = 16) -> dict:
    ple = model.model.language_model.layers[1].ple
    out = {}
    # Subsample 80 EN/DE + 60 MT + 40 Retention for fast knockout generation (~4 min total for 4 scales)
    gec_sub = load_jsonl(data_dir / "eval_gec_12l.jsonl")[:80]
    mt_sub = load_jsonl(data_dir / "eval_mt.jsonl")[:60]
    ret_sub = load_jsonl(data_dir / "eval_retention.jsonl")

    for scale in (0.0, 0.5, 1.0, 1.5):
        handle = ple.register_forward_hook(lambda m, i, o, s=scale: o * s)
        try:
            nll_gec = compute_eval_nll(model, tokenizer, gec_sub[:40])
            nll_mt = compute_eval_nll(model, tokenizer, mt_sub[:40])
            nll_ret = compute_eval_nll(model, tokenizer, ret_sub)
            p_gec = generate_batched(model, tokenizer, gec_sub, batch_size=eval_bs, max_new_tokens=96)
            p_mt = generate_batched(model, tokenizer, mt_sub, batch_size=eval_bs, max_new_tokens=96)
            p_ret = generate_batched(model, tokenizer, ret_sub, batch_size=eval_bs, max_new_tokens=32)
            out[f"scale_{scale:.1f}"] = {
                "nll_gec": nll_gec,
                "nll_mt": nll_mt,
                "nll_retention": nll_ret,
                "gec_primary_sub": SM.score_gec_predictions(gec_sub, p_gec),
                "mt_sub_chrfpp": round(SM.corpus_chrfpp(p_mt, [r["reference"] for r in mt_sub]), 2),
                "retention": SM.score_retention(ret_sub, p_ret),
            }
            print(f"[PLE-Knockout scale={scale:.1f}] gec_f05={out[f'scale_{scale:.1f}']['gec_primary_sub']['f05']} oe={out[f'scale_{scale:.1f}']['gec_primary_sub']['over_edit_rate']} mt_chrF++={out[f'scale_{scale:.1f}']['mt_sub_chrfpp']} ret={out[f'scale_{scale:.1f}']['retention']['accuracy']} nll_gec={nll_gec} nll_mt={nll_mt}", flush=True)
        finally:
            handle.remove()
    return out


# ---------------------------------------------------------------------------
# Phase 2: Controlled Single-Arm Trainer with Exact Restore
# ---------------------------------------------------------------------------
def run_arm(
    model,
    tokenizer,
    arm: str,
    data_dir: Path,
    out_dir: Path,
    steps: int = 250,
    micro_bs: int = 4,
    grad_accum: int = 4,
    lora_r: int = 16,
    eval_bs: int = 16,
    seed: int = 42,
) -> dict:
    spec = SM.ARM_SPECS[arm]
    eff_bs = micro_bs * grad_accum
    print(f"\n==================== ARM {arm}: {spec['desc']} (micro_bs={micro_bs} x accum={grad_accum} = {eff_bs}) ====================", flush=True)
    t_start = time.time()

    # Freeze all base params first
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None

    linear_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    param_names = [n for n, _ in model.named_parameters()]
    lora_targets, full_targets = SM.select_arm_modules(linear_names, param_names, arm)

    # Backup original full-trained params so we can restore pristine base model after this arm!
    full_backup: dict[str, torch.Tensor] = {}
    param_map = dict(model.named_parameters())
    for pname in full_targets:
        p = param_map[pname]
        full_backup[pname] = p.detach().cpu().clone()
        p.requires_grad_(True)

    installed_lora = install_lora_modules(model, lora_targets, r=lora_r, alpha=lora_r * 2.0)

    # Optional sparse CPU AdamW for Arm A1b (20.5B N-gram embedding table)
    sparse_ngram = None
    if spec.get("sparse_ngram"):
        ple_emb = model.model.language_model.layers[1].ple.ple_embedding
        sparse_ngram = SparseNGramAdamW(ple_emb, lr=spec.get("ngram_lr", 5e-4))
        sparse_ngram.attach()

    # Census of trainable parameters by subsystem
    trainable_by_sub: dict[str, int] = collections.Counter()
    opt_groups_main = []
    opt_groups_router = []
    for pname, p in model.named_parameters():
        if p.requires_grad:
            sub, _ = SM.classify_param_subsystem(pname)
            trainable_by_sub[sub] += p.numel()
            if sub == "router_gate" and "router_lr" in spec:
                opt_groups_router.append(p)
            else:
                opt_groups_main.append(p)
    tot_trainable = sum(trainable_by_sub.values())
    print(
        f"[Arm {arm}] LoRA modules={len(installed_lora)} | Full params={len(full_targets)} | "
        f"Total GPU trainable={tot_trainable:,} | sparse_ngram={bool(sparse_ngram)} | "
        f"by_sub={dict(trainable_by_sub)}",
        flush=True,
    )

    loss_curve: list[dict] = []
    train_sec = 0.0
    if arm != "A0" and (tot_trainable > 0 or sparse_ngram is not None):
        train_rows = load_jsonl(data_dir / "train.jsonl")
        rng = random.Random(seed)
        order = list(range(len(train_rows)))
        rng.shuffle(order)

        param_groups = []
        if opt_groups_main:
            param_groups.append({"params": opt_groups_main, "lr": spec["lr"], "weight_decay": 0.01})
        if opt_groups_router:
            param_groups.append({"params": opt_groups_router, "lr": spec["router_lr"], "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(param_groups) if param_groups else None

        model.train()
        _set_use_cache(model, False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        req_grad_h = _attach_input_require_grads(model)

        warmup = max(1, int(steps * 0.08))
        t_tr = time.time()
        cursor = 0
        try:
            for step in range(1, steps + 1):
                if step <= warmup:
                    lr_scale = step / warmup
                else:
                    prog = (step - warmup) / max(1, steps - warmup)
                    lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    for pg in optimizer.param_groups:
                        base_lr = spec["router_lr"] if (pg is optimizer.param_groups[-1] and opt_groups_router) else spec["lr"]
                        pg["lr"] = base_lr * lr_scale

                step_loss = 0.0
                valid_micro = 0
                for _ in range(grad_accum):
                    pairs: list[tuple[list[int], list[int]]] = []
                    for _ in range(micro_bs):
                        if cursor >= len(order):
                            rng.shuffle(order)
                            cursor = 0
                        row = train_rows[order[cursor]]
                        cursor += 1
                        ids, labels = encode_sft_example(tokenizer, row, max_len=384)
                        if any(x != -100 for x in labels):
                            pairs.append((ids, labels))
                    if not pairs:
                        continue
                    inp, attn_mask, lab = collate_sft_batch(pairs, tokenizer.pad_token_id, device="cuda:0")
                    out = model(input_ids=inp, attention_mask=attn_mask, labels=lab, use_cache=False)
                    loss = out.loss / grad_accum
                    loss.backward()
                    step_loss += float(out.loss.detach().item())
                    valid_micro += 1

                if optimizer is not None:
                    all_p = [p for pg in optimizer.param_groups for p in pg["params"]]
                    torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                    optimizer.step()
                if sparse_ngram is not None:
                    sparse_ngram.step(lr_scale=lr_scale, grad_scale=1.0)

                mean_l = step_loss / max(1, valid_micro)
                if step == 1 or step % 25 == 0 or step == steps:
                    elapsed = time.time() - t_tr
                    loss_curve.append({"step": step, "loss": round(mean_l, 4), "lr_scale": round(lr_scale, 4), "sec": round(elapsed, 1)})
                    print(f"[Arm {arm} step {step:3d}/{steps}] loss={mean_l:.4f} lr_scale={lr_scale:.3f} elapsed={elapsed:.0f}s", flush=True)
        finally:
            req_grad_h.remove()
            model.gradient_checkpointing_disable()

        train_sec = round(time.time() - t_tr, 1)
        if optimizer is not None:
            del optimizer
        gc.collect()
        torch.cuda.empty_cache()

    probe_rows = load_jsonl(data_dir / "probe_diag.jsonl")
    ple_after = measure_ple_gate_profile(model, tokenizer, probe_rows)
    eval_res = run_unified_eval(model, tokenizer, data_dir, eval_bs=eval_bs)

    # Save compact trained adapter weights for top/champion arms (A6, A7, A1a, A2)
    adapter_path = None
    if arm in ("A1a", "A2", "A6", "A7"):
        adapter_sd = {}
        for pname, p in model.named_parameters():
            if p.requires_grad:
                adapter_sd[pname] = p.detach().cpu()
        adapter_path = out_dir / f"adapter_{arm}.pt"
        torch.save(adapter_sd, adapter_path)

    # Restore pristine base weights cleanly for the next arm on this worker!
    sparse_stats = None
    if sparse_ngram is not None:
        sparse_ngram.detach()
        sparse_stats = sparse_ngram.stats_and_restore(restore=True)
    unwrap_lora_modules(model, installed_lora)
    param_map_after = dict(model.named_parameters())
    with torch.no_grad():
        for pname, orig in full_backup.items():
            param_map_after[pname].data.copy_(orig.to(param_map_after[pname].device))
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "arm": arm,
        "desc": spec["desc"],
        "steps": 0 if arm == "A0" else steps,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "eff_batch_size": eff_bs,
        "lora_r": lora_r,
        "trainable_gpu_params": tot_trainable,
        "trainable_by_subsystem": dict(trainable_by_sub),
        "n_lora_modules": len(installed_lora),
        "n_full_params": len(full_targets),
        "sparse_ngram_stats": sparse_stats,
        "train_sec": train_sec,
        "total_sec": round(time.time() - t_start, 1),
        "loss_curve": loss_curve,
        "eval": eval_res,
        "ple_gate_profile": ple_after,
    }
    out_file = out_dir / f"result_{arm}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== ARM {arm} DONE ({report['total_sec']}s) | "
        f"GEC_PRIMARY F0.5={eval_res['gec_primary_all']['f05']} OE={eval_res['gec_primary_all']['over_edit_rate']} | "
        f"GEC_10L F0.5={eval_res['gec_multi_10l']['f05']} OE={eval_res['gec_multi_10l']['over_edit_rate']} | "
        f"MT chrF++={eval_res['mt_all_chrfpp']} (XY={eval_res['mt_direct_xy_chrfpp']}) | "
        f"Retention={eval_res['retention']['accuracy']} ===",
        flush=True,
    )
    return report


def maybe_upload_file(stage_repo: str | None, local_path: Path, rel_path: str) -> None:
    if not stage_repo or not os.environ.get("HF_TOKEN"):
        return
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.repo_info(stage_repo, repo_type="dataset")
    assert info.private, "ABORT: stage repo must be private!"
    for attempt in range(1, 8):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=rel_path,
                repo_id=stage_repo,
                repo_type="dataset",
                commit_message=f"Upload study artifact {rel_path}",
            )
            assert api.file_exists(repo_id=stage_repo, repo_type="dataset", filename=rel_path)
            print(f"[HF_STAGE_OK] {rel_path}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[HF_STAGE_RETRY {attempt}] {rel_path}: {exc}", flush=True)
            time.sleep(min(20, attempt * 4))
    raise RuntimeError(f"Failed to upload {rel_path} after retries")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-probe", action="store_true", help="Run Phase 1 diagnostic probe (PLE gate + knockout + 40L grad heatmap)")
    ap.add_argument("--arms", default="", help="Comma-separated arms to run (e.g. A0,A1a,A1b)")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage-repo", default="", help="Private HF staging dataset repo for immediate per-arm upload")
    ap.add_argument("--stage-prefix", default="study_qwen4_v1", help="Folder prefix inside private HF staging repo")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_qwen4_model(args.model)

    if args.run_probe:
        print("\n==================== PHASE 1: DIAGNOSTIC PROBE ====================", flush=True)
        t0 = time.time()
        probe_rows = load_jsonl(args.data_dir / "probe_diag.jsonl")
        train_rows = load_jsonl(args.data_dir / "train.jsonl")
        ple_profile = measure_ple_gate_profile(model, tokenizer, probe_rows)
        knockout = run_ple_knockout_sweep(model, tokenizer, args.data_dir, eval_bs=args.eval_bs)
        grad_heatmap = measure_gradient_heatmap(model, tokenizer, train_rows, samples_per_task=24)
        probe_report = {
            "model": args.model,
            "elapsed_sec": round(time.time() - t0, 1),
            "ple_gate_profile": ple_profile,
            "ple_knockout_sweep": knockout,
            "gradient_heatmap": grad_heatmap,
        }
        p_out = args.out_dir / "phase1_probe.json"
        p_out.write_text(json.dumps(probe_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"=== PHASE 1 COMPLETE ({probe_report['elapsed_sec']}s) -> {p_out} ===", flush=True)
        maybe_upload_file(args.stage_repo or None, p_out, f"{args.stage_prefix}/phase1_probe.json")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        run_arm(
            model,
            tokenizer,
            arm,
            args.data_dir,
            args.out_dir,
            steps=args.steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            eval_bs=args.eval_bs,
            seed=args.seed,
        )
        maybe_upload_file(args.stage_repo or None, args.out_dir / f"result_{arm}.json", f"{args.stage_prefix}/result_{arm}.json")
        ap_file = args.out_dir / f"adapter_{arm}.pt"
        if ap_file.is_file():
            maybe_upload_file(args.stage_repo or None, ap_file, f"{args.stage_prefix}/adapter_{arm}.pt")

    print("=== ALL REQUESTED STUDY PHASES COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
