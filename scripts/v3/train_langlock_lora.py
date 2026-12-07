#!/usr/bin/env python3
"""Train fresh Quantization-Proof EuroLangLock Pure-LoRA adapters for Qwen4-35B-A3B.

Key innovations:
  1. Pure-LoRA surgical placement (`LangLock_DropIn_rsLoRA`, 0 `modules_to_save`, `index_qk_proj`
     omitted): Mid-QSA L{11,15,19,23} r=16, Outer-QSA r=8, Late-Shared L{24..39} r=16,
     Mid-Shared L{12..23} r=8, Late-DeltaNet L{24..39} r=8 @ 4e-5, rsLoRA (`alpha/sqrt(r)`).
     Early L{0..11} & 20.5B N-gram PLE stay 100% frozen -> preserves general retention!
  2. Quantization-Proof Margin Script-Lock Loss (`script_lock_chunked_ce_loss`) fused directly
     inside 256-token checkpointed valid-token `lm_head` CE (0 extra permanent VRAM):
       - Exact next-token CE
       - Forbidden-script LogSumExp Unlikelihood (`-log(1 - P_forbidden)`)
       - Smooth Top-K Forbidden Logit Margin Moat (`softplus(lse_topk_forb - (z_target - M))`,
         default M = 6.0 logits so 4-bit Q4_K_M / MLX-4bit / NVFP4 jitter cannot flip a Cyrillic
         homoglyph or Han/Kanji token over the winner!)
       - Per-sample `lock_active` switch so intentional cross-script examples get 0 penalty!
  3. Single-VRAM-load multi-language sweep (`--langs en,de,...,uk,universal`) + automatic
     export to PEFT + `llama.cpp` GGUF + Apple Silicon `mlx-lm`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.v3.arch_recipes import (
    DELTANET_LEAVES,
    FlexLoRALinear,
    LAYER_RE,
    SHARED_LEAVES,
    get_parent_and_attr,
    unwrap_arch_adapter,
)
from scripts.v3.fast_bf16_trainer import (
    FrozenPLEPrefetcher,
    LengthBucketBatchSampler,
    configure_selective_checkpointing,
    restore_selective_checkpointing,
)
from scripts.v3.script_lock_vocab import (
    EURO_LANGS,
    LANG_NAMES,
    LATIN_EURO_LANGS,
    analyze_script_leaks,
    build_lang_forbidden_mask,
    build_vocab_script_masks,
    split_think_and_answer,
)

# Omit `index_qk_proj` (exact zero gradient through discrete QSA top-k selection)
LANGLOCK_QSA_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj"}

LANGLOCK_SPEC = {
    "desc": "Pure Drop-In LangLock rsLoRA (Mid-QSA r=16, Outer-QSA r=8, Late-Shared r=16, Mid-Shared r=8, Late-DeltaNet r=8 @ 4e-5, no index_qk_proj, 0 modules_to_save)",
    "use_rslora": True,
    "default_r": 16,
    "default_alpha": 16.0,
    "lr_qsa": 1.5e-4,
    "lr_shared": 1.5e-4,
    "lr_deltanet": 4.0e-5,
}


def _layer_idx(name: str) -> int | None:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def select_langlock_modules(linear_names: list[str]) -> dict[str, tuple[int, float, str]]:
    """Select pure-LoRA target modules (`0` modules_to_save, `index_qk_proj` excluded)."""
    lora_plan: dict[str, tuple[int, float, str]] = {}
    for mname in sorted(linear_names):
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        li = _layer_idx(mname)
        if li is None:
            continue
        leaf = mname.rsplit(".", 1)[-1]

        if ".self_attn." in mname and leaf in LANGLOCK_QSA_LEAVES:
            r = 16 if li in (11, 15, 19, 23) else 8
            lora_plan[mname] = (r, float(r), "qsa")

        elif ".mlp.shared_expert." in mname and leaf in SHARED_LEAVES:
            if li < 12:
                continue  # Freeze early Shared Experts L0-11
            r = 16 if li >= 24 else 8
            lora_plan[mname] = (r, float(r), "shared")

        elif ".linear_attn." in mname and leaf in DELTANET_LEAVES:
            if li < 24:
                continue  # Only late DeltaNet L24-39 to damp recurrent script drift safely
            lora_plan[mname] = (8, 8.0, "deltanet")

    return lora_plan


def install_langlock_adapter(
    model: nn.Module,
    *,
    seed: int = 42,
    lr_scale: float = 1.0,
) -> tuple[dict[str, tuple[int, float, str]], list[dict[str, Any]]]:
    """Attach fresh `LangLock_DropIn_rsLoRA` FlexLoRALinear modules to frozen base model."""
    lin_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    lora_plan = select_langlock_modules(lin_names)

    for p in model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    qsa_p, shared_p, dn_p = [], [], []
    for mname, (r, alpha, gtag) in lora_plan.items():
        parent, attr = get_parent_and_attr(model, mname)
        orig = getattr(parent, attr)
        lw = FlexLoRALinear(orig, r=r, alpha=alpha, dropout=0.05, use_rslora=True)
        setattr(parent, attr, lw)
        if gtag == "qsa":
            qsa_p.extend([lw.lora_A, lw.lora_B])
        elif gtag == "shared":
            shared_p.extend([lw.lora_A, lw.lora_B])
        else:
            dn_p.extend([lw.lora_A, lw.lora_B])

    pgroups = []
    if qsa_p:
        pgroups.append({"params": qsa_p, "lr": LANGLOCK_SPEC["lr_qsa"] * lr_scale, "weight_decay": 0.01})
    if shared_p:
        pgroups.append({"params": shared_p, "lr": LANGLOCK_SPEC["lr_shared"] * lr_scale, "weight_decay": 0.01})
    if dn_p:
        pgroups.append({"params": dn_p, "lr": LANGLOCK_SPEC["lr_deltanet"] * lr_scale, "weight_decay": 0.01})
    return lora_plan, pgroups


def export_langlock_peft(
    model: nn.Module,
    lora_plan: dict[str, tuple[int, float, str]],
    save_dir: Path,
    *,
    base_model_id: str = "Qwen/Qwen4-35B-A3B",
) -> dict[str, Any]:
    """Export pure-LoRA `LangLock_DropIn_rsLoRA` to standard Hugging Face PEFT format."""
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, float] = {}
    default_r = int(LANGLOCK_SPEC["default_r"])
    default_alpha = float(LANGLOCK_SPEC["default_alpha"])

    for mname, (r, alpha, _) in lora_plan.items():
        parent, attr = get_parent_and_attr(model, mname)
        lw = getattr(parent, attr)
        tensors[f"base_model.model.{mname}.lora_A.weight"] = lw.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"base_model.model.{mname}.lora_B.weight"] = lw.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        if int(r) != default_r:
            rank_pattern[mname] = int(r)
        if abs(float(alpha) - default_alpha) > 1e-6:
            alpha_pattern[mname] = float(alpha)

    target_regex = "|".join(f"^{re.escape(m)}$" for m in sorted(lora_plan.keys()))
    cfg = {
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "exclude_modules": r".*(visual|mtp|ple_embedding).*",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "lora_alpha": default_alpha,
        "lora_bias": False,
        "lora_dropout": 0.05,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": default_r,
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
        "revision": None,
        "target_modules": target_regex,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": True,
    }
    (save_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(tensors, str(save_dir / "adapter_model.safetensors"))
    tot_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    tot_params = sum(t.numel() for t in tensors.values())
    return {
        "save_dir": str(save_dir),
        "n_lora_modules": len(lora_plan),
        "n_full_modules": 0,
        "trainable_params": tot_params,
        "size_mb": round(tot_bytes / (1024 * 1024), 2),
    }


# ---------------------------------------------------------------------------
# Quantization-Proof Margin Script-Lock Loss (Chunked Valid-Token CE + Moat)
# ---------------------------------------------------------------------------
def script_lock_chunked_ce_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    labels: torch.Tensor,
    forbidden_masks_bank: torch.Tensor,
    sample_mask_ids: torch.Tensor,
    sample_lock_active: torch.Tensor,
    *,
    lambda_unlik: float = 1.0,
    lambda_margin: float = 0.15,
    margin_logits: float = 6.0,
    topk_forb: int = 8,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact next-token CE + Quantization-Proof Script-Lock Unlikelihood & Margin Moat.

    Args:
        hidden_states: `[B, T, D]` final hidden states.
        lm_head: frozen `nn.Linear(D, V)`.
        labels: `[B, T]` causal labels (`-100` on prompt/pad).
        forbidden_masks_bank: `[K, V]` bool tensor on same device (e.g. `K=3` for `{latin, uk, el}`).
        sample_mask_ids: `[B]` long indices into `forbidden_masks_bank`.
        sample_lock_active: `[B]` bool — `True` to enforce script lock, `False` for intentional foreign-script rows.
        lambda_unlik: weight on `-log(1 - P_forbidden)` probability mass suppression.
        lambda_margin: weight on `softplus(lse_topk_forb - (z_target - margin_logits))`.
        margin_logits: target logit safety buffer (default `6.0` logits -> >400x suppression, survives 4-bit quants).
        topk_forb: number of top offending forbidden-script tokens penalized by smooth max.
        chunk_size: valid-token chunk size for bounded VRAM (`~250 MB` at `256`).
    """
    B, T, D = hidden_states.shape
    shift_h = hidden_states[:, :-1, :].reshape(-1, D)
    shift_y = labels[:, 1:].reshape(-1)
    # Broadcast per-sample lock metadata to shifted token positions
    shift_active = sample_lock_active.unsqueeze(1).expand(B, T - 1).reshape(-1)
    shift_mid = sample_mask_ids.unsqueeze(1).expand(B, T - 1).reshape(-1)

    valid_mask = shift_y != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = (shift_h.sum() * 0.0).float()
        return zero, {"n_valid": 0.0, "ce": 0.0, "unlik": 0.0, "margin": 0.0, "p_forb": 0.0, "gap": 0.0}

    h_valid = shift_h[valid_mask]
    y_valid = shift_y[valid_mask]
    act_valid = shift_active[valid_mask]
    mid_valid = shift_mid[valid_mask]

    w = lm_head.weight
    b = lm_head.bias
    k_eff = max(1, min(int(topk_forb), int(forbidden_masks_bank.shape[1])))

    def _chunk_loss_and_stats(
        hc: torch.Tensor,
        yc: torch.Tensor,
        ac: torch.Tensor,
        mc: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(hc, weight, bias).float()  # [C, V]
        ce_sum = F.cross_entropy(logits, yc, reduction="sum")

        zero_s = torch.zeros((), device=logits.device, dtype=torch.float32)
        if not bool(ac.any().item()) or (lambda_unlik <= 0.0 and lambda_margin <= 0.0):
            return ce_sum, ce_sum.detach(), zero_s, zero_s, zero_s, zero_s

        l_act = logits[ac]  # [Ca, V]
        y_act = yc[ac]
        m_act = mc[ac]

        # Gather per-token forbidden vocab mask [Ca, V] and NEVER forbid true target token y_act!
        f_mask = forbidden_masks_bank[m_act].clone()
        row_idx = torch.arange(l_act.shape[0], device=l_act.device)
        f_mask[row_idx, y_act] = False

        # Only evaluate rows that actually have >=1 forbidden vocab token
        has_forb = f_mask.any(dim=-1)
        if not bool(has_forb.any().item()):
            return ce_sum, ce_sum.detach(), zero_s, zero_s, zero_s, zero_s

        l_act = l_act[has_forb]
        y_act = y_act[has_forb]
        f_mask = f_mask[has_forb]

        forb_logits = l_act.masked_fill(~f_mask, -1e9)
        log_z_all = torch.logsumexp(l_act, dim=-1)
        log_z_forb = torch.logsumexp(forb_logits, dim=-1)
        # p_forb = sum_{v in F} softmax(z)_v, safely clamped away from 1.0
        p_forb = torch.exp((log_z_forb - log_z_all).clamp(max=-1e-6))
        unlik_vec = -torch.log1p(-p_forb)
        unlik_sum = unlik_vec.sum()

        # Top-K smooth max over worst competing forbidden script logits
        top_vals = torch.topk(forb_logits, k=k_eff, dim=-1).values  # [Ca, k]
        smooth_max_forb = torch.logsumexp(top_vals, dim=-1)  # tight upper bound on max_forb
        z_target = l_act.gather(-1, y_act.unsqueeze(-1)).squeeze(-1)
        margin_vec = F.softplus(smooth_max_forb - (z_target - float(margin_logits)))
        margin_sum = margin_vec.sum()

        gap_sum = (z_target - top_vals[:, 0]).detach().sum()
        tot_chunk = ce_sum + float(lambda_unlik) * unlik_sum + float(lambda_margin) * margin_sum
        return tot_chunk, ce_sum.detach(), unlik_sum.detach(), margin_sum.detach(), p_forb.detach().sum(), gap_sum

    tot_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    ce_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    unlik_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    margin_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    pforb_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    gap_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    n_locked = int(act_valid.sum().item())

    use_ckpt = torch.is_grad_enabled() and h_valid.requires_grad and (n_valid > chunk_size)
    for start in range(0, n_valid, chunk_size):
        hc = h_valid[start : start + chunk_size]
        yc = y_valid[start : start + chunk_size]
        ac = act_valid[start : start + chunk_size]
        mc = mid_valid[start : start + chunk_size]
        if use_ckpt:
            if b is None:
                c_tot, c_ce, c_u, c_m, c_pf, c_g = _ckpt.checkpoint(
                    lambda h_, y_, a_, m_, w_: _chunk_loss_and_stats(h_, y_, a_, m_, w_, None),
                    hc, yc, ac, mc, w,
                    use_reentrant=False,
                )
            else:
                c_tot, c_ce, c_u, c_m, c_pf, c_g = _ckpt.checkpoint(
                    _chunk_loss_and_stats, hc, yc, ac, mc, w, b, use_reentrant=False
                )
        else:
            c_tot, c_ce, c_u, c_m, c_pf, c_g = _chunk_loss_and_stats(hc, yc, ac, mc, w, b)
        tot_loss = tot_loss + c_tot
        ce_acc = ce_acc + c_ce
        unlik_acc = unlik_acc + c_u
        margin_acc = margin_acc + c_m
        pforb_acc = pforb_acc + c_pf
        gap_acc = gap_acc + c_g

    denom_locked = float(max(1, n_locked))
    stats = {
        "n_valid": float(n_valid),
        "n_locked": float(n_locked),
        "ce": float((ce_acc / float(n_valid)).item()),
        "unlik": float((unlik_acc / denom_locked).item()),
        "margin": float((margin_acc / denom_locked).item()),
        "p_forb": float((pforb_acc / denom_locked).item()),
        "gap": float((gap_acc / denom_locked).item()),
    }
    return tot_loss / float(n_valid), stats


# ---------------------------------------------------------------------------
# Native Human Prose Continuation Builder (Zero Generation Cost, 100% Public!)
# ---------------------------------------------------------------------------
_CONT_PROMPT_BY_LANG = {
    "en": "Continue the following English text naturally and coherently:",
    "de": "Setze den folgenden deutschen Text natürlich und flüssig fort:",
    "fr": "Poursuis le texte français suivant de manière naturelle et cohérente :",
    "es": "Continúa el siguiente texto en español de forma natural y coherente:",
    "it": "Continua il seguente testo in italiano in modo naturale e coerente:",
    "nl": "Zet de volgende Nederlandse tekst op een natuurlijke en vloeiende manier voort:",
    "pt": "Continua o seguinte texto em português de forma natural e coerente:",
    "pl": "Kontynuuj poniższy polski tekst w sposób naturalny i spójny:",
    "cs": "Pokračuj v následujícím českém textu přirozeně a plynule:",
    "sv": "Fortsätt följande svenska text på ett naturligt och sammanhängande sätt:",
    "el": "Συνέχισε φυσικά και με συνοχή το παρακάτω ελληνικό κείμενο:",
    "uk": "Продовж наведений український текст природно та послідовно:",
}


def build_native_prose_continuations(max_per_lang: int = 550, seed: int = 123) -> dict[str, list[dict[str, Any]]]:
    """Build clean native text-continuation pairs from public EuroMT/EuroGEC train splits.

    Every single assistant target is verified 100% leak-free via `analyze_script_leaks`.
    Gives rich native vocabulary/diacritic coverage across all 12 EU languages at 0 GPU gen cost!
    """
    from scripts.v3.build_langlock_prompts import _iter_hf_train_rows

    rng = random.Random(seed)
    pools: dict[str, list[str]] = {l: [] for l in EURO_LANGS}
    seen: set[str] = set()

    for repo_id in ("RheinIndustries/EuroMT-Clean-12L", "RheinIndustries/EuroGEC-Real-12L"):
        try:
            rows = _iter_hf_train_rows(repo_id)
        except Exception as e:
            print(f"[warn] prose loader skipped {repo_id}: {e}")
            continue
        for r in rows:
            pairs = (
                [(r.get("src_lang"), r.get("source")), (r.get("tgt_lang"), r.get("target"))]
                if "src_lang" in r
                else [(r.get("lang"), r.get("target"))]
            )
            for lang, txt in pairs:
                if lang not in pools or not txt:
                    continue
                txt = txt.strip()
                if not (90 <= len(txt) <= 600):
                    continue
                if txt in seen:
                    continue
                # Strict leak filter: never allow a contaminated target into LangLock training!
                if analyze_script_leaks(txt, lang)["has_any_leak"]:
                    continue
                seen.add(txt)
                pools[lang].append(txt)

    out: dict[str, list[dict[str, Any]]] = {l: [] for l in EURO_LANGS}
    for lang in EURO_LANGS:
        rng.shuffle(pools[lang])
        for i, txt in enumerate(pools[lang][:max_per_lang]):
            words = txt.split()
            if len(words) < 12:
                continue
            cut = max(4, min(len(words) - 6, len(words) // 3))
            prefix = " ".join(words[:cut])
            cont = " ".join(words[cut:])
            out[lang].append({
                "id": f"prose_{lang}_{i}",
                "lang": lang,
                "category": "native_prose",
                "enable_thinking": False,
                "lock_active": True,
                "system": "You are a helpful assistant.",
                "user": f"{_CONT_PROMPT_BY_LANG[lang]}\n\n{prefix}",
                "assistant": cont,
            })
    return out


def _mask_bucket_id(lang: str) -> int:
    """Map target language into the compact 3-row forbidden-mask bank: 0=latin_euro, 1=uk, 2=el."""
    if lang == "uk":
        return 1
    if lang == "el":
        return 2
    return 0


def tokenize_langlock_rows(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    max_len: int = 512,
) -> list[dict[str, Any]]:
    """Tokenize chat rows using Qwen4's exact native chat template across ALL 4 reasoning levels
    (`off`, `low`, `high`, `xhigh`) with the real `</think>` special token ID!
    """
    from scripts.v3.run_ch2_arch_study import _get_think_close_id

    tc_id = _get_think_close_id(tokenizer)
    efforts_cycle = ("low", "high", "xhigh")
    think_idx = 0
    out: list[dict[str, Any]] = []

    for r in rows:
        thinking = bool(r.get("enable_thinking", False))
        thought_txt = str(r.get("thought") or "").strip()
        ans_txt = str(r.get("assistant") or "").strip()
        if thinking and not thought_txt:
            t_split, a_split = split_think_and_answer(ans_txt)
            if t_split:
                thought_txt, ans_txt = t_split, a_split

        if thinking:
            effort = str(r.get("reasoning_effort") or efforts_cycle[think_idx % len(efforts_cycle)])
            think_idx += 1
        else:
            effort = "off"

        msgs = [
            {"role": "system", "content": r.get("system", "You are a helpful assistant.")},
            {"role": "user", "content": r["user"]},
        ]
        try:
            p_raw = tokenizer.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort=effort,
            )
        except TypeError:
            try:
                p_raw = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
            except TypeError:
                p_raw = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        prompt_ids = list(p_raw["input_ids"] if hasattr(p_raw, "input_ids") else p_raw)

        if thinking and thought_txt:
            thought_ids = tokenizer.encode(thought_txt, add_special_tokens=False)
            content_ids = tokenizer.encode(ans_txt, add_special_tokens=False)
            if tc_id is not None:
                ans_ids = thought_ids + [tc_id] + content_ids + [tokenizer.eos_token_id]
            else:
                ans_ids = tokenizer.encode(f"{thought_txt}</think>{ans_txt}", add_special_tokens=False) + [tokenizer.eos_token_id]
        else:
            ans_ids = tokenizer.encode(ans_txt, add_special_tokens=False) + [tokenizer.eos_token_id]

        f_ids = (prompt_ids + ans_ids)[:max_len]
        prompt_cut = min(len(prompt_ids), len(f_ids))
        labels = [-100] * prompt_cut + f_ids[prompt_cut:]
        if sum(1 for x in labels if x != -100) < 4:
            continue
        out.append({
            "input_ids": f_ids,
            "labels": labels,
            "task": r.get("category", "chat"),
            "lock_active": bool(r.get("lock_active", True)),
            "mask_id": _mask_bucket_id(r["lang"]),
        })
    return out


def collate_langlock_batch_cpu(
    items: list[dict[str, Any]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = ((max(len(x["input_ids"]) for x in items) + 7) // 8) * 8
    bs = len(items)
    ids = torch.full((bs, max_t), pad_id, dtype=torch.long)
    attn = torch.zeros((bs, max_t), dtype=torch.long)
    labs = torch.full((bs, max_t), -100, dtype=torch.long)
    mask_ids = torch.zeros(bs, dtype=torch.long)
    lock_act = torch.zeros(bs, dtype=torch.bool)
    for i, x in enumerate(items):
        L = len(x["input_ids"])
        ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
        attn[i, :L] = 1
        labs[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
        mask_ids[i] = int(x["mask_id"])
        lock_act[i] = bool(x["lock_active"])
    return ids, attn, labs, mask_ids, lock_act


def train_single_lang(
    model: nn.Module,
    tokenizer: Any,
    forbidden_bank_gpu: torch.Tensor,
    target_lang: str,
    train_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    steps: int = 120,
    micro_bs: int = 16,
    grad_accum: int = 2,
    max_len: int = 448,
    lambda_unlik: float = 1.0,
    lambda_margin: float = 0.15,
    margin_logits: float = 6.0,
    lr_scale: float = 1.0,
    seed: int = 42,
    convert_gguf_mlx: bool = True,
) -> dict[str, Any]:
    """Install fresh LangLock pure-LoRA, train `steps`, export PEFT (+GGUF +MLX), and unwrap cleanly."""
    from scripts.study import qwen4_probe_and_train as QPT

    t0 = time.time()
    device = next(p.device for p in model.parameters() if p.is_cuda)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    tok_rows = tokenize_langlock_rows(tokenizer, train_rows, max_len=max_len)
    if len(tok_rows) < micro_bs:
        raise RuntimeError(f"[{target_lang}] Too few tokenized rows ({len(tok_rows)}) for micro_bs={micro_bs}")

    lora_plan, pgroups = install_langlock_adapter(model, seed=seed, lr_scale=lr_scale)
    configure_selective_checkpointing(model, mode="skip_01")
    req_h = QPT._attach_input_require_grads(model)
    QPT._set_use_cache(model, False)
    model.train()

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    prefetcher = FrozenPLEPrefetcher(ple_emb, target_device=device, pin_memory=True)
    prefetcher.attach()

    opt = torch.optim.AdamW(pgroups, betas=(0.9, 0.95), eps=1e-8, fused=True)

    warmup = max(8, int(steps * 0.08))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    base_lrs = [pg["lr"] for pg in pgroups]
    sampler = LengthBucketBatchSampler(
        lengths=[len(x["input_ids"]) for x in tok_rows],
        micro_bs=micro_bs,
        grad_accum=grad_accum,
        seed=seed,
        tasks=[x["task"] for x in tok_rows],
    )

    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    assert backbone is not None and lm_head is not None, "Expected Qwen4 model with .model and .lm_head"

    mb_iter = sampler.iter_epoch_microbatches()
    mb_ptr = 0
    nxt_cpu = collate_langlock_batch_cpu([tok_rows[i] for i in mb_iter[0]], pad_id)
    prefetcher.submit(nxt_cpu[0])

    history: list[dict[str, float]] = []
    t_train_start = time.time()

    try:
        for step in range(steps):
            mult = _lr_mult(step)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)

            acc_loss = 0.0
            acc_ce = 0.0
            acc_unlik = 0.0
            acc_margin = 0.0
            acc_pforb = 0.0
            acc_gap = 0.0

            for _ in range(grad_accum):
                ic, ac, lc, mc, lac = nxt_cpu
                mb_ptr += 1
                if mb_ptr >= len(mb_iter):
                    mb_iter = sampler.iter_epoch_microbatches()
                    mb_ptr = 0
                nxt_cpu = collate_langlock_batch_cpu([tok_rows[i] for i in mb_iter[mb_ptr]], pad_id)

                ids = ic.to(device, non_blocking=True)
                attn = ac.to(device, non_blocking=True)
                labs = lc.to(device, non_blocking=True)
                mid = mc.to(device, non_blocking=True)
                l_act = lac.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True)
                    loss, st = script_lock_chunked_ce_loss(
                        out.last_hidden_state,
                        lm_head,
                        labs,
                        forbidden_bank_gpu,
                        mid,
                        l_act,
                        lambda_unlik=lambda_unlik,
                        lambda_margin=lambda_margin,
                        margin_logits=margin_logits,
                        chunk_size=256,
                    )
                prefetcher.submit(nxt_cpu[0])
                (loss / float(grad_accum)).backward()
                prefetcher.clear_active()

                acc_loss += float(loss.detach().item()) / float(grad_accum)
                acc_ce += st["ce"] / float(grad_accum)
                acc_unlik += st["unlik"] / float(grad_accum)
                acc_margin += st["margin"] / float(grad_accum)
                acc_pforb += st["p_forb"] / float(grad_accum)
                acc_gap += st["gap"] / float(grad_accum)

            trainable_params = [p for pg in pgroups for p in pg["params"]]
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()

            if step == 0 or (step + 1) % 20 == 0 or (step + 1) == steps:
                elapsed = time.time() - t_train_start
                sps = elapsed / float(step + 1)
                row_log = {
                    "step": step + 1,
                    "loss": round(acc_loss, 4),
                    "ce": round(acc_ce, 4),
                    "unlik": round(acc_unlik, 5),
                    "margin": round(acc_margin, 4),
                    "p_forb": round(acc_pforb, 6),
                    "logit_gap": round(acc_gap, 2),
                    "sec_per_step": round(sps, 2),
                }
                history.append(row_log)
                print(
                    f"[LANGLOCK:{target_lang}] step {step+1:3d}/{steps} | loss={acc_loss:.3f} ce={acc_ce:.3f} "
                    f"unlik={acc_unlik:.5f} margin={acc_margin:.3f} p_forb={acc_pforb:.5f} gap={acc_gap:.2f} "
                    f"({sps:.2f} s/st)",
                    flush=True,
                )

        # Export PEFT BEFORE unwrapping!
        lang_dir = out_dir / target_lang
        peft_dir = lang_dir / "peft"
        exp_meta = export_langlock_peft(model, lora_plan, peft_dir)
    finally:
        prefetcher.detach()
        if req_h is not None:
            req_h.remove()
        restore_selective_checkpointing(model)
        unwrap_arch_adapter(model, lora_plan, {})
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    gguf_meta: dict[str, Any] = {}
    mlx_meta: dict[str, Any] = {}
    if convert_gguf_mlx:
        from scripts.v3.convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf
        from scripts.v3.convert_qwen4_lora_to_mlx import convert_qwen4_peft_to_mlx

        gguf_dir = out_dir / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_path = gguf_dir / f"qwen4-langlock-{target_lang}.gguf"
        gguf_meta = convert_qwen4_peft_to_gguf(
            peft_dir,
            gguf_path,
            outtype="f16",
            merge_shared_inputs=True,
            adapter_name=f"Qwen4-35B-A3B-LangLock-{target_lang.upper()}",
        )

        mlx_dir = lang_dir / "mlx"
        mlx_meta = convert_qwen4_peft_to_mlx(peft_dir, mlx_dir, dtype="bf16")

    rep = {
        "target_lang": target_lang,
        "lang_name": LANG_NAMES.get(target_lang, target_lang),
        "n_train_rows": len(tok_rows),
        "steps": steps,
        "elapsed_sec": round(time.time() - t0, 1),
        "hyperparams": {
            "micro_bs": micro_bs,
            "grad_accum": grad_accum,
            "lambda_unlik": lambda_unlik,
            "lambda_margin": lambda_margin,
            "margin_logits": margin_logits,
            "lr_scale": lr_scale,
        },
        "start_metrics": history[0] if history else {},
        "end_metrics": history[-1] if history else {},
        "history": history,
        "peft": exp_meta,
        "gguf": gguf_meta,
        "mlx": mlx_meta,
    }
    (lang_dir / f"train_report_{target_lang}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--onpolicy-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--langs", type=str, default=",".join(list(EURO_LANGS) + ["universal"]))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--universal-steps", type=int, default=220)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=448)
    ap.add_argument("--prose-per-lang", type=int, default=550)
    ap.add_argument("--lambda-unlik", type=float, default=1.0)
    ap.add_argument("--lambda-margin", type=float, default=0.15)
    ap.add_argument("--margin-logits", type=float, default=6.0)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-prose", action="store_true")
    ap.add_argument("--no-convert", action="store_true")
    args = ap.parse_args()

    from scripts.study import qwen4_probe_and_train as QPT
    from huggingface_hub import hf_hub_download

    target_langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BOOT] Loading Qwen4 BF16 (20.5B N-gram PLE pinned on CPU RAM) ONCE for langs={target_langs} ...", flush=True)
    model, tokenizer = QPT.load_qwen4_model(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tiktoken_path = Path(hf_hub_download(args.model_id, "tiktoken.model"))
    vocab_size = int(model.lm_head.weight.shape[0])
    script_masks = build_vocab_script_masks(vocab_size=vocab_size, tiktoken_path=tiktoken_path, tokenizer=tokenizer)
    bank_cpu = torch.stack(
        [
            build_lang_forbidden_mask(script_masks, "en"),
            build_lang_forbidden_mask(script_masks, "uk"),
            build_lang_forbidden_mask(script_masks, "el"),
        ],
        dim=0,
    )  # [3, vocab_size] bool (~728 KB!)

    device = next(p.device for p in model.parameters() if p.is_cuda)
    forbidden_bank_gpu = bank_cpu.to(device)
    print(
        f"[BOOT] Ready on {device} | vocab={vocab_size} | forbidden counts: "
        f"latin={int(bank_cpu[0].sum())} uk={int(bank_cpu[1].sum())} el={int(bank_cpu[2].sum())}",
        flush=True,
    )

    # Load clean native human prose continuations once (zero GPU gen cost!)
    prose_by_lang = (
        {l: [] for l in EURO_LANGS}
        if args.no_prose
        else build_native_prose_continuations(max_per_lang=args.prose_per_lang, seed=args.seed)
    )

    # Load all on-policy distilled files
    onpolicy_by_lang: dict[str, list[dict[str, Any]]] = {}
    for l in EURO_LANGS:
        p = args.onpolicy_dir / f"onpolicy_{l}.jsonl"
        if p.is_file():
            onpolicy_by_lang[l] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            onpolicy_by_lang[l] = []

    all_reports: dict[str, Any] = {}
    rng = random.Random(args.seed)

    for idx, lang in enumerate(target_langs):
        if lang == "universal":
            rows: list[dict[str, Any]] = []
            for l in EURO_LANGS:
                rows.extend(onpolicy_by_lang.get(l, [])[:160])
                rows.extend(prose_by_lang.get(l, [])[:120])
            rng.shuffle(rows)
            n_steps = int(args.universal_steps)
        else:
            # 50/50 rich mix: upsample on-policy chat/code/reasoning/think/intentional rows so they
            # match native prose count (~50% on-policy general assistant, ~50% native human prose!)
            op = list(onpolicy_by_lang.get(lang, []))
            pr = list(prose_by_lang.get(lang, []))
            rows = list(op)
            if op and pr:
                while len(rows) < len(pr):
                    rows.extend(op)
                rows = rows[: len(pr)] + pr
            else:
                rows = op + pr
            rng.shuffle(rows)
            n_steps = int(args.steps)

        print(f"\n=== [{idx+1}/{len(target_langs)}] Training LangLock-{lang} ({len(rows)} rows, {n_steps} steps) ===", flush=True)
        rep = train_single_lang(
            model=model,
            tokenizer=tokenizer,
            forbidden_bank_gpu=forbidden_bank_gpu,
            target_lang=lang,
            train_rows=rows,
            out_dir=args.out_dir,
            steps=n_steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            max_len=args.max_len,
            lambda_unlik=args.lambda_unlik,
            lambda_margin=args.lambda_margin,
            margin_logits=args.margin_logits,
            lr_scale=args.lr_scale,
            seed=args.seed + idx * 17,
            convert_gguf_mlx=not args.no_convert,
        )
        all_reports[lang] = rep

    (args.out_dir / "all_train_reports.json").write_text(json.dumps(all_reports, indent=2) + "\n", encoding="utf-8")
    print("\nALL_LANGLOCK_TRAINING_COMPLETE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
