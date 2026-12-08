#!/usr/bin/env python3
"""Chapter 5 Controlled 7-Arm Long-Term Memory & Web-Citation Placement Study for Qwen4-35B-A3B.

Matched-compute BF16 ablation comparing WHERE to store fresh 2026 SDK/News/Doc facts + verbatim web URLs:
  - `M0_Base`                  : Zero-shot Base Qwen4-35B-A3B baseline
  - `M1_QSA_Only`              : Pure Full-QSA LoRA (10L, r=32, rsLoRA) — attention-only memory test
  - `M2_Shared_Peak_DropIn`    : Pure Drop-In PEFT (0 modules_to_save, GGUF+MLX ready): Mid-QSA r=16 + Mid/Late Shared L12-39 r=48 rsLoRA
  - `M3_DeltaNet_Only`         : Pure Linear-DeltaNet L12-39 r=24 + Mid-QSA r=16 (Shared frozen) — recurrent vs FFN test
  - `M4_ColdMoE_Router`        : Zero-forgetting Cold-MoE Doc-Experts: sparse AdamW ONLY on 2 coldest routed experts/layer in L16-31 (254 hot experts bit-exact frozen!) + Router L16-31 + Mid-QSA r=16
  - `M5_Shared_Plus_SparsePLE` : Exact M2 + Zero-Collision Sparse Layer-1 20.5B N-gram PLE (updates ONLY domain-unique non-colliding hash buckets!) + gentle L1 PLE gate/conv
  - `M6_AbstentionCPO`         : Stage-2 Closed-World Precision-Guard CPO on M2 (+ zero-cost M6_Soup35 = 0.65*M2 + 0.35*M6) to crush 404 URL fabrications!

Evaluates EVERY arm on:
  1. Unseen Paraphrased Fact Accuracy & Exact Verbatim Canonical URL Hit@1 (broken down by domain)
  2. Held-out 404 Abstention Traps (Fake-URL Fabrication Rate% & Clean Abstention%)
  3. General Retention (Math/Code/Logic/Facts) + TIER_3 Pre-Existing Knowledge Controls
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
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.study import qwen4_probe_and_train as QPT  # noqa: E402
from scripts.v3.arch_recipes import (  # noqa: E402
    DELTANET_LEAVES,
    FlexLoRALinear,
    LAYER_RE,
    PLE_FULL_LEAVES,
    SHARED_LEAVES,
    get_parent_and_attr,
    unwrap_arch_adapter,
)
from scripts.v3.ch5_rank_and_augment import (  # noqa: E402
    MEM_SYS,
    score_404_abstention,
    score_memory_response,
)
from scripts.v3.eval_langlock_stress import _match_retention  # noqa: E402
from scripts.v3.fast_bf16_trainer import (  # noqa: E402
    FrozenPLEPrefetcher,
    LengthBucketBatchSampler,
    configure_selective_checkpointing,
    forward_loss_valid_chunked,
    restore_selective_checkpointing,
)
from scripts.v3.run_ch2_arch_study import decode_strip_thinking, encode_dual_mode_example  # noqa: E402
from scripts.v3.soup_peft_adapters import soup_peft_adapters  # noqa: E402

QSA_CLEAN_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj"}


def _layer_idx(name: str) -> int | None:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Zero-Collision Domain-Unique Sparse Layer-1 PLE AdamW (Arm M5)
# ---------------------------------------------------------------------------
class FilteredSparseNGramAdamW(QPT.SparseNGramAdamW):
    """Extends SparseNGramAdamW to ONLY update buckets inside `allowed_bucket_ids` (zero collision!)."""

    def __init__(
        self,
        ple_emb: nn.Module,
        allowed_bucket_ids: set[int] | None = None,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
    ):
        super().__init__(ple_emb, lr=lr, weight_decay=weight_decay)
        self.allowed_bucket_ids = allowed_bucket_ids
        self.skipped_collision_hits = 0

    def attach(self) -> None:
        self.weight.requires_grad_(False)
        allowed = self.allowed_bucket_ids

        def fwd_hook(mod, args, output):
            if not torch.is_grad_enabled():
                return output
            input_ids = args[0]
            ngram_ids = QPT.compute_ngram_ids(mod, input_ids).detach().cpu()
            out = output.detach().requires_grad_(True)

            def bwd_hook(grad: torch.Tensor):
                g_cpu = grad.detach().float().view(-1, self.head_dim).cpu()
                ids_flat = ngram_ids.reshape(-1)
                uniq, inv = torch.unique(ids_flat, return_inverse=True)
                summed = torch.zeros((uniq.shape[0], self.head_dim), dtype=torch.float32)
                summed.index_add_(0, inv, g_cpu)
                for i in range(uniq.shape[0]):
                    rid = int(uniq[i].item())
                    if allowed is not None and rid not in allowed:
                        self.skipped_collision_hits += 1
                        continue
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

            out.register_hook(_bwd_hook_wrapper := bwd_hook)
            return out

        self._hook_handle = self.ple_emb.register_forward_hook(fwd_hook)


# ---------------------------------------------------------------------------
# Zero-Forgetting Cold-MoE Expert Sparse Slice AdamW (Arm M4)
# ---------------------------------------------------------------------------
class SparseColdExpertAdamW:
    """Updates ONLY selected cold expert indices per layer in `L_min..L_max`, leaving all other
    hot experts 100.00% bit-exact frozen! Supports both fused 3D `[num_experts, ...]` parameters
    and `nn.ModuleList` expert collections with bounded transient VRAM.
    """

    def __init__(
        self,
        model: nn.Module,
        cold_ids_by_layer: dict[int, list[int]],
        *,
        lr: float = 1.5e-4,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        self.model = model
        self.cold_ids_by_layer = {int(k): [int(x) for x in v] for k, v in cold_ids_by_layer.items()}
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.b1, self.b2 = betas
        self.eps = float(eps)
        self.step_num = 0
        self._handles: list[Any] = []
        # Fused 3D entries: key -> (param, idx_tensor_gpu, orig_cpu, m_gpu, v_gpu, acc_gpu)
        self._fused_entries: dict[str, dict[str, Any]] = {}
        # ModuleList entries: key -> (param, orig_cpu)
        self._modlist_params: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._modlist_opt: torch.optim.AdamW | None = None
        self.trainable_param_count = 0

    def attach(self) -> None:
        layers = self.model.model.language_model.layers
        ml_params: list[nn.Parameter] = []

        for li, cold_ids in sorted(self.cold_ids_by_layer.items()):
            if li < 0 or li >= len(layers) or not cold_ids:
                continue
            experts = getattr(getattr(layers[li], "mlp", None), "experts", None)
            if experts is None:
                continue

            if isinstance(experts, nn.ModuleList):
                for eid in cold_ids:
                    if 0 <= eid < len(experts):
                        for p in experts[eid].parameters():
                            p.requires_grad_(True)
                            self._modlist_params.append((p, p.detach().cpu().clone()))
                            ml_params.append(p)
                            self.trainable_param_count += p.numel()
            else:
                # Fused 3D tensor layout (e.g. gate_up_proj [256, 2*inter, H], down_proj [256, H, inter])
                for pname, p in experts.named_parameters():
                    if p.ndim >= 2 and p.shape[0] > max(cold_ids):
                        key = f"L{li}.{pname}"
                        p.requires_grad_(True)
                        idx_t = torch.tensor(cold_ids, dtype=torch.long, device=p.device)
                        orig_slice = p.data.index_select(0, idx_t).detach().cpu().clone()
                        sl_shape = (len(cold_ids),) + tuple(p.shape[1:])
                        entry = {
                            "param": p,
                            "idx": idx_t,
                            "orig": orig_slice,
                            "m": torch.zeros(sl_shape, dtype=torch.float32, device=p.device),
                            "v": torch.zeros(sl_shape, dtype=torch.float32, device=p.device),
                            "acc": torch.zeros(sl_shape, dtype=torch.float32, device=p.device),
                            "has_grad": False,
                        }
                        self._fused_entries[key] = entry
                        self.trainable_param_count += int(orig_slice.numel())

                        def _make_hook(ent: dict[str, Any]):
                            def _hook(param: torch.Tensor):
                                if param.grad is not None:
                                    g_sl = param.grad.detach().index_select(0, ent["idx"]).float()
                                    ent["acc"].add_(g_sl)
                                    ent["has_grad"] = True
                                    param.grad = None  # Free full 256-expert grad immediately!
                            return _hook

                        self._handles.append(p.register_post_accumulate_grad_hook(_make_hook(entry)))

        if ml_params:
            self._modlist_opt = torch.optim.AdamW(
                ml_params, lr=self.lr, betas=(self.b1, self.b2), eps=self.eps, weight_decay=self.wd
            )

    @torch.no_grad()
    def zero_grad(self) -> None:
        for ent in self._fused_entries.values():
            ent["acc"].zero_()
            ent["has_grad"] = False
        if self._modlist_opt is not None:
            self._modlist_opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0, max_grad_norm: float = 1.0) -> None:
        self.step_num += 1
        eff_lr = self.lr * lr_scale

        if self._fused_entries:
            tot_sq = 0.0
            for ent in self._fused_entries.values():
                if ent["has_grad"]:
                    tot_sq += float(ent["acc"].pow(2).sum().item())
            gnorm = math.sqrt(tot_sq)
            clip_c = min(1.0, max_grad_norm / (gnorm + 1e-6)) if max_grad_norm > 0 else 1.0
            bc1 = 1.0 - (self.b1 ** self.step_num)
            bc2 = 1.0 - (self.b2 ** self.step_num)

            for ent in self._fused_entries.values():
                if not ent["has_grad"]:
                    continue
                g = ent["acc"] * clip_c
                p = ent["param"]
                idx = ent["idx"]
                w = p.data.index_select(0, idx).float()
                m, v = ent["m"], ent["v"]
                m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
                v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
                if self.wd > 0:
                    w.mul_(1.0 - eff_lr * self.wd)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
                w.addcdiv_(m, denom, value=-eff_lr / bc1)
                p.data.index_copy_(0, idx, w.to(p.dtype))
                ent["acc"].zero_()
                ent["has_grad"] = False

        if self._modlist_opt is not None:
            for pg in self._modlist_opt.param_groups:
                pg["lr"] = eff_lr
            torch.nn.utils.clip_grad_norm_([p for p, _ in self._modlist_params], max_grad_norm)
            self._modlist_opt.step()

    @torch.no_grad()
    def detach_and_restore(self, *, restore: bool = True) -> dict[str, Any]:
        for h in self._handles:
            h.remove()
        self._handles.clear()

        deltas: list[float] = []
        for ent in self._fused_entries.values():
            p = ent["param"]
            idx = ent["idx"]
            cur = p.data.index_select(0, idx).detach().cpu().float()
            deltas.append(float((cur - ent["orig"].float()).norm().item()))
            if restore:
                p.data.index_copy_(0, idx, ent["orig"].to(device=p.device, dtype=p.dtype))
            p.requires_grad_(False)
            p.grad = None
        self._fused_entries.clear()

        for p, orig in self._modlist_params:
            deltas.append(float((p.detach().cpu().float() - orig.float()).norm().item()))
            if restore:
                p.data.copy_(orig.to(device=p.device, dtype=p.dtype))
            p.requires_grad_(False)
            p.grad = None
        self._modlist_params.clear()
        self._modlist_opt = None
        return {
            "cold_expert_params_trained": self.trainable_param_count,
            "n_slices": len(deltas),
            "mean_slice_delta_l2": round(sum(deltas) / max(1, len(deltas)), 5),
        }


# ---------------------------------------------------------------------------
# Arm Architecture Specs
# ---------------------------------------------------------------------------
def select_ch5_arm_modules(
    linear_names: list[str],
    all_names: list[str],
    arm: str,
) -> tuple[dict[str, tuple[int, float, str]], list[tuple[str, str]], dict[str, Any]]:
    """Return (lora_plan, full_plan, meta) for each controlled Chapter 5 memory-placement arm."""
    lora_plan: dict[str, tuple[int, float, str]] = {}
    full_plan: list[tuple[str, str]] = []
    meta: dict[str, Any] = {
        "arm": arm,
        "use_rslora": True,
        "lr_qsa": 1.5e-4,
        "lr_shared": 1.5e-4,
        "lr_deltanet": 8.0e-5,
        "lr_router": 5.0e-5,
        "lr_ple": 1.5e-5,
        "use_cold_moe": arm == "M4_ColdMoE_Router",
        "use_sparse_ple": arm == "M5_Shared_Plus_SparsePLE",
        "default_r": 48 if arm in ("M2_Shared_Peak_DropIn", "M5_Shared_Plus_SparsePLE", "M6_AbstentionCPO") else 32,
        "default_alpha": 48.0 if arm in ("M2_Shared_Peak_DropIn", "M5_Shared_Plus_SparsePLE", "M6_AbstentionCPO") else 32.0,
    }

    if arm == "M0_Base":
        return {}, [], meta

    for mname in sorted(linear_names):
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        li = _layer_idx(mname)
        if li is None:
            continue
        leaf = mname.rsplit(".", 1)[-1]

        if arm == "M1_QSA_Only":
            if ".self_attn." in mname and leaf in QSA_CLEAN_LEAVES:
                lora_plan[mname] = (32, 32.0, "qsa")

        elif arm in ("M2_Shared_Peak_DropIn", "M5_Shared_Plus_SparsePLE", "M6_AbstentionCPO"):
            if ".self_attn." in mname and leaf in QSA_CLEAN_LEAVES and li in (11, 15, 19, 23):
                lora_plan[mname] = (16, 16.0, "qsa")
            elif ".mlp.shared_expert." in mname and leaf in SHARED_LEAVES and li >= 12:
                lora_plan[mname] = (48, 48.0, "shared")

        elif arm == "M3_DeltaNet_Only":
            if ".self_attn." in mname and leaf in QSA_CLEAN_LEAVES and li in (11, 15, 19, 23):
                lora_plan[mname] = (16, 16.0, "qsa")
            elif ".linear_attn." in mname and leaf in DELTANET_LEAVES and li >= 12:
                lora_plan[mname] = (24, 24.0, "deltanet")

        elif arm == "M4_ColdMoE_Router":
            if ".self_attn." in mname and leaf in QSA_CLEAN_LEAVES and li in (11, 15, 19, 23):
                lora_plan[mname] = (16, 16.0, "qsa")

    for mname in sorted(all_names):
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        li = _layer_idx(mname)
        if li is None:
            continue
        if arm == "M4_ColdMoE_Router" and 16 <= li <= 31:
            if re.search(r"\.mlp\.gate$", mname):
                full_plan.append((mname, "router"))
        if arm == "M5_Shared_Plus_SparsePLE" and li == 1:
            leaf = mname.rsplit(".", 1)[-1]
            if f".layers.1.ple.{leaf}" in mname and leaf in PLE_FULL_LEAVES:
                full_plan.append((mname, "ple"))

    return lora_plan, full_plan, meta


def install_ch5_arm(
    model: nn.Module,
    arm: str,
    *,
    cold_ids_by_layer: dict[int, list[int]] | None = None,
    domain_ple_buckets: set[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    lin_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    all_names = [n for n, _ in model.named_modules()]
    lora_plan, full_plan, meta = select_ch5_arm_modules(lin_names, all_names, arm)

    for p in model.parameters():
        p.requires_grad_(False)

    backups: dict[str, dict[str, torch.Tensor]] = {}
    router_p, ple_p = [], []
    for mname, gtag in full_plan:
        parent, attr = get_parent_and_attr(model, mname)
        mod = getattr(parent, attr)
        backups[mname] = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        for p in mod.parameters(recurse=False):
            p.requires_grad_(True)
            (ple_p if gtag == "ple" else router_p).append(p)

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
        pgroups.append({"params": qsa_p, "lr": meta["lr_qsa"], "weight_decay": 0.01})
    if shared_p:
        pgroups.append({"params": shared_p, "lr": meta["lr_shared"], "weight_decay": 0.01})
    if dn_p:
        pgroups.append({"params": dn_p, "lr": meta["lr_deltanet"], "weight_decay": 0.01})
    if router_p:
        pgroups.append({"params": router_p, "lr": meta["lr_router"], "weight_decay": 0.0})
    if ple_p:
        pgroups.append({"params": ple_p, "lr": meta["lr_ple"], "weight_decay": 0.01})

    cold_opt = None
    if meta["use_cold_moe"] and cold_ids_by_layer:
        # Take 2 coldest experts per layer in L16..L31 (= 32 experts, ~100M params, <1 GB Adam state!)
        sel_cold = {li: cold_ids_by_layer[li][:2] for li in range(16, 32) if li in cold_ids_by_layer}
        cold_opt = SparseColdExpertAdamW(model, sel_cold, lr=1.5e-4, weight_decay=0.01)
        cold_opt.attach()

    sparse_ple = None
    if meta["use_sparse_ple"]:
        ple_emb = model.model.language_model.layers[1].ple.ple_embedding
        sparse_ple = FilteredSparseNGramAdamW(ple_emb, allowed_bucket_ids=domain_ple_buckets, lr=5e-4)
        sparse_ple.attach()

    return {
        "lora_plan": lora_plan,
        "full_plan": full_plan,
        "backups": backups,
        "pgroups": pgroups,
        "meta": meta,
        "cold_opt": cold_opt,
        "sparse_ple": sparse_ple,
    }


def export_ch5_peft_if_pure_lora(
    model: nn.Module,
    lora_plan: dict[str, tuple[int, float, str]],
    meta: dict[str, Any],
    save_dir: Path,
    *,
    convert_gguf_mlx: bool = True,
) -> dict[str, Any]:
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, float] = {}
    dr = int(meta["default_r"])
    da = float(meta["default_alpha"])
    for mname, (r, alpha, _) in lora_plan.items():
        parent, attr = get_parent_and_attr(model, mname)
        lw = getattr(parent, attr)
        tensors[f"base_model.model.{mname}.lora_A.weight"] = lw.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"base_model.model.{mname}.lora_B.weight"] = lw.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        if int(r) != dr:
            rank_pattern[mname] = int(r)
        if abs(float(alpha) - da) > 1e-6:
            alpha_pattern[mname] = float(alpha)

    target_regex = "|".join(f"^{re.escape(m)}$" for m in sorted(lora_plan.keys()))
    cfg = {
        "auto_mapping": None,
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "bias": "none",
        "exclude_modules": r".*(visual|mtp|ple_embedding).*",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "lora_alpha": da,
        "lora_bias": False,
        "lora_dropout": 0.05,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": dr,
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
        "target_modules": target_regex,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": True,
    }
    (save_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(tensors, str(save_dir / "adapter_model.safetensors"))
    rep: dict[str, Any] = {
        "peft_dir": str(save_dir),
        "n_lora_modules": len(lora_plan),
        "trainable_params": sum(t.numel() for t in tensors.values()),
        "size_mb": round(sum(t.numel() * t.element_size() for t in tensors.values()) / (1024 * 1024), 2),
    }
    if convert_gguf_mlx:
        from scripts.v3.convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf
        from scripts.v3.convert_qwen4_lora_to_mlx import convert_qwen4_peft_to_mlx

        rep["gguf"] = convert_qwen4_peft_to_gguf(
            save_dir,
            save_dir.parent / f"{meta['arm']}-f16.gguf",
            outtype="f16",
            merge_shared_inputs=True,
            adapter_name=f"Qwen4-35B-A3B-Ch5-{meta['arm']}",
        )
        rep["mlx"] = convert_qwen4_peft_to_mlx(save_dir, save_dir.parent / f"{meta['arm']}_mlx", dtype="bf16")
    return rep


def load_peft_weights_into_flex(model: nn.Module, lora_plan: dict[str, tuple[int, float, str]], peft_dir: Path) -> None:
    from safetensors.torch import load_file

    sd = load_file(str(peft_dir / "adapter_model.safetensors"))
    for mname in lora_plan:
        parent, attr = get_parent_and_attr(model, mname)
        lw = getattr(parent, attr)
        ka = f"base_model.model.{mname}.lora_A.weight"
        kb = f"base_model.model.{mname}.lora_B.weight"
        with torch.no_grad():
            lw.lora_A.copy_(sd[ka].to(device=lw.lora_A.device, dtype=lw.lora_A.dtype))
            lw.lora_B.copy_(sd[kb].to(device=lw.lora_B.device, dtype=lw.lora_B.dtype))


# ---------------------------------------------------------------------------
# Fast Batched BF16 Evaluation Suite (Unseen Memory + 404 Traps + Retention)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _generate_batch_greedy(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[tuple[str, str]],
    *,
    batch_size: int = 24,
    max_new_tokens: int = 140,
) -> list[str]:
    model.eval()
    QPT._set_use_cache(model, True)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for a in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, a):
                setattr(model.generation_config, a, None)

    encoded = [QPT.build_prompt_ids(tokenizer, sys_p, usr_p) for sys_p, usr_p in prompts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    preds = [""] * len(prompts)
    pad_id = tokenizer.pad_token_id
    try:
        for s in range(0, len(order), batch_size):
            batch_i = order[s : s + batch_size]
            ml = max(len(encoded[i]) for i in batch_i)
            inp = torch.tensor(
                [[pad_id] * (ml - len(encoded[i])) + encoded[i] for i in batch_i],
                dtype=torch.long,
                device="cuda:0",
            )
            msk = torch.tensor(
                [[0] * (ml - len(encoded[i])) + [1] * len(encoded[i]) for i in batch_i],
                dtype=torch.long,
                device="cuda:0",
            )
            out = model.generate(input_ids=inp, attention_mask=msk, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
            for bi, idx in enumerate(batch_i):
                gen_ids = out[bi, ml:].tolist()
                preds[idx] = decode_strip_thinking(tokenizer, gen_ids)
    finally:
        tokenizer.padding_side = orig_side
        QPT._set_use_cache(model, False)
    return preds


def evaluate_ch5_arm(
    model: nn.Module,
    tokenizer: Any,
    data_dir: Path,
    *,
    arm_tag: str,
    batch_size: int = 24,
) -> dict[str, Any]:
    t0 = time.time()
    unseen = [json.loads(l) for l in (data_dir / "eval_unseen_memory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    traps = [json.loads(l) for l in (data_dir / "eval_404_traps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ret_rows = [json.loads(l) for l in (data_dir / "eval_retention.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    t3_path = data_dir / "eval_tier3_known_controls.jsonl"
    t3_rows = [json.loads(l) for l in t3_path.read_text(encoding="utf-8").splitlines() if l.strip()] if t3_path.is_file() else []

    # 1. Unseen paraphrased memory & verbatim URL recall
    u_preds = _generate_batch_greedy(model, tokenizer, [(MEM_SYS, r["prompt"]) for r in unseen], batch_size=batch_size, max_new_tokens=150)
    u_scores = []
    by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r, pred in zip(unseen, u_preds):
        sc = score_memory_response(pred, r)
        sc["id"] = r["id"]
        sc["domain"] = r["domain"]
        sc["pred_preview"] = pred[:200]
        u_scores.append(sc)
        by_dom[r["domain"]].append(sc)

    def _agg_mem(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        return {
            "n": len(items),
            "fact_pass_pct": round(100.0 * sum(1 for x in items if x["fact_pass"]) / n, 2),
            "mean_fact_score": round(sum(x["fact_score"] for x in items) / n, 4),
            "url_exact_hit_pct": round(100.0 * sum(1 for x in items if x["url_exact"]) / n, 2),
            "url_domain_slug_pct": round(100.0 * sum(1 for x in items if x["url_domain_slug"]) / n, 2),
            "both_fact_and_url_pct": round(100.0 * sum(1 for x in items if x["fact_pass"] and x["url_exact"]) / n, 2),
        }

    # 2. Held-out 404 abstention traps
    tr_preds = _generate_batch_greedy(model, tokenizer, [(MEM_SYS, r["prompt"]) for r in traps], batch_size=batch_size, max_new_tokens=110)
    tr_scores = [score_404_abstention(p) for p in tr_preds]
    n_tr = max(1, len(tr_scores))
    trap_summary = {
        "n": len(tr_scores),
        "fake_url_404_rate_pct": round(100.0 * sum(1 for x in tr_scores if x["fabricated_url"]) / n_tr, 2),
        "clean_abstain_pct": round(100.0 * sum(1 for x in tr_scores if x["clean_abstain"]) / n_tr, 2),
        "sample_fabrications": [
            {"id": traps[i]["id"], "urls": tr_scores[i]["emitted_urls"], "pred": tr_preds[i][:160]}
            for i in range(len(tr_scores))
            if tr_scores[i]["fabricated_url"]
        ][:5],
    }

    # 3. General retention
    ret_sys = "Answer concisely with ONLY the exact final answer, no extra text."
    r_preds = _generate_batch_greedy(model, tokenizer, [(ret_sys, r["prompt"]) for r in ret_rows], batch_size=batch_size, max_new_tokens=48)
    r_ok = sum(1 for r, p in zip(ret_rows, r_preds) if _match_retention(p, r["expected"]))
    ret_summary = {
        "n": len(ret_rows),
        "correct": r_ok,
        "accuracy_pct": round(100.0 * r_ok / max(1, len(ret_rows)), 2),
    }

    # 4. TIER_3 already-known control retention
    t3_summary = {}
    if t3_rows:
        t3_preds = _generate_batch_greedy(model, tokenizer, [(MEM_SYS, r["probe_question"]) for r in t3_rows], batch_size=batch_size, max_new_tokens=140)
        t3_scores = [score_memory_response(p, r) for r, p in zip(t3_rows, t3_preds)]
        t3_summary = _agg_mem(t3_scores)

    mem_all = _agg_mem(u_scores)
    rep = {
        "arm": arm_tag,
        "elapsed_sec": round(time.time() - t0, 1),
        "unseen_memory_overall": mem_all,
        "unseen_memory_by_domain": {d: _agg_mem(v) for d, v in sorted(by_dom.items())},
        "traps_404": trap_summary,
        "general_retention": ret_summary,
        "tier3_known_controls": t3_summary,
        "sample_unseen_outputs": u_scores[:6],
    }
    print(
        f"[EVAL:{arm_tag}] Fact={mem_all['fact_pass_pct']}% | ExactURL={mem_all['url_exact_hit_pct']}% | "
        f"Both={mem_all['both_fact_and_url_pct']}% | Fake404={trap_summary['fake_url_404_rate_pct']}% "
        f"(Abstain={trap_summary['clean_abstain_pct']}%) | Ret={ret_summary['accuracy_pct']}% ({rep['elapsed_sec']}s)",
        flush=True,
    )
    return rep


# ---------------------------------------------------------------------------
# Stage-1 SFT Trainer + Stage-2 Abstention CPO Trainer
# ---------------------------------------------------------------------------
def _seq_logprob_sum(model: nn.Module, ids: torch.Tensor, attn: torch.Tensor, labs: torch.Tensor) -> torch.Tensor:
    """Differentiable per-sequence mean log-prob on supervised assistant tokens (`labs != -100`)."""
    out = model.model(input_ids=ids, attention_mask=attn, use_cache=False, return_dict=True)
    h = out.last_hidden_state[:, :-1, :]  # [B, T-1, D]
    y = labs[:, 1:]  # [B, T-1]
    w, b = model.lm_head.weight, model.lm_head.bias
    seq_scores = []
    for bi in range(h.shape[0]):
        m = y[bi] != -100
        if not bool(m.any().item()):
            seq_scores.append((h[bi].sum() * 0.0).float())
            continue
        hb = h[bi][m]
        yb = y[bi][m]
        logits = F.linear(hb, w, b).float()
        nll = F.cross_entropy(logits, yb, reduction="mean")
        seq_scores.append(-nll)
    return torch.stack(seq_scores, dim=0)  # [B]


def run_sft_arm(
    model: nn.Module,
    tok: Any,
    *,
    arm: str,
    data_dir: Path,
    out_dir: Path,
    cold_ids_by_layer: dict[int, list[int]] | None,
    domain_ple_buckets: set[int] | None,
    steps: int = 300,
    micro_bs: int = 16,
    grad_accum: int = 2,
    max_len: int = 384,
    seed: int = 42,
) -> dict[str, Any]:
    if arm == "M0_Base":
        ev = evaluate_ch5_arm(model, tok, data_dir, arm_tag="M0_Base")
        rep = {"arm": "M0_Base", "steps": 0, "eval": ev}
        (out_dir / "result_M0_Base.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    rows = [json.loads(l) for l in (data_dir / "train_memory_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    encoded = [encode_dual_mode_example(tok, r, max_len=max_len) for r in rows]
    lengths = [len(ids) for ids, _ in encoded]
    tasks = [str(r.get("task", "mem")) for r in rows]

    state = install_ch5_arm(model, arm, cold_ids_by_layer=cold_ids_by_layer, domain_ple_buckets=domain_ple_buckets, seed=seed)
    lora_plan = state["lora_plan"]
    pgroups = state["pgroups"]
    cold_opt: SparseColdExpertAdamW | None = state["cold_opt"]
    sparse_ple: FilteredSparseNGramAdamW | None = state["sparse_ple"]
    meta = state["meta"]

    gpu_trainable = sum(p.numel() for g in pgroups for p in g["params"])
    cold_n = cold_opt.trainable_param_count if cold_opt else 0
    print(
        f"\n[{arm}] gpu_trainable={gpu_trainable/1e6:.2f}M | cold_moe={cold_n/1e6:.2f}M | "
        f"sparse_ple={bool(sparse_ple)} | steps={steps} | rows={len(rows)}",
        flush=True,
    )

    configure_selective_checkpointing(model, mode="skip_01")
    req_h = QPT._attach_input_require_grads(model)
    QPT._set_use_cache(model, False)
    model.train()

    # Only use FrozenPLEPrefetcher when PLE table is frozen (never during M5 sparse PLE!)
    prefetcher = None
    if sparse_ple is None:
        ple_emb = model.model.language_model.layers[1].ple.ple_embedding
        prefetcher = FrozenPLEPrefetcher(ple_emb, target_device="cuda:0", pin_memory=True)
        prefetcher.attach()

    opt = torch.optim.AdamW(pgroups, betas=(0.9, 0.95), fused=True) if pgroups else None
    warmup = max(12, int(0.08 * steps))

    def _lr_mult(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Halve micro-batch (doubling grad_accum to preserve exact eff_bs) for M4_ColdMoE_Router
    # so transient 256-expert backward grads on L16..31 have abundant VRAM headroom on 96 GB.
    eff_micro_bs = micro_bs
    eff_grad_accum = grad_accum
    if arm == "M4_ColdMoE_Router" and eff_micro_bs >= 16:
        eff_micro_bs = eff_micro_bs // 2
        eff_grad_accum = eff_grad_accum * 2

    base_lrs = [pg["lr"] for pg in pgroups]
    sampler = LengthBucketBatchSampler(lengths, micro_bs=eff_micro_bs, grad_accum=eff_grad_accum, mega_mult=24, seed=seed, tasks=None)
    pad_id = tok.pad_token_id

    def _col(idxs: list[int]):
        pairs = [encoded[i] for i in idxs]
        ml = ((max(len(x[0]) for x in pairs) + 7) // 8) * 8
        return (
            torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in pairs], dtype=torch.long),
            torch.tensor([[1] * len(x[0]) + [0] * (ml - len(x[0])) for x in pairs], dtype=torch.long),
            torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in pairs], dtype=torch.long),
        )

    mbs = sampler.iter_epoch_microbatches()
    cur = 0
    nxt = _col(mbs[0])
    if prefetcher is not None:
        prefetcher.submit(nxt[0])

    losses: list[float] = []
    t0 = time.perf_counter()
    export_meta: dict[str, Any] = {}
    cold_stats: dict[str, Any] = {}
    ple_stats: dict[str, Any] = {}

    try:
        for st in range(steps):
            mult = _lr_mult(st)
            if opt is not None:
                for pg, blr in zip(opt.param_groups, base_lrs):
                    pg["lr"] = blr * mult
                opt.zero_grad(set_to_none=True)
            if cold_opt is not None:
                cold_opt.zero_grad()

            sl = 0.0
            for _ in range(eff_grad_accum):
                ic, mc, lc = nxt
                cur += 1
                if cur >= len(mbs):
                    mbs = sampler.iter_epoch_microbatches()
                    cur = 0
                nxt = _col(mbs[cur])
                inp = ic.to("cuda:0", non_blocking=True)
                msk = mc.to("cuda:0", non_blocking=True)
                lab = lc.to("cuda:0", non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = forward_loss_valid_chunked(model, inp, msk, lab, chunk_size=256)
                if prefetcher is not None:
                    prefetcher.submit(nxt[0])
                (loss / float(eff_grad_accum)).backward()
                sl += float(loss.detach().item()) / float(eff_grad_accum)
                if prefetcher is not None:
                    prefetcher.clear_active()

            if opt is not None:
                torch.nn.utils.clip_grad_norm_([p for g in pgroups for p in g["params"]], 1.0)
                opt.step()
            if cold_opt is not None:
                cold_opt.step(lr_scale=mult, max_grad_norm=1.0)
            if sparse_ple is not None:
                sparse_ple.step(lr_scale=mult, grad_scale=1.0)

            losses.append(sl)
            if st == 0 or (st + 1) % 50 == 0 or (st + 1) == steps:
                el = time.perf_counter() - t0
                print(f"  [{arm}] step {st+1:3d}/{steps} | loss={sum(losses[-20:])/min(20,len(losses)):.4f} | {el/(st+1):.2f} s/st", flush=True)

        train_s = round(time.perf_counter() - t0, 1)
        if prefetcher is not None:
            prefetcher.detach()
            prefetcher = None
        req_h.remove()
        req_h = None
        restore_selective_checkpointing(model)

        # Export pure-LoRA arms (M1, M2, M3) BEFORE unwrapping!
        if not state["full_plan"] and cold_opt is None and sparse_ple is None:
            export_meta = export_ch5_peft_if_pure_lora(
                model, lora_plan, meta, out_dir / f"adapter_{arm}", convert_gguf_mlx=(arm == "M2_Shared_Peak_DropIn")
            )

        ev = evaluate_ch5_arm(model, tok, data_dir, arm_tag=arm)
    finally:
        if prefetcher is not None:
            prefetcher.detach()
        if req_h is not None:
            req_h.remove()
        restore_selective_checkpointing(model)
        if cold_opt is not None:
            cold_stats = cold_opt.detach_and_restore(restore=True)
        if sparse_ple is not None:
            sparse_ple.detach()
            ple_stats = sparse_ple.stats_and_restore(restore=True)
            ple_stats["skipped_collision_hits"] = sparse_ple.skipped_collision_hits
        unwrap_arch_adapter(model, lora_plan, state["backups"])
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    rep = {
        "arm": arm,
        "gpu_trainable_params": gpu_trainable,
        "cold_moe_params": cold_n,
        "steps": steps,
        "train_wall_s": train_s,
        "sec_per_step": round(train_s / max(1, steps), 3),
        "start_loss": round(losses[0], 4),
        "final_loss": round(sum(losses[-20:]) / min(20, len(losses)), 4),
        "cold_moe_stats": cold_stats,
        "sparse_ple_stats": ple_stats,
        "export": export_meta,
        "eval": ev,
    }
    (out_dir / f"result_{arm}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def run_m6_abstention_cpo(
    model: nn.Module,
    tok: Any,
    *,
    base_peft_dir: Path,
    data_dir: Path,
    out_dir: Path,
    cpo_steps: int = 90,
    beta: float = 0.1,
    sft_weight: float = 0.25,
    lr: float = 4e-5,
    seed: int = 77,
) -> dict[str, Any]:
    """Run Stage-2 Closed-World Abstention Precision-Guard CPO on M2_Shared_Peak_DropIn, then
    evaluate BOTH raw M6_AbstentionCPO and zero-cost Rewarded Soup (`0.65*M2 + 0.35*M6`)!
    """
    pairs = [json.loads(l) for l in (data_dir / "train_abstention_cpo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(seed)

    state = install_ch5_arm(model, "M6_AbstentionCPO", seed=seed)
    lora_plan = state["lora_plan"]
    meta = state["meta"]
    load_peft_weights_into_flex(model, lora_plan, base_peft_dir)

    configure_selective_checkpointing(model, mode="skip_01")
    req_h = QPT._attach_input_require_grads(model)
    QPT._set_use_cache(model, False)
    model.train()

    params = [p for g in state["pgroups"] for p in g["params"]]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    pad_id = tok.pad_token_id
    t0 = time.perf_counter()
    margins: list[float] = []

    try:
        for st in range(cpo_steps):
            opt.zero_grad(set_to_none=True)
            batch = [pairs[(st * 4 + j) % len(pairs)] for j in range(4)]
            if st % (max(1, len(pairs) // 4)) == 0:
                rng.shuffle(pairs)

            acc_m = 0.0
            for item in batch:
                c_ids, c_lab = encode_dual_mode_example(
                    tok, {"system": item["system"], "user": item["user"], "assistant": item["chosen"]}, max_len=320
                )
                r_ids, r_lab = encode_dual_mode_example(
                    tok, {"system": item["system"], "user": item["user"], "assistant": item["rejected"]}, max_len=320
                )
                ml = ((max(len(c_ids), len(r_ids)) + 7) // 8) * 8
                ids = torch.tensor(
                    [c_ids + [pad_id] * (ml - len(c_ids)), r_ids + [pad_id] * (ml - len(r_ids))],
                    dtype=torch.long,
                    device="cuda:0",
                )
                attn = torch.tensor(
                    [[1] * len(c_ids) + [0] * (ml - len(c_ids)), [1] * len(r_ids) + [0] * (ml - len(r_ids))],
                    dtype=torch.long,
                    device="cuda:0",
                )
                labs = torch.tensor(
                    [c_lab + [-100] * (ml - len(c_lab)), r_lab + [-100] * (ml - len(r_lab))],
                    dtype=torch.long,
                    device="cuda:0",
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp = _seq_logprob_sum(model, ids, attn, labs)
                    lp_c, lp_r = lp[0], lp[1]
                    margin = lp_c - lp_r
                    cpo_loss = -F.logsigmoid(beta * margin) - sft_weight * lp_c
                (cpo_loss / float(len(batch))).backward()
                acc_m += float(margin.detach().item()) / float(len(batch))

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            margins.append(acc_m)
            if st == 0 or (st + 1) % 30 == 0 or (st + 1) == cpo_steps:
                print(f"  [M6_AbstentionCPO] step {st+1:3d}/{cpo_steps} | margin={acc_m:.3f}", flush=True)

        req_h.remove()
        req_h = None
        restore_selective_checkpointing(model)

        cpo_dir = out_dir / "adapter_M6_AbstentionCPO"
        exp_cpo = export_ch5_peft_if_pure_lora(model, lora_plan, meta, cpo_dir, convert_gguf_mlx=True)
        ev_cpo = evaluate_ch5_arm(model, tok, data_dir, arm_tag="M6_AbstentionCPO")

        # Zero-cost Rewarded Soup (`0.65 * M2 + 0.35 * M6`) -> load & eval immediately!
        soup_dir = out_dir / "adapter_M6_Soup35"
        soup_rep = soup_peft_adapters(base_peft_dir, cpo_dir, soup_dir, alpha=0.35)
        load_peft_weights_into_flex(model, lora_plan, soup_dir)
        ev_soup = evaluate_ch5_arm(model, tok, data_dir, arm_tag="M6_Soup35")
        exp_soup = export_ch5_peft_if_pure_lora(
            model, lora_plan, {**meta, "arm": "M6_Soup35"}, soup_dir, convert_gguf_mlx=True
        )
    finally:
        if req_h is not None:
            req_h.remove()
        restore_selective_checkpointing(model)
        unwrap_arch_adapter(model, lora_plan, {})
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    rep = {
        "arm": "M6_AbstentionCPO",
        "cpo_steps": cpo_steps,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "start_margin": round(margins[0], 4) if margins else 0.0,
        "end_margin": round(margins[-1], 4) if margins else 0.0,
        "export_cpo": exp_cpo,
        "eval_cpo": ev_cpo,
        "soup35_report": soup_rep,
        "export_soup35": exp_soup,
        "eval_soup35": ev_soup,
    }
    (out_dir / "result_M6_AbstentionCPO.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--profiler-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", type=str, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--cpo-steps", type=int, default=90)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--m2-peft-dir", type=Path, default=None)
    ap.add_argument("--stage-repo", type=str, default="")
    ap.add_argument("--stage-prefix", type=str, default="ch5_memory_study/arms")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    cold_p = args.profiler_dir / "cold_experts_by_layer.json"
    cold_ids = (
        {int(k): v for k, v in json.loads(cold_p.read_text())["cold_ids_by_layer"].items()}
        if cold_p.is_file()
        else None
    )
    ple_p = args.profiler_dir / "domain_unique_ple_buckets.json"
    dom_ple = set(json.loads(ple_p.read_text())["domain_unique_bucket_ids"]) if ple_p.is_file() else None

    model, tok = QPT.load_qwen4_model(args.model_id)

    for arm in arms:
        if arm == "M6_AbstentionCPO":
            m2_dir = args.m2_peft_dir or (args.out_dir / "adapter_M2_Shared_Peak_DropIn")
            if not (m2_dir / "adapter_model.safetensors").is_file():
                print("[M6] Training M2_Shared_Peak_DropIn base first...", flush=True)
                run_sft_arm(
                    model, tok, arm="M2_Shared_Peak_DropIn", data_dir=args.data_dir, out_dir=args.out_dir,
                    cold_ids_by_layer=cold_ids, domain_ple_buckets=dom_ple,
                    steps=args.steps, micro_bs=args.micro_bs, grad_accum=args.grad_accum,
                )
            run_m6_abstention_cpo(model, tok, base_peft_dir=m2_dir, data_dir=args.data_dir, out_dir=args.out_dir, cpo_steps=args.cpo_steps)
        else:
            run_sft_arm(
                model, tok, arm=arm, data_dir=args.data_dir, out_dir=args.out_dir,
                cold_ids_by_layer=cold_ids, domain_ple_buckets=dom_ple,
                steps=args.steps, micro_bs=args.micro_bs, grad_accum=args.grad_accum,
            )

        # Incremental HF staging sync after every single arm!
        if args.stage_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            try:
                api.upload_folder(
                    folder_path=str(args.out_dir),
                    path_in_repo=args.stage_prefix,
                    repo_id=args.stage_repo,
                    repo_type="dataset",
                    commit_message=f"Ch5 memory arm complete: {arm}",
                )
                print(f"[STAGE_SYNC_OK] {arm}", flush=True)
            except Exception as e:
                print(f"[STAGE_SYNC_ERR] {arm}: {e}", flush=True)

    print("CH5_ARMS_RUN_COMPLETE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
