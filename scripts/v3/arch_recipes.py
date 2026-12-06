#!/usr/bin/env python3
"""Chapter 2 Architecture Recipes for Qwen4-35B-A3B:
  - Asymmetric Gradient-Peak Rank Allocation (Mid-QSA L{11,15,19,23} r=32 + Late Shared L{24..39} r=32)
  - Rank-Stabilized rsLoRA (scaling = alpha / sqrt(r))
  - Native PEFT export with exact `rank_pattern`, `alpha_pattern`, and `use_rslora`
  - Dedicated Specialist vs Polyglot isolation configs
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYER_RE = re.compile(r"\.language_model\.layers\.(\d+)\.")


class FlexLoRALinear(nn.Module):
    """Exact per-module rank/alpha/rsLoRA linear wrapper with clean zero-overhead unwrap."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        use_rslora: bool = False,
    ):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.use_rslora = bool(use_rslora)
        self.scaling = (self.alpha / math.sqrt(self.r)) if self.use_rslora else (self.alpha / float(self.r))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def _layer_idx(name: str) -> int | None:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def get_parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


QSA_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"}
SHARED_LEAVES = {"gate_proj", "up_proj", "down_proj"}
DELTANET_LEAVES = {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
PLE_FULL_LEAVES = {"key_proj", "value_proj", "conv1d", "norm_key", "norm_query", "norm_conv"}


ARCH_SPECS: dict[str, dict] = {
    # Baseline P1 control: uniform r=16 on 10 QSA + 40 Shared + 40 Router + L1 PLE
    "C2_P1_Uniform": {
        "desc": "Uniform P1 control (r=16 on 10L QSA + 40L Shared, 2e-5 Router, 5e-5 L1 PLE)",
        "use_rslora": False,
        "default_r": 16,
        "default_alpha": 32,
        "lr_qsa": 1.5e-4,
        "lr_shared": 1.5e-4,
        "lr_deltanet": 0.0,
        "lr_router": 2.0e-5,
        "lr_ple": 5.0e-5,
        "ple_layers": [1],
        "router_min_layer": 0,
    },
    # Asymmetric Gradient-Peak Rank Allocation:
    #   Mid-QSA {11,15,19,23}: r=32 | Outer-QSA: r=8
    #   Late-Shared {24..39}: r=32  | Mid-Shared {12..23}: r=16 | Early-Shared {0..11}: frozen (0)
    #   Router {12..39}: 2e-5       | L1 PLE: gentle 1.5e-5
    "C2_AsymPeak": {
        "desc": "Asymmetric peak-band capacity (Mid-QSA r=32, Late-Shared L24-39 r=32, Early-Shared frozen, 1.5e-5 PLE)",
        "use_rslora": False,
        "default_r": 16,
        "default_alpha": 32,
        "lr_qsa": 1.5e-4,
        "lr_shared": 1.5e-4,
        "lr_deltanet": 0.0,
        "lr_router": 2.0e-5,
        "lr_ple": 1.5e-5,
        "ple_layers": [1],
        "router_min_layer": 12,
    },
    # Same asymmetric peak allocation with rank-stabilized rsLoRA (alpha / sqrt(r))!
    "C2_AsymPeak_rsLoRA": {
        "desc": "Asymmetric peak-band capacity + rank-stabilized rsLoRA (alpha/sqrt(r))",
        "use_rslora": True,
        "default_r": 16,
        "default_alpha": 16,
        "lr_qsa": 1.5e-4,
        "lr_shared": 1.5e-4,
        "lr_deltanet": 0.0,
        "lr_router": 2.0e-5,
        "lr_ple": 1.5e-5,
        "ple_layers": [1],
        "router_min_layer": 12,
    },
    # Pure Drop-In PEFT Asymmetric Peak + Gentle Late DeltaNet (zero modules_to_save, vLLM/SGLang dynamic LoRA ready!)
    "C2_AsymDropIn_rsLoRA": {
        "desc": "Pure drop-in PEFT Asymmetric Peak (Mid-QSA r=32, Late-Shared r=32, Mid/Late DeltaNet r=8 @ 4e-5, rsLoRA)",
        "use_rslora": True,
        "default_r": 16,
        "default_alpha": 16,
        "lr_qsa": 1.5e-4,
        "lr_shared": 1.5e-4,
        "lr_deltanet": 4.0e-5,
        "lr_router": 0.0,
        "lr_ple": 0.0,
        "ple_layers": [],
        "router_min_layer": 999,
    },
}


def select_arch_modules(
    linear_names: list[str],
    all_names: list[str],
    spec_key: str,
) -> tuple[dict[str, tuple[int, float, str]], list[tuple[str, str]]]:
    """Return (lora_plan, full_plan) with zero vision/mtp/ngram_embedding leakage.

    lora_plan: {module_name: (rank, alpha, group_tag)} where group_tag in {'qsa', 'shared', 'deltanet'}
    full_plan: [(module_name, group_tag)] where group_tag in {'router', 'ple'}
    """
    spec = ARCH_SPECS[spec_key]
    is_asym = "Asym" in spec_key
    use_rs = bool(spec["use_rslora"])
    alpha_mult = 1.0 if use_rs else 2.0

    lora_plan: dict[str, tuple[int, float, str]] = {}
    for mname in sorted(linear_names):
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        li = _layer_idx(mname)
        if li is None:
            continue
        leaf = mname.rsplit(".", 1)[-1]

        if ".self_attn." in mname and leaf in QSA_LEAVES:
            if is_asym:
                r = 32 if li in (11, 15, 19, 23) else 8
            else:
                r = 16
            lora_plan[mname] = (r, float(r) * alpha_mult, "qsa")

        elif ".mlp.shared_expert." in mname and leaf in SHARED_LEAVES:
            if is_asym:
                if li < 12:
                    continue  # Freeze cold early Shared Experts (proven harmful in D3!)
                r = 32 if li >= 24 else 16
            else:
                r = 16
            lora_plan[mname] = (r, float(r) * alpha_mult, "shared")

        elif spec["lr_deltanet"] > 0 and ".linear_attn." in mname and leaf in DELTANET_LEAVES:
            if is_asym and li < 12:
                continue
            r = 8 if is_asym else 16
            lora_plan[mname] = (r, float(r) * alpha_mult, "deltanet")

    full_plan: list[tuple[str, str]] = []
    for mname in sorted(all_names):
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        li = _layer_idx(mname)
        if li is None:
            continue
        if spec["lr_router"] > 0 and li >= spec["router_min_layer"]:
            if re.search(r"\.mlp\.(shared_expert_gate|gate)$", mname):
                full_plan.append((mname, "router"))
        if spec["lr_ple"] > 0 and li in spec["ple_layers"]:
            leaf = mname.rsplit(".", 1)[-1]
            if f".layers.{li}.ple.{leaf}" in mname and leaf in PLE_FULL_LEAVES:
                full_plan.append((mname, "ple"))

    return lora_plan, full_plan


def install_arch_adapter(
    model: nn.Module,
    spec_key: str,
    *,
    seed: int = 42,
) -> tuple[dict[str, tuple[int, float, str]], list[tuple[str, str]], dict[str, dict[str, torch.Tensor]], list[dict]]:
    """Install FlexLoRALinear + full trainable modules and return optimizer param groups + pristine backups."""
    spec = ARCH_SPECS[spec_key]
    lin_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    all_names = [n for n, _ in model.named_modules()]
    lora_plan, full_plan = select_arch_modules(lin_names, all_names, spec_key)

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
            if gtag == "ple":
                ple_p.append(p)
            else:
                router_p.append(p)

    torch.manual_seed(seed)
    qsa_p, shared_p, dn_p = [], [], []
    for mname, (r, alpha, gtag) in lora_plan.items():
        parent, attr = get_parent_and_attr(model, mname)
        orig = getattr(parent, attr)
        lw = FlexLoRALinear(orig, r=r, alpha=alpha, dropout=0.05, use_rslora=bool(spec["use_rslora"]))
        setattr(parent, attr, lw)
        if gtag == "qsa":
            qsa_p.extend([lw.lora_A, lw.lora_B])
        elif gtag == "shared":
            shared_p.extend([lw.lora_A, lw.lora_B])
        else:
            dn_p.extend([lw.lora_A, lw.lora_B])

    pgroups = []
    if qsa_p:
        pgroups.append({"params": qsa_p, "lr": spec["lr_qsa"], "weight_decay": 0.01})
    if shared_p:
        pgroups.append({"params": shared_p, "lr": spec["lr_shared"], "weight_decay": 0.01})
    if dn_p:
        pgroups.append({"params": dn_p, "lr": spec["lr_deltanet"], "weight_decay": 0.01})
    if router_p:
        pgroups.append({"params": router_p, "lr": spec["lr_router"], "weight_decay": 0.01})
    if ple_p:
        pgroups.append({"params": ple_p, "lr": spec["lr_ple"], "weight_decay": 0.01})

    return lora_plan, full_plan, backups, pgroups


def unwrap_arch_adapter(
    model: nn.Module,
    lora_plan: dict[str, tuple[int, float, str]],
    backups: dict[str, dict[str, torch.Tensor]],
) -> None:
    for mname in lora_plan:
        parent, attr = get_parent_and_attr(model, mname)
        wrapped = getattr(parent, attr)
        if isinstance(wrapped, FlexLoRALinear):
            setattr(parent, attr, wrapped.base)
    for mname, sd in backups.items():
        parent, attr = get_parent_and_attr(model, mname)
        mod = getattr(parent, attr)
        dev = next(mod.parameters()).device
        dt = next(mod.parameters()).dtype
        mod.load_state_dict({k: v.to(device=dev, dtype=dt) for k, v in sd.items()})
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None


def export_flex_peft_adapter(
    model: nn.Module,
    lora_plan: dict[str, tuple[int, float, str]],
    full_plan: list[tuple[str, str]],
    spec_key: str,
    save_dir: Path,
    base_model_id: str = "Qwen/Qwen4-35B-A3B",
) -> dict:
    """Export FlexLoRALinear + full modules to standard PEFT format with rank_pattern & alpha_pattern."""
    from safetensors.torch import save_file

    spec = ARCH_SPECS[spec_key]
    save_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, float] = {}
    target_leaves: set[str] = set()

    default_r = int(spec["default_r"])
    default_alpha = float(spec["default_alpha"])

    for mname, (r, alpha, _) in lora_plan.items():
        parent, attr = get_parent_and_attr(model, mname)
        lw = getattr(parent, attr)
        tensors[f"base_model.model.{mname}.lora_A.weight"] = lw.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"base_model.model.{mname}.lora_B.weight"] = lw.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        target_leaves.add(mname.rsplit(".", 1)[-1])
        if int(r) != default_r:
            rank_pattern[mname] = int(r)
        if abs(float(alpha) - default_alpha) > 1e-6:
            alpha_pattern[mname] = float(alpha)

    modules_to_save: list[str] | None = None
    if full_plan:
        modules_to_save = []
        for mname, _ in full_plan:
            parent, attr = get_parent_and_attr(model, mname)
            mod = getattr(parent, attr)
            for pname, p in mod.named_parameters(recurse=False):
                tensors[f"base_model.model.{mname}.{pname}"] = p.detach().to(torch.bfloat16).cpu().contiguous()
            # Keep layer-specific suffix so PEFT matches only the selected layers
            short = mname.split("language_model.", 1)[-1]
            modules_to_save.append(short)

    # Exact target_modules regex matching ONLY the adapted modules (prevents PEFT creating unused adapters on frozen layers!)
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
        "modules_to_save": modules_to_save,
        "peft_type": "LORA",
        "r": default_r,
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
        "revision": None,
        "target_modules": target_regex,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": bool(spec["use_rslora"]),
    }
    (save_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(tensors, str(save_dir / "adapter_model.safetensors"))

    tot_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    return {
        "save_dir": str(save_dir),
        "spec_key": spec_key,
        "n_lora_modules": len(lora_plan),
        "n_full_modules": len(full_plan),
        "use_rslora": bool(spec["use_rslora"]),
        "size_mb": round(tot_bytes / (1024 * 1024), 2),
    }
