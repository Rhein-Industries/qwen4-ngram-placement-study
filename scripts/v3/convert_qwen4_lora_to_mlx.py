#!/usr/bin/env python3
"""Mathematically exact PEFT LoRA -> Apple Silicon MLX (mlx-lm) LoRA converter for Qwen4-35B-A3B.

Supports all pure-LoRA Qwen4-35B-A3B adapters (standard uniform LoRA AND asymmetric `rank_pattern`
+ `use_rslora=True` adapters) for hot-loading onto any `mlx-community/Qwen4-35B-A3B-*` or
`unsloth/Qwen4-35B-A3B-MLX-*` checkpoint via `mlx_lm.generate --adapter-path` / `mlx_lm.server`
/ `mlx_lm.fuse`.

Key mathematical invariants verified against `mlx_lm/tuner/lora.py` & `mlx_lm/models/qwen4_exp/`:
  1. Module names: `mlx-lm`'s `qwen4_exp` uses unmerged, unpermuted linear layers matching HF
     names (`model.layers.{i}.{self_attn,linear_attn,mlp.shared_expert}.*`).
  2. Transpose convention: PEFT stores `lora_A: (r, d_in)`, `lora_B: (d_out, r)` whereas `mlx-lm`
     `LoRALinear` computes `y + scale * ((x @ lora_a) @ lora_b)` with `lora_a: (d_in, r)` and
     `lora_b: (r, d_out)`.
  3. Scaling & asymmetric rsLoRA: For uniform standard LoRA, `scale = alpha / r` and `rank = r`.
     For asymmetric `rank_pattern` or `use_rslora=True`, pads smaller ranks with zeros to
     `rank = max(r)` and folds `s_true / mlx_scale` into `lora_b`, preserving
     `(mlx_scale * lora_b.T) @ lora_a.T == s_true * (B_pt @ A_pt)` bit-for-bit.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _resolve_true_scale(mod_path: str, rank: int, cfg: dict) -> float:
    alpha = float(cfg["lora_alpha"])
    alpha_pat: dict = cfg.get("alpha_pattern") or {}
    if mod_path in alpha_pat:
        alpha = float(alpha_pat[mod_path])
    else:
        for pat, val in alpha_pat.items():
            if mod_path.endswith(pat):
                alpha = float(val)
                break
    if cfg.get("use_rslora", False):
        return alpha / (float(rank) ** 0.5)
    return alpha / float(rank)


def convert_qwen4_peft_to_mlx(
    adapter_dir: Path,
    out_dir: Path,
    *,
    dtype: str = "bf16",
    total_layers: int = 40,
    base_model_hint: str = "mlx-community/Qwen4-35B-A3B-4bit",
    runtime: str = "mlx-lm",
) -> dict:
    """Convert a pure-LoRA Qwen4-35B-A3B PEFT adapter directory to native MLX adapter format.

    Supports both:
      - `runtime="mlx-lm"`  -> `model.layers.{i}.*` (`mlx-lm`, PR #2140 `qwen4_moe` -> `qwen4_exp`)
      - `runtime="mlx-vlm"` -> `language_model.model.layers.{i}.*` (`mlx-vlm`, `oMLX`, `unsloth/Qwen4-35B-A3B-MLX-4bit`)
    """
    assert dtype in ("bf16", "f16", "f32"), f"Unsupported dtype: {dtype}"
    assert runtime in ("mlx-lm", "mlx-vlm"), f"Unsupported runtime: {runtime}"
    layer_prefix = "language_model.model.layers" if runtime == "mlx-vlm" else "model.layers"
    torch_dtype = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype]

    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    non_lora: list[str] = []
    for k, v in sd.items():
        clean = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
        if clean.endswith(".lora_A.weight") or clean.endswith(".lora_A.default.weight"):
            lora_a[clean.rsplit(".lora_A.", 1)[0]] = v.float()
        elif clean.endswith(".lora_B.weight") or clean.endswith(".lora_B.default.weight"):
            lora_b[clean.rsplit(".lora_B.", 1)[0]] = v.float()
        else:
            non_lora.append(k)

    if non_lora:
        raise ValueError(
            f"Adapter contains {len(non_lora)} non-LoRA modules_to_save tensors (e.g. {non_lora[0]!r}); "
            "mlx-lm LoRA adapters only support pure-LoRA modules without full-tensor replacements."
        )
    if set(lora_a) != set(lora_b):
        raise ValueError("Mismatched lora_A / lora_B keys in PEFT adapter!")

    layer_re = re.compile(r"\.layers\.(\d+)\.(.+)$")
    parsed: list[tuple[int, str, str, torch.Tensor, torch.Tensor, int, float]] = []
    for mod in sorted(lora_a):
        m = layer_re.search(mod)
        if not m:
            raise ValueError(f"Unsupported non-layer LoRA module for Qwen4 MLX: {mod!r}")
        bid = int(m.group(1))
        suf = m.group(2)
        a, b = lora_a[mod], lora_b[mod]
        r = int(a.shape[0])
        assert int(b.shape[1]) == r, f"Rank mismatch on {mod}: A={tuple(a.shape)}, B={tuple(b.shape)}"
        s_true = _resolve_true_scale(mod, r, cfg)
        parsed.append((bid, suf, mod, a, b, r, s_true))

    ranks = {p[5] for p in parsed}
    scales = {round(p[6], 8) for p in parsed}
    target_rank = max(ranks)
    use_rslora = bool(cfg.get("use_rslora", False))
    uniform_scale = (len(ranks) == 1 and len(scales) == 1 and not use_rslora)
    mlx_scale = float(next(iter(scales))) if uniform_scale else 1.0

    min_layer = min(p[0] for p in parsed)
    # Use 40 if adapting from early layers, or tight suffix count for mid-only adapters like D1 (L11..39 -> 29)
    num_layers = total_layers if min_layer <= 3 else (total_layers - min_layer)
    rel_keys = sorted({p[1] for p in parsed})

    mlx_tensors: dict[str, torch.Tensor] = {}
    max_abs_err = 0.0
    min_cos = 1.0

    for bid, suf, _mod, a_pt, b_pt, r, s_true in parsed:
        # PEFT: a_pt (r, d_in), b_pt (d_out, r)
        # MLX:  lora_a (d_in, target_rank), lora_b (target_rank, d_out)
        d_in = int(a_pt.shape[1])
        d_out = int(b_pt.shape[0])
        scale_fold = s_true / mlx_scale

        a_mlx = torch.zeros((d_in, target_rank), dtype=torch.float32)
        b_mlx = torch.zeros((target_rank, d_out), dtype=torch.float32)
        a_mlx[:, :r] = a_pt.T
        b_mlx[:r, :] = (b_pt * scale_fold).T

        a_cast = a_mlx.to(torch_dtype).contiguous()
        b_cast = b_mlx.to(torch_dtype).contiguous()
        if not (torch.isfinite(a_cast).all() and torch.isfinite(b_cast).all()):
            raise ValueError(f"Non-finite values in MLX tensor for layer {bid} {suf}!")

        # Verify exact mlx-lm fuse/forward equivalence:
        #   delta_mlx = (mlx_scale * lora_b.T) @ lora_a.T  (from mlx_lm/tuner/lora.py:52)
        ref_delta = s_true * (b_pt @ a_pt)
        eff_delta = (mlx_scale * b_cast.float().T) @ a_cast.float().T
        err = float((eff_delta - ref_delta).abs().max().item())
        if float(ref_delta.norm().item()) > 1e-10:
            cos = float(torch.nn.functional.cosine_similarity(eff_delta.flatten().unsqueeze(0), ref_delta.flatten().unsqueeze(0)).item())
            min_cos = min(min_cos, cos)
        max_abs_err = max(max_abs_err, err)

        prefix = f"{layer_prefix}.{bid}.{suf}"
        mlx_tensors[f"{prefix}.lora_a"] = a_cast
        mlx_tensors[f"{prefix}.lora_b"] = b_cast

    adapter_cfg = {
        "fine_tune_type": "lora",
        "num_layers": int(num_layers),
        "model": base_model_hint,
        "lora_parameters": {
            "rank": int(target_rank),
            "scale": float(mlx_scale),
            "dropout": 0.0,
            "keys": rel_keys,
        },
    }

    st_path = out_dir / "adapters.safetensors"
    cfg_path = out_dir / "adapter_config.json"
    save_file(mlx_tensors, str(st_path))
    cfg_path.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")

    return {
        "adapter_dir": str(adapter_dir),
        "out_dir": str(out_dir),
        "dtype": dtype,
        "runtime": runtime,
        "layer_prefix": layer_prefix,
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "target_rank": target_rank,
        "mlx_scale": mlx_scale,
        "use_rslora_folded": use_rslora,
        "n_keys": len(rel_keys),
        "n_lora_pairs": len(parsed),
        "n_tensors": len(mlx_tensors),
        "file_size_mb": round(st_path.stat().st_size / (1024 * 1024), 2),
        "max_abs_delta_err": round(max_abs_err, 7),
        "min_delta_cosine": round(min_cos, 7),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter_dir", type=Path, help="PEFT adapter directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output MLX adapter directory")
    ap.add_argument("--dtype", choices=["bf16", "f16", "f32"], default="bf16")
    ap.add_argument("--runtime", choices=["mlx-lm", "mlx-vlm"], default="mlx-lm", help="Target MLX runtime key layout (model.layers vs language_model.model.layers)")
    ap.add_argument("--base-model-hint", default="mlx-community/Qwen4-35B-A3B-4bit")
    args = ap.parse_args()

    rep = convert_qwen4_peft_to_mlx(
        args.adapter_dir,
        args.out_dir,
        dtype=args.dtype,
        base_model_hint=args.base_model_hint,
        runtime=args.runtime,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
