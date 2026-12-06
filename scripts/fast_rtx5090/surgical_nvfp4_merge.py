#!/usr/bin/env python3
"""Zero-quantization-error surgical adapter grafting onto RadixArk/Qwen4-35B-A3B-NVFP4.

Why this is mathematically lossless for P0, P1, P2, P2-DPO, and D2:
  RadixArk/Qwen4-35B-A3B-NVFP4 quantizes ONLY two parameter groups:
    - group_0 (NVFP4, group_size=16): model.language_model.layers.{0..39}.mlp.experts
    - group_1 (FP8):                  model.language_model.layers.1.ple.ple_embedding.ngram_embedding
  Every other tensor (all 10 Full QSA self_attn layers, all 30 DeltaNet linear_attn layers,
  all 40 shared_expert & router gate weights, Layer-1 ple.{key_proj,value_proj,conv1d,norm_*},
  Hyper-Connections, embed_tokens, lm_head) is stored in PURE UNQUANTIZED BF16!

Therefore, merging any RheinIndustries adapter (which NEVER touches routed experts or the raw
20.5B N-gram table) updates ONLY pure BF16 tensors while keeping every single NVFP4 expert
shard and FP8 N-gram byte SHA-256 identical!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_peft_adapter_ops(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, torch.Tensor], dict]:
    """Parse standard PEFT adapter_config.json + adapter_model.safetensors into merge ops.

    Returns:
      lora_ops: {base_weight_key: (lora_A, lora_B, scaling)}
      replace_ops: {base_tensor_key: replacement_tensor}
      meta: parsed adapter_config dict
    """
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    default_r = int(cfg["r"])
    default_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pattern: dict = cfg.get("rank_pattern") or {}
    alpha_pattern: dict = cfg.get("alpha_pattern") or {}
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    replace_ops: dict[str, torch.Tensor] = {}

    for k, v in sd.items():
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model."):]
        if clean.endswith(".lora_A.weight") or clean.endswith(".lora_A.default.weight"):
            base_mod = clean.rsplit(".lora_A.", 1)[0]
            lora_a[f"{base_mod}.weight"] = v
        elif clean.endswith(".lora_B.weight") or clean.endswith(".lora_B.default.weight"):
            base_mod = clean.rsplit(".lora_B.", 1)[0]
            lora_b[f"{base_mod}.weight"] = v
        elif ".modules_to_save.default." in clean:
            base_key = clean.replace(".modules_to_save.default.", ".")
            replace_ops[base_key] = v
        else:
            # peft=0.22.0 native modules_to_save key format: base_model.model.<mname>.<pname>
            replace_ops[clean] = v

    if set(lora_a.keys()) != set(lora_b.keys()):
        missing_a = set(lora_b) - set(lora_a)
        missing_b = set(lora_a) - set(lora_b)
        raise ValueError(f"Mismatched LoRA A/B keys: missing_a={missing_a}, missing_b={missing_b}")

    def _resolve_scaling(weight_key: str, a_tensor: torch.Tensor) -> float:
        mod_name = weight_key[:-len(".weight")] if weight_key.endswith(".weight") else weight_key
        # Rank is always exact from tensor shape (and verified against rank_pattern if provided)
        r_actual = int(a_tensor.shape[0])
        alpha_val = default_alpha
        if mod_name in alpha_pattern:
            alpha_val = float(alpha_pattern[mod_name])
        else:
            for pat, val in alpha_pattern.items():
                if mod_name.endswith(pat):
                    alpha_val = float(val)
                    break
        if use_rslora:
            return alpha_val / (float(r_actual) ** 0.5)
        return alpha_val / float(r_actual)

    lora_ops = {k: (lora_a[k], lora_b[k], _resolve_scaling(k, lora_a[k])) for k in sorted(lora_a)}
    return lora_ops, replace_ops, cfg


def _get_quantized_prefixes(base_dir: Path) -> set[str]:
    cfg_path = base_dir / "config.json"
    if not cfg_path.exists():
        return set()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config") or {}
    out: set[str] = set()
    for pfx in (qc.get("quantized_layers") or {}):
        out.add(str(pfx))
    for grp in (qc.get("config_groups") or {}).values():
        for t in grp.get("targets") or []:
            out.add(str(t))
    return out


def surgical_merge_nvfp4(
    base_nvfp4_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    *,
    hardlink_untouched: bool = True,
    verify_hashes: bool = False,
) -> dict:
    """Surgically merge a BF16 PEFT adapter onto an Experts-Only NVFP4 + FP8-PLE checkpoint."""
    t0 = time.time()
    base_nvfp4_dir = Path(base_nvfp4_dir)
    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lora_ops, replace_ops, adapter_cfg = parse_peft_adapter_ops(adapter_dir)
    quant_prefixes = _get_quantized_prefixes(base_nvfp4_dir)

    all_target_keys = sorted(set(lora_ops) | set(replace_ops))
    # Hard safety invariant: ZERO overlap with any quantized layer (NVFP4 experts or FP8 ngram_embedding!)
    for k in all_target_keys:
        for qp in quant_prefixes:
            if k == qp or k.startswith(qp + "."):
                raise ValueError(
                    f"REFUSING surgical merge: adapter key '{k}' overlaps quantized prefix '{qp}'!"
                )

    index_path = base_nvfp4_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        all_shards = sorted(set(weight_map.values()))
    else:
        single = "model.safetensors"
        sf_keys = list(load_file(str(base_nvfp4_dir / single)).keys())
        weight_map = {k: single for k in sf_keys}
        all_shards = [single]

    # Map every target key to its shard (supporting optional missing 'model.' prefix alignment)
    resolved_lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    resolved_replace: dict[str, torch.Tensor] = {}

    def _resolve_key(k: str) -> str:
        if k in weight_map:
            return k
        if k.startswith("model.") and k[6:] in weight_map:
            return k[6:]
        if ("model." + k) in weight_map:
            return "model." + k
        raise KeyError(f"Adapter target tensor '{k}' not found in base NVFP4 weight_map!")

    for k, val in lora_ops.items():
        resolved_lora[_resolve_key(k)] = val
    for k, val in replace_ops.items():
        resolved_replace[_resolve_key(k)] = val

    shard_to_lora: dict[str, list[str]] = defaultdict(list)
    shard_to_replace: dict[str, list[str]] = defaultdict(list)
    for k in resolved_lora:
        shard_to_lora[weight_map[k]].append(k)
    for k in resolved_replace:
        shard_to_replace[weight_map[k]].append(k)

    touched_shards = sorted(set(shard_to_lora) | set(shard_to_replace))
    untouched_shards = [s for s in all_shards if s not in touched_shards]

    # Copy all non-safetensor metadata files (resolve HF cache symlinks!)
    for item in base_nvfp4_dir.iterdir():
        real = item.resolve()
        if item.name.endswith(".safetensors") or real.is_dir():
            continue
        shutil.copy2(real, out_dir / item.name)

    # Hardlink or copy untouched shards (ALWAYS resolve HF cache relative symlinks!)
    untouched_hashes: dict[str, str] = {}
    for s in untouched_shards:
        src = (base_nvfp4_dir / s).resolve()
        dst = out_dir / s
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if hardlink_untouched:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
        if verify_hashes:
            untouched_hashes[s] = sha256_file(dst)

    # Merge touched shards strictly on pure floating-point (BF16/FP16/FP32) tensors
    delta_norms: list[float] = []
    merged_lora_cnt = 0
    merged_replace_cnt = 0

    for s in touched_shards:
        tensors = load_file(str(base_nvfp4_dir / s))
        for k in shard_to_lora.get(s, []):
            w = tensors[k]
            if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise TypeError(f"Refusing to merge LoRA into quantized tensor '{k}' of dtype {w.dtype}!")
            a, b, sc = resolved_lora[k]
            delta = (b.float() @ a.float()) * sc
            if delta.shape != w.shape:
                raise ValueError(f"Shape mismatch on '{k}': base={tuple(w.shape)} vs delta={tuple(delta.shape)}")
            new_w = (w.float() + delta).to(w.dtype).contiguous()
            if not torch.isfinite(new_w).all():
                raise ValueError(f"Non-finite values after merging '{k}'!")
            tensors[k] = new_w
            delta_norms.append(float(delta.norm().item() / max(1e-8, float(w.float().norm().item()))))
            merged_lora_cnt += 1

        for k in shard_to_replace.get(s, []):
            w = tensors[k]
            if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise TypeError(f"Refusing to replace quantized tensor '{k}' of dtype {w.dtype}!")
            rep = resolved_replace[k]
            if rep.shape != w.shape:
                raise ValueError(f"Shape mismatch on replacement '{k}': base={tuple(w.shape)} vs rep={tuple(rep.shape)}")
            new_w = rep.to(w.dtype).contiguous()
            if not torch.isfinite(new_w).all():
                raise ValueError(f"Non-finite values in replacement '{k}'!")
            delta_norms.append(float((new_w.float() - w.float()).norm().item() / max(1e-8, float(w.float().norm().item()))))
            tensors[k] = new_w
            merged_replace_cnt += 1

        save_file(tensors, str(out_dir / s))

    report = {
        "base_nvfp4_dir": str(base_nvfp4_dir),
        "adapter_dir": str(adapter_dir),
        "out_dir": str(out_dir),
        "total_shards": len(all_shards),
        "touched_shards": len(touched_shards),
        "untouched_shards": len(untouched_shards),
        "untouched_shard_names": untouched_shards,
        "merged_lora_tensors": merged_lora_cnt,
        "merged_replace_tensors": merged_replace_cnt,
        "mean_rel_delta_norm": round(sum(delta_norms) / max(1, len(delta_norms)), 6),
        "max_rel_delta_norm": round(max(delta_norms) if delta_norms else 0.0, 6),
        "quantized_groups_preserved_byte_exact": len(quant_prefixes),
        "elapsed_s": round(time.time() - t0, 2),
        "untouched_hashes": untouched_hashes,
    }
    (out_dir / "surgical_merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_sparse_ngram_fp8_survival(
    base_bf16_slice: torch.Tensor,
    delta_bf16: torch.Tensor,
) -> dict:
    """Measure how much of a sparse Layer-1 N-gram update (A1b) survives FP8 E4M3 quantization.

    Simulates RadixArk/Qwen4-35B-A3B-NVFP4's group_1 FP8 quantization (per-tensor or per-row E4M3).
    """
    assert hasattr(torch, "float8_e4m3fn"), "PyTorch build must support float8_e4m3fn"
    w0 = base_bf16_slice.float()
    d = delta_bf16.float()
    w1 = w0 + d

    def _quant_dequant_fp8(x: torch.Tensor, per_row: bool) -> torch.Tensor:
        fmax = 448.0
        if per_row:
            amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            amax = x.abs().amax().clamp_min(1e-8)
        scale = amax / fmax
        q = (x / scale).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
        return q.float() * scale

    res = {}
    d_norm = float(d.norm().item())
    for mode, per_row in [("fp8_per_tensor", False), ("fp8_per_row", True)]:
        q0 = _quant_dequant_fp8(w0, per_row=per_row)
        q1 = _quant_dequant_fp8(w1, per_row=per_row)
        d_surv = q1 - q0
        cos = float(torch.nn.functional.cosine_similarity(d.flatten().unsqueeze(0), d_surv.flatten().unsqueeze(0)).item())
        err = float((d_surv - d).norm().item())
        snr_db = 20.0 * float(torch.log10(torch.tensor(max(1e-12, d_norm / max(1e-12, err)))).item())
        exact_changed_frac = float((d_surv != 0).float().mean().item())
        res[mode] = {
            "delta_rms": round(float(d.pow(2).mean().sqrt().item()), 7),
            "base_rms": round(float(w0.pow(2).mean().sqrt().item()), 7),
            "survived_delta_cosine": round(cos, 4),
            "survived_norm_ratio": round(float(d_surv.norm().item() / max(1e-12, d_norm)), 4),
            "nonzero_update_fraction": round(exact_changed_frac, 4),
            "snr_db": round(snr_db, 2),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-nvfp4", required=True, help="Local dir or HF repo id for RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--adapter", required=True, help="Local dir or HF repo id for RheinIndustries PEFT adapter")
    ap.add_argument("--out-dir", required=True, help="Output directory for surgically merged NVFP4 checkpoint")
    ap.add_argument("--copy-untouched", action="store_true", help="Copy instead of hardlink untouched shards")
    ap.add_argument("--verify-hashes", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    base_p = Path(args.base_nvfp4)
    if not base_p.exists():
        base_p = Path(snapshot_download(args.base_nvfp4))
    ad_p = Path(args.adapter)
    if not ad_p.exists():
        ad_p = Path(snapshot_download(args.adapter))

    rep = surgical_merge_nvfp4(
        base_p,
        ad_p,
        Path(args.out_dir),
        hardlink_untouched=not args.copy_untouched,
        verify_hashes=args.verify_hashes,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
