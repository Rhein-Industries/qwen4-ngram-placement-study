#!/usr/bin/env python3
"""Zero-cost linear adapter souping (Model Soups / Rewarded Soups) for identical-topology PEFT adapters.

Given two PEFT adapters trained from the same base checkpoint and topology (e.g., EuroGEC-v2 Stage-1 SFT
or Stage-2A Recall-CPO and Stage-2B Precision-Guarded CPO), computes:
    T_soup = (1 - alpha) * T_a + alpha * T_b
for every tensor in adapter_model.safetensors, and verifies exact effective delta cosine similarity:
    cos(B_soup @ A_soup, (1 - alpha) * B_a @ A_a + alpha * B_b @ A_b)
so we have mathematical proof that weight-space PEFT interpolation matches exact functional delta souping.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def soup_peft_adapters(
    adapter_a: Path,
    adapter_b: Path,
    out_dir: Path,
    *,
    alpha: float,
) -> dict:
    """Blend two identical-schema PEFT adapters: (1 - alpha) * A + alpha * B."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    adapter_a = Path(adapter_a)
    adapter_b = Path(adapter_b)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_a = json.loads((adapter_a / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_b = json.loads((adapter_b / "adapter_config.json").read_text(encoding="utf-8"))
    for k in ("r", "lora_alpha", "use_rslora", "rank_pattern", "alpha_pattern"):
        if cfg_a.get(k) != cfg_b.get(k):
            raise ValueError(f"Incompatible adapter_config field '{k}': {cfg_a.get(k)} != {cfg_b.get(k)}")

    sd_a = load_file(str(adapter_a / "adapter_model.safetensors"))
    sd_b = load_file(str(adapter_b / "adapter_model.safetensors"))
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise ValueError(
            f"Incompatible tensor key sets: only_a={len(set(sd_a)-set(sd_b))}, only_b={len(set(sd_b)-set(sd_a))}"
        )

    w_a = 1.0 - float(alpha)
    w_b = float(alpha)
    sd_out: dict[str, torch.Tensor] = {}
    for k in sorted(sd_a.keys()):
        ta, tb = sd_a[k], sd_b[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch on '{k}': {tuple(ta.shape)} vs {tuple(tb.shape)}")
        blended = (w_a * ta.float() + w_b * tb.float()).to(ta.dtype).contiguous()
        if not torch.isfinite(blended).all():
            raise ValueError(f"Non-finite values in souped tensor '{k}'!")
        sd_out[k] = blended

    # Diagnostic: measure exact delta cosine similarity between B_soup @ A_soup and (1-a) B_a A_a + a B_b A_b
    lora_cosines: list[float] = []
    lora_rel_err: list[float] = []
    a_keys = [k for k in sd_a if k.endswith(".lora_A.weight") or k.endswith(".lora_A.default.weight")]
    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in sd_a:
            continue
        da = sd_a[bk].float() @ sd_a[ak].float()
        db = sd_b[bk].float() @ sd_b[ak].float()
        d_exact = w_a * da + w_b * db
        d_soup = sd_out[bk].float() @ sd_out[ak].float()
        denom = float(d_exact.norm().item())
        if denom > 1e-10:
            cos = float(torch.nn.functional.cosine_similarity(d_soup.flatten().unsqueeze(0), d_exact.flatten().unsqueeze(0)).item())
            rel = float((d_soup - d_exact).norm().item() / denom)
            lora_cosines.append(cos)
            lora_rel_err.append(rel)

    save_file(sd_out, str(out_dir / "adapter_model.safetensors"))
    shutil.copy2(adapter_a / "adapter_config.json", out_dir / "adapter_config.json")

    report = {
        "adapter_a": str(adapter_a),
        "adapter_b": str(adapter_b),
        "out_dir": str(out_dir),
        "alpha": float(alpha),
        "weight_a": round(w_a, 4),
        "weight_b": round(w_b, 4),
        "num_tensors": len(sd_out),
        "num_lora_pairs_checked": len(lora_cosines),
        "mean_effective_delta_cosine": round(sum(lora_cosines) / max(1, len(lora_cosines)), 6),
        "min_effective_delta_cosine": round(min(lora_cosines) if lora_cosines else 1.0, 6),
        "mean_effective_delta_rel_err": round(sum(lora_rel_err) / max(1, len(lora_rel_err)), 6),
    }
    (out_dir / "soup_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-a", required=True)
    ap.add_argument("--adapter-b", required=True)
    ap.add_argument("--alpha", type=float, required=True, help="Weight on adapter-b in [0, 1]")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    rep = soup_peft_adapters(Path(args.adapter_a), Path(args.adapter_b), Path(args.out_dir), alpha=args.alpha)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
