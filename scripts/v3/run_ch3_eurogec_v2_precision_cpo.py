#!/usr/bin/env python3
"""Chapter 3B-v2 Precision-Guarded CPO (OE-Balanced 70/30) on top of EuroGEC-v2 Stage-1 SFT:
Demonstrates causally how balancing CPO preference pairs (70% clean over-edit guards +
30% hard-language recall pairs, with a strong nll_alpha=0.55 anchor including Explained JSON)
steers the Precision-Recall-OverEdit Pareto frontier vs unguarded 88/12 recall-heavy CPO!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.study import qwen4_probe_and_train as QPT  # noqa: E402
from scripts.v3.arch_recipes import (  # noqa: E402
    export_flex_peft_adapter,
    get_parent_and_attr,
    install_arch_adapter,
    unwrap_arch_adapter,
)
from scripts.v3.run_ch2_arch_study import eval_public_1036, generate_batched_mode  # noqa: E402
from scripts.v3.run_ch3_v2_specialist import run_cpo_stage  # noqa: E402


def load_flex_weights_from_adapter(model, lora_plan: dict, full_plan: list, adapter_dir: Path) -> None:
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    loaded_lora = 0
    loaded_full = 0
    for mname in lora_plan:
        parent, attr = get_parent_and_attr(model, mname)
        lw = getattr(parent, attr)
        ka = f"base_model.model.{mname}.lora_A.weight"
        kb = f"base_model.model.{mname}.lora_B.weight"
        with torch.no_grad():
            lw.lora_A.copy_(sd[ka].to(device=lw.lora_A.device, dtype=lw.lora_A.dtype))
            lw.lora_B.copy_(sd[kb].to(device=lw.lora_B.device, dtype=lw.lora_B.dtype))
        loaded_lora += 1
    for mname, _ in full_plan:
        parent, attr = get_parent_and_attr(model, mname)
        mod = getattr(parent, attr)
        with torch.no_grad():
            for pname, p in mod.named_parameters(recurse=False):
                k = f"base_model.model.{mname}.{pname}"
                if k in sd:
                    p.copy_(sd[k].to(device=p.device, dtype=p.dtype))
                    loaded_full += 1
    print(f"[LOAD_ADAPTER_OK] Loaded {loaded_lora} FlexLoRA modules + {loaded_full} full params from {adapter_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch-spec", default="C2_AsymPeak_rsLoRA")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--sft-stage-path", default="outputs/v3/ch3_specialists/adapter_eurogec_v2_sft")
    ap.add_argument("--v3-dir", type=Path, required=True)
    ap.add_argument("--prod-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cpo-steps", type=int, default=160)
    ap.add_argument("--stage-repo", default="")
    ap.add_argument("--stage-prefix", default="outputs/v3/ch3_specialists")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    adp_in = args.out_dir / "in_sft_adapter"
    adp_in.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        p = hf_hub_download(args.stage_repo, f"{args.sft_stage_path}/{fn}", repo_type="dataset")
        shutil.copy2(p, adp_in / fn)

    model, tok = QPT.load_qwen4_model(args.model)
    lora_plan, full_plan, backups, pgroups = install_arch_adapter(model, args.arch_spec, seed=2026)
    load_flex_weights_from_adapter(model, lora_plan, full_plan, adp_in)

    # Mine REAL on-policy clean over-edits across ALL 1,600 clean guard seeds + 600 recall seeds!
    seed_pairs = QPT.load_jsonl(args.v3_dir / "ch3_gec_dpo_pairs.jsonl")
    clean_seeds = [r for r in seed_pairs if r["kind"] == "clean_over_edit_guard"]
    recall_seeds = [r for r in seed_pairs if r["kind"] == "recall_under_edit"]

    t0 = time.perf_counter()
    clean_preds = generate_batched_mode(model, tok, clean_seeds, batch_size=32, max_new_tokens=112, enable_thinking=False)
    mined_oe = []
    for r, pred in zip(clean_seeds, clean_preds):
        gold = r["chosen"].strip()
        p = pred.strip()
        if p and p != gold:
            mined_oe.append({
                "id": f"onpol_oe_{r['id']}",
                "kind": "onpolicy_oe_guard",
                "lang": r["lang"],
                "system": r["system"],
                "user": r["user"],
                "chosen": gold,
                "rejected": p,
            })

    recall_sub = recall_seeds[:700]
    recall_preds = generate_batched_mode(model, tok, recall_sub, batch_size=32, max_new_tokens=112, enable_thinking=False)
    mined_fn = []
    for r, pred in zip(recall_sub, recall_preds):
        gold = r["chosen"].strip()
        p = pred.strip()
        if p and p != gold:
            mined_fn.append({
                "id": f"onpol_fn_{r['id']}",
                "kind": "onpolicy_recall",
                "lang": r["lang"],
                "system": r["system"],
                "user": r["user"],
                "chosen": gold,
                "rejected": p,
            })
    print(
        f"[PrecisionMine] Probed {len(clean_seeds)} clean + {len(recall_sub)} error rows in {time.perf_counter()-t0:.1f}s -> "
        f"mined {len(mined_oe)} REAL clean OEs + {len(mined_fn)} REAL FNs!",
        flush=True,
    )

    # Also mine Explained JSON repair pairs from ch3_eurogec_v2_train.jsonl (preserve 98%+ JSON validity & high JSON F0.5!)
    tr_rows = QPT.load_jsonl(args.v3_dir / "ch3_eurogec_v2_train.jsonl")
    json_rows = [r for r in tr_rows if r.get("task") == "gec_explained"][:240]
    json_preds = generate_batched_mode(model, tok, json_rows, batch_size=24, max_new_tokens=224, enable_thinking=False)
    mined_json = []
    for r, pred in zip(json_rows, json_preds):
        gold = r["assistant"].strip()
        p = pred.strip()
        if p and p != gold:
            mined_json.append({
                "id": f"onpol_json_{r['id']}",
                "kind": "onpolicy_json",
                "lang": r.get("lang", "en"),
                "system": r["system"],
                "user": r["user"],
                "chosen": gold,
                "rejected": p,
            })
    print(f"[JSONMine] Probed {len(json_rows)} JSON rows -> {len(mined_json)} JSON preference pairs!", flush=True)

    # Build strict Precision-First 65% Clean-OE-Guard / 25% Hard-Recall / 10% JSON-Guard pool!
    rng = random.Random(2026)
    rng.shuffle(clean_seeds)
    rng.shuffle(mined_fn)
    rng.shuffle(mined_json)

    # Upweight REAL on-policy clean OEs 4x + supplement with diverse clean_seeds to hit 65%
    oe_block = (mined_oe * 4) + clean_seeds[: max(200, 900 - 4 * len(mined_oe))]
    fn_block = mined_fn[: max(120, int(len(oe_block) * 0.35))]
    js_block = mined_json[: max(80, int(len(oe_block) * 0.18))]
    cpo_pool = oe_block + fn_block + js_block
    rng.shuffle(cpo_pool)
    print(
        f"[CPO_POOL] total={len(cpo_pool)} | OE_guards={len(oe_block)} ({100*len(oe_block)/len(cpo_pool):.1f}%) | "
        f"Recall={len(fn_block)} ({100*len(fn_block)/len(cpo_pool):.1f}%) | JSON={len(js_block)} ({100*len(js_block)/len(cpo_pool):.1f}%)",
        flush=True,
    )

    cpo_stats = run_cpo_stage(
        model, tok, cpo_pool, pgroups,
        tag="eurogec_v2_pguard",
        steps=args.cpo_steps,
        pairs_per_step=8,
        beta=2.0,
        nll_alpha=0.55,
        lr_scale=0.10,
        gc_mode="skip_01",
    )

    adp_out = args.out_dir / "adapter_eurogec_v2_pguard"
    exp_meta = export_flex_peft_adapter(model, lora_plan, full_plan, args.arch_spec, adp_out)
    ev = eval_public_1036(model, tok, args.prod_dir, eval_bs=24, eval_thinking_gec=False)
    print(
        f"[eurogec_v2_pguard:EVAL] 12L GEC={ev['gec_12l_test']['f05']} (P={ev['gec_12l_test']['precision']} "
        f"R={ev['gec_12l_test']['recall']} OE={ev['gec_12l_test']['over_edit_rate']*100:.1f}%) | "
        f"JSON={ev['gec_explained_test']['corrected_f05']} ({ev['gec_explained_test']['valid_json_rate']*100:.1f}%) | "
        f"MT={ev['mt_66p_all']} | Ret={ev['retention']['accuracy']*100:.1f}%",
        flush=True,
    )

    rep = {
        "track": "eurogec_v2_pguard",
        "arch_spec": args.arch_spec,
        "base_checkpoint": args.sft_stage_path,
        "mined_counts": {"real_oe": len(mined_oe), "real_fn": len(mined_fn), "real_json": len(mined_json)},
        "pool_mix": {"oe_guards": len(oe_block), "recall": len(fn_block), "json": len(js_block)},
        "cpo_stats": cpo_stats,
        "export": exp_meta,
        "eval": ev,
    }
    rep_p = args.out_dir / "report_eurogec_v2_pguard.json"
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    if args.stage_repo and os.environ.get("HF_TOKEN"):
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(rep_p), path_in_repo=f"{args.stage_prefix}/report_eurogec_v2_pguard.json", repo_id=args.stage_repo, repo_type="dataset")
        api.upload_folder(folder_path=str(adp_out), path_in_repo=f"{args.stage_prefix}/adapter_eurogec_v2_pguard", repo_id=args.stage_repo, repo_type="dataset")
        print("[STAGE_OK] eurogec_v2_pguard adapter & report uploaded!", flush=True)

    unwrap_arch_adapter(model, lora_plan, backups)
    print("CH3_EUROGEC_V2_PGUARD_COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
