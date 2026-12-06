#!/usr/bin/env python3
"""Production BF16 trainer + PEFT exporter + full public test-set evaluator for Qwen/Qwen4-35B-A3B.

Runs one production recipe (P0, P1, or P2) per 96 GB RTX PRO 6000 Blackwell node:
  - Pure BF16 backbone (70.08 GB on cuda:0) + native CPU-resident 20.5B N-gram table (40.96 GB in Host RAM)
  - Differential learning rates per architectural subsystem (study-proven!)
  - OOM-safe automatic micro-batch splitting (micro_bs=8 -> 2x4 if a long batch ever spikes VRAM)
  - Optional frozen baseline evaluation on the full public test suite (run once on P0's worker)
  - Mid-training checkpoint + final checkpoint selection, exported as standard PEFT adapter_model.safetensors
  - Immediate upload of results + PEFT adapter to strictly private HF staging repo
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

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.common import metrics as SM  # noqa: E402
from scripts.study import qwen4_probe_and_train as QPT  # noqa: E402
from scripts.prod import recipes as PR  # noqa: E402

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_explained_json(text: str) -> dict | None:
    s = _FENCE_RE.sub("", text.strip()).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("corrected"), str) and isinstance(obj.get("edits"), list):
            return obj
    except Exception:
        pass
    # Fallback: extract outermost JSON object if model emitted stray prefix/suffix
    l, r = s.find("{"), s.rfind("}")
    if l != -1 and r > l:
        try:
            obj = json.loads(s[l : r + 1])
            if isinstance(obj, dict) and isinstance(obj.get("corrected"), str) and isinstance(obj.get("edits"), list):
                return obj
        except Exception:
            pass
    return None


def score_explained_gec(rows: list[dict], preds: list[str]) -> dict:
    """Score native-language Explained JSON GEC on validity, corrected-text F0.5/OE, and edit structure."""
    valid_json = 0
    clean_n = clean_empty_edits = 0
    err_n = err_has_explained = 0
    extracted_preds: list[str] = []

    for r, raw in zip(rows, preds):
        obj = parse_explained_json(raw)
        if obj is None:
            extracted_preds.append(r["source"])
            if r.get("is_clean"):
                clean_n += 1
            else:
                err_n += 1
            continue
        valid_json += 1
        extracted_preds.append(obj["corrected"])
        edits = obj["edits"]
        if r.get("is_clean"):
            clean_n += 1
            if len(edits) == 0:
                clean_empty_edits += 1
        else:
            err_n += 1
            good_e = [
                e for e in edits
                if isinstance(e, dict)
                and str(e.get("explanation") or "").strip()
                and str(e.get("rule_id") or "").strip()
            ]
            if good_e:
                err_has_explained += 1

    gec_sc = SM.score_gec_predictions(rows, extracted_preds)
    return {
        "n": len(rows),
        "valid_json_rate": round(valid_json / max(1, len(rows)), 4),
        "corrected_f05": gec_sc["f05"],
        "corrected_precision": gec_sc["precision"],
        "corrected_recall": gec_sc["recall"],
        "corrected_over_edit_rate": gec_sc["over_edit_rate"],
        "clean_empty_edits_rate": round(clean_empty_edits / max(1, clean_n), 4),
        "err_explained_rate": round(err_has_explained / max(1, err_n), 4),
    }


def score_12l_by_lang(rows: list[dict], preds: list[str]) -> dict[str, dict]:
    by_lang: dict[str, list[tuple[dict, str]]] = collections.defaultdict(list)
    for r, p in zip(rows, preds):
        by_lang[r["lang"]].append((r, p))
    return {
        lang: SM.score_gec_predictions([x[0] for x in items], [x[1] for x in items])
        for lang, items in sorted(by_lang.items())
    }


def run_full_prod_eval(
    model,
    tokenizer,
    data_dir: Path,
    eval_bs: int = 16,
    quick: bool = False,
) -> dict:
    """Evaluate across ALL public test benchmarks + continuity EN/DE + general retention + PLE gate."""
    t0 = time.time()
    gec_12l = QPT.load_jsonl(data_dir / "eval_gec_12l_test.jsonl")
    gec_exp = QPT.load_jsonl(data_dir / "eval_gec_explained_test.jsonl")
    mt_66p = QPT.load_jsonl(data_dir / "eval_mt_66p_test.jsonl")
    gec_aux_rows = QPT.load_jsonl(data_dir / "eval_gec_12l_test.jsonl")
    ret_eval = QPT.load_jsonl(data_dir / "eval_retention.jsonl")

    if quick:
        # Fast mid-training eval (~3 min): 120 12L GEC + 132 MT (2 per pair) + 200 EN/DE + 40 Retention
        gec_12l_sub = [r for i, r in enumerate(gec_12l) if i % 4 == 0]
        mt_sub = [r for i, r in enumerate(mt_66p) if i % 3 == 0]
        p_12l = QPT.generate_batched(model, tokenizer, gec_12l_sub, batch_size=eval_bs, max_new_tokens=112)
        p_mt = QPT.generate_batched(model, tokenizer, mt_sub, batch_size=eval_bs, max_new_tokens=112)
        p_ende = QPT.generate_batched(model, tokenizer, gec_aux_rows, batch_size=eval_bs, max_new_tokens=112)
        p_ret = QPT.generate_batched(model, tokenizer, ret_eval, batch_size=eval_bs, max_new_tokens=32)
        xy_i = [i for i, r in enumerate(mt_sub) if r["is_direct_xy"]]
        return {
            "quick": True,
            "gec_12l_sub": SM.score_gec_predictions(gec_12l_sub, p_12l),
            "gec_aux": SM.score_gec_predictions(gec_aux_rows, p_ende),
            "mt_sub_all_chrfpp": round(SM.corpus_chrfpp(p_mt, [r["reference"] for r in mt_sub]), 2),
            "mt_sub_xy_chrfpp": round(SM.corpus_chrfpp([p_mt[i] for i in xy_i], [mt_sub[i]["reference"] for i in xy_i]), 2),
            "retention": SM.score_retention(ret_eval, p_ret),
            "eval_sec": round(time.time() - t0, 1),
        }

    # Full comprehensive public test evaluation (~8 min)
    nll = {
        "gec_12l_nll": QPT.compute_eval_nll(model, tokenizer, gec_12l[:96]),
        "mt_66p_nll": QPT.compute_eval_nll(model, tokenizer, mt_66p[:96]),
        "gec_aux_nll": QPT.compute_eval_nll(model, tokenizer, gec_aux_rows[:80]),
        "retention_nll": QPT.compute_eval_nll(model, tokenizer, ret_eval),
    }
    p_12l = QPT.generate_batched(model, tokenizer, gec_12l, batch_size=eval_bs, max_new_tokens=112)
    p_exp = QPT.generate_batched(model, tokenizer, gec_exp, batch_size=eval_bs, max_new_tokens=224)
    p_mt = QPT.generate_batched(model, tokenizer, mt_66p, batch_size=eval_bs, max_new_tokens=112)
    p_ende = QPT.generate_batched(model, tokenizer, gec_aux_rows, batch_size=eval_bs, max_new_tokens=112)
    p_ret = QPT.generate_batched(model, tokenizer, ret_eval, batch_size=eval_bs, max_new_tokens=32)

    en_i = [i for i, r in enumerate(gec_aux_rows) if r["lang"] == "en"]
    de_i = [i for i, r in enumerate(gec_aux_rows) if r["lang"] == "de"]
    xy_i = [i for i, r in enumerate(mt_66p) if r["is_direct_xy"]]
    enx_i = [i for i, r in enumerate(mt_66p) if not r["is_direct_xy"]]

    # Per-target-language MT chrF++ (12 European languages)
    mt_by_tgt: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for r, p in zip(mt_66p, p_mt):
        mt_by_tgt[r["tgt_lang"]].append((p, r["reference"]))
    mt_by_tgt_scores = {
        lang: round(SM.corpus_chrfpp([x[0] for x in v], [x[1] for x in v]), 2)
        for lang, v in sorted(mt_by_tgt.items())
    }

    probe_rows = QPT.load_jsonl(data_dir / "probe_diag.jsonl")
    ple_profile = QPT.measure_ple_gate_profile(model, tokenizer, probe_rows)

    return {
        "quick": False,
        "nll": nll,
        "gec_12l_test_all": SM.score_gec_predictions(gec_12l, p_12l),
        "gec_12l_test_by_lang": score_12l_by_lang(gec_12l, p_12l),
        "gec_explained_test": score_explained_gec(gec_exp, p_exp),
        "mt_66p_test_all_chrfpp": round(SM.corpus_chrfpp(p_mt, [r["reference"] for r in mt_66p]), 2),
        "mt_66p_test_direct_xy_chrfpp": round(SM.corpus_chrfpp([p_mt[i] for i in xy_i], [mt_66p[i]["reference"] for i in xy_i]), 2),
        "mt_66p_test_enx_chrfpp": round(SM.corpus_chrfpp([p_mt[i] for i in enx_i], [mt_66p[i]["reference"] for i in enx_i]), 2),
        "mt_66p_test_by_tgt_lang": mt_by_tgt_scores,
        "gec_aux_all": SM.score_gec_predictions(gec_aux_rows, p_ende),
        "gec_aux_en": SM.score_gec_predictions([gec_aux_rows[i] for i in en_i], [p_ende[i] for i in en_i]),
        "gec_aux_de": SM.score_gec_predictions([gec_aux_rows[i] for i in de_i], [p_ende[i] for i in de_i]),
        "retention": SM.score_retention(ret_eval, p_ret),
        "ple_gate_profile": ple_profile,
        "eval_sec": round(time.time() - t0, 1),
    }


def upload_folder_to_stage(stage_repo: str | None, local_dir: Path, remote_prefix: str) -> None:
    if not stage_repo or not os.environ.get("HF_TOKEN"):
        return
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.repo_info(stage_repo, repo_type="dataset")
    assert info.private, "ABORT: staging repo must be private!"
    for attempt in range(1, 8):
        try:
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=remote_prefix,
                repo_id=stage_repo,
                repo_type="dataset",
                commit_message=f"Upload production checkpoint {remote_prefix}",
            )
            print(f"[HF_STAGE_FOLDER_OK] {remote_prefix}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[HF_STAGE_RETRY {attempt}] {remote_prefix}: {exc}", flush=True)
            time.sleep(min(20, attempt * 4))
    raise RuntimeError(f"Failed uploading folder {remote_prefix}")


def _forward_backward_oom_safe(model, pairs: list[tuple[list[int], list[int]]], pad_id: int, scale: float) -> float:
    """Run forward+backward; if micro_bs=8 ever spikes VRAM on long items, auto-split into 2 sub-batches."""
    try:
        inp, attn_mask, lab = QPT.collate_sft_batch(pairs, pad_id, device="cuda:0")
        out = model(input_ids=inp, attention_mask=attn_mask, labels=lab, use_cache=False)
        loss = out.loss * scale
        loss.backward()
        val = float(out.loss.detach().item())
        del inp, attn_mask, lab, out, loss
        return val
    except torch.cuda.OutOfMemoryError:
        if len(pairs) <= 1:
            raise
        torch.cuda.empty_cache()
        mid = len(pairs) // 2
        l1 = _forward_backward_oom_safe(model, pairs[:mid], pad_id, scale * (mid / len(pairs)))
        l2 = _forward_backward_oom_safe(model, pairs[mid:], pad_id, scale * ((len(pairs) - mid) / len(pairs)))
        return (l1 * mid + l2 * (len(pairs) - mid)) / len(pairs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", required=True, choices=sorted(PR.PROD_RECIPES.keys()))
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=0, help="Override recipe default steps if > 0")
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-baseline", action="store_true", help="Evaluate frozen base model on full public test suite first")
    ap.add_argument("--stage-repo", default="", help="Private HF staging dataset repo")
    ap.add_argument("--stage-prefix", default="prod_qwen4_v1")
    args = ap.parse_args()

    spec = PR.PROD_RECIPES[args.recipe]
    steps = args.steps if args.steps > 0 else spec["steps"]
    mid_step = spec["mid_eval_step"] if steps >= spec["mid_eval_step"] + 100 else 0
    eff_bs = args.micro_bs * args.grad_accum
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = QPT.load_qwen4_model(args.model)

    # 1. Optional frozen baseline evaluation on the exact public test suite (run once on P0 worker)
    if args.eval_baseline:
        print("\n==================== FROZEN BASELINE FULL PUBLIC TEST EVAL ====================", flush=True)
        base_ev = run_full_prod_eval(model, tokenizer, args.data_dir, eval_bs=args.eval_bs, quick=False)
        base_report = {"model": args.model, "recipe": "BASE_FROZEN", "eval": base_ev}
        b_path = args.out_dir / "eval_baseline_public_test.json"
        b_path.write_text(json.dumps(base_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"=== BASELINE DONE ({base_ev['eval_sec']}s) | 12L_TEST F0.5={base_ev['gec_12l_test_all']['f05']} OE={base_ev['gec_12l_test_all']['over_edit_rate']} | "
            f"EXP_JSON valid={base_ev['gec_explained_test']['valid_json_rate']} F0.5={base_ev['gec_explained_test']['corrected_f05']} | "
            f"MT_66P={base_ev['mt_66p_test_all_chrfpp']} (XY={base_ev['mt_66p_test_direct_xy_chrfpp']}) | "
            f"ENDE={base_ev['gec_aux_all']['f05']} | Ret={base_ev['retention']['accuracy']} ===",
            flush=True,
        )
        QPT.maybe_upload_file(args.stage_repo or None, b_path, f"{args.stage_prefix}/eval_baseline_public_test.json")

    # 2. Configure trainable parameters for this recipe
    print(f"\n==================== PRODUCTION {args.recipe}: {spec['title']} ====================", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None

    linear_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    all_mod_names = [n for n, _ in model.named_modules()]
    lora_mods, full_mods = PR.select_recipe_modules(linear_names, all_mod_names, args.recipe)

    installed_lora = QPT.install_lora_modules(
        model, lora_mods, r=spec["lora_r"], alpha=spec["lora_alpha"]
    )
    mod_map = dict(model.named_modules())
    for mname in full_mods:
        for p in mod_map[mname].parameters(recurse=False):
            p.requires_grad_(True)

    # Group parameters by differential LR
    groups_map: dict[str, list[nn.Parameter]] = collections.defaultdict(list)
    trainable_by_sub: dict[str, int] = collections.Counter()
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        sub, _ = SM.classify_param_subsystem(pname)
        trainable_by_sub[sub] += p.numel()
        if sub == "router_gate" and spec["lr_router"] > 0:
            groups_map["router"].append(p)
        elif sub == "ple_gate_conv" and spec["lr_ple"] > 0:
            groups_map["ple"].append(p)
        elif sub == "linear_attn" and spec["lr_deltanet"] > 0:
            groups_map["deltanet"].append(p)
        else:
            groups_map["main"].append(p)

    lr_lookup = {
        "main": spec["lr_main"],
        "deltanet": spec["lr_deltanet"],
        "router": spec["lr_router"],
        "ple": spec["lr_ple"],
    }
    param_groups = []
    for gname, plist in groups_map.items():
        if plist:
            param_groups.append({
                "name": gname,
                "params": plist,
                "base_lr": lr_lookup[gname],
                "lr": lr_lookup[gname],
                "weight_decay": 0.0 if gname == "router" else 0.01,
            })

    tot_trainable = sum(trainable_by_sub.values())
    print(
        f"[{args.recipe}] LoRA modules={len(installed_lora)} | Full modules={len(full_mods)} | "
        f"Total trainable={tot_trainable:,} | groups={[(g['name'], len(g['params']), g['base_lr']) for g in param_groups]} | "
        f"by_sub={dict(trainable_by_sub)}",
        flush=True,
    )

    # 3. Train loop (pure BF16 + gradient checkpointing + OOM-safe micro-batching)
    train_rows = QPT.load_jsonl(args.data_dir / spec["train_file"])
    rng = random.Random(args.seed)
    order = list(range(len(train_rows)))
    rng.shuffle(order)

    optimizer = torch.optim.AdamW(param_groups)
    model.train()
    QPT._set_use_cache(model, False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    req_grad_h = QPT._attach_input_require_grads(model)

    warmup = max(20, int(steps * 0.06))
    t_tr = time.time()
    cursor = 0
    loss_curve: list[dict] = []
    mid_eval: dict | None = None

    try:
        for step in range(1, steps + 1):
            if step <= warmup:
                lr_scale = step / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

            optimizer.zero_grad(set_to_none=True)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_scale

            step_loss = 0.0
            valid_micro = 0
            for _ in range(args.grad_accum):
                pairs: list[tuple[list[int], list[int]]] = []
                for _ in range(args.micro_bs):
                    if cursor >= len(order):
                        rng.shuffle(order)
                        cursor = 0
                    row = train_rows[order[cursor]]
                    cursor += 1
                    ids, labels = QPT.encode_sft_example(tokenizer, row, max_len=384)
                    if any(x != -100 for x in labels):
                        pairs.append((ids, labels))
                if not pairs:
                    continue
                mloss = _forward_backward_oom_safe(model, pairs, tokenizer.pad_token_id, 1.0 / args.grad_accum)
                step_loss += mloss
                valid_micro += 1

            all_p = [p for pg in optimizer.param_groups for p in pg["params"]]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            optimizer.step()

            mean_l = step_loss / max(1, valid_micro)
            if step == 1 or step % 50 == 0 or step == steps:
                elapsed = time.time() - t_tr
                loss_curve.append({"step": step, "loss": round(mean_l, 4), "lr_scale": round(lr_scale, 4), "sec": round(elapsed, 1)})
                print(
                    f"[{args.recipe} step {step:4d}/{steps}] loss={mean_l:.4f} lr_scale={lr_scale:.3f} "
                    f"elapsed={elapsed:.0f}s ({elapsed/step:.1f}s/step)",
                    flush=True,
                )

            # Mid-training checkpoint + quick validation + upload to private HF staging!
            if mid_step and step == mid_step:
                req_grad_h.remove()
                model.gradient_checkpointing_disable()
                mid_dir = args.out_dir / f"peft_{args.recipe}_step{step}"
                mid_exp = PR.export_peft_adapter(model, installed_lora, full_mods, args.recipe, mid_dir, base_model_id=args.model)
                mid_eval = run_full_prod_eval(model, tokenizer, args.data_dir, eval_bs=args.eval_bs, quick=True)
                print(
                    f"=== [{args.recipe} MID step={step}] 12L_sub F0.5={mid_eval['gec_12l_sub']['f05']} OE={mid_eval['gec_12l_sub']['over_edit_rate']} | "
                    f"ENDE={mid_eval['gec_aux']['f05']} OE={mid_eval['gec_aux']['over_edit_rate']} | "
                    f"MT_sub={mid_eval['mt_sub_all_chrfpp']} (XY={mid_eval['mt_sub_xy_chrfpp']}) | Ret={mid_eval['retention']['accuracy']} | "
                    f"ckpt={mid_exp['size_mb']}MB ===",
                    flush=True,
                )
                upload_folder_to_stage(args.stage_repo or None, mid_dir, f"{args.stage_prefix}/{args.recipe}_step{step}")
                # Resume training cleanly
                model.train()
                QPT._set_use_cache(model, False)
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                req_grad_h = QPT._attach_input_require_grads(model)
    finally:
        req_grad_h.remove()
        model.gradient_checkpointing_disable()

    train_sec = round(time.time() - t_tr, 1)
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Export final standard PEFT adapter & run full comprehensive public test evaluation!
    final_dir = args.out_dir / f"peft_{args.recipe}_final"
    export_meta = PR.export_peft_adapter(model, installed_lora, full_mods, args.recipe, final_dir, base_model_id=args.model)
    print(f"[{args.recipe}] Exported standard PEFT adapter -> {export_meta}", flush=True)

    final_ev = run_full_prod_eval(model, tokenizer, args.data_dir, eval_bs=args.eval_bs, quick=False)
    report = {
        "recipe": args.recipe,
        "repo_slug": spec["repo_slug"],
        "title": spec["title"],
        "base_model": args.model,
        "train_file": spec["train_file"],
        "steps": steps,
        "micro_bs": args.micro_bs,
        "grad_accum": args.grad_accum,
        "eff_batch_size": eff_bs,
        "total_train_examples_seen": steps * eff_bs,
        "lora_r": spec["lora_r"],
        "lora_alpha": spec["lora_alpha"],
        "trainable_params": tot_trainable,
        "trainable_by_subsystem": dict(trainable_by_sub),
        "export_meta": export_meta,
        "train_sec": train_sec,
        "loss_curve": loss_curve,
        "mid_eval": mid_eval,
        "eval": final_ev,
    }
    rep_path = args.out_dir / f"prod_report_{args.recipe}.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Also save report JSON inside adapter folder for full provenance
    (final_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n=== PRODUCTION {args.recipe} COMPLETE ({train_sec}s train + {final_ev['eval_sec']}s eval) ===\n"
        f"  EuroGEC 12L TEST (480): F0.5={final_ev['gec_12l_test_all']['f05']} P={final_ev['gec_12l_test_all']['precision']} R={final_ev['gec_12l_test_all']['recall']} OE={final_ev['gec_12l_test_all']['over_edit_rate']}\n"
        f"  Explained JSON TEST (120): valid={final_ev['gec_explained_test']['valid_json_rate']} F0.5={final_ev['gec_explained_test']['corrected_f05']} OE={final_ev['gec_explained_test']['corrected_over_edit_rate']} clean_empty={final_ev['gec_explained_test']['clean_empty_edits_rate']}\n"
        f"  EuroMT 66P TEST (396): All={final_ev['mt_66p_test_all_chrfpp']} | Direct X<->Y={final_ev['mt_66p_test_direct_xy_chrfpp']} | EN<->X={final_ev['mt_66p_test_enx_chrfpp']}\n"
        f"  EN/DE Study (200): F0.5={final_ev['gec_aux_all']['f05']} (EN={final_ev['gec_aux_en']['f05']} DE={final_ev['gec_aux_de']['f05']}) OE={final_ev['gec_aux_all']['over_edit_rate']}\n"
        f"  General Retention (40): Acc={final_ev['retention']['accuracy']} NLL={final_ev['nll']['retention_nll']}\n",
        flush=True,
    )

    QPT.maybe_upload_file(args.stage_repo or None, rep_path, f"{args.stage_prefix}/prod_report_{args.recipe}.json")
    upload_folder_to_stage(args.stage_repo or None, final_dir, f"{args.stage_prefix}/{args.recipe}_final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
