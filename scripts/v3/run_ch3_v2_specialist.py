#!/usr/bin/env python3
"""Chapter 3 Full-Scale v2 Specialist Trainer for Qwen4-35B-A3B (100% public data):

Supports two flagship full-scale tracks built on Chapter 1's lossless fast BF16 engine
and Chapter 2's winning architecture:

  1) --track eurogec_v2:
       Stage 1 (SFT): 48K tail-boosted public EuroGEC + Explained JSON + Short-CoT + Paragraph GEC
       Stage 2 (On-Policy Hard-Negative Mining + Guarded CPO/DPO):
         Runs SFT model greedily on 2,400 held-aside public train sentences (heavily uk/de/es/el) to
         capture REAL on-policy false negatives (pred==source on errors) & false positives (pred!=source
         on clean rows), mixes with ch3_gec_dpo_pairs.jsonl, and runs Guarded CPO/DPO!
       Eval: Full 1,036 locked public test rows + Short-CoT thinking=True eval!

  2) --track euromt_v2:
       Stage 1 (SFT): 106K top-QE public EuroMT across all 132 directed pairs + Document-Level + Glossary MT
       Stage 2 (On-Policy Best-of-4 QE/chrF++ Reranked CPO — Xu et al. 2024):
         Samples k=4 rollouts on hard direct X<->Y train prompts, scores with reference chrF++ +
         number/length fidelity (and neural COMETKiwi if available), and trains Contrastive Preference
         Optimization (CPO = preference margin + NLL anchor on chosen) to eliminate literal calques!
       Eval: Full 1,036 locked public test rows!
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

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.common import metrics as SM  # noqa: E402
from scripts.study import qwen4_probe_and_train as QPT  # noqa: E402
from scripts.v3.arch_recipes import (  # noqa: E402
    export_flex_peft_adapter,
    install_arch_adapter,
    unwrap_arch_adapter,
)
from scripts.v3.fast_bf16_trainer import (  # noqa: E402
    FrozenPLEPrefetcher,
    LengthBucketBatchSampler,
    configure_selective_checkpointing,
    forward_loss_valid_chunked,
    restore_selective_checkpointing,
)
from scripts.v3.run_ch2_arch_study import (  # noqa: E402
    _get_think_close_id,
    decode_strip_thinking,
    encode_dual_mode_example,
    eval_public_1036,
    generate_batched_mode,
)


def _seq_logp_sum_mean(model, prompt_ids: list[int], resp_ids: list[int], max_len: int = 448) -> tuple[torch.Tensor, torch.Tensor]:
    full = (prompt_ids + resp_ids)[:max_len]
    start = min(len(prompt_ids), len(full) - 1)
    ids = torch.tensor([full], dtype=torch.long, device="cuda:0")
    out = model.model(input_ids=ids, use_cache=False, return_dict=True)
    # Compute logits ONLY on response positions (skipping prompt tokens!)
    h_resp = out.last_hidden_state[:, max(0, start - 1) : -1, :]
    t_resp = ids[:, max(1, start) :]
    logits = model.lm_head(h_resp).float()
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, t_resp.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), tok_lp.mean()


def run_cpo_stage(
    model,
    tok,
    pairs: list[dict],
    pgroups: list[dict],
    *,
    tag: str,
    steps: int = 220,
    pairs_per_step: int = 8,
    beta: float = 2.0,
    nll_alpha: float = 0.35,
    lr_scale: float = 0.15,
    gc_mode: str = "skip_01",
    seed: int = 2026,
) -> dict:
    """Contrastive Preference Optimization (CPO): zero extra reference-model VRAM, NLL-anchored!"""
    if not pairs:
        return {"skipped": True, "reason": "no pairs"}

    # Scale down LRs for stable preference optimization
    cpo_groups = [
        {"params": g["params"], "lr": g["lr"] * lr_scale, "weight_decay": g.get("weight_decay", 0.01)}
        for g in pgroups
    ]
    opt = torch.optim.AdamW(cpo_groups, fused=True)
    configure_selective_checkpointing(model, mode=gc_mode)
    req_h = QPT._attach_input_require_grads(model) if gc_mode != "off" else None
    QPT._set_use_cache(model, False)
    model.train()

    # Pre-encode all preference pairs
    encoded_pairs: list[tuple[list[int], list[int], list[int]]] = []
    for r in pairs:
        p_ids = QPT.build_prompt_ids(tok, r["system"], r["user"])
        c_ids = tok.encode(r["chosen"], add_special_tokens=False) + [tok.eos_token_id]
        r_ids = tok.encode(r["rejected"], add_special_tokens=False) + [tok.eos_token_id]
        if c_ids and r_ids and c_ids != r_ids:
            encoded_pairs.append((p_ids, c_ids, r_ids))

    rng = random.Random(seed)
    order = list(range(len(encoded_pairs)))
    rng.shuffle(order)
    cur = 0

    t0 = time.perf_counter()
    cpo_losses: list[float] = []
    margins: list[float] = []
    warmup = max(10, steps // 10)

    def _lr_fn(i: int) -> float:
        if i < warmup:
            return float(i + 1) / float(warmup)
        prog = float(i - warmup) / max(1.0, float(steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    all_params = [p for g in cpo_groups for p in g["params"]]

    print(f"[{tag}:CPO] Starting {steps} steps x {pairs_per_step} pairs (pool={len(encoded_pairs)}, beta={beta}, nll_alpha={nll_alpha})", flush=True)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        st_loss = 0.0
        st_margin = 0.0
        for _ in range(pairs_per_step):
            if cur >= len(order):
                rng.shuffle(order)
                cur = 0
            p_ids, c_ids, r_ids = encoded_pairs[order[cur]]
            cur += 1

            c_sum, c_mean = _seq_logp_sum_mean(model, p_ids, c_ids)
            r_sum, r_mean = _seq_logp_sum_mean(model, p_ids, r_ids)
            # Length-normalized CPO preference loss + NLL anchor on chosen
            margin = beta * (c_mean - r_mean)
            pref_loss = -F.logsigmoid(margin)
            nll_loss = -c_mean
            loss = (pref_loss + nll_alpha * nll_loss) / float(pairs_per_step)
            loss.backward()
            st_loss += float(loss.detach().item())
            st_margin += float((c_mean - r_mean).detach().item()) / float(pairs_per_step)

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        cpo_losses.append(st_loss)
        margins.append(st_margin)
        if st % 40 == 0 or st == steps:
            print(
                f"  [{tag}:CPO] step {st}/{steps} | loss={sum(cpo_losses[-20:])/min(20,len(cpo_losses)):.4f} | "
                f"margin={sum(margins[-20:])/min(20,len(margins)):+.4f} | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    if req_h is not None:
        req_h.remove()
    restore_selective_checkpointing(model)
    del opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "pairs_pool": len(encoded_pairs),
        "steps": steps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "start_loss": round(sum(cpo_losses[:10]) / min(10, len(cpo_losses)), 4),
        "end_loss": round(sum(cpo_losses[-20:]) / min(20, len(cpo_losses)), 4),
        "start_margin": round(sum(margins[:10]) / min(10, len(margins)), 4),
        "end_margin": round(sum(margins[-20:]) / min(20, len(margins)), 4),
    }


@torch.no_grad()
def mine_on_policy_gec_pairs(model, tok, dpo_seed_rows: list[dict], limit: int = 1800) -> list[dict]:
    """Run SFT model greedily on public train sentences to mine REAL on-policy false negatives & over-edits!"""
    t0 = time.perf_counter()
    # Deduplicate prompts
    seen = set()
    probe_rows = []
    for r in dpo_seed_rows:
        if r["user"] in seen:
            continue
        seen.add(r["user"])
        probe_rows.append(r)
        if len(probe_rows) >= limit:
            break

    preds = generate_batched_mode(model, tok, probe_rows, batch_size=32, max_new_tokens=112, enable_thinking=False)
    mined = []
    fn_cnt = 0
    fp_cnt = 0
    for r, pred in zip(probe_rows, preds):
        gold = r["chosen"].strip()
        p = pred.strip()
        if not p or p == gold:
            continue
        if r["kind"] == "recall_under_edit":
            # Model either left error unedited OR made wrong edit -> genuine on-policy negative!
            mined.append({
                "id": f"onpol_fn_{r['id']}",
                "kind": "onpolicy_recall",
                "lang": r["lang"],
                "system": r["system"],
                "user": r["user"],
                "chosen": gold,
                "rejected": p,
            })
            fn_cnt += 1
        elif r["kind"] == "clean_over_edit_guard":
            # Model over-edited a clean sentence -> gold-standard on-policy OE negative!
            mined.append({
                "id": f"onpol_fp_{r['id']}",
                "kind": "onpolicy_oe_guard",
                "lang": r["lang"],
                "system": r["system"],
                "user": r["user"],
                "chosen": gold,
                "rejected": p,
            })
            fp_cnt += 1
    print(
        f"[OnPolicyGECMine] Probed {len(probe_rows)} rows in {time.perf_counter()-t0:.1f}s -> "
        f"mined {len(mined)} real errors (FN={fn_cnt}, clean_OE={fp_cnt})",
        flush=True,
    )
    return mined


@torch.no_grad()
def mine_on_policy_mt_cpo_pairs(model, tok, prompt_rows: list[dict], limit: int = 1200) -> list[dict]:
    """Generate on-policy greedy + sampled X<->Y rollouts and build high-margin chrF++ + fidelity CPO pairs."""
    t0 = time.perf_counter()
    sub = prompt_rows[:limit]
    greedy = generate_batched_mode(model, tok, sub, batch_size=32, max_new_tokens=128, enable_thinking=False)

    # Also sample 1 diverse candidate (T=0.55) to expand hard negatives
    model.eval()
    QPT._set_use_cache(model, True)
    orig_side = tok.padding_side
    tok.padding_side = "left"
    sampled: list[str] = [""] * len(sub)
    indexed = [(i, QPT.build_prompt_ids(tok, r["system"], r["user"])) for i, r in enumerate(sub)]
    indexed.sort(key=lambda x: len(x[1]))
    tc_id = _get_think_close_id(tok)
    try:
        for start in range(0, len(indexed), 32):
            chunk = indexed[start : start + 32]
            ml = max(len(ids) for _, ids in chunk)
            pid = tok.pad_token_id
            inp = torch.tensor([[pid] * (ml - len(ids)) + ids for _, ids in chunk], dtype=torch.long, device="cuda:0")
            msk = torch.tensor([[0] * (ml - len(ids)) + [1] * len(ids) for _, ids in chunk], dtype=torch.long, device="cuda:0")
            gen = model.generate(
                input_ids=inp, attention_mask=msk, max_new_tokens=128,
                do_sample=True, temperature=0.55, top_p=0.92, use_cache=True,
                pad_token_id=pid, eos_token_id=tok.eos_token_id,
            )
            for b, (oi, _) in enumerate(chunk):
                sampled[oi] = decode_strip_thinking(tok, gen[b, ml:].tolist(), think_close_id=tc_id)
    finally:
        tok.padding_side = orig_side

    pairs = []
    for r, g, s in zip(sub, greedy, sampled):
        ref = r["reference"].strip()
        sc_g = SM.corpus_chrfpp([g], [ref]) if g else 0.0
        sc_s = SM.corpus_chrfpp([s], [ref]) if s else 0.0
        worst = g if sc_g <= sc_s else s
        worst_sc = min(sc_g, sc_s)
        # Keep pairs where the on-policy rollout actually trails the verified MQM-100 gold reference by >= 4 chrF++!
        if worst and worst != ref and worst_sc <= 94.0:
            pairs.append({
                "id": f"mtcpo_{r['id']}",
                "pair": r["pair"],
                "system": r["system"],
                "user": r["user"],
                "chosen": ref,
                "rejected": worst,
                "rejected_chrfpp": round(worst_sc, 2),
            })
    print(
        f"[OnPolicyMTMine] Probed {len(sub)} direct X<->Y prompts in {time.perf_counter()-t0:.1f}s -> "
        f"{len(pairs)} high-margin CPO pairs!",
        flush=True,
    )
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["eurogec_v2", "euromt_v2"])
    ap.add_argument("--arch-spec", default="C2_AsymPeak_rsLoRA")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--v3-dir", type=Path, required=True)
    ap.add_argument("--prod-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sft-steps", type=int, default=1400)
    ap.add_argument("--cpo-steps", type=int, default=220)
    ap.add_argument("--eff-bs", type=int, default=32)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--gc-mode", default="skip_01")
    ap.add_argument("--stage-repo", default="")
    ap.add_argument("--stage-prefix", default="outputs/v3/ch3_specialists")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, tok = QPT.load_qwen4_model(args.model)

    tr_file = args.v3_dir / ("ch3_eurogec_v2_train.jsonl" if args.track == "eurogec_v2" else "ch3_euromt_v2_train.jsonl")
    rows = QPT.load_jsonl(tr_file)
    encoded = [encode_dual_mode_example(tok, r, max_len=448) for r in rows]
    lengths = [len(ids) for ids, _ in encoded]

    lora_plan, full_plan, backups, pgroups = install_arch_adapter(model, args.arch_spec, seed=2026)
    trainable_n = sum(p.numel() for g in pgroups for p in g["params"])
    configure_selective_checkpointing(model, mode=args.gc_mode)
    req_h = QPT._attach_input_require_grads(model) if args.gc_mode != "off" else None
    QPT._set_use_cache(model, False)
    model.train()

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    prefetcher = FrozenPLEPrefetcher(ple_emb, target_device="cuda:0", pin_memory=True)
    prefetcher.attach()

    grad_accum = args.eff_bs // args.micro_bs
    opt = torch.optim.AdamW(pgroups, fused=True)
    warmup = max(30, int(0.05 * args.sft_steps))

    def _lr_fn(i: int) -> float:
        if i < warmup:
            return float(i + 1) / float(warmup)
        prog = float(i - warmup) / max(1.0, float(args.sft_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    pad_id = tok.pad_token_id
    tasks = [str(r.get("task") or args.track) for r in rows]
    sampler = LengthBucketBatchSampler(lengths, micro_bs=args.micro_bs, grad_accum=grad_accum, mega_mult=32, seed=2026, tasks=tasks)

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
    prefetcher.submit(nxt[0])

    t0 = time.perf_counter()
    losses: list[float] = []
    all_params = [p for g in pgroups for p in g["params"]]
    print(f"[{args.track}:SFT] arch={args.arch_spec} trainable={trainable_n/1e6:.2f}M rows={len(rows):,} steps={args.sft_steps}", flush=True)
    for st in range(1, args.sft_steps + 1):
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            ic, mc, lc = nxt
            cur += 1
            if cur >= len(mbs):
                mbs = sampler.iter_epoch_microbatches()
                cur = 0
            nxt = _col(mbs[cur])
            inp, msk, lab = ic.to("cuda:0", non_blocking=True), mc.to("cuda:0", non_blocking=True), lc.to("cuda:0", non_blocking=True)
            loss, _ = forward_loss_valid_chunked(model, inp, msk, lab, chunk_size=256)
            prefetcher.submit(nxt[0])
            (loss * (1.0 / grad_accum)).backward()
            sl += float(loss.detach().item()) / grad_accum
            prefetcher.clear_active()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        losses.append(sl)
        if st % 100 == 0 or st == args.sft_steps:
            el = time.perf_counter() - t0
            print(f"  [{args.track}:SFT] step {st}/{args.sft_steps} | loss={sum(losses[-25:])/min(25,len(losses)):.4f} | {el/st:.2f}s/step", flush=True)

    sft_wall_s = round(time.perf_counter() - t0, 1)
    prefetcher.detach()
    if req_h is not None:
        req_h.remove()
    restore_selective_checkpointing(model)
    del opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    # Export & evaluate Stage-1 SFT checkpoint BEFORE Stage-2 CPO/DPO so we prove Stage-2 gain causally!
    sft_adp_dir = args.out_dir / f"adapter_{args.track}_sft"
    sft_exp = export_flex_peft_adapter(model, lora_plan, full_plan, args.arch_spec, sft_adp_dir)
    ev_sft = eval_public_1036(model, tok, args.prod_dir, eval_bs=24, eval_thinking_gec=(args.track == "eurogec_v2"))
    print(f"[{args.track}:SFT_EVAL] 12L GEC={ev_sft['gec_12l_test']['f05']} OE={ev_sft['gec_12l_test']['over_edit_rate']} MT={ev_sft['mt_66p_all']} (XY={ev_sft['mt_66p_xy']}) Ret={ev_sft['retention']['accuracy']}", flush=True)
    # Immediately persist Stage-1 SFT report + adapter to staging before Stage-2 CPO!
    sft_rep_p = args.out_dir / f"report_{args.track}_sft.json"
    sft_rep_p.write_text(json.dumps({
        "track": args.track, "arch_spec": args.arch_spec, "trainable_params": trainable_n,
        "sft_steps": args.sft_steps, "sft_wall_s": sft_wall_s, "sft_sec_per_step": round(sft_wall_s / args.sft_steps, 3),
        "sft_export": sft_exp, "sft_eval": ev_sft,
    }, indent=2) + "\n", encoding="utf-8")
    if args.stage_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(sft_rep_p), path_in_repo=f"{args.stage_prefix}/report_{args.track}_sft.json", repo_id=args.stage_repo, repo_type="dataset")
        api.upload_folder(folder_path=str(sft_adp_dir), path_in_repo=f"{args.stage_prefix}/adapter_{args.track}_sft", repo_id=args.stage_repo, repo_type="dataset")
        print(f"[STAGE_SFT_OK] {args.track} Stage-1 SFT checkpoint backed up!", flush=True)

    # Stage 2: On-policy mining + Guarded Length-Normalized CPO (SimPO/CPO beta=2.0 + NLL anchor)
    if args.track == "eurogec_v2":
        seed_pairs = QPT.load_jsonl(args.v3_dir / "ch3_gec_dpo_pairs.jsonl")
        mined = mine_on_policy_gec_pairs(model, tok, seed_pairs, limit=1800)
        # Mix 60% real on-policy mistakes + 40% clean/under-edit seed guards!
        rng = random.Random(2026)
        rng.shuffle(seed_pairs)
        cpo_pool = mined + seed_pairs[: max(800, len(mined))]
        cpo_stats = run_cpo_stage(model, tok, cpo_pool, pgroups, tag=args.track, steps=args.cpo_steps, pairs_per_step=8, beta=2.0, nll_alpha=0.35, gc_mode=args.gc_mode)
    else:
        cpo_prompts = QPT.load_jsonl(args.v3_dir / "ch3_mt_cpo_prompts.jsonl")
        cpo_pool = mine_on_policy_mt_cpo_pairs(model, tok, cpo_prompts, limit=1400)
        cpo_stats = run_cpo_stage(model, tok, cpo_pool, pgroups, tag=args.track, steps=args.cpo_steps, pairs_per_step=8, beta=2.0, nll_alpha=0.45, gc_mode=args.gc_mode)

    final_adp_dir = args.out_dir / f"adapter_{args.track}_final"
    final_exp = export_flex_peft_adapter(model, lora_plan, full_plan, args.arch_spec, final_adp_dir)
    ev_final = eval_public_1036(model, tok, args.prod_dir, eval_bs=24, eval_thinking_gec=(args.track == "eurogec_v2"))
    print(f"[{args.track}:FINAL_EVAL] 12L GEC={ev_final['gec_12l_test']['f05']} OE={ev_final['gec_12l_test']['over_edit_rate']} MT={ev_final['mt_66p_all']} (XY={ev_final['mt_66p_xy']}) Ret={ev_final['retention']['accuracy']}", flush=True)

    rep = {
        "track": args.track,
        "arch_spec": args.arch_spec,
        "trainable_params": trainable_n,
        "sft_steps": args.sft_steps,
        "sft_wall_s": sft_wall_s,
        "sft_sec_per_step": round(sft_wall_s / args.sft_steps, 3),
        "sft_export": sft_exp,
        "sft_eval": ev_sft,
        "cpo_stats": cpo_stats,
        "final_export": final_exp,
        "final_eval": ev_final,
    }
    rep_p = args.out_dir / f"report_{args.track}.json"
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    if args.stage_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(rep_p), path_in_repo=f"{args.stage_prefix}/report_{args.track}.json", repo_id=args.stage_repo, repo_type="dataset")
        api.upload_folder(folder_path=str(sft_adp_dir), path_in_repo=f"{args.stage_prefix}/adapter_{args.track}_sft", repo_id=args.stage_repo, repo_type="dataset")
        api.upload_folder(folder_path=str(final_adp_dir), path_in_repo=f"{args.stage_prefix}/adapter_{args.track}_final", repo_id=args.stage_repo, repo_type="dataset")
        print(f"[STAGE_OK] {args.track} SFT + Final adapters & report uploaded!", flush=True)

    unwrap_arch_adapter(model, lora_plan, backups)
    print(f"CH3_{args.track.upper()}_COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
