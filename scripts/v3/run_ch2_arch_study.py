#!/usr/bin/env python3
"""Chapter 2 Architecture Study Engine (built on Chapter 1's verified lossless fast BF16 trainer).

Supports running any matched-compute Chapter 2 architecture arm on 100% public datasets:
  - C2_P1_Uniform         : Baseline uniform P1 (r=16 QSA+Shared, Router 2e-5, PLE 5e-5) on ch2_arch_mix
  - C2_AsymPeak           : Asymmetric Peak-Band Capacity (Mid-QSA r=32, Late-Shared r=32, Early-Shared frozen)
  - C2_AsymPeak_rsLoRA    : Asymmetric Peak + Rank-Stabilized rsLoRA (alpha/sqrt(r))
  - C2_AsymDropIn_rsLoRA  : Pure drop-in PEFT Asymmetric Peak + gentle Mid/Late DeltaNet (4e-5) + rsLoRA
  - C2_Spec_GEC           : Dedicated GEC Specialist (using --arch-spec, trained on ch2_gec_spec)
  - C2_Spec_MT            : Dedicated MT Specialist  (using --arch-spec, trained on ch2_mt_spec)
  - C2_DualMode_CoT       : Dual-Mode Fast (off) + Concise Short-CoT (thinking=True) evaluated in BOTH modes!

Evaluates EVERY arm on all 1,036 locked public test rows (480 12L EuroGEC + 120 Explained JSON +
396 66-pair EuroMT + 40 Retention) + exports native PEFT adapters for immediate surgical NVFP4 merge!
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

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.common import metrics as SM  # noqa: E402
from scripts.study import qwen4_probe_and_train as QPT  # noqa: E402
from scripts.prod import train_qwen4_prod as TP  # noqa: E402
from scripts.v3.arch_recipes import (  # noqa: E402
    ARCH_SPECS,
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


def _get_think_close_id(tokenizer) -> int | None:
    st = getattr(tokenizer, "special_tokens", None)
    if isinstance(st, dict) and "</think>" in st:
        return int(st["</think>"])
    try:
        tid = tokenizer.convert_tokens_to_ids("</think>")
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            return tid
    except Exception:
        pass
    return None


def _apply_qwen4_prompt(tokenizer, msgs: list[dict], *, thinking: bool) -> list[int]:
    try:
        out = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="low" if thinking else "off",
        )
    except TypeError:
        try:
            out = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=thinking
            )
        except TypeError:
            out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    return list(out["input_ids"] if hasattr(out, "input_ids") else out)


def encode_dual_mode_example(tokenizer, row: dict, max_len: int = 448) -> tuple[list[int], list[int]]:
    """Encode either fast (reasoning_effort='off') or concise Short-CoT (reasoning_effort='low') example
    matching Qwen4ChatEncoder's exact native special-token layout:
      prompt ends with '<|im_start|>assistant\\n<think>' (thinking) or '...<think></think>' (fast),
      assistant body = thought + [</think> special token] + content + [eos].
    """
    thinking = bool(row.get("enable_thinking", False))
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    prompt_ids = _apply_qwen4_prompt(tokenizer, msgs, thinking=thinking)

    if thinking and row.get("thought"):
        tc_id = _get_think_close_id(tokenizer)
        thought_ids = tokenizer.encode(str(row["thought"]).strip(), add_special_tokens=False)
        content_ids = tokenizer.encode(str(row["assistant"]).strip(), add_special_tokens=False)
        if tc_id is not None:
            ans_ids = thought_ids + [tc_id] + content_ids + [tokenizer.eos_token_id]
        else:
            ans_ids = tokenizer.encode(f"{str(row['thought']).strip()}</think>{str(row['assistant']).strip()}", add_special_tokens=False) + [tokenizer.eos_token_id]
    else:
        ans_ids = tokenizer.encode(str(row["assistant"]).strip(), add_special_tokens=False) + [tokenizer.eos_token_id]
    full_ids = (prompt_ids + ans_ids)[:max_len]
    prompt_cut = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_cut + full_ids[prompt_cut:]
    return full_ids, labels


def decode_strip_thinking(tokenizer, token_ids: list[int], think_close_id: int | None = None) -> str:
    """Strip Qwen4 thinking span BEFORE skip_special_tokens=True (since </think> is a special token!)."""
    ids = list(token_ids)
    tc_id = think_close_id if think_close_id is not None else _get_think_close_id(tokenizer)
    if tc_id is not None and tc_id in ids:
        # Take everything strictly after the LAST </think> special token
        last_pos = len(ids) - 1 - ids[::-1].index(tc_id)
        ids = ids[last_pos + 1 :]
    txt = tokenizer.decode(ids, skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    return txt


@torch.no_grad()
def generate_batched_mode(
    model,
    tokenizer,
    rows: list[dict],
    *,
    batch_size: int = 24,
    max_new_tokens: int = 112,
    enable_thinking: bool = False,
) -> list[str]:
    model.eval()
    QPT._set_use_cache(model, True)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    preds: list[str] = [""] * len(rows)
    tc_id = _get_think_close_id(tokenizer)

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    def _mk_prompt(r: dict) -> list[int]:
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
        return _apply_qwen4_prompt(tokenizer, msgs, thinking=enable_thinking)

    indexed = [(i, _mk_prompt(r)) for i, r in enumerate(rows)]
    indexed.sort(key=lambda x: len(x[1]))

    try:
        for start in range(0, len(indexed), batch_size):
            chunk = indexed[start : start + batch_size]
            max_l = max(len(ids) for _, ids in chunk)
            pad_id = tokenizer.pad_token_id
            inp_list = [[pad_id] * (max_l - len(ids)) + ids for _, ids in chunk]
            mask_list = [[0] * (max_l - len(ids)) + [1] * len(ids) for _, ids in chunk]
            inp = torch.tensor(inp_list, dtype=torch.long, device="cuda:0")
            msk = torch.tensor(mask_list, dtype=torch.long, device="cuda:0")
            gen = model.generate(
                input_ids=inp,
                attention_mask=msk,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for b, (orig_i, _) in enumerate(chunk):
                gen_ids = gen[b, max_l:].tolist()
                preds[orig_i] = decode_strip_thinking(tokenizer, gen_ids, think_close_id=tc_id)
    finally:
        tokenizer.padding_side = orig_side
    return preds


def eval_public_1036(model, tok, prod_dir: Path, *, eval_bs: int = 24, eval_thinking_gec: bool = False) -> dict:
    """Evaluate strictly on the 1,036 locked public test rows (100% public EuroGEC/EuroMT/Retention)."""
    t0 = time.time()
    gec_12l = QPT.load_jsonl(prod_dir / "eval_gec_12l_test.jsonl")
    gec_exp = QPT.load_jsonl(prod_dir / "eval_gec_explained_test.jsonl")
    mt_66p = QPT.load_jsonl(prod_dir / "eval_mt_66p_test.jsonl")
    ret_eval = QPT.load_jsonl(prod_dir / "eval_retention.jsonl")

    p_12l = generate_batched_mode(model, tok, gec_12l, batch_size=eval_bs, max_new_tokens=112, enable_thinking=False)
    p_exp = generate_batched_mode(model, tok, gec_exp, batch_size=eval_bs, max_new_tokens=224, enable_thinking=False)
    p_mt = generate_batched_mode(model, tok, mt_66p, batch_size=eval_bs, max_new_tokens=112, enable_thinking=False)
    p_ret = generate_batched_mode(model, tok, ret_eval, batch_size=eval_bs, max_new_tokens=32, enable_thinking=False)

    xy_i = [i for i, r in enumerate(mt_66p) if r["is_direct_xy"]]
    enx_i = [i for i, r in enumerate(mt_66p) if not r["is_direct_xy"]]
    mt_by_tgt: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for r, p in zip(mt_66p, p_mt):
        mt_by_tgt[r["tgt_lang"]].append((p, r["reference"]))

    res = {
        "gec_12l_test": SM.score_gec_predictions(gec_12l, p_12l),
        "gec_12l_by_lang": TP.score_12l_by_lang(gec_12l, p_12l),
        "gec_explained_test": TP.score_explained_gec(gec_exp, p_exp),
        "mt_66p_all": round(SM.corpus_chrfpp(p_mt, [r["reference"] for r in mt_66p]), 2),
        "mt_66p_xy": round(SM.corpus_chrfpp([p_mt[i] for i in xy_i], [mt_66p[i]["reference"] for i in xy_i]), 2),
        "mt_66p_enx": round(SM.corpus_chrfpp([p_mt[i] for i in enx_i], [mt_66p[i]["reference"] for i in enx_i]), 2),
        "mt_by_tgt_lang": {l: round(SM.corpus_chrfpp([x[0] for x in v], [x[1] for x in v]), 2) for l, v in sorted(mt_by_tgt.items())},
        "retention": SM.score_retention(ret_eval, p_ret),
        "eval_sec": round(time.time() - t0, 1),
    }
    if eval_thinking_gec:
        p_12l_cot = generate_batched_mode(model, tok, gec_12l, batch_size=eval_bs, max_new_tokens=192, enable_thinking=True)
        res["gec_12l_thinking_low"] = SM.score_gec_predictions(gec_12l, p_12l_cot)
        res["gec_12l_thinking_by_lang"] = TP.score_12l_by_lang(gec_12l, p_12l_cot)
    return res


def run_one_arm(
    model,
    tok,
    *,
    arm_tag: str,
    arch_spec: str,
    train_jsonl: Path,
    prod_dir: Path,
    out_dir: Path,
    steps: int,
    eff_bs: int,
    micro_bs: int,
    gc_mode: str,
    chunked_ce: bool,
    length_bucket: bool,
    ple_prefetch: bool,
    fused_adamw: bool,
    eval_thinking_gec: bool = False,
    max_len: int = 448,
    seed: int = 42,
) -> dict:
    assert eff_bs % micro_bs == 0
    grad_accum = eff_bs // micro_bs
    rows = QPT.load_jsonl(train_jsonl)
    encoded = [encode_dual_mode_example(tok, r, max_len=max_len) for r in rows]
    lengths = [len(ids) for ids, _ in encoded]

    lora_plan, full_plan, backups, pgroups = install_arch_adapter(model, arch_spec, seed=seed)
    trainable_n = sum(p.numel() for g in pgroups for p in g["params"])
    gc_info = configure_selective_checkpointing(model, mode=gc_mode)
    req_h = QPT._attach_input_require_grads(model) if gc_mode != "off" else None
    QPT._set_use_cache(model, False)
    model.train()

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    prefetcher = FrozenPLEPrefetcher(ple_emb, target_device="cuda:0", pin_memory=True) if ple_prefetch else None
    if prefetcher is not None:
        prefetcher.attach()

    opt = torch.optim.AdamW(pgroups, fused=fused_adamw)
    warmup = max(20, int(0.06 * steps))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / max(1.0, float(steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    pad_id = tok.pad_token_id
    tasks = [str(r.get("task") or "gec") for r in rows]
    sampler = LengthBucketBatchSampler(lengths, micro_bs=micro_bs, grad_accum=grad_accum, mega_mult=32, seed=seed, tasks=tasks)

    def _next_epoch_mbs() -> list[list[int]]:
        if length_bucket:
            return sampler.iter_epoch_microbatches()
        rng = random.Random(seed + len(losses))
        order = list(range(len(encoded)))
        rng.shuffle(order)
        return [order[j : j + micro_bs] for j in range(0, len(order) - micro_bs + 1, micro_bs)]

    def _col(idxs: list[int]):
        pairs = [encoded[i] for i in idxs]
        ml = ((max(len(x[0]) for x in pairs) + 7) // 8) * 8
        return (
            torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in pairs], dtype=torch.long),
            torch.tensor([[1] * len(x[0]) + [0] * (ml - len(x[0])) for x in pairs], dtype=torch.long),
            torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in pairs], dtype=torch.long),
        )

    losses: list[float] = []
    mbs = _next_epoch_mbs()
    cur = 0
    nxt = _col(mbs[0])
    if prefetcher is not None:
        prefetcher.submit(nxt[0])

    t0 = time.perf_counter()
    print(f"\n[{arm_tag}] spec={arch_spec} trainable={trainable_n/1e6:.2f}M steps={steps} mbs={micro_bs} gc={gc_mode}", flush=True)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            ic, mc, lc = nxt
            cur += 1
            if cur >= len(mbs):
                mbs = _next_epoch_mbs()
                cur = 0
            nxt = _col(mbs[cur])
            inp, msk, lab = ic.to("cuda:0", non_blocking=True), mc.to("cuda:0", non_blocking=True), lc.to("cuda:0", non_blocking=True)
            if chunked_ce:
                loss, _ = forward_loss_valid_chunked(model, inp, msk, lab, chunk_size=256)
            else:
                loss = model(input_ids=inp, attention_mask=msk, labels=lab, use_cache=False).loss
            if prefetcher is not None:
                prefetcher.submit(nxt[0])
            (loss * (1.0 / grad_accum)).backward()
            sl += float(loss.detach().item()) / grad_accum
            if prefetcher is not None:
                prefetcher.clear_active()
        torch.nn.utils.clip_grad_norm_([p for g in pgroups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        losses.append(sl)
        if st % 50 == 0 or st == steps:
            elapsed = time.perf_counter() - t0
            print(f"  [{arm_tag}] step {st}/{steps} | loss={sum(losses[-20:])/min(20,len(losses)):.4f} | {elapsed/st:.2f}s/step", flush=True)

    train_s = round(time.perf_counter() - t0, 1)
    if prefetcher is not None:
        prefetcher.detach()
    if req_h is not None:
        req_h.remove()
    restore_selective_checkpointing(model)

    # Export native PEFT adapter cleanly BEFORE unwrapping!
    adp_dir = out_dir / f"adapter_{arm_tag}"
    exp_meta = export_flex_peft_adapter(model, lora_plan, full_plan, arch_spec, adp_dir)

    ev = eval_public_1036(model, tok, prod_dir, eval_bs=24, eval_thinking_gec=eval_thinking_gec)
    unwrap_arch_adapter(model, lora_plan, backups)
    del opt, sched, backups
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "arm": arm_tag,
        "arch_spec": arch_spec,
        "trainable_params": trainable_n,
        "steps": steps,
        "eff_bs": eff_bs,
        "micro_bs": micro_bs,
        "gc_mode": gc_mode,
        "train_wall_s": train_s,
        "sec_per_step": round(train_s / steps, 3),
        "final_loss": round(sum(losses[-20:]) / min(20, len(losses)), 4),
        "export": exp_meta,
        "eval": ev,
    }
    (out_dir / f"result_{arm_tag}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{arm_tag}:DONE] {rep['sec_per_step']}s/step | 12L GEC={ev['gec_12l_test']['f05']} "
        f"(OE={ev['gec_12l_test']['over_edit_rate']*100:.1f}%) | JSON={ev['gec_explained_test']['corrected_f05']} "
        f"({ev['gec_explained_test']['valid_json_rate']*100:.1f}%) | MT={ev['mt_66p_all']} "
        f"(XY={ev['mt_66p_xy']}) | Ret={ev['retention']['accuracy']*100:.1f}%",
        flush=True,
    )
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--v3-dir", type=Path, required=True)
    ap.add_argument("--prod-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--eff-bs", type=int, default=32)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--gc-mode", default="every_2")
    ap.add_argument("--chunked-ce", action="store_true", default=True)
    ap.add_argument("--length-bucket", action="store_true", default=True)
    ap.add_argument("--ple-prefetch", action="store_true", default=True)
    ap.add_argument("--fused-adamw", action="store_true", default=True)
    ap.add_argument("--spec-arch", default="C2_AsymPeak_rsLoRA", help="Arch spec used by Specialist/DualMode arms")
    ap.add_argument("--stage-repo", default="")
    ap.add_argument("--stage-prefix", default="outputs/v3/ch2_arch")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, tok = QPT.load_qwen4_model(args.model)

    arm_map = {
        "C2_P1_Uniform":        ("C2_P1_Uniform",        args.v3_dir / "ch2_arch_mix.jsonl", False),
        "C2_AsymPeak":          ("C2_AsymPeak",          args.v3_dir / "ch2_arch_mix.jsonl", False),
        "C2_AsymPeak_rsLoRA":   ("C2_AsymPeak_rsLoRA",   args.v3_dir / "ch2_arch_mix.jsonl", False),
        "C2_AsymDropIn_rsLoRA": ("C2_AsymDropIn_rsLoRA", args.v3_dir / "ch2_arch_mix.jsonl", False),
        "C2_Spec_GEC":          (args.spec_arch,         args.v3_dir / "ch2_gec_spec.jsonl", False),
        "C2_Spec_MT":           (args.spec_arch,         args.v3_dir / "ch2_mt_spec.jsonl",  False),
        "C2_DualMode_CoT":      (args.spec_arch,         args.v3_dir / "ch2_dual_cot.jsonl", True),
    }

    for arm in args.arms:
        spec_key, tr_file, eval_cot = arm_map[arm]
        rep = run_one_arm(
            model, tok,
            arm_tag=arm,
            arch_spec=spec_key,
            train_jsonl=tr_file,
            prod_dir=args.prod_dir,
            out_dir=args.out_dir,
            steps=args.steps,
            eff_bs=args.eff_bs,
            micro_bs=args.micro_bs,
            gc_mode=args.gc_mode,
            chunked_ce=args.chunked_ce,
            length_bucket=args.length_bucket,
            ple_prefetch=args.ple_prefetch,
            fused_adamw=args.fused_adamw,
            eval_thinking_gec=eval_cot,
        )
        if args.stage_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.upload_file(
                path_or_fileobj=str(args.out_dir / f"result_{arm}.json"),
                path_in_repo=f"{args.stage_prefix}/result_{arm}.json",
                repo_id=args.stage_repo, repo_type="dataset",
            )
            api.upload_folder(
                folder_path=str(args.out_dir / f"adapter_{arm}"),
                path_in_repo=f"{args.stage_prefix}/adapter_{arm}",
                repo_id=args.stage_repo, repo_type="dataset",
            )
            print(f"[STAGE_OK] {arm} result + adapter uploaded!", flush=True)

    print("CH2_ARMS_COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
