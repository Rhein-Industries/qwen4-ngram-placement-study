#!/usr/bin/env python3
"""RTX 5090 Fast-Inference & Quality-Preservation Benchmark Harness.

Measures BOTH:
  1. Speed & Latency (streaming SSE):
     - Single-stream C=1 decode tok/s (weighted & p50), e2e tok/s, warm TTFT, p50/p95 ITL
       broken down by workload: GEC-12L, Explained-JSON, MT-66P, and 4K-token Prefix-Cached!
     - Continuous-batch concurrency sweep C=4, 8, 16 (aggregate tok/s, per-user p50/mean tok/s,
       p95 ITL, burst wall time, zero errors).
     - Supports both greedy (T=0.0) and real lossless stochastic sampling (T=0.2).
     - Scrapes SGLang /metrics for spec_accept_length, spec_accept_rate, cache_hit_rate + nvidia-smi VRAM.
  2. Exact Public-Test Quality Preservation (matching Phase 3 BF16 evaluators identically):
     - EuroGEC-12L Test (480 rows, 12 languages: F0.5, P, R, OE%, per-lang)
     - Explained JSON Test (120 rows: Valid JSON %, F0.5, OE%)
     - EuroMT-66P Test (396 rows: All chrF++, Direct X<->Y, EN<->X)
     - General Retention (40 rows: accuracy %)
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.common import metrics as study_metrics
from scripts.prod.train_qwen4_prod import score_12l_by_lang, score_explained_gec


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def scrape_sglang_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as r:
            txt = r.read().decode("utf-8", errors="replace")
    except Exception:
        return out
    patterns = {
        "spec_accept_length": r"^sglang:spec_accept_length(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "spec_accept_rate": r"^sglang:spec_accept_rate(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "cache_hit_rate": r"^sglang:cache_hit_rate(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "num_spec_accepted": r"^sglang:num_spec_accepted_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "num_spec_draft": r"^sglang:num_spec_draft_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "num_spec_verify": r"^sglang:num_spec_verify_ct_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, txt, flags=re.M)
        if m:
            try:
                out[k] = float(m.group(1))
            except ValueError:
                pass
    return out


def get_hw_telemetry() -> dict:
    info: dict = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,clocks.gr,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        info["gpu_name"] = parts[0]
        info["vram_used_gib"] = round(float(parts[1]) / 1024.0, 2)
        info["vram_total_gib"] = round(float(parts[2]) / 1024.0, 2)
        info["gpu_clock_mhz"] = float(parts[3]) if len(parts) > 3 and parts[3] != "[N/A]" else 0.0
        info["power_w"] = float(parts[4]) if len(parts) > 4 and parts[4] != "[N/A]" else 0.0
    except Exception:
        pass
    try:
        meminfo = Path("/proc/meminfo").read_text()
        mt = int(re.search(r"MemTotal:\s+(\d+)", meminfo).group(1))
        ma = int(re.search(r"MemAvailable:\s+(\d+)", meminfo).group(1))
        info["host_ram_total_gib"] = round(mt / (1024 * 1024), 2)
        info["host_ram_used_gib"] = round((mt - ma) / (1024 * 1024), 2)
    except Exception:
        pass
    return info


def get_model_name(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data["data"][0]["id"])


def strip_thinking(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    s = re.sub(r"<thought>.*?</thought>", "", s, flags=re.S)
    return s.strip()


def call_chat_stream(
    base_url: str,
    model_name: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 160,
    temperature: float = 0.0,
    timeout: int = 120,
) -> dict:
    """Streaming SSE chat completion returning exact text, TTFT, ITLs, and token count."""
    body = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.0:
        body["top_p"] = 0.95
        body["seed"] = 42

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    chunk_times: list[float] = []
    pieces: list[str] = []
    completion_tokens = 0
    prompt_tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if usage:
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok_txt = delta.get("content") or ""
                    if tok_txt:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        chunk_times.append(now)
                        pieces.append(tok_txt)
        t_end = time.perf_counter()
        text = strip_thinking("".join(pieces))
        if completion_tokens <= 0:
            completion_tokens = max(1, len(chunk_times))
        ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
        decode_s = max(1e-6, (t_end - t_first) if t_first is not None else (t_end - t_start))
        itls_ms = [
            (chunk_times[i] - chunk_times[i - 1]) * 1000.0
            for i in range(1, len(chunk_times))
        ]
        decode_toks = max(1, completion_tokens - 1)
        return {
            "ok": True,
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft_s * 1000.0,
            "wall_s": t_end - t_start,
            "decode_s": decode_s,
            "decode_tok_s": decode_toks / decode_s if completion_tokens > 1 else completion_tokens / max(1e-6, t_end - t_start),
            "e2e_tok_s": completion_tokens / max(1e-6, t_end - t_start),
            "itls_ms": itls_ms,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "text": "", "completion_tokens": 0, "wall_s": time.perf_counter() - t_start, "itls_ms": []}


def _delta_spec_accept(m0: dict[str, float], m1: dict[str, float]) -> dict:
    out: dict = {}
    if "num_spec_accepted" in m0 and "num_spec_accepted" in m1 and "num_spec_verify" in m0 and "num_spec_verify" in m1:
        da = m1["num_spec_accepted"] - m0["num_spec_accepted"]
        dv = m1["num_spec_verify"] - m0["num_spec_verify"]
        dd = m1.get("num_spec_draft", 0.0) - m0.get("num_spec_draft", 0.0)
        if dv > 0:
            # SGLang counts accepted draft tokens + 1 bonus verified token per verify step
            out["accept_length_window"] = round((da + dv) / dv, 3)
        if dd > 0:
            out["accept_rate_window"] = round(da / dd, 4)
    if "spec_accept_length" in m1:
        out["spec_accept_length_cum"] = round(m1["spec_accept_length"], 3)
    if "cache_hit_rate" in m1:
        out["cache_hit_rate"] = round(m1["cache_hit_rate"], 4)
    return out


def bench_single_stream(
    base_url: str,
    model_name: str,
    rows: list[dict],
    *,
    max_tokens: int = 140,
    temperature: float = 0.0,
    warmup: int = 3,
) -> dict:
    for r in rows[:warmup]:
        call_chat_stream(base_url, model_name, r["system"], r["user"], max_tokens=max_tokens, temperature=temperature)
    m0 = scrape_sglang_metrics(base_url)
    res = [call_chat_stream(base_url, model_name, r["system"], r["user"], max_tokens=max_tokens, temperature=temperature) for r in rows]
    m1 = scrape_sglang_metrics(base_url)
    ok = [x for x in res if x["ok"]]
    tot_toks = sum(x["completion_tokens"] for x in ok)
    tot_dec_toks = sum(max(1, x["completion_tokens"] - 1) for x in ok)
    tot_dec_s = sum(x["decode_s"] for x in ok)
    tot_wall_s = sum(x["wall_s"] for x in ok)
    all_itls = [v for x in ok for v in x["itls_ms"]]
    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "temperature": temperature,
        "output_tokens": tot_toks,
        "decode_tok_s_weighted": round(tot_dec_toks / max(1e-6, tot_dec_s), 2),
        "decode_tok_s_p50": round(percentile([x["decode_tok_s"] for x in ok], 50), 2),
        "e2e_tok_s": round(tot_toks / max(1e-6, tot_wall_s), 2),
        "ttft_p50_ms": round(percentile([x["ttft_ms"] for x in ok], 50), 2),
        "ttft_p95_ms": round(percentile([x["ttft_ms"] for x in ok], 95), 2),
        "itl_p50_ms": round(percentile(all_itls, 50), 2),
        "itl_p95_ms": round(percentile(all_itls, 95), 2),
        "spec_metrics": _delta_spec_accept(m0, m1),
    }


def bench_concurrency(
    base_url: str,
    model_name: str,
    rows: list[dict],
    concurrency: int,
    *,
    max_tokens: int = 128,
    temperature: float = 0.2,
) -> dict:
    m0 = scrape_sglang_metrics(base_url)
    t0 = time.perf_counter()
    with futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(call_chat_stream, base_url, model_name, r["system"], r["user"], max_tokens=max_tokens, temperature=temperature)
            for r in rows
        ]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    m1 = scrape_sglang_metrics(base_url)
    ok = [x for x in res if x["ok"]]
    tot_toks = sum(x["completion_tokens"] for x in ok)
    all_itls = [v for x in ok for v in x["itls_ms"]]
    per_user_tps = [x["decode_tok_s"] for x in ok]
    return {
        "concurrency": concurrency,
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "wall_s": round(wall_s, 3),
        "output_tokens": tot_toks,
        "agg_tok_s": round(tot_toks / max(1e-6, wall_s), 2),
        "req_s": round(len(ok) / max(1e-6, wall_s), 2),
        "per_user_tok_s_p50": round(percentile(per_user_tps, 50), 2),
        "per_user_tok_s_mean": round(statistics.mean(per_user_tps), 2) if per_user_tps else 0.0,
        "ttft_p50_ms": round(percentile([x["ttft_ms"] for x in ok], 50), 2),
        "ttft_p95_ms": round(percentile([x["ttft_ms"] for x in ok], 95), 2),
        "itl_p95_ms": round(percentile(all_itls, 95), 2),
        "spec_metrics": _delta_spec_accept(m0, m1),
    }


def bench_prefix_4k_cache(base_url: str, model_name: str, gec_rows: list[dict]) -> dict:
    """Measure cold vs warm ~4,000-token static policy prefix TTFT (mirroring Perence's 4K prefix test)."""
    policy_block = (
        "SECTION POLICY GUIDELINES FOR EUROPEAN COPY EDITING AND QUALITY COMPLIANCE.\n"
        + "\n".join(
            f"Rule {i:03d}: Preserve all proper nouns, legal entity suffixes (GmbH, AG, BV, SA, SpA, AB), "
            f"ISO dates (YYYY-MM-DD), currency amounts (EUR, CHF, SEK, PLN, CZK, UAH), negations, and "
            f"regional spelling conventions without rewriting stylistically acceptable sentences."
            for i in range(1, 105)
        )
    )
    sys_4k = gec_rows[0]["system"] + "\n\n" + policy_block
    cold = call_chat_stream(base_url, model_name, sys_4k, gec_rows[0]["user"], max_tokens=96, temperature=0.0)
    warms = [
        call_chat_stream(base_url, model_name, sys_4k, r["user"], max_tokens=96, temperature=0.0)
        for r in gec_rows[1:9]
    ]
    ok_w = [x for x in warms if x["ok"]]
    return {
        "prompt_tokens_measured": cold.get("prompt_tokens", 0),
        "cold_ttft_ms": round(cold.get("ttft_ms", 0.0), 2),
        "warm_ttft_p50_ms": round(percentile([x["ttft_ms"] for x in ok_w], 50), 2),
        "warm_ttft_p95_ms": round(percentile([x["ttft_ms"] for x in ok_w], 95), 2),
        "warm_decode_tok_s_p50": round(percentile([x["decode_tok_s"] for x in ok_w], 50), 2),
        "effective_prompt_tok_s": round(
            cold.get("prompt_tokens", 0) / max(1e-6, percentile([x["ttft_ms"] for x in ok_w], 50) / 1000.0),
            1,
        ) if ok_w else 0.0,
    }


def eval_full_public_test_via_server(base_url: str, model_name: str, prod_dir: Path, concurrency: int = 16) -> dict:
    """Run the EXACT Phase 3 public test suite through the serving engine to measure NVFP4 quality survival."""
    t0 = time.time()

    def _run_split(rows: list[dict], max_toks: int) -> list[str]:
        preds = [""] * len(rows)
        with futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            fut_map = {
                ex.submit(call_chat_stream, base_url, model_name, r["system"], r["user"], max_tokens=max_toks, temperature=0.0): i
                for i, r in enumerate(rows)
            }
            for f in futures.as_completed(fut_map):
                preds[fut_map[f]] = f.result()["text"]
        return preds

    gec12 = load_jsonl(prod_dir / "eval_gec_12l_test.jsonl")
    expl = load_jsonl(prod_dir / "eval_gec_explained_test.jsonl")
    mt66 = load_jsonl(prod_dir / "eval_mt_66p_test.jsonl")
    ret = load_jsonl(prod_dir / "eval_retention.jsonl")

    p_gec12 = _run_split(gec12, 160)
    p_expl = _run_split(expl, 280)
    p_mt66 = _run_split(mt66, 160)
    p_ret = _run_split(ret, 48)

    def _row_ref(r: dict) -> str:
        if r.get("target"):
            return str(r["target"])
        if r.get("reference"):
            return str(r["reference"])
        if r.get("references"):
            return str(r["references"][0])
        return str(r.get("assistant") or "")

    gec12_all = study_metrics.score_gec([r["source"] for r in gec12], [_row_ref(r) for r in gec12], p_gec12)
    gec12_by_lang = score_12l_by_lang(gec12, p_gec12)
    expl_sc = score_explained_gec(expl, p_expl)

    mt_all = study_metrics.corpus_chrfpp(p_mt66, [_row_ref(r) for r in mt66])
    xy_idx = [i for i, r in enumerate(mt66) if r.get("is_direct_xy")]
    en_idx = [i for i, r in enumerate(mt66) if not r.get("is_direct_xy")]
    mt_xy = study_metrics.corpus_chrfpp([p_mt66[i] for i in xy_idx], [_row_ref(mt66[i]) for i in xy_idx])
    mt_en = study_metrics.corpus_chrfpp([p_mt66[i] for i in en_idx], [_row_ref(mt66[i]) for i in en_idx])
    ret_sc = study_metrics.score_retention(ret, p_ret)

    return {
        "eval_wall_s": round(time.time() - t0, 1),
        "gec_12l_test": gec12_all,
        "gec_12l_by_lang": gec12_by_lang,
        "gec_explained_test": expl_sc,
        "mt_66p_test": {
            "n": len(mt66),
            "all_chrfpp": round(mt_all, 2),
            "direct_xy_chrfpp": round(mt_xy, 2),
            "en_x_chrfpp": round(mt_en, 2),
        },
        "retention": ret_sc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--prod-dir", default="data/qwen4_prod")
    ap.add_argument("--out-dir", default="results/qwen4_v2/node3_rtx5090_serve")
    ap.add_argument("--mode", choices=["speed", "quality", "full"], default="speed")
    ap.add_argument("--concs", default="4,8,16")
    ap.add_argument("--test-t02", action="store_true", help="Also run lossless T=0.2 single-stream benchmark")
    ap.add_argument("--stage-repo", default="")
    ap.add_argument("--stage-prefix", default="study_qwen4_v2/node3_rtx5090_serve")
    args = ap.parse_args()

    prod_dir = Path(args.prod_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = get_model_name(args.url)
    gec12 = load_jsonl(prod_dir / "eval_gec_12l_test.jsonl")
    expl = load_jsonl(prod_dir / "eval_gec_explained_test.jsonl")
    mt66 = load_jsonl(prod_dir / "eval_mt_66p_test.jsonl")

    print(f"[bench:{args.tag}] model={model_name} mode={args.mode}", flush=True)
    speed: dict = {}
    if args.mode in ("speed", "full"):
        # Workload-segmented C=1 speed (reveals huge acceptance difference between GEC verbatim-copy vs JSON vs MT!)
        speed["c1_gec_t0"] = bench_single_stream(args.url, model_name, gec12[:24], max_tokens=140, temperature=0.0)
        speed["c1_json_t0"] = bench_single_stream(args.url, model_name, expl[:16], max_tokens=240, temperature=0.0)
        speed["c1_mt_t0"] = bench_single_stream(args.url, model_name, mt66[:24], max_tokens=140, temperature=0.0)
        if args.test_t02:
            speed["c1_gec_t02"] = bench_single_stream(args.url, model_name, gec12[:24], max_tokens=140, temperature=0.2)
            speed["c1_json_t02"] = bench_single_stream(args.url, model_name, expl[:16], max_tokens=240, temperature=0.2)
            speed["c1_mt_t02"] = bench_single_stream(args.url, model_name, mt66[:24], max_tokens=140, temperature=0.2)

        speed["prefix_4k"] = bench_prefix_4k_cache(args.url, model_name, gec12[:12])

        # Concurrency sweep on mixed European GEC+MT+JSON burst
        mix_burst = (gec12[:24] + mt66[:24] + expl[:16])[:64]
        speed["batch"] = {}
        for c_str in args.concs.split(","):
            c_str = c_str.strip()
            if not c_str:
                continue
            c = int(c_str)
            speed["batch"][f"c{c}"] = bench_concurrency(args.url, model_name, mix_burst, c, max_tokens=140, temperature=0.2)

    result: dict = {
        "tag": args.tag,
        "model": model_name,
        "notes": args.notes,
        "hardware": get_hw_telemetry(),
        "speed": speed,
    }

    if args.mode in ("quality", "full"):
        print(f"[bench:{args.tag}] Running full 1,036-row public test quality eval ...", flush=True)
        result["quality"] = eval_full_public_test_via_server(args.url, model_name, prod_dir, concurrency=16)

    out_path = out_dir / f"bench_{args.tag}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if speed:
        print(
            f"[bench:{args.tag}] DONE | C1 GEC={speed['c1_gec_t0']['decode_tok_s_weighted']} tok/s "
            f"(tau={speed['c1_gec_t0']['spec_metrics'].get('accept_length_window', 0)}) | "
            f"JSON={speed['c1_json_t0']['decode_tok_s_weighted']} | "
            f"MT={speed['c1_mt_t0']['decode_tok_s_weighted']} | "
            f"C16={speed['batch'].get('c16', {}).get('agg_tok_s', 0)} tok/s",
            flush=True,
        )
    else:
        q = result["quality"]
        print(
            f"[bench:{args.tag}] DONE (quality-only) | 12L GEC={q['gec_12l_test']['f05']} "
            f"(P={q['gec_12l_test']['precision']} R={q['gec_12l_test']['recall']} OE={q['gec_12l_test']['clean_over_edit_rate']}) | "
            f"JSON={q['gec_explained_test']['corrected_f05']} (valid={q['gec_explained_test']['valid_json_rate']}) | "
            f"MT={q['mt_66p_test']['all_chrfpp']} | Ret={q['retention']['accuracy']}",
            flush=True,
        )

    if args.stage_repo:
        from scripts.study.qwen4_probe_and_train import maybe_upload_file
        maybe_upload_file(args.stage_repo, out_path, f"{args.stage_prefix}/bench_{args.tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
