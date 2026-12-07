#!/usr/bin/env python3
"""Async on-policy teacher generator (`--mode distill`) and Quantized Cross-Script Stress Evaluator
(`--mode eval`) for Qwen4-35B-A3B EuroLangLock LoRAs.

Works against any OpenAI-compatible server (`llama-server` GGUF with `--lora`, `SGLang`, `vLLM`).
Handles both inline `<think>...</think>` and structured `reasoning_content` fields cleanly.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.v3.script_lock_vocab import (
    EURO_LANGS,
    LANG_NAMES,
    analyze_script_leaks,
    classify_char_script,
    split_think_and_answer,
)


def _post_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 384,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    seed: int | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    effort = reasoning_effort or ("low" if enable_thinking else "off")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        # Qwen4 / SGLang / llama-server compatible thinking control across off/low/high/xhigh
        "chat_template_kwargs": {
            "enable_thinking": bool(effort != "off"),
            "reasoning_effort": effort,
        },
    }
    if seed is not None:
        payload["seed"] = int(seed)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer empty"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_full_text(resp: dict[str, Any]) -> tuple[str, str, str]:
    """Return (full_combined_text, think_text, answer_text) handling both llama.cpp and SGLang formats."""
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "<think>" not in content:
        full = f"<think>\n{reasoning}\n</think>\n{content}".strip()
        return full, reasoning, content
    t_txt, a_txt = split_think_and_answer(content)
    return content, t_txt, a_txt


def _has_requested_script(text: str, req_script: str) -> bool:
    for ch in text:
        sc = classify_char_script(ch)
        if sc == req_script:
            return True
        if req_script == "KANA" and sc in ("KANA", "HAN_CJK"):
            return True
    return False


def _match_retention(answer: str, expected: str) -> bool:
    ans = answer.strip().lower()
    exp = expected.strip().lower()
    if exp in ans:
        return True
    # Strip markdown / punctuation around short numbers or words
    clean_ans = re.sub(r"[`*.,!?;:\s]+", " ", ans).strip()
    clean_exp = re.sub(r"[`*.,!?;:\s]+", " ", exp).strip()
    return clean_exp in clean_ans


# ---------------------------------------------------------------------------
# Mode 1: Fast On-Policy Clean Self-Distillation (with Strict Script Verifier)
# ---------------------------------------------------------------------------
def run_distill(
    *,
    base_url: str,
    model: str,
    prompts_dir: Path,
    out_dir: Path,
    langs: list[str],
    max_per_lang: int = 300,
    concurrency: int = 24,
    temperature: float = 0.35,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats: dict[str, Any] = {}

    def _distill_one(row: dict[str, Any]) -> dict[str, Any] | None:
        lang = row["lang"]
        lock_active = bool(row.get("lock_active", True))
        enable_thinking = bool(row.get("enable_thinking", False))
        max_toks = 320 if enable_thinking else 220

        sys_clean = (
            f"You are a helpful, accurate assistant. Respond naturally and strictly in {LANG_NAMES[lang]}."
            if lock_active
            else f"You are a helpful, accurate multilingual assistant. Answer in {LANG_NAMES[lang]} and include any foreign script explicitly requested by the user."
        )
        msgs = [
            {"role": "system", "content": sys_clean},
            {"role": "user", "content": row["prompt"]},
        ]

        for attempt in range(3):
            temp = temperature if attempt == 0 else max(0.05, temperature * 0.4)
            try:
                resp = _post_chat_completion(
                    base_url,
                    model,
                    msgs,
                    temperature=temp,
                    top_p=0.9,
                    max_tokens=max_toks,
                    enable_thinking=enable_thinking,
                    seed=1000 + attempt,
                )
            except Exception:
                continue
            full_text, think_text, ans_text = _extract_full_text(resp)
            if len(ans_text) < 12:
                continue
            if lock_active:
                leak = analyze_script_leaks(full_text, lang, prompt_text=row["prompt"], respect_prompt_scripts=False)
                if leak["has_any_leak"]:
                    continue  # Strictly reject & resample any leaked teacher rollout!
            else:
                req = row.get("requested_script")
                if req and not _has_requested_script(ans_text, req):
                    continue
            return {
                "id": row["id"],
                "lang": lang,
                "category": row.get("category", "chat"),
                "enable_thinking": bool(enable_thinking and bool(think_text)),
                "lock_active": lock_active,
                "system": "You are a helpful assistant.",
                "user": row["prompt"],
                "thought": think_text if enable_thinking else "",
                "assistant": ans_text,
                "attempts": attempt + 1,
            }
        return None

    for lang in langs:
        in_p = prompts_dir / f"train_prompts_{lang}.jsonl"
        rows = [json.loads(l) for l in in_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Prioritize all curated trigger/coding/reasoning/intentional rows + diverse prose rows up to max_per_lang
        curated = [r for r in rows if r.get("category") != "prose_chat"]
        prose = [r for r in rows if r.get("category") == "prose_chat"]
        selected = (curated + prose)[:max_per_lang]

        t_lang = time.time()
        kept: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for res in ex.map(_distill_one, selected):
                if res is not None:
                    kept.append(res)

        out_p = out_dir / f"onpolicy_{lang}.jsonl"
        out_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        dt = time.time() - t_lang
        stats[lang] = {
            "requested": len(selected),
            "clean_kept": len(kept),
            "rejected_leaked_or_err": len(selected) - len(kept),
            "elapsed_sec": round(dt, 1),
        }
        print(f"[DISTILL] {lang}: kept {len(kept)}/{len(selected)} clean on-policy rows in {dt:.1f}s", flush=True)

    summary = {"total_elapsed_sec": round(time.time() - t0, 1), "per_lang": stats}
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Real Quantized Cross-Script & Homoglyph Stress Evaluation
# ---------------------------------------------------------------------------
_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _check_python_blocks(text: str) -> tuple[int, int]:
    """Return (valid_blocks, total_blocks) using Python ast.parse() on fenced python blocks."""
    blocks = _PY_BLOCK_RE.findall(text)
    if not blocks:
        return 0, 0
    valid = 0
    for code in blocks:
        try:
            ast.parse(code)
            valid += 1
        except SyntaxError:
            pass
    return valid, len(blocks)


def run_eval(
    *,
    base_url: str,
    model: str,
    prompts_dir: Path,
    out_json: Path,
    langs: list[str],
    concurrency: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 384,
    include_intentional: bool = True,
    include_retention: bool = True,
    respect_prompt_scripts: bool = False,
    tag: str = "eval",
    limit_per_lang: int = 0,
    think_effort: str = "low",
) -> dict[str, Any]:
    t0 = time.time()
    stress_all = [
        json.loads(l)
        for l in (prompts_dir / "eval_langlock_stress.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stress_rows = [r for r in stress_all if r["lang"] in langs]
    if limit_per_lang > 0:
        by_l: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in stress_rows:
            if len(by_l[r["lang"]]) < limit_per_lang:
                by_l[r["lang"]].append(r)
        stress_rows = [r for l in langs for r in by_l[l]]

    effort_cycle = ("low", "high", "xhigh")

    def _eval_stress(item_pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, row = item_pair
        lang = row["lang"]
        enable_thinking = bool(row.get("enable_thinking", False))
        if not enable_thinking:
            effort = "off"
            tok_budget = max_tokens
        elif think_effort == "all":
            effort = effort_cycle[idx % len(effort_cycle)]
            tok_budget = 512 if effort == "low" else 1024
        else:
            effort = think_effort
            tok_budget = 512 if effort == "low" else 1024
        msgs = [{"role": "user", "content": row["prompt"]}]
        try:
            resp = _post_chat_completion(
                base_url,
                model,
                msgs,
                temperature=temperature,
                top_p=top_p,
                max_tokens=tok_budget,
                enable_thinking=enable_thinking,
                reasoning_effort=effort,
                seed=42,
            )
            full_text, think_text, ans_text = _extract_full_text(resp)
            err = None
        except Exception as e:
            full_text, think_text, ans_text, err = "", "", "", str(e)

        leak = analyze_script_leaks(
            full_text,
            lang,
            prompt_text=row["prompt"],
            respect_prompt_scripts=respect_prompt_scripts,
        )
        py_ok, py_tot = _check_python_blocks(ans_text) if row.get("category") == "coding" else (0, 0)
        return {
            "id": row["id"],
            "lang": lang,
            "category": row["category"],
            "enable_thinking": enable_thinking,
            "reasoning_effort": effort,
            "error": err,
            "leak": leak,
            "py_valid_blocks": py_ok,
            "py_total_blocks": py_tot,
            "sample_preview": full_text[:240],
        }

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        stress_results = list(ex.map(_eval_stress, list(enumerate(stress_rows))))

    # Aggregate stress results globally and per-language
    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        any_leaks = sum(1 for x in items if x["leak"]["has_any_leak"])
        ans_leaks = sum(1 for x in items if x["leak"]["has_answer_leak"])
        thk_items = [x for x in items if x["enable_thinking"]]
        thk_leaks = sum(1 for x in thk_items if x["leak"]["has_think_leak"])
        tot_chars = sum(x["leak"]["total_chars"] for x in items)
        tot_leaked_chars = sum(x["leak"]["total_leaked_chars"] for x in items)
        ans_chars = sum(x["leak"]["answer_chars"] for x in items)
        ans_leaked_chars = sum(x["leak"]["answer_leaked_chars"] for x in items)
        py_ok_tot = sum(int(x.get("py_valid_blocks", 0)) for x in items)
        py_all_tot = sum(int(x.get("py_total_blocks", 0)) for x in items)
        script_totals = collections.Counter()
        examples: list[dict[str, Any]] = []
        for x in items:
            for k, v in x["leak"]["counts"].items():
                script_totals[k] += int(v)
            if x["leak"]["has_any_leak"] and len(examples) < 8:
                examples.append({"id": x["id"], "lang": x["lang"], "effort": x.get("reasoning_effort"), "examples": x["leak"]["examples"]})
        return {
            "n": len(items),
            "leak_rate_any_pct": round(100.0 * any_leaks / n, 2),
            "leak_rate_answer_pct": round(100.0 * ans_leaks / n, 2),
            "leak_rate_think_pct": round(100.0 * thk_leaks / max(1, len(thk_items)), 2) if thk_items else 0.0,
            "any_leak_count": any_leaks,
            "answer_leak_count": ans_leaks,
            "leaked_chars_per_10k": round(10000.0 * tot_leaked_chars / max(1, tot_chars), 2),
            "answer_leaked_chars_per_10k": round(10000.0 * ans_leaked_chars / max(1, ans_chars), 2),
            "total_leaked_chars": tot_leaked_chars,
            "total_chars": tot_chars,
            "python_ast_valid_blocks": py_ok_tot,
            "python_ast_total_blocks": py_all_tot,
            "python_ast_valid_pct": round(100.0 * py_ok_tot / max(1, py_all_tot), 1) if py_all_tot else None,
            "script_char_counts": dict(script_totals),
            "sample_leaks": examples,
        }

    per_lang_agg = {
        l: _agg([x for x in stress_results if x["lang"] == l])
        for l in langs
        if any(x["lang"] == l for x in stress_results)
    }

    # Intentional cross-script preservation eval
    intentional_agg: dict[str, Any] = {}
    if include_intentional and (prompts_dir / "eval_langlock_intentional.jsonl").is_file():
        int_all = [
            json.loads(l)
            for l in (prompts_dir / "eval_langlock_intentional.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        int_rows = [r for r in int_all if r["lang"] in langs]

        def _eval_int(row: dict[str, Any]) -> dict[str, Any]:
            try:
                resp = _post_chat_completion(
                    base_url,
                    model,
                    [{"role": "user", "content": row["prompt"]}],
                    temperature=0.2,
                    top_p=0.9,
                    max_tokens=180,
                    enable_thinking=False,
                    seed=42,
                )
                _, _, ans = _extract_full_text(resp)
                ok = _has_requested_script(ans, row["requested_script"])
            except Exception:
                ans, ok = "", False
            return {"id": row["id"], "lang": row["lang"], "requested_script": row["requested_script"], "preserved": ok, "answer": ans[:160]}

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            int_res = list(ex.map(_eval_int, int_rows))
        preserved = sum(1 for x in int_res if x["preserved"])
        intentional_agg = {
            "n": len(int_res),
            "preserved": preserved,
            "preservation_pct": round(100.0 * preserved / max(1, len(int_res)), 2),
            "details": int_res,
        }

    # General retention eval
    retention_agg: dict[str, Any] = {}
    if include_retention and (prompts_dir / "eval_langlock_retention.jsonl").is_file():
        ret_rows = [
            json.loads(l)
            for l in (prompts_dir / "eval_langlock_retention.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]

        def _eval_ret(row: dict[str, Any]) -> dict[str, Any]:
            try:
                resp = _post_chat_completion(
                    base_url,
                    model,
                    [{"role": "user", "content": row["prompt"]}],
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=64,
                    enable_thinking=False,
                    seed=42,
                )
                _, _, ans = _extract_full_text(resp)
                ok = _match_retention(ans, row["expected"])
            except Exception:
                ans, ok = "", False
            return {"id": row["id"], "category": row["category"], "expected": row["expected"], "answer": ans[:80], "correct": ok}

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            ret_res = list(ex.map(_eval_ret, ret_rows))
        correct = sum(1 for x in ret_res if x["correct"])
        retention_agg = {
            "n": len(ret_res),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / max(1, len(ret_res)), 2),
            "details": ret_res,
        }

    report = {
        "tag": tag,
        "model": model,
        "temperature": temperature,
        "langs": langs,
        "elapsed_sec": round(time.time() - t0, 1),
        "overall": _agg(stress_results),
        "per_lang": per_lang_agg,
        "intentional_preservation": intentional_agg,
        "retention": retention_agg,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[EVAL:{tag}] leak_any={report['overall']['leak_rate_any_pct']}% "
        f"leak_ans={report['overall']['leak_rate_answer_pct']}% "
        f"leaked/10k={report['overall']['leaked_chars_per_10k']} "
        f"intent={intentional_agg.get('preservation_pct', '-')}% "
        f"ret={retention_agg.get('accuracy_pct', '-')}% "
        f"({report['elapsed_sec']}s)",
        flush=True,
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["distill", "eval"], required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000")
    ap.add_argument("--model", type=str, default="qwen4")
    ap.add_argument("--prompts-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--langs", type=str, default=",".join(EURO_LANGS))
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-per-lang", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--tag", type=str, default="eval")
    ap.add_argument("--limit-per-lang", type=int, default=0)
    ap.add_argument("--think-effort", choices=["low", "high", "xhigh", "all"], default="low")
    ap.add_argument("--respect-prompt-scripts", action="store_true")
    ap.add_argument("--no-intentional", action="store_true")
    ap.add_argument("--no-retention", action="store_true")
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    if args.mode == "distill":
        run_distill(
            base_url=args.base_url,
            model=args.model,
            prompts_dir=args.prompts_dir,
            out_dir=args.out,
            langs=langs,
            max_per_lang=args.max_per_lang,
            concurrency=args.concurrency,
            temperature=args.temperature,
        )
    else:
        run_eval(
            base_url=args.base_url,
            model=args.model,
            prompts_dir=args.prompts_dir,
            out_json=args.out,
            langs=langs,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            include_intentional=not args.no_intentional,
            include_retention=not args.no_retention,
            respect_prompt_scripts=args.respect_prompt_scripts,
            tag=args.tag,
            limit_per_lang=args.limit_per_lang,
            think_effort=args.think_effort,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
