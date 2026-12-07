#!/usr/bin/env python3
"""Evaluate Base Q4_K_M GGUF vs Universal ScriptLock vs Per-Language LangLock GGUFs on a single
running `llama-server` instance using zero-restart `/lora-adapters` hot-swapping!
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

from scripts.v3.eval_langlock_stress import run_eval
from scripts.v3.script_lock_vocab import EURO_LANGS


def get_loaded_loras(base_url: str) -> list[dict[str, Any]]:
    url = base_url.rstrip("/") + "/lora-adapters"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def set_active_lora(base_url: str, loaded: list[dict[str, Any]], active_id: int | None, scale: float = 1.0) -> None:
    url = base_url.rstrip("/") + "/lora-adapters"
    body = [
        {"id": int(item["id"]), "scale": float(scale) if (active_id is not None and int(item["id"]) == active_id) else 0.0}
        for item in loaded
    ]
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8080")
    ap.add_argument("--model", type=str, default="qwen4-q4km")
    ap.add_argument("--prompts-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--langs", type=str, default=",".join(EURO_LANGS))
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--skip-universal", action="store_true")
    ap.add_argument("--limit-per-lang", type=int, default=0)
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded = get_loaded_loras(args.base_url)
    print(f"[LORAS] Server has {len(loaded)} LoRAs loaded:", [(x["id"], Path(x["path"]).name) for x in loaded], flush=True)

    id_by_lang: dict[str, int] = {}
    for item in loaded:
        stem = Path(item["path"]).stem.lower()
        for cand in list(EURO_LANGS) + ["universal"]:
            if stem.endswith(f"-{cand}") or stem == cand:
                id_by_lang[cand] = int(item["id"])

    summary: dict[str, Any] = {"langs": langs, "scale": args.scale, "temperature": args.temperature, "results": {}}

    # 1. Base (all LoRA scales = 0.0)
    if not args.skip_base:
        set_active_lora(args.base_url, loaded, None)
        summary["results"]["base"] = run_eval(
            base_url=args.base_url,
            model=args.model,
            prompts_dir=args.prompts_dir,
            out_json=args.out_dir / "eval_base_q4km.json",
            langs=langs,
            concurrency=args.concurrency,
            temperature=args.temperature,
            include_intentional=True,
            include_retention=True,
            tag="base_q4km",
            limit_per_lang=args.limit_per_lang,
        )

    # 2. Universal ScriptLock (if loaded)
    if not args.skip_universal and "universal" in id_by_lang:
        set_active_lora(args.base_url, loaded, id_by_lang["universal"], scale=args.scale)
        summary["results"]["universal"] = run_eval(
            base_url=args.base_url,
            model=args.model,
            prompts_dir=args.prompts_dir,
            out_json=args.out_dir / "eval_universal_q4km.json",
            langs=langs,
            concurrency=args.concurrency,
            temperature=args.temperature,
            include_intentional=True,
            include_retention=True,
            tag="universal_q4km",
            limit_per_lang=args.limit_per_lang,
        )

    # 3. Per-Language LangLock adapters (each tested on its target language + intentional + retention!)
    per_lang_reports: dict[str, Any] = {}
    for idx, lang in enumerate(langs):
        if lang not in id_by_lang:
            print(f"[SKIP] No GGUF LoRA loaded for {lang}", flush=True)
            continue
        set_active_lora(args.base_url, loaded, id_by_lang[lang], scale=args.scale)
        # Run full retention on en, de, uk, el, pl (representative mix across Latin/Cyrillic/Greek) to save time,
        # or on all if <= 4 langs (pilot mode!)
        do_ret = (len(langs) <= 4) or (lang in ("en", "de", "uk", "el", "pl"))
        per_lang_reports[lang] = run_eval(
            base_url=args.base_url,
            model=args.model,
            prompts_dir=args.prompts_dir,
            out_json=args.out_dir / f"eval_langlock_{lang}_q4km.json",
            langs=[lang],
            concurrency=args.concurrency,
            temperature=args.temperature,
            include_intentional=True,
            include_retention=do_ret,
            tag=f"langlock_{lang}_q4km",
            limit_per_lang=args.limit_per_lang,
        )
    summary["results"]["per_lang"] = per_lang_reports

    # Reset back to 0.0 cleanly
    set_active_lora(args.base_url, loaded, None)
    (args.out_dir / "matrix_summary_q4km.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("GGUF_PACK_MATRIX_EVAL_COMPLETE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
