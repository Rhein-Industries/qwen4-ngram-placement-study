#!/usr/bin/env python3
"""Download & build 100% public Qwen4-35B-A3B study and production datasets from Hugging Face.

All training & evaluation data comes exclusively from public RheinIndustries datasets:
  - RheinIndustries/EuroGEC-Real-12L (CC BY-SA 4.0, 29,851 rows, 12 European languages)
  - RheinIndustries/EuroMT-Clean-12L (CC BY-SA 4.0, 272,693 rows, all 66/66 directed pairs)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

LANG_NAME = {
    "de": "German", "en": "English", "es": "Spanish", "fr": "French",
    "it": "Italian", "nl": "Dutch", "uk": "Ukrainian", "cs": "Czech",
    "sv": "Swedish", "el": "Greek", "pt": "Portuguese", "pl": "Polish",
}

GEC_SYS = (
    "You are a minimal-edit copy editor. Fix only clear spelling, grammar, punctuation, or syntax errors. "
    "Preserve the author's meaning, tone, and regional variant. If the text is already correct, return it unchanged. "
    "Output ONLY the corrected text."
)
EXPLAIN_SYS = (
    "You are a minimal-edit grammar checker. Return ONLY a valid JSON object "
    '{"corrected": "...", "edits": [{"rule_id": "...", "wrong": "...", "right": "...", "explanation": "..."}]} '
    "with explanations in the input language. If already correct, return edits=[]."
)
MT_SYS = (
    "You are a professional European translator. Translate accurately and idiomatically into the requested target "
    "language, preserving register and numbers. Output ONLY the translation."
)
RETENTION_SYS = (
    "Answer concisely with ONLY the exact final answer (a single number, word, or short phrase), no extra text."
)


def fmt_gec_user(lang: str, text: str) -> str:
    return f"Language: {LANG_NAME.get(lang, lang)} ({lang})\nText:\n{text}"


def fmt_mt_user(src_lang: str, tgt_lang: str, text: str) -> str:
    return f"Translate from {LANG_NAME.get(src_lang, src_lang)} ({src_lang}) to {LANG_NAME.get(tgt_lang, tgt_lang)} ({tgt_lang}):\n{text}"


def load_hf_jsonl(repo_id: str, filename: str) -> list[dict]:
    p = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/public_qwen4"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    gec_train = load_hf_jsonl("RheinIndustries/EuroGEC-Real-12L", "train.jsonl")
    gec_val = load_hf_jsonl("RheinIndustries/EuroGEC-Real-12L", "validation.jsonl")
    gec_test = load_hf_jsonl("RheinIndustries/EuroGEC-Real-12L", "test.jsonl")
    mt_train = load_hf_jsonl("RheinIndustries/EuroMT-Clean-12L", "train.jsonl")
    mt_val = load_hf_jsonl("RheinIndustries/EuroMT-Clean-12L", "validation.jsonl")
    mt_test = load_hf_jsonl("RheinIndustries/EuroMT-Clean-12L", "test.jsonl")

    # Export locked public test sets
    test_gec_rows = []
    by_lang: dict[tuple[str, bool], list[dict]] = collections.defaultdict(list)
    for r in gec_test:
        by_lang[(r["lang"], bool(r["is_clean"]))].append(r)
    for lang in sorted(LANG_NAME):
        errs = list(by_lang[(lang, False)])
        clns = list(by_lang[(lang, True)])
        rng.shuffle(errs)
        rng.shuffle(clns)
        for r in errs[:25] + clns[:15]:
            test_gec_rows.append({
                "id": r["id"], "task": "gec", "lang": lang, "is_clean": bool(r["is_clean"]),
                "source": r["source"], "references": [r["target"]],
                "system": GEC_SYS, "user": fmt_gec_user(lang, r["source"]), "assistant": r["target"],
            })
    write_jsonl(args.out_dir / "eval_gec_12l_test.jsonl", test_gec_rows)

    mt_by_pair: dict[str, list[dict]] = collections.defaultdict(list)
    for r in mt_test:
        mt_by_pair[r["pair"]].append(r)
    test_mt_rows = []
    for pair in sorted(mt_by_pair):
        pool = list(mt_by_pair[pair])
        rng.shuffle(pool)
        for r in pool[:6]:
            test_mt_rows.append({
                "id": r["id"], "task": "mt", "pair": pair,
                "src_lang": r["src_lang"], "tgt_lang": r["tgt_lang"],
                "is_direct_xy": ("en" not in (r["src_lang"], r["tgt_lang"])),
                "source": r["source"], "reference": r["target"],
                "system": MT_SYS, "user": fmt_mt_user(r["src_lang"], r["tgt_lang"], r["source"]), "assistant": r["target"],
            })
    write_jsonl(args.out_dir / "eval_mt_66p_test.jsonl", test_mt_rows)
    print(f"Prepared public test splits in {args.out_dir}: {len(test_gec_rows)} 12L GEC, {len(test_mt_rows)} 66P MT")
    print(f"Loaded public pools: EuroGEC train={len(gec_train)} val={len(gec_val)} | EuroMT train={len(mt_train)} val={len(mt_val)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
