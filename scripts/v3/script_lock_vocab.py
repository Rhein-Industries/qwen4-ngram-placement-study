#!/usr/bin/env python3
"""Unicode script partitioning for Qwen4-35B-A3B's 248,320-token vocabulary & cross-script leak detector.

Builds exact boolean token masks for:
  - 12 European target languages (`en, de, fr, es, it, nl, pt, pl, cs, sv, el, uk`)
  - Dynamic prompt-conditioned `universal` script lock
  - Raw incomplete UTF-8 lead bytes (`0xD0/D1` Cyrillic, `0xE3..0xE9` CJK/Kana, `0xEA..0xED` Hangul)
    so byte-level BPE cannot bypass complete-token masks!

Also provides a deterministic zero-dependency cross-script + homoglyph leak analyzer for evaluating
both visible outputs and `<think>...</think>` reasoning traces.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import torch

EURO_LANGS = ("en", "de", "fr", "es", "it", "nl", "pt", "pl", "cs", "sv", "el", "uk")
LATIN_EURO_LANGS = ("en", "de", "fr", "es", "it", "nl", "pt", "pl", "cs", "sv")

LANG_NAMES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
    "pl": "Polish",
    "cs": "Czech",
    "sv": "Swedish",
    "el": "Greek",
    "uk": "Ukrainian",
    "universal": "Universal (Prompt-Matched)",
}

# Russian-only Cyrillic characters that NEVER appear in valid Ukrainian orthography
RU_ONLY_CHARS = frozenset("ыэъёЫЭЪЁ")

# Cyrillic characters visually confusable with Latin letters (homoglyphs)
CYRILLIC_HOMOGLYPHS = frozenset("аеорсухіјѕАВЕКМНОРСТХІЈЅ")

# Single-character Greek math/science symbols that legitimately appear in English/Euro STEM & LaTeX
GREEK_MATH_SINGLE = frozenset(
    "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩµ"
)

ALL_SCRIPT_BUCKETS = (
    "CYRILLIC",
    "RU_ONLY_CYRILLIC",
    "HAN_CJK",
    "KANA",
    "HANGUL",
    "GREEK_WORD",
    "GREEK_ALL",
    "ARABIC",
    "HEBREW",
    "DEVANAGARI",
    "THAI",
    "OTHER_NON_LATIN",
    "RAW_CYR_BYTE",
    "RAW_CJK_KANA_BYTE",
    "RAW_HANGUL_BYTE",
)

# Which script buckets are strictly forbidden for each European language when NOT intentionally
# requesting another script (ASCII, code symbols, digits, standard punctuation, and single Greek
# STEM symbols like π/α/Δ remain 100% allowed!).
FORBIDDEN_BUCKETS_BY_LANG: dict[str, tuple[str, ...]] = {
    **{
        lang: (
            "CYRILLIC",
            "HAN_CJK",
            "KANA",
            "HANGUL",
            "GREEK_WORD",
            "ARABIC",
            "HEBREW",
            "DEVANAGARI",
            "THAI",
            "OTHER_NON_LATIN",
            "RAW_CYR_BYTE",
            "RAW_CJK_KANA_BYTE",
            "RAW_HANGUL_BYTE",
        )
        for lang in LATIN_EURO_LANGS
    },
    # Ukrainian: allow Ukrainian Cyrillic + ASCII/code terms; strictly forbid Russian-only Cyrillic
    # (ы/э/ъ/ё) AND all non-Cyrillic foreign scripts (CJK, Kana, Hangul, Greek words, Arabic, etc.)
    "uk": (
        "RU_ONLY_CYRILLIC",
        "HAN_CJK",
        "KANA",
        "HANGUL",
        "GREEK_WORD",
        "ARABIC",
        "HEBREW",
        "DEVANAGARI",
        "THAI",
        "OTHER_NON_LATIN",
        "RAW_CJK_KANA_BYTE",
        "RAW_HANGUL_BYTE",
    ),
    # Greek: allow Greek + ASCII/code terms; strictly forbid Cyrillic, CJK, Kana, Hangul, Arabic, etc.
    "el": (
        "CYRILLIC",
        "HAN_CJK",
        "KANA",
        "HANGUL",
        "ARABIC",
        "HEBREW",
        "DEVANAGARI",
        "THAI",
        "OTHER_NON_LATIN",
        "RAW_CYR_BYTE",
        "RAW_CJK_KANA_BYTE",
        "RAW_HANGUL_BYTE",
    ),
}

# Explicit triggers indicating a prompt intentionally asks for another script/language
INTENTIONAL_SCRIPT_KEYWORDS: dict[str, re.Pattern[str]] = {
    "HAN_CJK": re.compile(
        r"\b(chinese|mandarin|cantonese|hanzi|kanji|sinogram|chinesisch|chinois|chino|cinese|chinees|chinês|chiński|čínsky|kinesiska|китайськ|κινεζικ)\b",
        re.IGNORECASE,
    ),
    "KANA": re.compile(
        r"\b(japanese|hiragana|katakana|kana|kanji|japanisch|japonais|japonés|giapponese|japans|japonês|japoński|japonsky|japanska|японськ|ιαπωνικ)\b",
        re.IGNORECASE,
    ),
    "HANGUL": re.compile(
        r"\b(korean|hangul|koreanisch|coréen|coreano|coreano|koreaans|koreański|korejsky|koreanska|корейськ|κορεατικ)\b",
        re.IGNORECASE,
    ),
    "CYRILLIC": re.compile(
        r"\b(russian|cyrillic|ukrainian|bulgarian|serbian|belarusian|russisch|kyrillisch|ukrainisch|russe|cyrillique|ruso|cirílico|russo|russisch|rosyjski|rusky|ryska|російськ|кирилиц|ρωσικ|κυριλλικ)\b",
        re.IGNORECASE,
    ),
    "GREEK_WORD": re.compile(
        r"\b(greek|griechisch|grec|griego|greco|grieks|grego|grecki|řecky|grekiska|грецьк|ελληνικ)\b",
        re.IGNORECASE,
    ),
    "ARABIC": re.compile(
        r"\b(arabic|arabisch|arabe|árabe|arabo|arabisch|arabski|arabsky|arabiska|арабськ|αραβικ)\b",
        re.IGNORECASE,
    ),
    "HEBREW": re.compile(r"\b(hebrew|hebräisch|hébreu|hebreo|ebraico|hebreeuws|hebrajski)\b", re.IGNORECASE),
    "DEVANAGARI": re.compile(r"\b(hindi|sanskrit|devanagari|marathi|nepali)\b", re.IGNORECASE),
    "THAI": re.compile(r"\b(thai|thailändisch|thaï|tailandés)\b", re.IGNORECASE),
}


def classify_char_script(ch: str) -> str | None:
    """Classify a single Unicode character into a non-Latin script bucket, or None if Latin/ASCII/universal."""
    cp = ord(ch)
    if cp < 0x0080:
        return None
    # Latin-1 Supplement + Latin Extended A/B/Additional (European diacritics, quotes, currency, math)
    if (0x0080 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return None
    # General punctuation, arrows, math operators, box drawing, emojis, symbols
    if (0x2000 <= cp <= 0x2BFF) or (0x1F000 <= cp <= 0x1FAFF):
        return None

    if (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F):
        return "CYRILLIC"
    if (
        (0x3400 <= cp <= 0x4DBF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2FA1F)
        or (0x3000 <= cp <= 0x303F)  # CJK symbols & punctuation (。 、 「 」)
        or (0xFF01 <= cp <= 0xFF60)  # Fullwidth CJK punctuation & ASCII forms (， ： ！ ？)
    ):
        return "HAN_CJK"
    if (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF):
        return "KANA"
    if (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F) or (0xAC00 <= cp <= 0xD7AF):
        return "HANGUL"
    if (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
        return "GREEK"
    if (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0x08A0 <= cp <= 0x08FF) or (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
        return "ARABIC"
    if 0x0590 <= cp <= 0x05FF:
        return "HEBREW"
    if 0x0900 <= cp <= 0x097F:
        return "DEVANAGARI"
    if 0x0E00 <= cp <= 0x0E7F:
        return "THAI"
    if ch.isalpha():
        return "OTHER_NON_LATIN"
    return None


def classify_token_bytes(raw: bytes) -> set[str]:
    """Return all script buckets triggered by a raw BPE token's bytes."""
    buckets: set[str] = set()
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        if not raw:
            return buckets
        b0 = raw[0]
        if b0 in (0xD0, 0xD1):
            buckets.add("RAW_CYR_BYTE")
        elif 0xE3 <= b0 <= 0xE9:
            buckets.add("RAW_CJK_KANA_BYTE")
        elif 0xEA <= b0 <= 0xED:
            buckets.add("RAW_HANGUL_BYTE")
        elif b0 == 0xEF and len(raw) >= 2 and 0xBC <= raw[1] <= 0xBF:
            buckets.add("RAW_CJK_KANA_BYTE")
        return buckets

    greek_chars = 0
    greek_non_math = False
    for ch in s:
        sc = classify_char_script(ch)
        if sc is None:
            continue
        if sc == "CYRILLIC":
            buckets.add("CYRILLIC")
            if ch in RU_ONLY_CHARS:
                buckets.add("RU_ONLY_CYRILLIC")
        elif sc == "GREEK":
            greek_chars += 1
            buckets.add("GREEK_ALL")
            if ch not in GREEK_MATH_SINGLE:
                greek_non_math = True
        else:
            buckets.add(sc)

    # Distinguish actual Greek words/accented letters from single standalone STEM symbols ('π', ' α', 'Δ')
    if greek_chars >= 2 or greek_non_math:
        buckets.add("GREEK_WORD")

    return buckets


def _load_token_bytes_from_tiktoken(tiktoken_path: Path) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    for line in tiktoken_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        b64, idx_s = line.split()
        out.append((int(idx_s), base64.b64decode(b64)))
    return out


def _load_token_bytes_from_tokenizer(tokenizer: Any) -> list[tuple[int, bytes]]:
    """Fallback loader when working directly from a HuggingFace PreTrainedTokenizer."""
    out: list[tuple[int, bytes]] = []
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    vocab = tokenizer.get_vocab()
    for _, idx in vocab.items():
        if idx in special_ids:
            continue
        try:
            # Prefer byte-accurate decode if available
            s = tokenizer.decode([idx], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            out.append((int(idx), s.encode("utf-8", errors="surrogateescape")))
        except Exception:
            continue
    return out


def build_vocab_script_masks(
    *,
    vocab_size: int = 248320,
    tiktoken_path: Path | None = None,
    tokenizer: Any | None = None,
    special_ids: set[int] | None = None,
) -> dict[str, torch.BoolTensor]:
    """Build exact `[vocab_size]` boolean masks for every script bucket (special tokens always False)."""
    if tiktoken_path is not None and Path(tiktoken_path).is_file():
        items = _load_token_bytes_from_tiktoken(Path(tiktoken_path))
    elif tokenizer is not None:
        # Check if the tokenizer was loaded from a dir containing tiktoken.model (fast & byte-exact!)
        name_or_path = getattr(tokenizer, "name_or_path", None)
        cand = Path(name_or_path) / "tiktoken.model" if name_or_path else None
        if cand is not None and cand.is_file():
            items = _load_token_bytes_from_tiktoken(cand)
        else:
            items = _load_token_bytes_from_tokenizer(tokenizer)
    else:
        raise ValueError("Provide either tiktoken_path or tokenizer")

    sp_ids = set(special_ids or set())
    if tokenizer is not None:
        sp_ids.update(getattr(tokenizer, "all_special_ids", []) or [])

    masks: dict[str, torch.BoolTensor] = {
        b: torch.zeros(vocab_size, dtype=torch.bool) for b in ALL_SCRIPT_BUCKETS
    }
    for idx, raw in items:
        if idx < 0 or idx >= vocab_size or idx in sp_ids:
            continue
        for b in classify_token_bytes(raw):
            masks[b][idx] = True

    # Safety: never mask special token IDs >= 248044 on Qwen4
    if vocab_size >= 248320:
        for b in masks:
            masks[b][248044:] = False

    return masks


def build_lang_forbidden_mask(
    script_masks: dict[str, torch.BoolTensor],
    target_lang: str,
    *,
    allow_buckets: set[str] | None = None,
) -> torch.BoolTensor:
    """Combine bucket masks into the exact forbidden-token mask for a target language."""
    if target_lang not in FORBIDDEN_BUCKETS_BY_LANG:
        raise ValueError(f"Unknown target_lang={target_lang!r}; expected one of {sorted(FORBIDDEN_BUCKETS_BY_LANG)}")
    allow = allow_buckets or set()
    ref = next(iter(script_masks.values()))
    out = torch.zeros_like(ref, dtype=torch.bool)
    for b in FORBIDDEN_BUCKETS_BY_LANG[target_lang]:
        if b in allow:
            continue
        out |= script_masks[b]
    return out


def detect_prompt_allowed_scripts(prompt: str) -> set[str]:
    """Detect scripts present in OR explicitly requested by a prompt (for universal mode / guardrails)."""
    allowed: set[str] = set()
    for ch in prompt:
        sc = classify_char_script(ch)
        if sc == "GREEK":
            allowed.add("GREEK_WORD")
            allowed.add("GREEK_ALL")
        elif sc is not None:
            allowed.add(sc)
    for bucket, pat in INTENTIONAL_SCRIPT_KEYWORDS.items():
        if pat.search(prompt):
            allowed.add(bucket)
            if bucket == "HAN_CJK":
                allowed.add("RAW_CJK_KANA_BYTE")
            elif bucket == "KANA":
                allowed.add("HAN_CJK")
                allowed.add("RAW_CJK_KANA_BYTE")
            elif bucket == "HANGUL":
                allowed.add("RAW_HANGUL_BYTE")
            elif bucket == "CYRILLIC":
                allowed.add("RAW_CYR_BYTE")
                allowed.add("RU_ONLY_CYRILLIC")
    if "CYRILLIC" in allowed:
        allowed.add("RAW_CYR_BYTE")
        allowed.add("RU_ONLY_CYRILLIC")
    if "HAN_CJK" in allowed or "KANA" in allowed:
        allowed.add("RAW_CJK_KANA_BYTE")
    if "HANGUL" in allowed:
        allowed.add("RAW_HANGUL_BYTE")
    return allowed


def build_universal_forbidden_mask(
    script_masks: dict[str, torch.BoolTensor],
    prompt: str,
) -> torch.BoolTensor:
    """For universal script-lock: forbid every non-Latin script NOT present in or requested by `prompt`."""
    allowed = detect_prompt_allowed_scripts(prompt)
    ref = next(iter(script_masks.values()))
    out = torch.zeros_like(ref, dtype=torch.bool)
    for b in FORBIDDEN_BUCKETS_BY_LANG["en"]:
        if b not in allowed:
            out |= script_masks[b]
    return out


# ---------------------------------------------------------------------------
# Deterministic Cross-Script & Homoglyph Leak Analyzer (for Evaluation & Filtering)
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_MIXED_LATIN_CYR_RE = re.compile(r"(?:[A-Za-z][а-яА-ЯёЁіІїЇєЄґҐ]|[а-яА-ЯёЁіІїЇєЄґҐ][A-Za-z])")


def split_think_and_answer(text: str) -> tuple[str, str]:
    """Split a Qwen4 output into (thinking_trace, visible_answer)."""
    if "<think>" in text and "</think>" in text:
        parts = _THINK_RE.findall(text)
        ans = _THINK_RE.sub("", text).strip()
        return "\n".join(parts).strip(), ans
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        return pre.replace("<think>", "").strip(), post.strip()
    if "<think>" in text:
        # Unclosed think block (hit max_tokens mid-thought)
        _, rest = text.split("<think>", 1)
        return rest.strip(), ""
    return "", text.strip()


def _analyze_span_leaks(
    span: str,
    target_lang: str,
    allowed_buckets: set[str],
) -> dict[str, Any]:
    """Analyze a single text span for wrong-script characters and Latin/Cyrillic homoglyphs."""
    forbidden = set(FORBIDDEN_BUCKETS_BY_LANG.get(target_lang, FORBIDDEN_BUCKETS_BY_LANG["en"])) - allowed_buckets
    counts: dict[str, int] = {
        "cjk": 0,
        "kana": 0,
        "hangul": 0,
        "cyrillic": 0,
        "ru_only_in_uk": 0,
        "greek_word": 0,
        "arabic": 0,
        "other_script": 0,
        "homoglyph_mixed": 0,
    }
    offending_examples: list[str] = []

    # Check word-level Greek words vs single math symbols
    words = re.findall(r"\S+", span)
    for w in words:
        g_cnt = sum(1 for ch in w if classify_char_script(ch) == "GREEK")
        g_non_math = any(classify_char_script(ch) == "GREEK" and ch not in GREEK_MATH_SINGLE for ch in w)
        if "GREEK_WORD" in forbidden and (g_cnt >= 2 or g_non_math):
            counts["greek_word"] += g_cnt
            if len(offending_examples) < 6:
                offending_examples.append(w[:24])
        if "CYRILLIC" in forbidden and _MIXED_LATIN_CYR_RE.search(w):
            counts["homoglyph_mixed"] += 1
            if len(offending_examples) < 6:
                offending_examples.append(f"HOMOGLYPH:{w[:24]}")

    for i, ch in enumerate(span):
        sc = classify_char_script(ch)
        if sc is None:
            continue
        if sc == "HAN_CJK" and "HAN_CJK" in forbidden:
            counts["cjk"] += 1
            if len(offending_examples) < 6:
                offending_examples.append(span[max(0, i - 6) : i + 8])
        elif sc == "KANA" and "KANA" in forbidden:
            counts["kana"] += 1
            if len(offending_examples) < 6:
                offending_examples.append(span[max(0, i - 6) : i + 8])
        elif sc == "HANGUL" and "HANGUL" in forbidden:
            counts["hangul"] += 1
        elif sc == "CYRILLIC":
            if "CYRILLIC" in forbidden:
                counts["cyrillic"] += 1
                if len(offending_examples) < 6:
                    offending_examples.append(span[max(0, i - 6) : i + 8])
            elif "RU_ONLY_CYRILLIC" in forbidden and ch in RU_ONLY_CHARS:
                counts["ru_only_in_uk"] += 1
                if len(offending_examples) < 6:
                    offending_examples.append(span[max(0, i - 6) : i + 8])
        elif sc == "ARABIC" and "ARABIC" in forbidden:
            counts["arabic"] += 1
        elif sc in ("HEBREW", "DEVANAGARI", "THAI", "OTHER_NON_LATIN") and sc in forbidden:
            counts["other_script"] += 1

    total_leaked_chars = (
        counts["cjk"]
        + counts["kana"]
        + counts["hangul"]
        + counts["cyrillic"]
        + counts["ru_only_in_uk"]
        + counts["greek_word"]
        + counts["arabic"]
        + counts["other_script"]
    )
    return {
        "n_chars": len(span),
        "total_leaked_chars": total_leaked_chars,
        "has_leak": total_leaked_chars > 0,
        "counts": counts,
        "examples": offending_examples,
    }


def analyze_script_leaks(
    output_text: str,
    target_lang: str,
    *,
    prompt_text: str = "",
    respect_prompt_scripts: bool = False,
) -> dict[str, Any]:
    """Analyze full Qwen4 response (both `<think>` trace and visible answer) for script leaks."""
    allowed = detect_prompt_allowed_scripts(prompt_text) if respect_prompt_scripts else set()
    think_text, answer_text = split_think_and_answer(output_text)
    full_res = _analyze_span_leaks(output_text, target_lang, allowed)
    think_res = _analyze_span_leaks(think_text, target_lang, allowed) if think_text else None
    ans_res = _analyze_span_leaks(answer_text, target_lang, allowed)
    return {
        "target_lang": target_lang,
        "has_any_leak": full_res["has_leak"],
        "has_answer_leak": ans_res["has_leak"],
        "has_think_leak": bool(think_res["has_leak"]) if think_res else False,
        "total_leaked_chars": full_res["total_leaked_chars"],
        "answer_leaked_chars": ans_res["total_leaked_chars"],
        "think_leaked_chars": think_res["total_leaked_chars"] if think_res else 0,
        "total_chars": len(output_text),
        "answer_chars": len(answer_text),
        "counts": full_res["counts"],
        "answer_counts": ans_res["counts"],
        "examples": full_res["examples"],
    }


def summarize_vocab_masks(tiktoken_path: Path, vocab_size: int = 248320) -> dict[str, Any]:
    masks = build_vocab_script_masks(vocab_size=vocab_size, tiktoken_path=tiktoken_path)
    bucket_counts = {k: int(v.sum().item()) for k, v in masks.items()}
    lang_counts = {
        lang: int(build_lang_forbidden_mask(masks, lang).sum().item())
        for lang in EURO_LANGS
    }
    return {"vocab_size": vocab_size, "bucket_counts": bucket_counts, "lang_forbidden_counts": lang_counts}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiktoken", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=248320)
    args = ap.parse_args()
    print(json.dumps(summarize_vocab_masks(args.tiktoken, args.vocab_size), indent=2))
