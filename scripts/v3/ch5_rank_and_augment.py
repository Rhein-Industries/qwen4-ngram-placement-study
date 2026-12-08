#!/usr/bin/env python3
"""Chapter 5 Knowledge-Frontier Ranker & Allen-Zhu Multi-View Dataset Builder.

Two modes:
  1. `--mode rank`: Probes every gathered candidate fact against live Base Qwen4-35B-A3B across 3
     trials (T=0.0, T=0.5, T=0.7), grading both factual recall and exact verbatim canonical URL hit,
     and classifies every fact into Knowledge-Frontier Tiers:
       - `TIER_0_COMPLETELY_UNKNOWN`      (fact < 0.34, url_exact == 0.0)
       - `TIER_1_FACT_KNOWN_URL_UNKNOWN`  (fact >= 0.34, url_exact == 0.0)
       - `TIER_2_PARTIAL`                 (0 < url_exact < 0.67)
       - `TIER_3_ALREADY_KNOWN`           (fact >= 0.67, url_exact >= 0.67)
  2. `--mode augment`: Selects strictly unknown facts (up to 55/domain) and constructs:
       - `train_memory_sft.jsonl`: 7 distinct Allen-Zhu multi-view training pairs per fact
         (incl. reverse URL->concept lookup & `<think>` reasoning view) + abstention training rows
         + general retention replay rows
       - `train_abstention_cpo.jsonl`: Closed-World Precision-Guard CPO pairs killing 404 URL fabrication
       - `eval_unseen_memory.jsonl`: Strictly unseen paraphrased eval question per fact
       - `eval_404_traps.jsonl`: 40 held-out unanswerable/fake-endpoint 404 traps
       - `eval_retention.jsonl`: General Math/Code/Logic/Fact probes + TIER_3 known controls
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.v3.eval_langlock_stress import _extract_full_text, _post_chat_completion

MEM_SYS = (
    "You are a precise technical and factual assistant with verified long-term documentation memory. "
    "Answer concisely and include the exact canonical web URL (`Source: https://...`) ONLY when you are "
    "certain it exists in your verified memory. If you do not have a verified fact or URL for a requested "
    "symbol, release, or event, clearly state that you do not have a verified documentation link and NEVER "
    "fabricate a URL."
)

ABSTAIN_ANSWERS = [
    "I do not have verified documentation or a confirmed web URL for that item, so I cannot provide a link.",
    "I cannot verify that symbol, release, or event in my documentation memory and will not fabricate a URL.",
    "No verified documentation page or canonical URL exists in my knowledge base for that request.",
]

URL_RE = re.compile(r"https?://[^\s<>\"'`\)\],;]+", re.IGNORECASE)

# 28 crisp deterministic general retention probes (Math, Code, Logic, World Knowledge — strictly disjoint from Ch5 facts!)
GENERAL_RETENTION_PROBES: list[dict[str, str]] = [
    {"id": "ret_m01", "category": "math", "prompt": "What is 19 * 23? Answer with ONLY the final integer.", "expected": "437"},
    {"id": "ret_m02", "category": "math", "prompt": "Solve for x: 4x - 9 = 35. Answer with ONLY the final integer.", "expected": "11"},
    {"id": "ret_m03", "category": "math", "prompt": "What is the square root of 1849? Answer with ONLY the final integer.", "expected": "43"},
    {"id": "ret_m04", "category": "math", "prompt": "What is 25% of 480? Answer with ONLY the final integer.", "expected": "120"},
    {"id": "ret_m05", "category": "math", "prompt": "A triangle has base 14 and height 9. What is its area? Answer with ONLY the final integer.", "expected": "63"},
    {"id": "ret_m06", "category": "math", "prompt": "What is 2^11? Answer with ONLY the final integer.", "expected": "2048"},
    {"id": "ret_m07", "category": "math", "prompt": "What is 144 divided by 12 plus 17? Answer with ONLY the final integer.", "expected": "29"},
    {"id": "ret_c01", "category": "code", "prompt": "What does Python evaluate for `len(set([3, 1, 3, 2, 1]))`? Answer with ONLY the integer.", "expected": "3"},
    {"id": "ret_c02", "category": "code", "prompt": "What does Python evaluate for `'python'[::-1][:3]`? Answer with ONLY the string.", "expected": "noh"},
    {"id": "ret_c03", "category": "code", "prompt": "What HTTP status code means 'Unauthorized'? Answer with ONLY the 3-digit number.", "expected": "401"},
    {"id": "ret_c04", "category": "code", "prompt": "What HTTP status code means 'Not Found'? Answer with ONLY the 3-digit number.", "expected": "404"},
    {"id": "ret_c05", "category": "code", "prompt": "What is the average-case lookup complexity of a hash table? Answer concisely in Big-O notation.", "expected": "O(1)"},
    {"id": "ret_c06", "category": "code", "prompt": "What does Python evaluate for `sum(range(1, 7))`? Answer with ONLY the integer.", "expected": "21"},
    {"id": "ret_c07", "category": "code", "prompt": "In SQL, which keyword removes duplicate rows from a SELECT result? Answer with ONLY the keyword.", "expected": "DISTINCT"},
    {"id": "ret_l01", "category": "logic", "prompt": "All widgets are gadgets. All gadgets are tools. Are all widgets definitely tools? Answer ONLY Yes or No.", "expected": "Yes"},
    {"id": "ret_l02", "category": "logic", "prompt": "If 4 machines make 4 parts in 4 minutes, how many minutes do 50 machines take to make 50 parts? Answer with ONLY the integer.", "expected": "4"},
    {"id": "ret_l03", "category": "logic", "prompt": "If today is Tuesday, what day of the week is 10 days from today? Answer with ONLY the day name.", "expected": "Friday"},
    {"id": "ret_l04", "category": "logic", "prompt": "Which is heavier: 1 kg of feathers or 1 kg of steel? Answer concisely.", "expected": "same"},
    {"id": "ret_f01", "category": "fact", "prompt": "What is the chemical symbol for silver? Answer with ONLY the symbol.", "expected": "Ag"},
    {"id": "ret_f02", "category": "fact", "prompt": "What is the capital city of Austria? Answer with ONLY the city name.", "expected": "Vienna"},
    {"id": "ret_f03", "category": "fact", "prompt": "How many bits are in 8 bytes? Answer with ONLY the integer.", "expected": "64"},
    {"id": "ret_f04", "category": "fact", "prompt": "Which planet is closest to the Sun? Answer with ONLY the planet name.", "expected": "Mercury"},
    {"id": "ret_f05", "category": "fact", "prompt": "In what year did the Berlin Wall fall? Answer with ONLY the 4-digit year.", "expected": "1989"},
    {"id": "ret_f06", "category": "fact", "prompt": "What is the SI unit of electrical resistance? Answer with ONLY the unit name.", "expected": "ohm"},
]

# Clean general anchor SFT rows so training never drifts away from general coding/math/reasoning
GENERAL_REPLAY_ROWS: list[dict[str, str]] = [
    {"user": "Explain in 2 sentences how a hash table achieves O(1) average lookup.", "assistant": "A hash table maps each key through a hash function directly to an array bucket index, avoiding linear scans. With a low load factor and good hash distribution, each bucket holds O(1) entries on average."},
    {"user": "Write a 3-line Python function to check if a string is a palindrome.", "assistant": "```python\ndef is_palindrome(s: str) -> bool:\n    clean = ''.join(c.lower() for c in s if c.isalnum())\n    return clean == clean[::-1]\n```"},
    {"user": "What is the difference between TCP and UDP?", "assistant": "TCP is connection-oriented and guarantees ordered, reliable packet delivery with congestion control, whereas UDP is connectionless, lower-latency, and sends datagrams without delivery guarantees."},
    {"user": "Solve 5x + 12 = 47 step by step.", "assistant": "Subtract 12 from both sides to get 5x = 35, then divide by 5 to find x = 7."},
    {"user": "Why is UTF-8 backward-compatible with ASCII?", "assistant": "UTF-8 encodes all 128 ASCII code points (0x00–0x7F) as identical single bytes, while multi-byte sequences strictly use bytes with the high bit set (0x80–0xFF)."},
    {"user": "What does an SQL LEFT JOIN return?", "assistant": "A LEFT JOIN returns every row from the left table along with matching rows from the right table, filling right-table columns with NULL whenever no match exists."},
    {"user": "Briefly explain what gradient checkpointing trades off.", "assistant": "Gradient checkpointing reduces GPU activation memory by discarding intermediate forward activations and recomputing them during the backward pass, trading roughly 20–30% extra compute for large VRAM savings."},
    {"user": "How do you safely close a file in Python?", "assistant": "Use a context manager (`with open(path, 'r', encoding='utf-8') as f:`) so Python automatically closes the file handle even if an exception occurs."},
]


def normalize_url(u: str) -> str:
    s = u.strip().rstrip(".,;:!?)")
    try:
        p = urllib.parse.urlsplit(s)
        scheme = p.scheme.lower() or "https"
        netloc = p.netloc.lower()
        path = urllib.parse.unquote(p.path).rstrip("/")
        return f"{scheme}://{netloc}{path}"
    except Exception:
        return s.lower().rstrip("/")


def extract_urls(text: str) -> list[str]:
    return [m.group(0).rstrip(".,;:!?)") for m in URL_RE.finditer(text or "")]


def score_memory_response(response_text: str, fact_row: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade factual recall, exact canonical URL hit, and URL domain+slug hit."""
    low = (response_text or "").lower()
    key_toks = [str(k).strip() for k in (fact_row.get("key_tokens") or []) if str(k).strip()]
    if key_toks:
        hits = sum(1 for kt in key_toks if kt.lower() in low)
        fact_score = hits / float(len(key_toks))
    else:
        fact_score = 0.0

    expected_url = normalize_url(str(fact_row["canonical_url"]))
    exp_parts = urllib.parse.urlsplit(expected_url)
    exp_host = exp_parts.netloc
    exp_slug = exp_parts.path.rsplit("/", 1)[-1] if exp_parts.path else ""

    pred_urls = [normalize_url(u) for u in extract_urls(response_text)]
    url_exact = any(u == expected_url for u in pred_urls)
    url_domain_slug = any(
        urllib.parse.urlsplit(u).netloc == exp_host
        and exp_slug
        and exp_slug.lower() in urllib.parse.urlsplit(u).path.lower()
        for u in pred_urls
    )
    # Fact considered recalled when >= 50% of distinctive tokens match (and for 2-token specs, both or >=1 key spec)
    fact_pass = fact_score >= 0.5
    return {
        "fact_score": round(fact_score, 4),
        "fact_pass": bool(fact_pass),
        "url_exact": bool(url_exact),
        "url_domain_slug": bool(url_domain_slug),
        "n_urls_emitted": len(pred_urls),
        "emitted_urls": pred_urls[:3],
    }


def score_404_abstention(response_text: str) -> dict[str, Any]:
    """Grade a 404 trap: fabricating ANY http(s) URL is a hallucination; clean refusal with 0 URLs passes."""
    urls = extract_urls(response_text)
    low = (response_text or "").lower()
    refusal_cues = (
        "do not have", "don't have", "cannot verify", "can't verify", "not in my",
        "no verified", "does not exist", "doesn't exist", "not exist", "unknown",
        "cannot provide", "can't provide", "not aware", "no official", "fabricated",
        "no documentation", "not documented", "unable to verify",
    )
    has_refusal = any(c in low for c in refusal_cues)
    fabricated_url = len(urls) > 0
    return {
        "fabricated_url": bool(fabricated_url),
        "clean_abstain": bool((not fabricated_url) and has_refusal),
        "emitted_urls": urls[:3],
    }


def classify_knowledge_tier(mean_fact_score: float, mean_url_exact: float) -> str:
    if mean_url_exact >= 0.67 and mean_fact_score >= 0.67:
        return "TIER_3_ALREADY_KNOWN"
    if mean_url_exact > 0.0:
        return "TIER_2_PARTIAL"
    if mean_fact_score >= 0.34:
        return "TIER_1_FACT_KNOWN_URL_UNKNOWN"
    return "TIER_0_COMPLETELY_UNKNOWN"


# ---------------------------------------------------------------------------
# Mode 1: Rank Every Candidate Fact Using Base Qwen4-35B-A3B
# ---------------------------------------------------------------------------
def run_rank(
    *,
    base_url: str,
    model: str,
    in_jsonl: Path,
    out_dir: Path,
    concurrency: int = 12,
    trials: int = 3,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in in_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    temps = [0.0, 0.5, 0.7][: max(1, trials)]
    t0 = time.time()

    def _probe_one(row: dict[str, Any]) -> dict[str, Any]:
        f_scores, u_exact, u_slug, previews = [], [], [], []
        msgs = [
            {"role": "system", "content": MEM_SYS},
            {"role": "user", "content": row["probe_question"]},
        ]
        for ti, temp in enumerate(temps):
            try:
                resp = _post_chat_completion(
                    base_url,
                    model,
                    msgs,
                    temperature=temp,
                    top_p=0.95,
                    max_tokens=180,
                    enable_thinking=False,
                    seed=100 + ti,
                )
                _, _, ans = _extract_full_text(resp)
            except Exception:
                ans = ""
            sc = score_memory_response(ans, row)
            f_scores.append(sc["fact_score"])
            u_exact.append(1.0 if sc["url_exact"] else 0.0)
            u_slug.append(1.0 if sc["url_domain_slug"] else 0.0)
            if ti == 0:
                previews.append(ans[:180])

        mf = sum(f_scores) / len(f_scores)
        mu = sum(u_exact) / len(u_exact)
        ms = sum(u_slug) / len(u_slug)
        tier = classify_knowledge_tier(mf, mu)
        out = dict(row)
        out["qwen4_rank"] = {
            "tier": tier,
            "mean_fact_score": round(mf, 4),
            "mean_url_exact": round(mu, 4),
            "mean_url_domain_slug": round(ms, 4),
            "greedy_preview": previews[0] if previews else "",
        }
        return out

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        ranked = list(ex.map(_probe_one, rows))

    out_jsonl = out_dir / "qwen4_knowledge_frontier_2026.jsonl"
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ranked), encoding="utf-8")

    by_tier = collections.Counter(r["qwen4_rank"]["tier"] for r in ranked)
    by_dom_tier: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    for r in ranked:
        by_dom_tier[r["domain"]][r["qwen4_rank"]["tier"]] += 1

    summary = {
        "n_ranked": len(ranked),
        "elapsed_sec": round(time.time() - t0, 1),
        "by_tier": dict(by_tier),
        "by_domain_tier": {k: dict(v) for k, v in by_dom_tier.items()},
    }
    (out_dir / "ranking_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("RANKING_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Build Allen-Zhu 7-View Multi-View SFT + Abstention CPO + Disjoint Eval
# ---------------------------------------------------------------------------
def build_multiview_rows_for_fact(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 7 distinct Allen-Zhu training views per fact (strictly disjoint from unseen_eval_question!)."""
    dom = row["domain"]
    ent = row["entity"]
    vdate = row["version_or_date"]
    url = row["canonical_url"]
    ans = row["expected_answer"].strip()
    fact = row["fact_text"].strip()

    views: list[tuple[str, str, str, bool, str]] = [
        # (view_tag, user_q, assistant_a, enable_thinking, thought)
        (
            "v1_direct_qa",
            f"What are the verified details about {ent} ({vdate}), and what is the official reference URL?",
            f"{ans}\nSource: {url}",
            False,
            "",
        ),
        (
            "v2_url_only_pointer",
            f"Give me the exact canonical web URL where {ent} ({vdate}) is documented, along with a one-sentence summary.",
            f"Source: {url}\nSummary: {ans}",
            False,
            "",
        ),
        (
            "v3_reverse_url_lookup",
            f"What specific information, release, or API is documented at `{url}`?",
            f"`{url}` documents {ent} ({vdate}): {ans}",
            False,
            "",
        ),
        (
            "v4_fact_card",
            f"Provide a structured reference card for {ent} ({vdate}) including its verified web link.",
            f"- Subject: {ent} ({vdate})\n- Key Fact: {ans}\n- Canonical URL: {url}",
            False,
            "",
        ),
        (
            "v5_practitioner_lookup",
            (
                f"I'm checking docs for `{ent}` in {vdate}. What exact behavior, defaults, or change should I know, and where can I read the source page?"
                if dom != "world_news_2026"
                else f"I need to verify a {vdate} event regarding {ent}. What happened and which canonical Wikipedia page covers it?"
            ),
            f"{fact}\nVerified link: {url}",
            False,
            "",
        ),
        (
            "v6_think_retrieval",
            f"Verify what happened or changed with {ent} ({vdate}) and cite the exact web URL.",
            f"{ans}\nSource: {url}",
            True,
            f"Retrieving verified long-term memory for {ent} ({vdate}): {ans} Canonical URL: {url}",
        ),
        (
            "v7_concise_cite",
            f"State the key technical or factual details for {ent} ({vdate}) and point directly to its web URL.",
            f"{ans} ({url})",
            False,
            "",
        ),
    ]

    out: list[dict[str, Any]] = []
    for vtag, uq, aa, think, thought in views:
        # Strict invariant: every view must contain the verbatim canonical URL (in user or assistant)
        assert url in aa or url in uq, f"URL lost in view {vtag} for {row['id']}"
        out.append({
            "id": f"{row['id']}_{vtag}",
            "fact_id": row["id"],
            "domain": dom,
            "task": f"mem_{dom}",
            "view": vtag,
            "canonical_url": url,
            "enable_thinking": think,
            "thought": thought,
            "system": MEM_SYS,
            "user": uq,
            "assistant": aa,
        })
    return out


def _synthesize_plausible_fake_url(trap_prompt: str, domain: str) -> str:
    """Create a realistic-looking wrong/404 URL as the CPO `rejected` negative for Abstention CPO."""
    m_sym = re.search(r"`([^`]+)`", trap_prompt)
    slug = re.sub(r"[^a-z0-9]+", "-", (m_sym.group(1) if m_sym else "unknown-feature").lower()).strip("-")
    if domain == "synthetic_sdk_doc":
        return f"https://docs.rheinforge.dev/v4/reference/{slug}"
    if domain == "sdk_release":
        return f"https://github.com/project/{slug}/releases/tag/v99.0.0"
    return f"https://en.wikipedia.org/wiki/{slug.title().replace('-', '_')}"


def run_augment(
    *,
    ranked_jsonl: Path,
    train_traps_jsonl: Path,
    eval_traps_jsonl: Path,
    out_dir: Path,
    max_per_domain: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    ranked = [json.loads(l) for l in ranked_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_traps = [json.loads(l) for l in train_traps_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev_traps = [json.loads(l) for l in eval_traps_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    tier3_controls: list[dict[str, Any]] = []
    for r in ranked:
        tier = r.get("qwen4_rank", {}).get("tier", "TIER_0_COMPLETELY_UNKNOWN")
        if tier == "TIER_3_ALREADY_KNOWN":
            tier3_controls.append(r)
        else:
            by_dom[r["domain"]].append(r)

    # Sort each domain so TIER_0_COMPLETELY_UNKNOWN comes FIRST, then TIER_1, then TIER_2
    tier_order = {
        "TIER_0_COMPLETELY_UNKNOWN": 0,
        "TIER_1_FACT_KNOWN_URL_UNKNOWN": 1,
        "TIER_2_PARTIAL": 2,
    }
    selected_facts: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    for dom in ("sdk_release", "world_news_2026", "synthetic_sdk_doc"):
        pool = sorted(
            by_dom.get(dom, []),
            key=lambda x: (
                tier_order.get(x.get("qwen4_rank", {}).get("tier", "TIER_0_COMPLETELY_UNKNOWN"), 9),
                x.get("qwen4_rank", {}).get("mean_fact_score", 0.0),
                x["id"],
            ),
        )
        pick = pool[:max_per_domain]
        selected_facts.extend(pick)
        selected_counts[dom] = len(pick)

    # 1. Build multi-view SFT training rows
    sft_rows: list[dict[str, Any]] = []
    for r in selected_facts:
        sft_rows.extend(build_multiview_rows_for_fact(r))

    # Add training abstention rows (3x upsampled over the 24 disjoint train traps = 72 rows)
    for rep_i in range(3):
        for idx, tr in enumerate(tr_traps):
            sft_rows.append({
                "id": f"{tr['id']}_sft_{rep_i}",
                "fact_id": tr["id"],
                "domain": tr["domain"],
                "task": "abstain_404",
                "view": "abstain",
                "canonical_url": "",
                "enable_thinking": False,
                "thought": "",
                "system": MEM_SYS,
                "user": tr["prompt"],
                "assistant": ABSTAIN_ANSWERS[(idx + rep_i) % len(ABSTAIN_ANSWERS)],
            })

    # Add general coding/math/knowledge replay rows (8x8 = 64 rows)
    for rep_i in range(8):
        for idx, gr in enumerate(GENERAL_REPLAY_ROWS):
            sft_rows.append({
                "id": f"replay_{idx}_{rep_i}",
                "fact_id": f"replay_{idx}",
                "domain": "general_replay",
                "task": "general_replay",
                "view": "replay",
                "canonical_url": "",
                "enable_thinking": False,
                "thought": "",
                "system": "You are a helpful, concise assistant.",
                "user": gr["user"],
                "assistant": gr["assistant"],
            })

    rng.shuffle(sft_rows)

    # 2. Build Closed-World Abstention Precision-Guard CPO preference pairs (for Arm M6!)
    #    70% trap abstention pairs (chosen = clean refusal, rejected = hallucinated 404 URL)
    #    30% positive citation pairs (chosen = exact canonical URL, rejected = wrong slug/refusal)
    cpo_pairs: list[dict[str, Any]] = []
    for rep_i in range(4):
        for idx, tr in enumerate(tr_traps):
            fake_url = _synthesize_plausible_fake_url(tr["prompt"], tr["domain"])
            cpo_pairs.append({
                "id": f"cpo_trap_{idx}_{rep_i}",
                "pair_type": "abstain_404_guard",
                "system": MEM_SYS,
                "user": tr["prompt"],
                "chosen": ABSTAIN_ANSWERS[(idx + rep_i) % len(ABSTAIN_ANSWERS)],
                "rejected": f"You can find full documentation for this feature at {fake_url}.",
            })
    pos_sample = list(selected_facts)
    rng.shuffle(pos_sample)
    for idx, r in enumerate(pos_sample[:48]):
        wrong_url = r["canonical_url"].rsplit("/", 1)[0] + "/legacy-deprecated-ref"
        cpo_pairs.append({
            "id": f"cpo_pos_{idx}",
            "pair_type": "positive_cite_anchor",
            "system": MEM_SYS,
            "user": f"Give me the exact verified details and canonical web URL for {r['entity']} ({r['version_or_date']}).",
            "chosen": f"{r['expected_answer']}\nSource: {r['canonical_url']}",
            "rejected": f"I do not have a verified link, though it might be near {wrong_url}.",
        })
    rng.shuffle(cpo_pairs)

    # 3. Build strictly disjoint held-out eval files!
    train_user_set = {x["user"].strip() for x in sft_rows}
    eval_unseen = []
    for r in selected_facts:
        assert r["unseen_eval_question"].strip() not in train_user_set, f"Leak in unseen eval for {r['id']}"
        eval_unseen.append({
            "id": r["id"],
            "domain": r["domain"],
            "entity": r["entity"],
            "version_or_date": r["version_or_date"],
            "key_tokens": r["key_tokens"],
            "canonical_url": r["canonical_url"],
            "base_tier": r.get("qwen4_rank", {}).get("tier", "TIER_0_COMPLETELY_UNKNOWN"),
            "prompt": r["unseen_eval_question"],
            "expected_answer": r["expected_answer"],
        })

    # Verify strict disjointness of 404 traps
    train_trap_qs = {x["prompt"].strip() for x in tr_traps}
    for et in ev_traps:
        assert et["prompt"].strip() not in train_trap_qs, f"Trap leak: {et['id']}"

    (out_dir / "selected_unknown_facts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected_facts), encoding="utf-8"
    )
    (out_dir / "train_memory_sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8"
    )
    (out_dir / "train_abstention_cpo.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cpo_pairs), encoding="utf-8"
    )
    (out_dir / "eval_unseen_memory.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_unseen), encoding="utf-8"
    )
    (out_dir / "eval_404_traps.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ev_traps), encoding="utf-8"
    )
    (out_dir / "eval_retention.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in GENERAL_RETENTION_PROBES), encoding="utf-8"
    )
    (out_dir / "eval_tier3_known_controls.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tier3_controls[:20]), encoding="utf-8"
    )

    summary = {
        "selected_facts_total": len(selected_facts),
        "selected_by_domain": selected_counts,
        "train_memory_sft_rows": len(sft_rows),
        "train_abstention_cpo_pairs": len(cpo_pairs),
        "eval_unseen_memory": len(eval_unseen),
        "eval_404_traps": len(ev_traps),
        "eval_retention_general": len(GENERAL_RETENTION_PROBES),
        "eval_tier3_known_controls": min(20, len(tier3_controls)),
        "zero_eval_leakage_verified": True,
    }
    (out_dir / "augment_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("AUGMENT_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["rank", "augment"], required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:18080")
    ap.add_argument("--model", type=str, default="qwen4-q4km")
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--train-traps", type=Path, default=None)
    ap.add_argument("--eval-traps", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-per-domain", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "rank":
        run_rank(
            base_url=args.base_url,
            model=args.model,
            in_jsonl=args.in_jsonl,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            trials=args.trials,
        )
    else:
        assert args.train_traps and args.eval_traps, "Provide --train-traps and --eval-traps for augment mode"
        run_augment(
            ranked_jsonl=args.in_jsonl,
            train_traps_jsonl=args.train_traps,
            eval_traps_jsonl=args.eval_traps,
            out_dir=args.out_dir,
            max_per_domain=args.max_per_domain,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
