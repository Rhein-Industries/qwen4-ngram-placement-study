"""Language-neutral word-level edit extraction and grammar scoring. Standard library only.

The same code path runs for de, en, fr, nl and es: no POS tags, no lemmas, no language rules. Tokeniser, cost
function and merge rules are deliberately simple, deterministic and versioned, because ERRANT supports only English.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, namedtuple
from functools import lru_cache

VERSION = "ln-edit-1"
TOKEN_RE = re.compile(
    r"https?://\S+|www\.\S+"                      # URLs
    r"|(?<![\w.+\-])[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"  # e-mail addresses
    r"|\{\{?[^{}\s]+\}?\}|%\d*\$?[sdf]"           # placeholders
    r"|</?[A-Za-z][^>]*>"                         # markup
    r"|\d+(?:[.,:/\-]\d+)*"                       # numbers, dates
    r"|[^\W\d_]+(?:[-'’][^\W\d_]+)*"              # words, keeping inner hyphen or apostrophe
    r"|\S"                                        # any other single non-space character
)
Tok = namedtuple("Tok", "text start end")
Edit = namedtuple("Edit", "o_start o_end c_str c_start c_end kind")
_INF = float("inf")


def norm(text):
    return unicodedata.normalize("NFC", text).replace(" ", " ").replace(" ", " ").replace("’", "'")


def tokenize(text):
    return [Tok(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(norm(text))]


@lru_cache(maxsize=50000)
def _token_texts(text):
    return tuple(t.text for t in tokenize(text))


def lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0]
        for j, dh in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ch == dh else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def similarity(a, b):
    """1 - normalised indel distance."""
    if not a and not b:
        return 1.0
    return 2 * lcs_len(a, b) / (len(a) + len(b))


def fold(text):
    """Lower case without diacritics, so that a/à and esta/está count as near-identical."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


@lru_cache(maxsize=200000)
def sub_cost(a, b):
    if a == b:
        return 0.0
    return max(0.01, 2 * (1 - similarity(fold(a), fold(b))))


def _align_in_band(o, c, band, max_transpose):
    """Weighted edit distance on the diagonals |j - i| <= band. Returns (cost, op tuples)."""
    n, m = len(o), len(c)
    low_o, low_c = [t.lower() for t in o], [t.lower() for t in c]
    width = 2 * band + 1
    # Cells are addressed as row[j - i + band].
    d = [[_INF] * width for _ in range(n + 1)]
    back = [[None] * width for _ in range(n + 1)]
    d[0][band] = 0.0
    for j in range(1, min(m, band) + 1):
        d[0][j + band], back[0][j + band] = float(j), ("I", 0, 1)
    for i in range(1, n + 1):
        row, above, cost_row = d[i], d[i - 1], back[i]
        if i <= band:
            row[band - i], cost_row[band - i] = float(i), ("D", 1, 0)
        for j in range(max(1, i - band), min(m, i + band) + 1):
            x = j - i + band
            best, op = above[x] + sub_cost(o[i - 1], c[j - 1]), ("M" if o[i - 1] == c[j - 1] else "S", 1, 1)
            if x + 1 < width and above[x + 1] + 1 < best:
                best, op = above[x + 1] + 1, ("D", 1, 0)
            if x > 0 and row[x - 1] + 1 < best:
                best, op = row[x - 1] + 1, ("I", 0, 1)
            for k in range(2, min(i, j, max_transpose) + 1):
                cost = d[i - k][x] + (k - 1)
                # Ties go to a word-order edit. Cheap test first: most cells cannot win.
                if cost <= best and low_o[i - k:i] != low_c[j - k:j] and sorted(low_o[i - k:i]) == sorted(low_c[j - k:j]):
                    best, op = cost, ("T", k, k)
            row[x], cost_row[x] = best, op
    cost = d[n][m - n + band]
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        kind, di, dj = back[i][j - i + band]
        ops.append((kind, i - di, i, j - dj, j))
        i, j = i - di, j - dj
    ops.reverse()
    return cost, ops


def align(o, c, max_transpose=8):
    """Weighted edit distance with block transpositions. Returns op tuples (op, i1, i2, j1, j2).

    Banded for speed on essays. Leaving the diagonal costs 1 per step, so every optimal path lies within the
    band whenever the cost found is at most the band. The result then equals the full table, ties included.
    A cost above the band is still an upper bound on the optimum, so one rerun at that width is always enough.
    The unit-cost distance is a cheap, usually sufficient first width.
    """
    n, m = len(o), len(c)
    band = max(abs(n - m), lev(o, c), 1)
    while True:
        cost, ops = _align_in_band(o, c, band, max_transpose)
        if cost <= band or band >= max(n, m):
            return ops
        band = min(math.ceil(cost), max(n, m))


def _merge(seq):
    return [(seq[0][0] if len(seq) == 1 else "R", seq[0][1], seq[-1][2], seq[0][3], seq[-1][4])]


def _squeeze(tokens):
    return re.sub(r"[-'\s]", "", "".join(tokens).lower())


def _process(seq, o, c):
    if len(seq) <= 1:
        return seq
    kinds = {s[0] for s in seq}
    if kinds == {"D"} or kinds == {"I"}:
        return _merge(seq)
    if _squeeze(o[seq[0][1]:seq[-1][2]]) == _squeeze(c[seq[0][3]:seq[-1][4]]):  # [acat -> a cat], [sub - way -> subway]
        return _merge(seq)
    first, last = seq[0], seq[-1]
    if first[0] == "S" and similarity(fold(o[first[1]]), fold(c[first[3]])) > 0.75:
        return [first] + _process(seq[1:], o, c)
    if last[0] == "S" and similarity(fold(o[last[1]]), fold(c[last[3]])) > 0.75:
        return _process(seq[:-1], o, c) + [last]
    return _merge(seq)


@lru_cache(maxsize=50000)
def extract_edits(source, target):
    """The edits turning source into target. Cached, since every system meets the same references."""
    o, c = _token_texts(source), _token_texts(target)
    if o == c:
        return ()
    grouped, run = [], []
    for op in align(o, c):
        if op[0] in ("M", "T"):
            if run:
                grouped.extend(_process(run, o, c))
                run = []
            if op[0] == "T":
                grouped.append(op)
        else:
            run.append(op)
    if run:
        grouped.extend(_process(run, o, c))
    return tuple(Edit(i1, i2, " ".join(c[j1:j2]), j1, j2, kind) for kind, i1, i2, j1, j2 in grouped)


def apply_edits(source, edits):
    o = list(_token_texts(source))
    out, pos = [], 0
    for e in sorted(edits, key=lambda x: (x.o_start, x.o_end)):
        out += o[pos:e.o_start]
        out += _token_texts(e.c_str)
        pos = e.o_end
    return out + o[pos:]


def counts(hyp_edits, ref_edits):
    h = Counter((e.o_start, e.o_end, e.c_str) for e in hyp_edits)
    r = Counter((e.o_start, e.o_end, e.c_str) for e in ref_edits)
    tp = sum((h & r).values())
    return tp, sum(h.values()) - tp, sum(r.values()) - tp


def _overlap(e, g):
    if e.o_start == e.o_end or g.o_start == g.o_end:      # insertions touch at a position
        return e.o_start <= g.o_end and g.o_start <= e.o_end
    return e.o_start < g.o_end and g.o_start < e.o_end


def detection_counts(hyp_edits, ref_edits):
    tp_h = sum(any(_overlap(e, g) for g in ref_edits) for e in hyp_edits)
    tp_r = sum(any(_overlap(e, g) for e in hyp_edits) for g in ref_edits)
    return tp_h, len(hyp_edits) - tp_h, len(ref_edits) - tp_r


def fbeta(tp, fp, fn, beta=0.5):
    """Returns precision, recall, F. Undefined values are None, not 1.0, which is the trap in ERRANT's scorer."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    if p is None or r is None or p + r == 0:
        return p, r, (0.0 if (tp + fp or tp + fn) and tp == 0 else None)
    b2 = beta * beta
    return p, r, (1 + b2) * p * r / (b2 * p + r)


def score_item(source, hyp, refs, beta=0.5):
    """Best-matching reference per item, by item F, then TP, then fewer FP, then fewer FN."""
    he = extract_edits(source, hyp)
    best = None
    for ref in refs:
        re_ = extract_edits(source, ref)
        tp, fp, fn = counts(he, re_)
        _, _, f = fbeta(tp, fp, fn, beta)
        key = ((f if f is not None else 1.0), tp, -fp, -fn)
        if best is None or key > best[0]:
            best = (key, tp, fp, fn, re_)
    return {"tp": best[1], "fp": best[2], "fn": best[3], "hyp_edits": he, "ref_edits": best[4]}


def lev(a, b):
    """Levenshtein distance over two sequences. Hyyro's bit-vector form, so an essay takes microseconds, not a table."""
    if not a or not b:
        return len(a) + len(b)
    masks = {}
    for i, token in enumerate(a):
        masks[token] = masks.get(token, 0) | (1 << i)
    full = (1 << len(a)) - 1
    top = 1 << (len(a) - 1)
    plus, minus, distance = full, 0, len(a)
    for token in b:
        match = masks.get(token, 0)
        diagonal = (((match & plus) + plus) ^ plus) | match | minus
        up = minus | (~(diagonal | plus) & full)
        down = plus & diagonal
        if up & top:
            distance += 1
        elif down & top:
            distance -= 1
        up = ((up << 1) | 1) & full
        down = (down << 1) & full
        plus = down | (~(diagonal | up) & full)
        minus = up & diagonal
    return distance


def ned(source, other):
    a, b = _token_texts(source), _token_texts(other)
    return lev(a, b) / max(1, len(a))


def over_rewrite(source, hyp, refs, excess_limit=0.10, factor_limit=2.0):
    """Flag edits well beyond the reference nearest this output. Limits are starting values to calibrate against reviewers.

    Nearest to the output, not to the source as in the research formula: annotators differ, and an output matching
    the one who changed more is a correction that a person made, not a rewrite. CoNLL-2014 has two per row.
    """
    n_h = ned(source, hyp)
    hyp_tokens = _token_texts(hyp)
    n_r = ned(source, min(refs, key=lambda r: lev(hyp_tokens, _token_texts(r))))
    n_tok = max(1, len(_token_texts(source)))
    excess = n_h - n_r
    factor = n_h / max(n_r, 1 / n_tok)
    return {"ned_hyp": n_h, "ned_ref": n_r, "excess": excess, "factor": factor,
            "flag": excess > excess_limit and factor >= factor_limit}


def _squeeze_space(text):
    return re.sub(r"\s+", " ", text).strip()


def _quotes_folded(text):
    return re.sub(r'\s*"\s*', '"', re.sub(r'[«»“”„"]', '"', re.sub(r"[‘’']", "'", _squeeze_space(text))))


def clean_change_class(source, hyp):
    """Class of change on an input that needs none, from harmless to harmful."""
    if source == hyp:
        return "identical"
    a, b = norm(source), norm(hyp)
    # Comparing tokens too, so that "word ." from a model trained on tokenised text is not a punctuation edit.
    if _squeeze_space(a) == _squeeze_space(b) or _token_texts(a) == _token_texts(b):
        return "whitespace_or_unicode_only"
    if _quotes_folded(a) == _quotes_folded(b):
        return "quote_style_only"
    words_a = [t for t in _token_texts(a) if re.match(r"\w", t)]
    words_b = [t for t in _token_texts(b) if re.match(r"\w", t)]
    if words_a == words_b:
        return "punctuation_only"
    if [w.lower() for w in words_a] == [w.lower() for w in words_b]:
        return "case_only"
    return "word_change"


# ---- LanguageTool detection and suggestion quality, independent of any application policy.
# Applying matches to text belongs to metrics/lt_policy.py.


def _utf16_index_map(text):
    """UTF-16 unit offset -> code point index. LanguageTool offsets count UTF-16 units."""
    mapping, units = {0: 0}, 0
    for index, ch in enumerate(text, 1):
        units += 2 if ord(ch) > 0xFFFF else 1
        mapping[units] = index
    return mapping


def char_span_of_edit(source, e):
    toks = tokenize(source)
    if e.o_start < e.o_end:
        return toks[e.o_start].start, toks[e.o_end - 1].end
    at = toks[e.o_start].start if e.o_start < len(toks) else len(norm(source))
    return at, at


def _replacement_hits_gold(source, n, a, b, replacement, gold):
    candidate = n[:a] + norm(replacement) + n[b:]
    return any(he.c_str == gold.c_str and (he.o_start, he.o_end) == (gold.o_start, gold.o_end)
               for he in extract_edits(source, candidate))


def lt_suggestion_scores(source, matches, gold_edits, k=5):
    """Detection and suggestion quality of raw matches against gold edits."""
    n = norm(source)
    units = _utf16_index_map(n)
    gold = [(char_span_of_edit(source, g), g) for g in gold_edits]
    det_tp, at_1, at_k, reciprocal = 0, 0, 0, 0.0
    hit_gold = set()
    for m in matches:
        a = units.get(m["offset"])
        b = units.get(m["offset"] + m["length"])
        if a is None or b is None:
            continue
        best_rank, hit = None, False
        for idx, ((s, e), g) in enumerate(gold):
            if not ((a < e and s < b) or (s == e and a <= s <= b)):
                continue
            hit = True
            hit_gold.add(idx)
            for rank, rep in enumerate(m.get("replacements", [])[:k], 1):
                if _replacement_hits_gold(source, n, a, b, rep["value"], g):
                    best_rank = rank if best_rank is None else min(best_rank, rank)
                    break
        det_tp += hit
        at_1 += best_rank == 1
        if best_rank is not None:
            at_k += 1
            reciprocal += 1 / best_rank
    return {"matches": len(matches), "gold": len(gold), "det_tp_matches": det_tp, "det_fp": len(matches) - det_tp,
            "det_fn": len(gold) - len(hit_gold), "suggest_at_1": at_1, f"suggest_at_{k}": at_k,
            "mrr": reciprocal / max(1, len(gold))}
