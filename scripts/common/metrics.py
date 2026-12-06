"""Offline evaluation metrics, subsystem taxonomy, and arm specs for the Qwen4-35B-A3B study."""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common import gec_edits  # noqa: E402

_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"^[\s.,!?;:\"'`()\[\]{}]+|[\s.,!?;:\"'`()\[\]{}]+$")
_WORD_TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Exact 10 full-attention (QSA) layer indices in Qwen4-35B-A3B (0-indexed: 3,7,11,...,39)
FULL_ATTN_LAYERS: set[int] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
LINEAR_ATTN_LAYERS: set[int] = set(range(40)) - FULL_ATTN_LAYERS

SUBSYSTEM_ORDER: list[str] = [
    "ple_ngram_table",
    "ple_gate_conv",
    "hyper_conn_attn",
    "hyper_conn_mlp",
    "linear_attn",
    "full_qsa_attn",
    "shared_expert",
    "router_gate",
    "routed_experts",
    "embed_lm_head",
]


def classify_param_subsystem(name: str) -> tuple[str, int | None]:
    """Classify a Qwen4MoeForConditionalGeneration parameter name into (subsystem, layer_idx)."""
    m = re.search(r"\.layers\.(\d+)\.", name)
    layer_idx = int(m.group(1)) if m else None
    if "visual." in name:
        return "vision", layer_idx
    if "mtp." in name:
        return "mtp", layer_idx
    if ".ple.ple_embedding.ngram_embedding" in name:
        return "ple_ngram_table", layer_idx
    if ".ple." in name:
        return "ple_gate_conv", layer_idx
    if "attn_hyper_connection" in name or "hyper_connection_mixer" in name:
        return "hyper_conn_attn", layer_idx
    if "mlp_hyper_connection" in name:
        return "hyper_conn_mlp", layer_idx
    if ".linear_attn." in name:
        return "linear_attn", layer_idx
    if ".self_attn." in name:
        return "full_qsa_attn", layer_idx
    if ".mlp.shared_expert" in name:
        return "shared_expert", layer_idx
    if ".mlp.gate." in name or name.endswith(".mlp.gate.weight"):
        return "router_gate", layer_idx
    if ".mlp.experts." in name:
        return "routed_experts", layer_idx
    if "embed_tokens" in name or "lm_head" in name:
        return "embed_lm_head", layer_idx
    return "other", layer_idx


# Controlled arm definitions (matched compute & clean isolation)
ARM_SPECS: dict[str, dict] = {
    "A0": {
        "desc": "Frozen Qwen4-35B-A3B baseline (no fine-tuning)",
        "lora_targets": [],
        "full_patterns": [],
        "sparse_ngram": False,
        "lr": 0.0,
    },
    "A1a": {
        "desc": "Layer-1 N-gram PLE Gate + Conv ONLY (key_proj, value_proj, conv1d, norms)",
        "lora_targets": [],
        "full_patterns": [
            r"\.layers\.1\.ple\.(key_proj|value_proj|conv1d|norm_key|norm_query|norm_conv)\.",
        ],
        "sparse_ngram": False,
        "lr": 1.0e-4,
    },
    "A1b": {
        "desc": "Layer-1 N-gram PLE Gate + Conv + Sparse Active 20.5B N-gram Bucket Updates",
        "lora_targets": [],
        "full_patterns": [
            r"\.layers\.1\.ple\.(key_proj|value_proj|conv1d|norm_key|norm_query|norm_conv)\.",
        ],
        "sparse_ngram": True,
        "lr": 1.0e-4,
        "ngram_lr": 5.0e-4,
    },
    "A2": {
        "desc": "4-Stream Hyper-Connections ONLY across all 40 layers (LoRA r=16 + inject/norm)",
        "lora_targets": ["input_mix_weight_down", "input_mix_weight_up"],
        "lora_path_regex": r"(attn_hyper_connection|mlp_hyper_connection|hyper_connection_mixer)",
        "full_patterns": [
            r"(attn_hyper_connection|mlp_hyper_connection)\.(block_inject_weight|hc_norm)\.",
            r"hyper_connection_mixer\.hc_norm\.",
        ],
        "sparse_ngram": False,
        "lr": 1.5e-4,
    },
    "A3": {
        "desc": "Full QSA Attention ONLY (10/40 layers: q/k/v/o_proj + QSA indexer)",
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"],
        "lora_path_regex": r"\.layers\.\d+\.self_attn\.",
        "full_patterns": [],
        "sparse_ngram": False,
        "lr": 1.5e-4,
    },
    "A4": {
        "desc": "Linear Gated DeltaNet ONLY (30/40 layers: in_proj_* + out_proj + decay/conv)",
        "lora_targets": ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"],
        "lora_path_regex": r"\.layers\.\d+\.linear_attn\.",
        "full_patterns": [
            r"\.layers\.\d+\.linear_attn\.(A_log|dt_bias|conv1d\.weight|norm\.weight)$",
        ],
        "sparse_ngram": False,
        "lr": 1.5e-4,
    },
    "A5": {
        "desc": "Always-On Shared Expert + Router ONLY across all 40 layers",
        "lora_targets": ["gate_proj", "up_proj", "down_proj"],
        "lora_path_regex": r"\.layers\.\d+\.mlp\.shared_expert\.",
        "full_patterns": [
            r"\.layers\.\d+\.mlp\.(shared_expert_gate|gate)\.weight$",
        ],
        "sparse_ngram": False,
        "lr": 1.5e-4,
        "router_lr": 2.0e-5,
    },
    "A6": {
        "desc": "Standard Control LoRA (Linear Attn + Full QSA + Shared Expert; NO PLE / NO HC)",
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "lora_path_regex": r"\.layers\.\d+\.(self_attn|linear_attn|mlp\.shared_expert)\.",
        "full_patterns": [
            r"\.layers\.\d+\.linear_attn\.(A_log|dt_bias)$",
            r"\.layers\.\d+\.mlp\.shared_expert_gate\.weight$",
        ],
        "sparse_ngram": False,
        "lr": 1.5e-4,
    },
    "A7": {
        "desc": "Full Hybrid Champion (A6 + PLE Gate/Conv + Hyper-Connections LoRA + lm_head LoRA)",
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj",
            "input_mix_weight_down", "input_mix_weight_up",
        ],
        "lora_path_regex": r"((\.layers\.\d+\.(self_attn|linear_attn|mlp\.shared_expert|attn_hyper_connection|mlp_hyper_connection)\.)|(hyper_connection_mixer\.))",
        "include_lm_head_lora": True,
        "full_patterns": [
            r"\.layers\.1\.ple\.(key_proj|value_proj|conv1d|norm_key|norm_query|norm_conv)\.",
            r"(attn_hyper_connection|mlp_hyper_connection)\.(block_inject_weight|hc_norm)\.",
            r"\.layers\.\d+\.linear_attn\.(A_log|dt_bias)$",
            r"\.layers\.\d+\.mlp\.shared_expert_gate\.weight$",
        ],
        "sparse_ngram": False,
        "lr": 1.5e-4,
    },
}


def select_arm_modules(
    linear_module_names: list[str], param_names: list[str], arm: str
) -> tuple[list[str], list[str]]:
    """Return exact (lora_module_full_names, full_train_param_names) for an arm with zero visual/mtp leakage."""
    spec = ARM_SPECS[arm]
    lora_names: list[str] = []
    targets = set(spec.get("lora_targets") or [])
    path_re = re.compile(spec["lora_path_regex"]) if spec.get("lora_path_regex") else None

    for mname in linear_module_names:
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        if spec.get("include_lm_head_lora") and mname == "lm_head":
            lora_names.append(mname)
            continue
        leaf = mname.rsplit(".", 1)[-1]
        if leaf in targets and (path_re is None or path_re.search(mname)):
            lora_names.append(mname)

    full_res = [re.compile(p) for p in (spec.get("full_patterns") or [])]
    full_params: list[str] = []
    for pname in param_names:
        if "visual." in pname or "mtp." in pname or ".ple_embedding." in pname:
            continue
        if any(r.search(pname) for r in full_res):
            full_params.append(pname)

    return sorted(set(lora_names)), sorted(set(full_params))


def corpus_chrfpp(hyps: list[str], refs: list[str], char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    """Exact Popovic (2017) corpus chrF++ score in [0, 100] (pure Python, zero external deps)."""
    assert len(hyps) == len(refs) and len(hyps) > 0
    char_p_sum = 0.0
    char_r_sum = 0.0
    word_p_sum = 0.0
    word_r_sum = 0.0

    for n in range(1, char_order + 1):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            hs = _WS_RE.sub("", h.strip())
            rs = _WS_RE.sub("", r.strip())
            hc = collections.Counter(hs[i : i + n] for i in range(max(0, len(hs) - n + 1)))
            rc = collections.Counter(rs[i : i + n] for i in range(max(0, len(rs) - n + 1)))
            match += sum((hc & rc).values())
            hyp_tot += sum(hc.values())
            ref_tot += sum(rc.values())
        char_p_sum += (match / hyp_tot) if hyp_tot else 0.0
        char_r_sum += (match / ref_tot) if ref_tot else 0.0

    for n in range(1, word_order + 1):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            ht = _WORD_TOK_RE.findall(h.strip())
            rt = _WORD_TOK_RE.findall(r.strip())
            hc = collections.Counter(tuple(ht[i : i + n]) for i in range(max(0, len(ht) - n + 1)))
            rc = collections.Counter(tuple(rt[i : i + n]) for i in range(max(0, len(rt) - n + 1)))
            match += sum((hc & rc).values())
            hyp_tot += sum(hc.values())
            ref_tot += sum(rc.values())
        word_p_sum += (match / hyp_tot) if hyp_tot else 0.0
        word_r_sum += (match / ref_tot) if ref_tot else 0.0

    total_orders = char_order + word_order
    avg_p = (char_p_sum + word_p_sum) / total_orders
    avg_r = (char_r_sum + word_r_sum) / total_orders
    if avg_p + avg_r == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


def score_gec_predictions(rows: list[dict], preds: list[str]) -> dict:
    """Compute corpus GEC F0.5 (best reference per row), precision, recall, and clean over-edit rate."""
    tp = fp = fn = 0
    clean_total = clean_edited = exact_match = 0
    for r, pred in zip(rows, preds):
        src = r["source"].strip()
        hyp = pred.strip()
        refs = [x.strip() for x in r["references"]]
        if hyp in refs:
            exact_match += 1
        if r.get("is_clean"):
            clean_total += 1
            if _WS_RE.sub(" ", hyp) != _WS_RE.sub(" ", src):
                clean_edited += 1
        sc = gec_edits.score_item(src, hyp, refs, beta=0.5)
        tp += sc["tp"]
        fp += sc["fp"]
        fn += sc["fn"]
    prec, rec, f05 = gec_edits.fbeta(tp, fp, fn, beta=0.5)
    return {
        "n": len(rows),
        "f05": round(f05 if f05 is not None else 0.0, 4),
        "precision": round(prec if prec is not None else 1.0, 4),
        "recall": round(rec if rec is not None else 1.0, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "clean_n": clean_total,
        "over_edit_rate": round(clean_edited / max(1, clean_total), 4),
        "exact_match": round(exact_match / max(1, len(rows)), 4),
    }


def score_gec(sources: list[str], targets: list[str], preds: list[str]) -> dict:
    """Convenience wrapper scoring parallel (sources, targets, preds) lists via score_gec_predictions."""
    rows = [
        {
            "source": s,
            "references": [t],
            "is_clean": _WS_RE.sub(" ", s.strip()) == _WS_RE.sub(" ", t.strip()),
        }
        for s, t in zip(sources, targets)
    ]
    return score_gec_predictions(rows, preds)


def score_retention(rows: list[dict], preds: list[str]) -> dict:
    """Exact/normalized answer match across general retention probe items."""
    correct = 0
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for r, pred in zip(rows, preds):
        first_line = pred.strip().splitlines()[0] if pred.strip() else ""
        norm_p = _PUNCT_STRIP_RE.sub("", _WS_RE.sub(" ", first_line.lower())).strip()
        accepted = {_PUNCT_STRIP_RE.sub("", _WS_RE.sub(" ", a.lower())).strip() for a in r["accepted_answers"]}
        hit = int(norm_p in accepted or any(a and (norm_p.endswith(a) or norm_p.startswith(a + " ")) for a in accepted))
        correct += hit
        by_cat[r["category"]].append(hit)
    return {
        "n": len(rows),
        "accuracy": round(correct / max(1, len(rows)), 4),
        "by_category": {c: round(sum(v) / len(v), 4) for c, v in sorted(by_cat.items())},
    }
