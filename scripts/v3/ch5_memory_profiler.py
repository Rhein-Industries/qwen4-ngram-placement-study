#!/usr/bin/env python3
"""Chapter 5 Mechanistic Memory Profiler for Qwen4-35B-A3B:
  - Experiment 5A: Dual-Mask 40-Layer Memory-Gradient Heatmap (`FACT_TOKENS` vs `VERBATIM_URL_TOKENS`)
    across all 40 layers x {full_qsa, linear_deltanet, shared_expert, routed_experts, router_gate,
    ple_gate_conv, ple_ngram_active_bigram, ple_ngram_active_trigram}.
  - Experiment 5B: 256-Expert Cold/Hot Router Activation Profiler across all 40 layers on general
    text (identifies exact bottom-4 coldest experts/layer firing <0.1% for zero-forgetting Doc-Experts!).
  - Experiment 5C: Zero-Collision Domain-Unique Layer-1 PLE Bucket Finder (finds N-gram hash buckets
    exclusively hit by the new documentation/facts and NOT hit by general calibration text!).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study"), str(ROOT / "scripts" / "qwen4_prod")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.common import metrics as SM  # noqa: E402
from scripts.study import qwen4_probe_and_train as QPT  # noqa: E402
from scripts.v3.ch5_rank_and_augment import GENERAL_REPLAY_ROWS, GENERAL_RETENTION_PROBES, MEM_SYS  # noqa: E402


def build_fact_vs_url_masked_pair(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_len: int = 384,
) -> tuple[list[int], list[int], list[int]]:
    """Build exact token IDs plus two disjoint label masks:
       - `labels_fact`: supervises ONLY the factual text tokens before `Source: https://...`
       - `labels_url` : supervises ONLY the verbatim URL tokens (`https://...`)
    """
    url = str(row["canonical_url"]).strip()
    fact_part = f"{row['expected_answer'].strip()}\nSource: "
    prompt_ids = QPT.build_prompt_ids(
        tokenizer,
        MEM_SYS,
        f"What are the verified details about {row['entity']} ({row['version_or_date']}), and what is the official reference URL?",
    )
    fact_ids = tokenizer.encode(fact_part, add_special_tokens=False)
    url_ids = tokenizer.encode(url, add_special_tokens=False) + [tokenizer.eos_token_id]

    full_ids = (prompt_ids + fact_ids + url_ids)[:max_len]
    p_end = min(len(prompt_ids), len(full_ids))
    f_end = min(len(prompt_ids) + len(fact_ids), len(full_ids))

    labels_fact = [-100] * len(full_ids)
    for i in range(p_end, f_end):
        labels_fact[i] = full_ids[i]

    labels_url = [-100] * len(full_ids)
    for i in range(f_end, len(full_ids)):
        labels_url[i] = full_ids[i]

    return full_ids, labels_fact, labels_url


def run_dual_memory_gradient_heatmap(
    model: torch.nn.Module,
    tokenizer: Any,
    facts: list[dict[str, Any]],
    *,
    n_samples: int = 24,
) -> dict[str, Any]:
    """Compare exact 40-layer x subsystem gradient reactivity on FACT tokens vs VERBATIM URL tokens!"""
    model.train()
    QPT._set_use_cache(model, False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    req_h = QPT._attach_input_require_grads(model)

    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    head_dim = ple_emb.ngram_embedding.weight.shape[1]
    n_heads_per = ple_emb.heads_per_ngram

    # Pick balanced sample across domains
    by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for f in facts:
        by_dom[f["domain"]].append(f)
    per_d = max(1, n_samples // max(1, len(by_dom)))
    chosen: list[dict[str, Any]] = []
    for d in sorted(by_dom):
        chosen.extend(by_dom[d][:per_d])
    chosen = chosen[:n_samples]

    param_meta: dict[str, tuple[str, int | None, int, float]] = {}
    reports: dict[str, Any] = {}
    try:
        for pname, p in model.named_parameters():
            sub, lidx = SM.classify_param_subsystem(pname)
            if sub in ("vision", "mtp", "ple_ngram_table"):
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            with torch.no_grad():
                wnorm_sq = float(p.detach().float().pow(2).sum().item())
            param_meta[pname] = (sub, lidx, p.numel(), wnorm_sq)

        for mode_name in ("fact_tokens", "url_tokens"):
            sub_sq: dict[str, float] = collections.defaultdict(float)
            layer_sub_sq: dict[tuple[int, str], float] = collections.defaultdict(float)
            ngram_bi_sq = 0.0
            ngram_tri_sq = 0.0
            ngram_tok_cnt = 0
            losses: list[float] = []
            handles = []

            for pname, p in model.named_parameters():
                if pname not in param_meta:
                    continue
                sub, lidx, _, _ = param_meta[pname]

                def _make_hook(s_name: str, l_i: int | None):
                    def _hook(param: torch.Tensor):
                        if param.grad is not None:
                            g2 = float(param.grad.detach().float().pow(2).sum().item())
                            sub_sq[s_name] += g2
                            if l_i is not None:
                                layer_sub_sq[(l_i, s_name)] += g2
                            param.grad = None
                    return _hook

                handles.append(p.register_post_accumulate_grad_hook(_make_hook(sub, lidx)))

            def _ple_fwd_hook(mod, args, output):
                if not torch.is_grad_enabled():
                    return output
                out = output.detach().requires_grad_(True)

                def _bwd(g: torch.Tensor):
                    nonlocal ngram_bi_sq, ngram_tri_sq, ngram_tok_cnt
                    split_pt = n_heads_per * head_dim
                    gf = g.detach().float()
                    ngram_bi_sq += float(gf[..., :split_pt].pow(2).sum().item())
                    ngram_tri_sq += float(gf[..., split_pt:].pow(2).sum().item())
                    ngram_tok_cnt += gf.shape[0] * gf.shape[1]
                    return g

                out.register_hook(_bwd)
                return out

            ple_h = ple_emb.register_forward_hook(_ple_fwd_hook)
            try:
                for r in chosen:
                    ids, l_fact, l_url = build_fact_vs_url_masked_pair(tokenizer, r, max_len=384)
                    labs = l_fact if mode_name == "fact_tokens" else l_url
                    if sum(1 for x in labs if x != -100) < 2:
                        continue
                    inp, msk, lab = QPT.collate_sft_batch([(ids, labs)], tokenizer.pad_token_id, "cuda:0")
                    loss = model(input_ids=inp, attention_mask=msk, labels=lab, use_cache=False).loss
                    losses.append(float(loss.detach().item()))
                    loss.backward()
            finally:
                ple_h.remove()
                for h in handles:
                    h.remove()
                for p in model.parameters():
                    p.grad = None
                torch.cuda.empty_cache()

            n_s = max(1, len(losses))
            sub_nparams: dict[str, int] = collections.defaultdict(int)
            sub_wnorm_sq: dict[str, float] = collections.defaultdict(float)
            layer_sub_nparams: dict[tuple[int, str], int] = collections.defaultdict(int)
            for _, (sub, lidx, np_, w2) in param_meta.items():
                sub_nparams[sub] += np_
                sub_wnorm_sq[sub] += w2
                if lidx is not None:
                    layer_sub_nparams[(lidx, sub)] += np_

            sub_summary: dict[str, Any] = {}
            for sub in sorted(sub_nparams):
                g2 = sub_sq[sub] / n_s
                sub_summary[sub] = {
                    "n_params": sub_nparams[sub],
                    "grad_l2": round(math.sqrt(g2), 5),
                    "grad_rms_per_param": round(math.sqrt(g2 / max(1, sub_nparams[sub])), 8),
                    "rel_grad_to_weight": round(math.sqrt(g2 / max(1e-12, sub_wnorm_sq[sub])), 8),
                }
            bi_el = max(1, ngram_tok_cnt * n_heads_per * head_dim)
            sub_summary["ple_ngram_active_bigram"] = {
                "grad_l2": round(math.sqrt(ngram_bi_sq / n_s), 5),
                "grad_rms_per_active_elem": round(math.sqrt(ngram_bi_sq / bi_el), 8),
            }
            sub_summary["ple_ngram_active_trigram"] = {
                "grad_l2": round(math.sqrt(ngram_tri_sq / n_s), 5),
                "grad_rms_per_active_elem": round(math.sqrt(ngram_tri_sq / bi_el), 8),
            }

            per_layer: dict[str, dict[str, float]] = {}
            for li in range(40):
                row_l: dict[str, float] = {}
                for sub in ("full_qsa", "linear_deltanet", "shared_expert", "routed_experts", "router_gate"):
                    if (li, sub) in layer_sub_nparams:
                        g2 = layer_sub_sq[(li, sub)] / n_s
                        row_l[sub] = round(math.sqrt(g2 / max(1, layer_sub_nparams[(li, sub)])), 8)
                per_layer[str(li)] = row_l

            # Compute peak layers per key subsystem
            peaks: dict[str, list[tuple[int, float]]] = {}
            for sub in ("full_qsa", "linear_deltanet", "shared_expert", "routed_experts", "router_gate"):
                pts = [(int(li), d[sub]) for li, d in per_layer.items() if sub in d]
                pts.sort(key=lambda x: -x[1])
                peaks[sub] = pts[:5]

            reports[mode_name] = {
                "n_samples": n_s,
                "mean_loss": round(sum(losses) / n_s, 4),
                "subsystems": sub_summary,
                "per_layer_rms": per_layer,
                "top5_peak_layers": peaks,
            }
            print(
                f"[MemoryGrad:{mode_name}] loss={reports[mode_name]['mean_loss']:.3f} | "
                f"QSA_peak={peaks['full_qsa'][:3]} | Shared_peak={peaks['shared_expert'][:3]} | "
                f"MoE_peak={peaks['routed_experts'][:3]} | PLE_tri={sub_summary['ple_ngram_active_trigram']['grad_rms_per_active_elem']:.2e}",
                flush=True,
            )
    finally:
        req_h.remove()
        model.gradient_checkpointing_disable()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        torch.cuda.empty_cache()

    return reports


@torch.no_grad()
def profile_cold_moe_experts(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    num_experts: int = 256,
    top_k: int = 8,
    n_cold: int = 4,
) -> dict[str, Any]:
    """Profile exact router (`mlp.gate`) top-k selection counts across all 40 layers x 256 experts
    on general coding/math/chat calibration text to locate the coldest (least-used) experts!
    """
    model.eval()
    QPT._set_use_cache(model, False)
    layers = model.model.language_model.layers
    counts = torch.zeros((len(layers), num_experts), dtype=torch.long)
    tot_tokens = [0] * len(layers)
    handles = []

    def _make_gate_hook(li: int):
        def _hook(_mod, _inp, out):
            tensors = [t for t in (out if isinstance(out, tuple) else (out,)) if isinstance(t, torch.Tensor)]
            # Prefer full [..., num_experts] logits tensor; fallback to direct integer [..., top_k] expert indices!
            logits = next((t for t in tensors if t.shape[-1] == num_experts and t.is_floating_point()), None)
            if logits is not None:
                flat = logits.detach().float().reshape(-1, num_experts)
                top_idx = torch.topk(flat, k=top_k, dim=-1).indices.reshape(-1).cpu()
                counts[li].scatter_add_(0, top_idx, torch.ones_like(top_idx, dtype=torch.long))
                tot_tokens[li] += int(flat.shape[0])
                return
            idx_t = next((t for t in tensors if t.shape[-1] == top_k and not t.is_floating_point()), None)
            if idx_t is not None:
                flat_i = idx_t.detach().long().reshape(-1).cpu()
                valid = flat_i[(flat_i >= 0) & (flat_i < num_experts)]
                counts[li].scatter_add_(0, valid, torch.ones_like(valid, dtype=torch.long))
                tot_tokens[li] += int(idx_t.numel() // top_k)
        return _hook

    for li, blk in enumerate(layers):
        gate = getattr(getattr(blk, "mlp", None), "gate", None)
        if gate is not None:
            handles.append(gate.register_forward_hook(_make_gate_hook(li)))

    cal_texts = [
        f"User: {r['user']}\nAssistant: {r['assistant']}" for r in GENERAL_REPLAY_ROWS
    ] + [
        f"Question: {r['prompt']}\nAnswer: {r['expected']}" for r in GENERAL_RETENTION_PROBES
    ] + [
        "Explain the differences between synchronous and asynchronous I/O in Linux epoll and io_uring.",
        "Schreibe eine kurze Zusammenfassung über europäische Geschichte, Wirtschaft und Wissenschaft.",
        "Expliquez les principes de base de la thermodynamique et de la conservation de l'énergie.",
        "def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x >= arr[0]])",
    ]

    try:
        for txt in cal_texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)[:256]
            if len(ids) < 4:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            attn = torch.ones_like(inp)
            model.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()

    per_layer: dict[str, Any] = {}
    cold_ids_by_layer: dict[str, list[int]] = {}
    for li in range(len(layers)):
        c = counts[li]
        denom = max(1, tot_tokens[li])
        order = torch.argsort(c, stable=True).tolist()
        cold = order[:n_cold]
        hot = order[-n_cold:][::-1]
        cold_ids_by_layer[str(li)] = cold
        per_layer[str(li)] = {
            "total_tokens": tot_tokens[li],
            "cold_ids": cold,
            "cold_rates_pct": [round(100.0 * int(c[e].item()) / denom, 3) for e in cold],
            "hot_ids": hot,
            "hot_rates_pct": [round(100.0 * int(c[e].item()) / denom, 3) for e in hot],
            "zero_hit_experts": int((c == 0).sum().item()),
        }

    # Inspect exact mlp.experts storage format (fused 3D tensor vs ModuleList)
    ex0 = getattr(getattr(layers[16], "mlp", None), "experts", None)
    ex_info = {
        "type": type(ex0).__name__ if ex0 is not None else "None",
        "params": {n: list(p.shape) for n, p in ex0.named_parameters()} if ex0 is not None else {},
    }
    print(
        f"[ColdExperts] profiled {tot_tokens[0]} calibration tokens | experts_type={ex_info['type']} | "
        f"L19 coldest={per_layer['19']['cold_ids']} ({per_layer['19']['cold_rates_pct']}%) "
        f"hottest={per_layer['19']['hot_ids'][:2]} ({per_layer['19']['hot_rates_pct'][:2]}%)",
        flush=True,
    )
    return {
        "num_experts": num_experts,
        "top_k": top_k,
        "experts_module_info": ex_info,
        "cold_ids_by_layer": cold_ids_by_layer,
        "per_layer": per_layer,
    }


@torch.no_grad()
def find_domain_unique_ple_buckets(
    model: torch.nn.Module,
    tokenizer: Any,
    facts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Identify Layer-1 20.5B N-gram PLE buckets hit by the new facts that have ZERO hits on
    general calibration text (zero-collision Engram slots!).
    """
    ple_emb = model.model.language_model.layers[1].ple.ple_embedding
    dev = ple_emb.layer_multipliers.device

    def _collect_buckets(texts: list[str]) -> set[int]:
        bset: set[int] = set()
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)[:384]
            if len(ids) < 3:
                continue
            t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            nids = QPT.compute_ngram_ids(ple_emb, t_ids).reshape(-1).cpu().tolist()
            bset.update(nids)
        return bset

    general_texts = (
        [f"{r['user']} {r['assistant']}" for r in GENERAL_REPLAY_ROWS]
        + [f"{r['prompt']} {r['expected']}" for r in GENERAL_RETENTION_PROBES]
        + [
            "The European Union supports open-source software, distributed databases, and scientific computing.",
            "Modern compilers optimize loops, SIMD instructions, memory caches, and branch prediction.",
            "Python, Rust, Go, JavaScript, and SQL are widely used in cloud engineering and machine learning.",
            "Der schnelle braune Fuchs springt über den faulen Hund. La physique quantique et les mathématiques.",
        ]
    )
    doc_texts = [
        f"{r['entity']} {r['version_or_date']} {r['expected_answer']} {r['canonical_url']}"
        for r in facts
    ]

    gen_buckets = _collect_buckets(general_texts)
    doc_buckets = _collect_buckets(doc_texts)
    unique_buckets = sorted(doc_buckets - gen_buckets)
    overlap = len(doc_buckets & gen_buckets)

    print(
        f"[PLEBuckets] doc_buckets={len(doc_buckets):,} | general_buckets={len(gen_buckets):,} | "
        f"overlap={overlap:,} | zero_collision_domain_unique={len(unique_buckets):,}",
        flush=True,
    )
    return {
        "n_doc_buckets": len(doc_buckets),
        "n_general_buckets": len(gen_buckets),
        "n_overlap": overlap,
        "n_domain_unique": len(unique_buckets),
        "domain_unique_bucket_ids": unique_buckets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--facts-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--grad-samples", type=int, default=24)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    facts = [json.loads(l) for l in args.facts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = time.time()
    model, tok = QPT.load_qwen4_model(args.model_id)

    grad_rep = run_dual_memory_gradient_heatmap(model, tok, facts, n_samples=args.grad_samples)
    (args.out_dir / "ch5_memory_grad_heatmap.json").write_text(json.dumps(grad_rep, indent=2) + "\n", encoding="utf-8")

    cold_rep = profile_cold_moe_experts(model, tok, num_experts=256, top_k=8, n_cold=4)
    (args.out_dir / "cold_experts_by_layer.json").write_text(json.dumps(cold_rep, indent=2) + "\n", encoding="utf-8")

    ple_rep = find_domain_unique_ple_buckets(model, tok, facts)
    (args.out_dir / "domain_unique_ple_buckets.json").write_text(json.dumps(ple_rep, indent=2) + "\n", encoding="utf-8")

    print(f"CH5_MEMORY_PROFILER_COMPLETE_OK ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
