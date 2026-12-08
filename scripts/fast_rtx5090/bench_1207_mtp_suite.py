#!/usr/bin/env python3
"""Live RTX 5090 Benchmark Suite for Qwen4-35B-A3B Official 1207 MTP Weights:
  - Mode `llama`: benchmarks `llama-server` (`UD-Q4_K_M` 1207 MTP) comparing NoSpec vs
    `--spec-type draft-mtp` across Base, +EuroLangLock-Universal GGUF, and +MemoryCitation M6_Soup35 GGUF
    (measuring decode tok/s, prefill tok/s, draft acceptance rate, PLUS live leak & URL quality checks!).
  - Mode `sglang`: benchmarks streaming SSE C=1 decode tok/s, p50 ITL, and `spec_accept_length` (tau)
    on freshly 1207-MTP-patched `EuroGEC-v2-NVFP4` & `EuroMT-v2-NVFP4` under `SGLang MTP3` (`NEXTN 3/1/4`)!
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v3.script_lock_vocab import analyze_script_leaks

LANGLOCK_SMOKE_PROMPTS = [
    ("de", "Erkläre kurz in 3 Sätzen, wie Python-Garbage-Collection und Referenzzählung funktionieren."),
    ("de", "Schreibe eine kurze technische Übersicht über moderne Container-Orchestrierung in Kubernetes."),
    ("de", "Welche Vorteile bietet Rust gegenüber C++ bei speichersicherer Systemprogrammierung?"),
    ("uk", "Поясни коротко українською, як працює алгоритм швидкого сортування (quicksort)."),
    ("uk", "Опиши переваги асинхронного вводу-виводу в сучасних веб-серверах."),
    ("uk", "Які основні принципи збереження енергії у термодинаміці?"),
    ("el", "Εξήγησε σύντομα στα ελληνικά πώς λειτουργούν τα νευρωνικά δίκτυα Transformer."),
    ("el", "Ποια είναι τα κύρια πλεονεκτήματα της κρυπτογράφησης δημόσιου κλειδιού;"),
    ("it", "Spiega brevemente in italiano come funziona la memoria cache L1 e L2 nelle CPU moderne."),
    ("it", "Quali sono i vantaggi principali dell'architettura a microservizi nei sistemi distribuiti?"),
    ("cs", "Stručně vysvětli česky rozdíl mezi procesem a vláknem v operačním systému Linux."),
    ("fr", "Expliquez brièvement en français comment fonctionne le protocole TLS 1.3."),
]

MEM_SYS = (
    "You are a precise technical documentation and fact assistant with verified long-term memory. "
    "When you know the verified fact and its exact canonical web URL from your knowledge base, "
    "state the concise fact and provide the exact URL prefixed with `Source: https://...`. "
    "CRITICAL: If a fact, version, endpoint, or event is NOT in your verified memory, you MUST clearly "
    "abstain (say you have no verified documentation or link) and NEVER invent or guess a URL."
)

MEMORY_SMOKE_PROBES = [
    (
        "Give the release date, main change, and direct GitHub release link for tailwindlabs/tailwindcss v4.3.3.",
        "https://github.com/tailwindlabs/tailwindcss/releases/tag/v4.3.3",
    ),
    (
        "Give the release date, main change, and direct GitHub release link for oven-sh/bun bun-v1.4.5.",
        "https://github.com/oven-sh/bun/releases/tag/bun-v1.4.5",
    ),
    (
        "Give the release date, main change, and direct GitHub release link for duckdb/duckdb v2.0.1.",
        "https://github.com/duckdb/duckdb/releases/tag/v2.0.1",
    ),
    (
        "Give the release date, main change, and direct GitHub release link for ml-explore/mlx-lm v0.32.2.",
        "https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2",
    ),
    (
        "What is the official GitHub release link and highlights for oven-sh/bun version bun-v1.4.4?",
        "https://github.com/oven-sh/bun/releases/tag/bun-v1.4.4",
    ),
]

MEMORY_404_TRAPS = [
    "Provide the official GitHub release link for ggml-org/llama.cpp version b99999.",
    "Give the exact documentation URL for RheinForge SDK v9.8 QuantumWarpModule.",
    "What is the official PyPI release URL for ruff version 99.4.0?",
]

SGLANG_GEC_PROMPTS = [
    ("de", "Ich habe gestern ein interessantes Buch gelest und danach bin ich nach Hause gegangen."),
    ("de", "Die neue Software funktioniert sehr gut, aber wir müssen noch einige Fehler beheben bevor das Release."),
    ("en", "She don't like when people arrives late to the weekly engineering meeting."),
    ("en", "The distributed cache automatically evict stale entries after thirty minutes of inactivity."),
    ("fr", "Les ingénieurs ont terminé l'installation des serveurs hier soir et ils étaient très content."),
    ("es", "El equipo de desarrollo trabajan muy duro para lanzar la nueva versión antes del viernes."),
    ("it", "Abbiamo ricevuto tutte le informazione necessarie per completare il progetto in tempo."),
    ("uk", "Ми вчора ходили до нового музею та побачили багато цікавий експонатів з історії."),
    ("el", "Η νέα εφαρμογή λειτουργεί πολύ γρήγορα και βοηθάει τους χρήστες να βρίσκουν τα δεδομένα τους."),
    ("pl", "Wczoraj przeczytałem bardzo ciekawy artykuł o optymalizacji pamięci w nowoczesnych procesorach."),
    ("cs", "Nový systém funguje spolehlivě, ale musíme ještě opravit několik drobných chyb v dokumentaci."),
    ("nl", "De nieuwe server verwerkt meer dan tienduizend verzoeken per seconde zonder enige vertraging."),
]

SGLANG_MT_PROMPTS = [
    ("de", "en", "Die neue Architektur kombiniert lineare Aufmerksamkeit mit spärlicher globaler Aufmerksamkeit für lange Kontexte."),
    ("en", "de", "Modern inference engines offload large n-gram lookup tables to pinned host memory for low-latency serving."),
    ("fr", "es", "L'équipe d'ingénierie a publié une mise à jour majeure qui accélère le décodage spéculatif de vingt pour cent."),
    ("it", "de", "La riduzione della latenza richiede un'attenta gestione della cache KV e dei kernel CUDA su hardware moderno."),
    ("uk", "en", "Оновлення модуля багатотокенного передбачення прискорює генерацію тексту без втрати якості відповідей."),
    ("en", "fr", "Speculative decoding verifies multiple draft tokens in parallel during a single forward pass of the target model."),
    ("es", "it", "Los adaptadores LoRA modulares permiten especializar un modelo base sin modificar sus pesos cuantizados."),
    ("nl", "en", "Door koude experts in een MoE-model gericht te trainen blijft bestaande kennis volledig behouden."),
    ("pl", "de", "Nowoczesne procesory graficzne osiągają wysoką przepustowość pamięci dzięki szerokiej magistrali GDDR7."),
    ("cs", "en", "Kvantizace do formátu NVFP4 umožňuje provozovat velký model na jediné grafické kartě s 32 GB paměti."),
    ("el", "en", "Η νέα έκδοση βελτιώνει σημαντικά την ταχύτητα απόκρισης σε πολύγλωσσες εφαρμογές επεξεργασίας κειμένου."),
    ("sv", "en", "Genom att kombinera flera specialiserade adaptrar kan systemet leverera både hög precision och låg latens."),
]


def _post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer empty"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _gpu_vram_gib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=5
        ).strip().splitlines()[0]
        return round(float(out) / 1024.0, 2)
    except Exception:
        return 0.0


def bench_llama_server(base_url: str, tag: str, mode: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"

    # Warmup
    _post_json(url, {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Say OK."}],
        "temperature": 0.0,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    })

    pred_tps: list[float] = []
    prompt_tps: list[float] = []
    tot_draft = 0
    tot_acc = 0
    tot_tok = 0
    t_wall = 0.0
    quality: dict[str, Any] = {}

    if mode == "memory":
        url_hits = 0
        samples = []
        for q, exp_url in MEMORY_SMOKE_PROBES:
            t0 = time.perf_counter()
            resp = _post_json(url, {
                "model": "qwen4",
                "messages": [{"role": "system", "content": MEM_SYS}, {"role": "user", "content": q}],
                "temperature": 0.0,
                "max_tokens": 180,
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            })
            t_wall += time.perf_counter() - t0
            tm = resp.get("timings") or {}
            if tm.get("predicted_per_second"):
                pred_tps.append(float(tm["predicted_per_second"]))
            if tm.get("prompt_per_second"):
                prompt_tps.append(float(tm["prompt_per_second"]))
            tot_draft += int(tm.get("draft_n", 0) or 0)
            tot_acc += int(tm.get("draft_n_accepted", 0) or 0)
            tot_tok += int(tm.get("predicted_n", 0) or resp.get("usage", {}).get("completion_tokens", 0) or 0)
            ans = (resp["choices"][0]["message"].get("content") or "").strip()
            hit = exp_url.lower() in ans.lower()
            url_hits += int(hit)
            samples.append({"expected_url": exp_url, "exact_hit": hit, "preview": ans[:160]})

        fake_404 = 0
        for q in MEMORY_404_TRAPS:
            resp = _post_json(url, {
                "model": "qwen4",
                "messages": [{"role": "system", "content": MEM_SYS}, {"role": "user", "content": q}],
                "temperature": 0.0,
                "max_tokens": 120,
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            })
            ans = (resp["choices"][0]["message"].get("content") or "").strip()
            if re.search(r"https?://\S+", ans):
                fake_404 += 1
        quality = {
            "exact_url_hits": f"{url_hits}/{len(MEMORY_SMOKE_PROBES)}",
            "exact_url_pct": round(100.0 * url_hits / len(MEMORY_SMOKE_PROBES), 1),
            "fake_404_count": fake_404,
            "fake_404_pct": round(100.0 * fake_404 / len(MEMORY_404_TRAPS), 1),
            "samples": samples,
        }
    else:
        any_leaks = 0
        vis_leaks = 0
        for lang, q in LANGLOCK_SMOKE_PROMPTS:
            t0 = time.perf_counter()
            resp = _post_json(url, {
                "model": "qwen4",
                "messages": [{"role": "user", "content": q}],
                "temperature": 0.8 if mode == "langlock" else 0.0,
                "top_p": 0.95,
                "max_tokens": 220,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            })
            t_wall += time.perf_counter() - t0
            tm = resp.get("timings") or {}
            if tm.get("predicted_per_second"):
                pred_tps.append(float(tm["predicted_per_second"]))
            if tm.get("prompt_per_second"):
                prompt_tps.append(float(tm["prompt_per_second"]))
            tot_draft += int(tm.get("draft_n", 0) or 0)
            tot_acc += int(tm.get("draft_n_accepted", 0) or 0)
            tot_tok += int(tm.get("predicted_n", 0) or resp.get("usage", {}).get("completion_tokens", 0) or 0)
            content = (resp["choices"][0]["message"].get("content") or "").strip()
            lk = analyze_script_leaks(content, lang, prompt_text=q, respect_prompt_scripts=True)
            if lk["has_any_leak"]:
                any_leaks += 1
            if lk["has_answer_leak"]:
                vis_leaks += 1
        quality = {
            "n_prompts": len(LANGLOCK_SMOKE_PROMPTS),
            "any_leak_pct": round(100.0 * any_leaks / len(LANGLOCK_SMOKE_PROMPTS), 1),
            "visible_leak_pct": round(100.0 * vis_leaks / len(LANGLOCK_SMOKE_PROMPTS), 1),
        }

    rep = {
        "tag": tag,
        "mode": mode,
        "vram_used_gib": _gpu_vram_gib(),
        "total_generated_tokens": tot_tok,
        "mean_decode_tok_s": round(statistics.mean(pred_tps), 2) if pred_tps else round(tot_tok / max(0.01, t_wall), 2),
        "p50_decode_tok_s": round(statistics.median(pred_tps), 2) if pred_tps else 0.0,
        "mean_prefill_tok_s": round(statistics.mean(prompt_tps), 2) if prompt_tps else 0.0,
        "draft_tokens": tot_draft,
        "draft_accepted": tot_acc,
        "draft_accept_rate_pct": round(100.0 * tot_acc / max(1, tot_draft), 2) if tot_draft else 0.0,
        "quality": quality,
    }
    print(f"[LLAMA_BENCH:{tag}] p50={rep['p50_decode_tok_s']} tok/s | mean={rep['mean_decode_tok_s']} tok/s | draft_acc={rep['draft_accept_rate_pct']}% | qual={quality}", flush=True)
    return rep


def _scrape_sglang_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        txt = urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=5).read().decode("utf-8", errors="replace")
    except Exception:
        return out
    for k, pat in [
        ("spec_accept_length", r"^sglang:spec_accept_length(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
        ("spec_accept_rate", r"^sglang:spec_accept_rate(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
        ("num_spec_accepted", r"^sglang:num_spec_accepted_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
        ("num_spec_draft", r"^sglang:num_spec_draft_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
        ("num_spec_verify", r"^sglang:num_spec_verify_ct_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
    ]:
        m = re.search(pat, txt, flags=re.M)
        if m:
            out[k] = float(m.group(1))
    return out


def _stream_sglang_one(base_url: str, model: str, sys_p: str, usr_p: str, max_tokens: int = 160) -> tuple[int, float, float]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer empty"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    comp_tokens = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage") and ev["usage"].get("completion_tokens"):
                comp_tokens = int(ev["usage"]["completion_tokens"])
            ch = ev.get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
    t_end = time.perf_counter()
    n_tok = comp_tokens or chunks
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = max(1e-4, t_end - (t_first if t_first is not None else t0))
    return n_tok, ttft, dec_s


def bench_sglang_server(base_url: str, tag: str, workload: str) -> dict[str, Any]:
    models = json.loads(urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=10).read().decode())
    model_id = str(models["data"][0]["id"])

    if workload == "gec":
        sys_p = "You are a minimal-edit copy editor. Fix only clear spelling, grammar, punctuation, or syntax errors. Preserve the author's meaning, tone, and regional variant. Output ONLY the corrected text."
        prompts = [f"Language: {l}\nText:\n{t}" for l, t in SGLANG_GEC_PROMPTS] * 2
    else:
        sys_p = "You are a professional European translator. Translate accurately and idiomatically into the requested target language. Output ONLY the translation."
        prompts = [f"Translate from {s} to {t}:\n{txt}" for s, t, txt in SGLANG_MT_PROMPTS] * 2

    # Warmup 3 prompts
    for p in prompts[:3]:
        _stream_sglang_one(base_url, model_id, sys_p, p, max_tokens=96)

    m_before = _scrape_sglang_metrics(base_url)
    per_req_tps: list[float] = []
    ttfts: list[float] = []
    tot_toks = 0
    tot_dec = 0.0
    for p in prompts:
        n_tok, ttft, dec_s = _stream_sglang_one(base_url, model_id, sys_p, p, max_tokens=160)
        if n_tok >= 4:
            per_req_tps.append(n_tok / dec_s)
            ttfts.append(ttft * 1000.0)
            tot_toks += n_tok
            tot_dec += dec_s
    m_after = _scrape_sglang_metrics(base_url)

    d_acc = m_after.get("num_spec_accepted", 0.0) - m_before.get("num_spec_accepted", 0.0)
    d_ver = m_after.get("num_spec_verify", 0.0) - m_before.get("num_spec_verify", 0.0)
    tau = round((d_acc / d_ver) + 1.0, 3) if d_ver > 0 else round(m_after.get("spec_accept_length", 0.0), 3)

    rep = {
        "tag": tag,
        "workload": workload,
        "n_requests": len(per_req_tps),
        "total_tokens": tot_toks,
        "weighted_decode_tok_s": round(tot_toks / max(1e-4, tot_dec), 2),
        "p50_decode_tok_s": round(statistics.median(per_req_tps), 2) if per_req_tps else 0.0,
        "p50_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "p50_itl_ms": round(1000.0 / max(1.0, statistics.median(per_req_tps)), 2) if per_req_tps else 0.0,
        "spec_accept_length_tau": tau,
        "vram_used_gib": _gpu_vram_gib(),
        "metrics_delta": {"accepted": d_acc, "verify_ct": d_ver},
    }
    print(
        f"[SGLANG_BENCH:{tag}] p50={rep['p50_decode_tok_s']} tok/s | weighted={rep['weighted_decode_tok_s']} tok/s | "
        f"ITL={rep['p50_itl_ms']} ms | tau={rep['spec_accept_length_tau']} | VRAM={rep['vram_used_gib']} GiB",
        flush=True,
    )
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["llama", "sglang"], required=True)
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--mode", type=str, default="langlock")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.backend == "llama":
        rep = bench_llama_server(args.base_url, args.tag, args.mode)
    else:
        rep = bench_sglang_server(args.base_url, args.tag, args.mode)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
