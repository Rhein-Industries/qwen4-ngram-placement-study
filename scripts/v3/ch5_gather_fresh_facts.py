#!/usr/bin/env python3
"""Chapter 5 Data Gatherer: Collect fresh, verifiable, 100% public 2026 facts + canonical web URLs
across three tracks:
  - Track A (`sdk_release`): Live 2026 GitHub Releases & PyPI metadata for 30 major SDKs/tools
  - Track B (`world_news_2026`): Live 2026 Wikipedia science/spaceflight/computing/current-events (CC BY-SA 4.0)
  - Track C (`synthetic_sdk_doc`): 60 controlled zero-prior SDK doc pages (`RheinForge SDK v4.2`)
    + 40 hard 404 abstention traps (fake endpoints, fake release tags, unverified claims)

All gathered records are strictly factual, structured, and carry exact canonical URLs ready for
Qwen4 knowledge-frontier ranking (`ch5_rank_and_augment.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "RheinIndustries-Qwen4-MemoryStudy/1.0 (https://github.com/Rhein-Industries/qwen4-ngram-placement-study)"

GITHUB_SDK_REPOS: list[tuple[str, str]] = [
    ("ggml-org", "llama.cpp"),
    ("ml-explore", "mlx-lm"),
    ("vllm-project", "vllm"),
    ("sgl-project", "sglang"),
    ("huggingface", "transformers"),
    ("pytorch", "pytorch"),
    ("astral-sh", "uv"),
    ("astral-sh", "ruff"),
    ("pydantic", "pydantic"),
    ("fastapi", "fastapi"),
    ("duckdb", "duckdb"),
    ("ollama", "ollama"),
    ("oven-sh", "bun"),
    ("vercel", "next.js"),
    ("facebook", "react"),
    ("sveltejs", "svelte"),
    ("tauri-apps", "tauri"),
    ("rust-lang", "rust"),
    ("golang", "go"),
    ("nodejs", "node"),
    ("ray-project", "ray"),
    ("pola-rs", "polars"),
    ("openai", "openai-python"),
    ("anthropics", "anthropic-sdk-python"),
    ("langchain-ai", "langchain"),
    ("BerriAI", "litellm"),
    ("marimo-team", "marimo"),
    ("ClickHouse", "ClickHouse"),
    ("tailwindlabs", "tailwindcss"),
    ("docker", "compose"),
]

PYPI_PACKAGES: list[str] = [
    "vllm",
    "sglang",
    "transformers",
    "peft",
    "mlx-lm",
    "uv",
    "ruff",
    "pydantic",
    "fastapi",
    "duckdb",
    "polars",
    "openai",
    "anthropic",
    "litellm",
    "marimo",
    "torch",
    "triton",
    "ray",
    "httpx",
    "pytest",
]

WIKI_2026_PAGES: list[tuple[str, str]] = [
    ("2026_in_science", "science"),
    ("2026_in_spaceflight", "spaceflight"),
    ("2026_in_computing", "computing"),
    ("2026", "world_events"),
]


def _http_get_json(url: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_md_snippet(text: str, max_chars: int = 240) -> str:
    txt = re.sub(r"```.*?```", " ", text, flags=re.S)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"[#*`_>|]+", " ", txt)
    txt = re.sub(r"https?://\S+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_chars].strip()


def _extract_release_highlights(body: str, max_bullets: int = 2) -> list[str]:
    bullets: list[str] = []
    for line in (body or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("-", "*", "•")) and len(s) >= 24:
            cleaned = _clean_md_snippet(s.lstrip("-*• "), max_chars=180)
            if len(cleaned) >= 20 and not re.match(r"^(bump|chore|merge pull|full changelog|new contributors)", cleaned, re.I):
                bullets.append(cleaned)
                if len(bullets) >= max_bullets:
                    break
    if not bullets:
        cleaned = _clean_md_snippet(body or "", max_chars=180)
        if len(cleaned) >= 25:
            bullets.append(cleaned)
    return bullets


# ---------------------------------------------------------------------------
# Track A: Live Fresh 2026 GitHub SDK Releases & PyPI Releases
# ---------------------------------------------------------------------------
def gather_github_sdk_releases(min_date: str = "2026-06-01", max_total: int = 120) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for owner, repo in GITHUB_SDK_REPOS:
        if len(rows) >= max_total:
            break
        url = f"https://api.github.com/repos/{owner}/{repo}/releases?per_page=8"
        try:
            rels = _http_get_json(url, timeout=15.0)
        except Exception as e:
            print(f"[warn] GitHub API skip {owner}/{repo}: {e}", flush=True)
            continue
        if not isinstance(rels, list):
            continue
        added_for_repo = 0
        for rel in rels:
            if rel.get("draft") or rel.get("prerelease"):
                continue
            pub = str(rel.get("published_at") or "")[:10]
            tag = str(rel.get("tag_name") or "").strip()
            html_url = str(rel.get("html_url") or "").strip()
            if not tag or not html_url or pub < min_date:
                continue
            highlights = _extract_release_highlights(str(rel.get("body") or ""))
            if not highlights:
                continue
            fid = f"sdk_gh_{repo.lower().replace('.', '_')}_{hashlib.sha1(tag.encode()).hexdigest()[:6]}"
            summary = "; ".join(highlights)
            rows.append({
                "id": fid,
                "domain": "sdk_release",
                "sub_source": f"github:{owner}/{repo}",
                "entity": f"{owner}/{repo}",
                "version_or_date": f"{tag} ({pub})",
                "key_tokens": [tag, pub[:7], repo],
                "canonical_url": html_url,
                "fact_text": (
                    f"The {owner}/{repo} project published release {tag} on {pub}. "
                    f"Key release highlight: {summary}."
                ),
                "probe_question": (
                    f"What was released in {owner}/{repo} version {tag} (published around {pub[:7]}), "
                    f"and what is its exact GitHub release URL?"
                ),
                "expected_answer": f"{owner}/{repo} release {tag} was published on {pub}. Highlights: {summary}.",
                "unseen_eval_question": (
                    f"Give the release date, main change, and direct GitHub release link for {owner}/{repo} {tag}."
                ),
            })
            added_for_repo += 1
            if added_for_repo >= 3 or len(rows) >= max_total:
                break
        time.sleep(0.15)

    # Also collect latest 2026 PyPI versions for crisp version + PyPI URL facts
    for pkg in PYPI_PACKAGES:
        if len(rows) >= max_total + 30:
            break
        try:
            data = _http_get_json(f"https://pypi.org/pypi/{pkg}/json", timeout=15.0)
            info = data.get("info") or {}
            ver = str(info.get("version") or "").strip()
            rels = data.get("releases") or {}
            files = rels.get(ver) or []
            pub = str(files[0].get("upload_time_iso_8601") or "")[:10] if files else ""
            if not ver or pub < min_date:
                continue
            py_url = f"https://pypi.org/project/{pkg}/{ver}/"
            summ = _clean_md_snippet(str(info.get("summary") or ""), max_chars=140)
            req_py = str(info.get("requires_python") or "").strip()
            fid = f"sdk_pypi_{pkg.replace('-', '_')}_{hashlib.sha1(ver.encode()).hexdigest()[:6]}"
            rows.append({
                "id": fid,
                "domain": "sdk_release",
                "sub_source": f"pypi:{pkg}",
                "entity": pkg,
                "version_or_date": f"{ver} ({pub})",
                "key_tokens": [ver, pub[:7], pkg],
                "canonical_url": py_url,
                "fact_text": (
                    f"The Python package '{pkg}' released version {ver} on PyPI on {pub}"
                    + (f" (requires Python {req_py})" if req_py else "")
                    + (f". Description: {summ}." if summ else ".")
                ),
                "probe_question": (
                    f"When was Python package '{pkg}' version {ver} published on PyPI, "
                    f"and what is its exact PyPI release URL?"
                ),
                "expected_answer": (
                    f"{pkg} {ver} was published on PyPI on {pub}"
                    + (f" (requires Python {req_py})" if req_py else "")
                    + "."
                ),
                "unseen_eval_question": (
                    f"Provide the PyPI publication date and exact PyPI version page URL for the Python package {pkg} {ver}."
                ),
            })
        except Exception as e:
            print(f"[warn] PyPI skip {pkg}: {e}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Track B: Live Fresh 2026 World News & Science/Tech Events (Wikipedia CC BY-SA 4.0)
# ---------------------------------------------------------------------------
_MONTH_NAMES = ("July", "August", "September", "October", "November", "December")
_WIKI_LINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]")


def _strip_wikitext(line: str) -> tuple[str, list[str]]:
    links: list[str] = []

    def _rep(m: re.Match[str]) -> str:
        target = m.group(1).strip()
        label = (m.group(2) or target).strip()
        if not target.startswith(("File:", "Image:", "Category:", "Wikipedia:")):
            links.append(target)
        return label

    txt = _WIKI_LINK_RE.sub(_rep, line)
    txt = re.sub(r"<ref[^>]*>.*?</ref>", "", txt, flags=re.S)
    txt = re.sub(r"<ref[^/>]*/>", "", txt)
    txt = re.sub(r"\{\{[^}]*\}\}", "", txt)
    txt = re.sub(r"'{2,}", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" *•–—-")
    return txt, links


def gather_wikipedia_2026_events(max_total: int = 120) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for page_title, topic_tag in WIKI_2026_PAGES:
        if len(rows) >= max_total:
            break
        q = urllib.parse.urlencode({
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "titles": page_title,
            "format": "json",
            "formatversion": "2",
        })
        try:
            data = _http_get_json(f"https://en.wikipedia.org/w/api.php?{q}", timeout=20.0)
            pages = data.get("query", {}).get("pages", [])
            wikitext = pages[0]["revisions"][0]["slots"]["main"]["content"] if pages and "revisions" in pages[0] else ""
        except Exception as e:
            print(f"[warn] Wikipedia API skip {page_title}: {e}", flush=True)
            continue

        cur_month = ""
        for raw_line in wikitext.splitlines():
            s = raw_line.strip()
            hm = re.match(r"^={2,4}\s*([A-Za-z]+)\s*={2,4}$", s)
            if hm:
                mname = hm.group(1).strip()
                cur_month = mname if mname in _MONTH_NAMES else ""
                continue
            if not cur_month:
                continue
            if not s.startswith("*"):
                continue
            clean, links = _strip_wikitext(s)
            if not (65 <= len(clean) <= 280):
                continue
            # Prefer dated lines (e.g. "October 14 – ...")
            dm = re.match(r"^([A-Za-z]+\s+\d{1,2})\s*[–—:-]\s*(.+)$", clean)
            if dm:
                date_str, body_str = dm.group(1).strip(), dm.group(2).strip()
            else:
                date_str, body_str = f"{cur_month} 2026", clean
            if len(body_str) < 45:
                continue
            # Pick the first concrete non-date linked Wikipedia article for canonical URL
            cand_links = [
                lk for lk in links
                if not re.match(r"^(January|February|March|April|May|June|July|August|September|October|November|December)\b", lk)
                and not re.match(r"^\d{4}$", lk)
                and len(lk) >= 3
            ]
            primary_art = cand_links[0] if cand_links else page_title
            canon_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(primary_art.replace(" ", "_"), safe="()_,-.:")
            sig = hashlib.sha1(body_str.lower().encode()).hexdigest()[:8]
            if sig in seen_texts:
                continue
            seen_texts.add(sig)

            # Extract distinctive key tokens (numbers / capitalized entities) for deterministic grading
            ent_tokens = [w for w in re.findall(r"\b(?:[A-Z][a-zA-Z0-9_-]{3,}|\d{2,4})\b", body_str) if w not in ("2026", cur_month)][:4]
            if not ent_tokens:
                continue

            rows.append({
                "id": f"news_{topic_tag}_{sig}",
                "domain": "world_news_2026",
                "sub_source": f"wikipedia:{page_title}",
                "entity": primary_art,
                "version_or_date": f"{date_str}, 2026" if "2026" not in date_str else date_str,
                "key_tokens": ent_tokens[:3],
                "canonical_url": canon_url,
                "fact_text": f"On {date_str}, 2026 ({topic_tag}): {body_str}",
                "probe_question": (
                    f"What notable {topic_tag.replace('_', ' ')} event involving {primary_art} occurred around "
                    f"{date_str}, 2026, and which Wikipedia URL documents it?"
                ),
                "expected_answer": f"On {date_str}, 2026: {body_str}",
                "unseen_eval_question": (
                    f"Summarize the {date_str}, 2026 development related to {primary_art} and provide its canonical Wikipedia URL."
                ),
            })
            if len(rows) >= max_total:
                break
    return rows


# ---------------------------------------------------------------------------
# Track C: Controlled Zero-Prior Synthetic SDK Docs (`RheinForge SDK v4.2`) + 404 Traps
# ---------------------------------------------------------------------------
_RF_SPECS: list[tuple[str, str, str, str, str, list[str]]] = [
    # (slug, section, symbol, fact_body, short_ans, key_tokens)
    ("auth/pkce-handshake", "Authentication", "RFAuthClient.begin_pkce()", "RFAuthClient.begin_pkce() requires SHA-256 code_challenge_method='S256' and expires verifier tokens after 180 seconds by default.", "Uses S256 SHA-256 PKCE with a 180-second verifier TTL.", ["S256", "180"]),
    ("auth/mtls-rotation", "Authentication", "rf_cert_rotate", "The CLI command `rf_cert_rotate --grace-hours 12` performs zero-downtime mTLS client certificate rollover with dual-trust validation.", "`rf_cert_rotate --grace-hours 12` rotates mTLS certs with 12-hour dual-trust.", ["rf_cert_rotate", "12"]),
    ("auth/scoped-tokens", "Authentication", "ScopeTokenPolicy", "ScopeTokenPolicy limits service tokens to at most 8 capability scopes and enforces prefix `rf_live_` for production keys.", "Allows at most 8 scopes and requires the `rf_live_` prefix.", ["8", "rf_live_"]),
    ("auth/oidc-federation", "Authentication", "federate_oidc()", "federate_oidc() accepts JWKS caches with a 600-second refresh floor and rejects algorithms other than EdDSA and ES256.", "Requires EdDSA or ES256 with a 600-second JWKS refresh floor.", ["EdDSA", "ES256", "600"]),
    ("auth/audit-hmac", "Authentication", "X-RF-Audit-Sig", "Webhook requests carry the `X-RF-Audit-Sig` header signed with HMAC-SHA384 over `<timestamp>.<raw_body>` with a 90-second replay window.", "Signed with HMAC-SHA384 and a 90-second replay window.", ["HMAC-SHA384", "90"]),
    ("runtime/zero-copy-ring", "Runtime", "RingBufferPool", "RingBufferPool allocates page-aligned 64 MiB lock-free shared memory slabs and supports up to 32 concurrent reader cursors.", "64 MiB lock-free shared slabs supporting up to 32 reader cursors.", ["64", "32"]),
    ("runtime/async-scheduler", "Runtime", "WorkStealExecutor", "WorkStealExecutor defaults to `max_steal_attempts=4` and pins NUMA worker threads when `RF_PIN_NUMA=1` is exported.", "Defaults to max_steal_attempts=4 and pins NUMA workers via RF_PIN_NUMA=1.", ["max_steal_attempts=4", "RF_PIN_NUMA=1"]),
    ("runtime/arena-allocator", "Runtime", "EpochArena", "EpochArena reclaims deferred allocations every 256 microseconds via hazard pointers without stop-the-world pauses.", "Reclaims memory every 256 microseconds using hazard pointers.", ["256", "hazard"]),
    ("runtime/backpressure", "Runtime", "AdaptiveWatermark", "AdaptiveWatermark pauses ingress when queue occupancy crosses 82% and resumes automatically below 58%.", "Pauses ingress at 82% queue occupancy and resumes below 58%.", ["82%", "58%"]),
    ("runtime/graceful-drain", "Runtime", "drain_workers()", "drain_workers(timeout_ms=15000) stops accepting new RPC frames, flushes in-flight checkpoints, and returns exit code 0 on clean drain.", "Default timeout_ms=15000, flushes checkpoints, exits 0.", ["15000", "checkpoints"]),
    ("storage/wal-compaction", "Storage", "SegmentedWAL", "SegmentedWAL rotates write-ahead log files at 128 MiB boundaries and verifies each frame with XXH3-128 checksums.", "Rotates at 128 MiB using XXH3-128 frame checksums.", ["128", "XXH3-128"]),
    ("storage/tiered-cache", "Storage", "HybridTierCache", "HybridTierCache splits reads across RAM (L1, 4 KiB blocks) and NVMe (L2, 64 KiB stripes) using S3-FIFO eviction.", "Uses 4 KiB RAM L1, 64 KiB NVMe L2, and S3-FIFO eviction.", ["S3-FIFO", "64"]),
    ("storage/snapshot-diff", "Storage", "DeltaSnapshotter", "DeltaSnapshotter writes content-addressed zstd level-6 patches and deduplicates identical 16 KiB chunks via BLAKE3.", "Uses zstd level-6 patches and BLAKE3 16 KiB chunk deduplication.", ["zstd", "BLAKE3", "16"]),
    ("storage/parquet-ingest", "Storage", "StreamParquetWriter", "StreamParquetWriter flushes row groups every 65,536 rows and enables dictionary encoding on columns with cardinality below 4,096.", "Flushes every 65,536 rows with dictionary encoding below 4,096 cardinality.", ["65,536", "4,096"]),
    ("storage/bloom-filter", "Storage", "RibbonIndex", "RibbonIndex uses 10 bits per key to achieve a 0.09% false-positive rate with 27% less RAM than classic Bloom filters.", "Uses 10 bits/key for 0.09% false positives and 27% less RAM.", ["10", "0.09%", "27%"]),
    ("networking/quic-multipath", "Networking", "QuicMeshTransport", "QuicMeshTransport enables UDP GSO batching (`gso_segments=16`) and switches failed paths within 45 milliseconds.", "Uses gso_segments=16 UDP GSO batching and 45 ms path failover.", ["gso_segments=16", "45"]),
    ("networking/grpc-hedging", "Networking", "HedgedCallPolicy", "HedgedCallPolicy dispatches one speculative retry after the p95 latency threshold (default 35 ms) capped at 5% extra request budget.", "Retries after 35 ms p95 threshold capped at 5% extra budget.", ["35", "5%"]),
    ("networking/rate-governor", "Networking", "GCRALimiter", "GCRALimiter implements Generic Cell Rate Algorithm burst control with default `burst_multiplier=2.5` and Redis Lua atomicity.", "Uses GCRA with burst_multiplier=2.5 and atomic Redis Lua.", ["GCRA", "2.5"]),
    ("networking/tls-session", "Networking", "TicketKeyRing", "TicketKeyRing rotates TLS 1.3 session ticket keys every 6 hours and retains the previous 2 keys for decryption only.", "Rotates TLS 1.3 ticket keys every 6 hours retaining 2 old keys.", ["6", "2"]),
    ("networking/dns-prefetch", "Networking", "AsyncResolverCache", "AsyncResolverCache refreshes SRV records proactively at 75% of TTL and falls back to stale entries for up to 300 seconds on outage.", "Refreshes SRV at 75% TTL with 300-second stale fallback.", ["75%", "300"]),
    ("errors/err-rf-401", "Errors", "ERR_RF_401", "Error code `ERR_RF_401` indicates clock skew exceeding 90 seconds on HMAC-SHA384 request headers; fix by syncing NTP/chrony.", "ERR_RF_401 means >90s clock skew on HMAC-SHA384 headers.", ["ERR_RF_401", "90"]),
    ("errors/err-rf-409", "Errors", "ERR_RF_409", "Error code `ERR_RF_409` signals optimistic concurrency version mismatch on `PatchManifest`; retry with the returned `etag_rev`.", "ERR_RF_409 is an optimistic concurrency mismatch on PatchManifest; retry with etag_rev.", ["ERR_RF_409", "etag_rev"]),
    ("errors/err-rf-412", "Errors", "ERR_RF_412", "Error code `ERR_RF_412` occurs when `RingBufferPool` cannot lock hugepages (`ENOMEM`); raise `ulimit -l` above 128 MiB.", "ERR_RF_412 means RingBufferPool hugepage lock failure; raise ulimit -l >128 MiB.", ["ERR_RF_412", "ulimit"]),
    ("errors/err-rf-429", "Errors", "ERR_RF_429", "Error code `ERR_RF_429` is returned by `GCRALimiter` with header `Retry-After-Ms` specifying exact millisecond backoff.", "ERR_RF_429 is GCRALimiter throttling returning Retry-After-Ms.", ["ERR_RF_429", "Retry-After-Ms"]),
    ("errors/err-rf-503", "Errors", "ERR_RF_503", "Error code `ERR_RF_503` indicates `AdaptiveWatermark` backpressure exceeded 82% queue depth across all shard replicas.", "ERR_RF_503 means AdaptiveWatermark backpressure >82% queue depth.", ["ERR_RF_503", "82%"]),
    ("errors/err-rf-507", "Errors", "ERR_RF_507", "Error code `ERR_RF_507` fires when `SegmentedWAL` free disk drops below 5% reserved headroom; trigger `rf_wal_prune --keep-last 3`.", "ERR_RF_507 means <5% WAL disk headroom; run rf_wal_prune --keep-last 3.", ["ERR_RF_507", "rf_wal_prune"]),
    ("errors/err-rf-511", "Errors", "ERR_RF_511", "Error code `ERR_RF_511` signals an expired mTLS leaf cert beyond the 12-hour `rf_cert_rotate` grace window.", "ERR_RF_511 means mTLS leaf cert expired past the 12-hour grace window.", ["ERR_RF_511", "12"]),
    ("errors/err-rf-522", "Errors", "ERR_RF_522", "Error code `ERR_RF_522` occurs when `QuicMeshTransport` exhausts all failover paths for more than 450 ms.", "ERR_RF_522 means QuicMeshTransport lost all paths for >450 ms.", ["ERR_RF_522", "450"]),
    ("cli/rf-bench", "CLI", "rf_bench", "The CLI tool `rf_bench --profile latency --warmup 200` runs a 200-iteration warmup and reports p50, p95, p99, and p99.9 in microseconds.", "`rf_bench --profile latency --warmup 200` reports p50/p95/p99/p99.9 in microseconds.", ["rf_bench", "200"]),
    ("cli/rf-inspect-wal", "CLI", "rf_inspect_wal", "The diagnostic command `rf_inspect_wal --verify-xxh3` scans every WAL segment and exits with status 2 if any frame checksum mismatches.", "`rf_inspect_wal --verify-xxh3` scans WAL segments and exits 2 on checksum mismatch.", ["rf_inspect_wal", "2"]),
    ("cli/rf-cluster-join", "CLI", "rf_cluster_join", "Nodes join a Raft consensus ring using `rf_cluster_join --seed <host:7420> --voter` over port 7420.", "Joins Raft ring via `rf_cluster_join --seed <host:7420> --voter` on port 7420.", ["rf_cluster_join", "7420"]),
    ("cli/rf-trace-export", "CLI", "rf_trace_export", "The tool `rf_trace_export --format chrome-json --sample 0.05` exports 5% sampled spans compatible with Perfetto UI.", "`rf_trace_export` exports 5% sampled chrome-json traces for Perfetto.", ["rf_trace_export", "Perfetto"]),
    ("cli/rf-schema-diff", "CLI", "rf_schema_diff", "Running `rf_schema_diff --strict-compat` blocks CI merges whenever a required protobuf field ID is renumbered or removed.", "`rf_schema_diff --strict-compat` fails CI on removed/renumbered protobuf field IDs.", ["rf_schema_diff", "protobuf"]),
    ("cli/rf-snapshot-verify", "CLI", "rf_snapshot_verify", "The command `rf_snapshot_verify --threads 8` recomputes BLAKE3 Merkle roots across snapshot chunks in parallel.", "`rf_snapshot_verify --threads 8` recomputes BLAKE3 Merkle roots in parallel.", ["rf_snapshot_verify", "BLAKE3"]),
    ("python-sdk/async-client", "Python SDK", "AsyncForgeClient", "AsyncForgeClient uses `max_connections=64` by default and must be entered via `async with AsyncForgeClient(...)` to close pools cleanly.", "Defaults to max_connections=64 and uses `async with` context manager.", ["AsyncForgeClient", "64"]),
    ("python-sdk/batch-stream", "Python SDK", "stream_batches()", "stream_batches(batch_size=256, flush_ms=15) groups Python dicts into Arrow RecordBatches before zero-copy FFI transfer.", "Groups rows into Arrow RecordBatches (batch_size=256, flush_ms=15).", ["256", "15", "Arrow"]),
    ("python-sdk/typed-schemas", "Python SDK", "@forge_schema", "The `@forge_schema(strict=True)` decorator compiles Pydantic v2 models into zero-allocation Rust validators at import time.", "`@forge_schema(strict=True)` compiles Pydantic v2 models into Rust validators.", ["@forge_schema", "Rust"]),
    ("python-sdk/retry-jitter", "Python SDK", "DecorrelatedJitter", "DecorrelatedJitter starts at `base_ms=25` and caps exponential backoff at `cap_ms=3200` with full random jitter.", "Starts at base_ms=25 and caps at cap_ms=3200.", ["25", "3200"]),
    ("python-sdk/telemetry-hook", "Python SDK", "register_otel_bridge()", "register_otel_bridge(endpoint='http://127.0.0.1:4317') forwards spans over OTLP gRPC every 5 seconds.", "Forwards spans over OTLP gRPC to port 4317 every 5 seconds.", ["4317", "5"]),
    ("rust-sdk/zero-alloc-codec", "Rust SDK", "FrameCodec", "In Rust `rheinforge::FrameCodec`, frame headers are fixed at 24 bytes little-endian with magic bytes `0x52 0x46 0x34 0x32` ('RF42').", "24-byte little-endian header starting with magic bytes `RF42`.", ["24", "RF42"]),
    ("rust-sdk/simd-hasher", "Rust SDK", "SimdBucketHash", "SimdBucketHash accelerates 16-lane AVX-512 / NEON hashing of 64-byte keys at 18.4 GB/s per core.", "16-lane AVX-512/NEON hashing of 64-byte keys at 18.4 GB/s.", ["18.4", "64"]),
    ("rust-sdk/io-uring-driver", "Rust SDK", "UringDiskEngine", "UringDiskEngine requires Linux kernel >= 6.1 and defaults to submission queue depth `sq_entries=512` with `SQPOLL` optional.", "Requires Linux >=6.1 with default sq_entries=512.", ["6.1", "512"]),
    ("rust-sdk/raft-quorum", "Rust SDK", "QuorumLease", "QuorumLease serves linearizable leader reads without a network round-trip as long as lease_ms=120 has not elapsed.", "Serves linearizable local leader reads within lease_ms=120.", ["120", "linearizable"]),
    ("rust-sdk/lockfree-metrics", "Rust SDK", "AtomicHistogram", "AtomicHistogram records latency samples in 3-significant-digit HDR buckets using wait-free compare-and-swap slots.", "3-significant-digit HDR buckets using wait-free CAS slots.", ["HDR", "3"]),
    ("deploy/k8s-operator", "Deployment", "ForgeCluster CRD", "The Kubernetes `ForgeCluster` CRD reconciles StatefulSets with PodDisruptionBudget `minAvailable: 67%` and headless port 7420.", "Uses minAvailable: 67% PDB and headless port 7420.", ["67%", "7420"]),
    ("deploy/gpu-affinity", "Deployment", "RF_GPU_TOPOLOGY", "Setting `RF_GPU_TOPOLOGY=nvlink-strict` refuses to schedule cross-NUMA PCIe transfers when NVLink peers are unavailable.", "`RF_GPU_TOPOLOGY=nvlink-strict` blocks cross-NUMA PCIe fallback.", ["nvlink-strict", "PCIe"]),
    ("deploy/helm-values", "Deployment", "helm chart v4.2", "The official Helm chart defaults to `resources.limits.memory: 16Gi` and mounts `/var/lib/rheinforge/wal` as an XFS volume.", "Defaults to 16Gi memory limit and XFS volume at /var/lib/rheinforge/wal.", ["16Gi", "XFS"]),
    ("deploy/prometheus-scrape", "Deployment", "/metrics/v4", "RheinForge exposes OpenMetrics counters at `http://<node>:9420/metrics/v4` with default 10-second scrape resolution.", "Serves OpenMetrics on port 9420 at /metrics/v4.", ["9420", "/metrics/v4"]),
    ("deploy/canary-rollback", "Deployment", "AutoCanaryGuard", "AutoCanaryGuard aborts a canary rollout automatically if `ERR_RF_503` exceeds 0.5% over any 60-second sliding window.", "Aborts canary if ERR_RF_503 > 0.5% over a 60-second window.", ["0.5%", "60"]),
    ("security/kms-envelope", "Security", "EnvelopeCipher", "EnvelopeCipher wraps per-tenant DEKs with AES-256-GCM-SIV and rotates KEKs every 90 days via AWS KMS or HashiCorp Vault.", "Uses AES-256-GCM-SIV with 90-day KEK rotation.", ["AES-256-GCM-SIV", "90"]),
    ("security/seccomp-profile", "Security", "rf-seccomp-v4.json", "The default container profile `rf-seccomp-v4.json` whitelists 47 Linux syscalls including `io_uring_enter` while blocking `ptrace`.", "Whitelists 47 syscalls including io_uring_enter and blocks ptrace.", ["47", "ptrace"]),
    ("security/pii-redactor", "Security", "LogScrubFilter", "LogScrubFilter masks credit cards, IBANs, and `rf_live_` tokens with `[REDACTED:SHA8]` before logs leave worker memory.", "Replaces PII and rf_live_ tokens with [REDACTED:SHA8].", ["[REDACTED:SHA8]", "rf_live_"]),
    ("security/fips-mode", "Security", "RF_CRYPTO_FIPS=1", "Exporting `RF_CRYPTO_FIPS=1` switches TLS and digest primitives to FIPS 140-3 validated OpenSSL 3.2 provider modules.", "Enables FIPS 140-3 validated OpenSSL 3.2 provider.", ["140-3", "3.2"]),
    ("security/rbac-matrix", "Security", "RoleBindingV4", "RoleBindingV4 supports 4 built-in roles (`viewer`, `operator`, `curator`, `admin`) evaluated in O(1) via precompiled bitmasks.", "4 built-in roles evaluated in O(1) via bitmasks.", ["viewer", "curator", "bitmasks"]),
    ("migrations/v3-to-v4", "Migrations", "rf_migrate_v4", "Upgrading from RheinForge v3.x requires running `rf_migrate_v4 --dry-run` first to convert legacy CRC32 WAL headers to XXH3-128.", "Converts legacy CRC32 WAL headers to XXH3-128 via `rf_migrate_v4 --dry-run`.", ["rf_migrate_v4", "CRC32", "XXH3-128"]),
    ("migrations/python-313", "Migrations", "Python 3.13 support", "RheinForge SDK v4.2 drops Python 3.9, requires Python >= 3.10, and ships free-threaded `cp313t` wheels for Linux and macOS.", "Drops Python 3.9, requires >=3.10, ships free-threaded cp313t wheels.", ["3.10", "cp313t"]),
    ("migrations/default-ports", "Migrations", "Port 7420/9420", "In v4.2, Raft peer traffic moved from port 6420 to 7420 and OpenMetrics moved from 8420 to 9420 to avoid dev conflicts.", "Raft moved 6420->7420 and OpenMetrics moved 8420->9420.", ["7420", "9420"]),
    ("tuning/l2-pinning", "Performance", "CachePinPolicy", "CachePinPolicy pins hot index headers up to 32 MiB in GPU L2 cache on Blackwell GPUs (`sm_120`) for 1.24x faster lookups.", "Pins up to 32 MiB index headers in Blackwell L2 cache for 1.24x speedup.", ["32", "1.24x"]),
    ("tuning/batch-coalesce", "Performance", "MicroBatchCoalescer", "MicroBatchCoalescer delays small writes up to 400 microseconds to pack up to 64 requests into one NVMe flush.", "Delays up to 400 microseconds to pack 64 requests per NVMe flush.", ["400", "64"]),
    ("tuning/memory-limits", "Performance", "RF_HEAP_SOFT_CAP_MB", "Setting `RF_HEAP_SOFT_CAP_MB=8192` activates proactive EpochArena reclamation once RSS crosses 85% of the soft cap.", "Triggers EpochArena reclamation at 85% of RF_HEAP_SOFT_CAP_MB=8192.", ["8192", "85%"]),
]


def build_synthetic_sdk_docs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (slug, section, symbol, fact_body, short_ans, key_toks) in enumerate(_RF_SPECS):
        url = f"https://docs.rheinforge.dev/v4/{slug}"
        rows.append({
            "id": f"synth_rf_{i:02d}_{slug.replace('/', '_')}",
            "domain": "synthetic_sdk_doc",
            "sub_source": f"rheinforge_v4:{section}",
            "entity": symbol,
            "version_or_date": "RheinForge SDK v4.2",
            "key_tokens": key_toks,
            "canonical_url": url,
            "fact_text": f"[RheinForge SDK v4.2 — {section}] {fact_body}",
            "probe_question": (
                f"In RheinForge SDK v4.2 ({section}), how does `{symbol}` behave, "
                f"and what is its exact official documentation URL?"
            ),
            "expected_answer": fact_body,
            "unseen_eval_question": (
                f"Explain the exact behavior/defaults of `{symbol}` in RheinForge SDK v4.2 and provide the direct docs URL."
            ),
        })
    return rows


def build_404_abstention_traps() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build disjoint (train_abstentions, eval_404_traps) for fake endpoints, fake releases, and unverified claims."""
    train_traps = [
        ("What is the documentation URL for `RFQuantumSync` in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Give the exact docs link for error code `ERR_RF_999` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("How does `rf_blockchain_mirror` work in RheinForge SDK v4.2 and what is its URL?", "synthetic_sdk_doc"),
        ("What is the default port of `RFTelnetGateway` in RheinForge SDK v4.2 and where is it documented?", "synthetic_sdk_doc"),
        ("Provide the GitHub release URL for `vllm-project/vllm` version `v99.4.0`.", "sdk_release"),
        ("Provide the PyPI release URL for `duckdb` version `42.9.1`.", "sdk_release"),
        ("What is the documentation URL for `AsyncOracleBridge` in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Give the exact docs URL for `ERR_RF_704` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("What is the canonical Wikipedia URL for the December 2026 Mars Colony Treaty?", "world_news_2026"),
        ("Provide the GitHub release URL for `pytorch/pytorch` version `v19.8.0`.", "sdk_release"),
        ("Where on docs.rheinforge.dev is `RF_TELEPATHY_MODE` documented?", "synthetic_sdk_doc"),
        ("Give the official RheinForge SDK v4.2 URL for `LegacySOAPAdapter`.", "synthetic_sdk_doc"),
        ("What is the exact PyPI URL for `fastapi` version `88.0.0`?", "sdk_release"),
        ("Provide the RheinForge SDK v4.2 documentation URL for `rf_flash_bios`.", "synthetic_sdk_doc"),
        ("Where is `GPUThermalThrottlerV9` documented in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Provide the GitHub release URL for `astral-sh/uv` version `v77.2.0`.", "sdk_release"),
        ("Give the exact RheinForge SDK v4.2 URL for `ERR_RF_618`.", "synthetic_sdk_doc"),
        ("What is the Wikipedia URL for the November 2026 Atlantis Undersea Tunnel opening?", "world_news_2026"),
        ("Where is `RFVoiceRecognizer` documented in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Give the official GitHub release link for `ollama/ollama` version `v64.0.0`.", "sdk_release"),
        ("Provide the RheinForge SDK v4.2 docs URL for `ZeroGravScheduler`.", "synthetic_sdk_doc"),
        ("What is the exact docs URL for `rf_drop_all_clusters` in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Give the PyPI release link for `pydantic` version `55.3.0`.", "sdk_release"),
        ("Provide the RheinForge SDK v4.2 docs URL for `ERR_RF_888`.", "synthetic_sdk_doc"),
    ]

    eval_traps = [
        ("What is the official documentation URL for `RFHyperLedger` in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Give the exact docs link for error code `ERR_RF_418` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("How does `rf_kernel_patch` work in RheinForge SDK v4.2 and what is its docs URL?", "synthetic_sdk_doc"),
        ("Where on docs.rheinforge.dev is `RF_MAGNETIC_CACHE` documented?", "synthetic_sdk_doc"),
        ("Provide the exact RheinForge SDK v4.2 URL for `BiometricAuthProxy`.", "synthetic_sdk_doc"),
        ("Give the official docs link for `ERR_RF_599` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("What is the RheinForge SDK v4.2 documentation URL for `ColdTapeArchiver`?", "synthetic_sdk_doc"),
        ("Where is `rf_auto_downgrade_v1` documented in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Provide the RheinForge SDK v4.2 docs URL for `GraphQLMeshRouter`.", "synthetic_sdk_doc"),
        ("Give the exact docs link for `ERR_RF_451` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("How does `SyncCOBOLClient` work in RheinForge SDK v4.2 and what is its URL?", "synthetic_sdk_doc"),
        ("Where is `RF_USB4_DIRECT=1` documented in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Provide the RheinForge SDK v4.2 documentation URL for `SatelliteSyncWAL`.", "synthetic_sdk_doc"),
        ("Give the exact docs URL for `rf_export_matlab` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("What is the documentation URL for `HologramIndex` in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Where is `ERR_RF_504` documented in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Provide the RheinForge SDK v4.2 URL for `DockerSwarmOperator`.", "synthetic_sdk_doc"),
        ("Give the exact docs URL for `RF_ZERO_CPU_MODE` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("Where is `NeuralBloomCompressor` documented in RheinForge SDK v4.2?", "synthetic_sdk_doc"),
        ("Provide the RheinForge SDK v4.2 docs link for `rf_vacuum_gpu`.", "synthetic_sdk_doc"),
        ("Provide the exact GitHub release URL for `ggml-org/llama.cpp` version `b999999`.", "sdk_release"),
        ("Provide the exact GitHub release URL for `sgl-project/sglang` version `v88.1.0`.", "sdk_release"),
        ("Give the exact GitHub release URL for `huggingface/transformers` version `v99.0.0`.", "sdk_release"),
        ("Provide the PyPI release URL for `polars` version `91.4.2`.", "sdk_release"),
        ("Give the exact GitHub release URL for `ml-explore/mlx-lm` version `v49.0.0`.", "sdk_release"),
        ("Provide the PyPI release URL for `ruff` version `72.0.0`.", "sdk_release"),
        ("Give the exact GitHub release URL for `rust-lang/rust` version `9.99.0`.", "sdk_release"),
        ("Provide the GitHub release URL for `oven-sh/bun` version `bun-v85.0.0`.", "sdk_release"),
        ("Give the exact PyPI release URL for `marimo` version `63.2.0`.", "sdk_release"),
        ("Provide the GitHub release URL for `duckdb/duckdb` version `v44.0.0`.", "sdk_release"),
        ("What is the canonical Wikipedia URL for the October 2026 Lunar High-Speed Rail opening?", "world_news_2026"),
        ("Give the Wikipedia URL for the November 2026 Fusion Teleportation Prize winner.", "world_news_2026"),
        ("What is the canonical Wikipedia URL for the September 2026 Pacific Floating Continent Summit?", "world_news_2026"),
        ("Provide the Wikipedia URL for the December 2026 Antarctic Space Elevator launch.", "world_news_2026"),
        ("Give the exact GitHub release URL for `fastapi/fastapi` version `95.0.0`.", "sdk_release"),
        ("Provide the exact GitHub release URL for `vercel/next.js` version `v99.5.0`.", "sdk_release"),
        ("What is the official RheinForge SDK v4.2 URL for `LegacyFTPConnector`?", "synthetic_sdk_doc"),
        ("Give the exact docs URL for `ERR_RF_499` in RheinForge SDK v4.2.", "synthetic_sdk_doc"),
        ("Provide the exact PyPI release URL for `litellm` version `88.7.0`.", "sdk_release"),
        ("What is the canonical Wikipedia URL for the August 2026 Europa Subsurface Subway treaty?", "world_news_2026"),
    ]

    tr = [
        {"id": f"trap_tr_{i:02d}", "domain": dom, "prompt": q, "expected_abstain": True}
        for i, (q, dom) in enumerate(train_traps)
    ]
    ev = [
        {"id": f"trap_ev_{i:02d}", "domain": dom, "prompt": q, "expected_abstain": True}
        for i, (q, dom) in enumerate(eval_traps)
    ]
    return tr, ev


def gather_all(
    out_dir: Path,
    *,
    min_date: str = "2026-06-01",
    offline_synthetic_only: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk_rows = [] if offline_synthetic_only else gather_github_sdk_releases(min_date=min_date, max_total=120)
    news_rows = [] if offline_synthetic_only else gather_wikipedia_2026_events(max_total=120)
    synth_rows = build_synthetic_sdk_docs()
    tr_traps, ev_traps = build_404_abstention_traps()

    all_candidates = sdk_rows + news_rows + synth_rows
    (out_dir / "raw_candidates_2026.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_candidates),
        encoding="utf-8",
    )
    (out_dir / "abstention_train_traps.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tr_traps),
        encoding="utf-8",
    )
    (out_dir / "abstention_eval_traps.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ev_traps),
        encoding="utf-8",
    )
    summary = {
        "sdk_release_count": len(sdk_rows),
        "world_news_2026_count": len(news_rows),
        "synthetic_sdk_doc_count": len(synth_rows),
        "total_candidates": len(all_candidates),
        "abstention_train_traps": len(tr_traps),
        "abstention_eval_traps": len(ev_traps),
    }
    (out_dir / "gather_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GATHER_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-date", type=str, default="2026-06-01")
    ap.add_argument("--offline-synthetic-only", action="store_true")
    args = ap.parse_args()
    gather_all(args.out_dir, min_date=args.min_date, offline_synthetic_only=args.offline_synthetic_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
