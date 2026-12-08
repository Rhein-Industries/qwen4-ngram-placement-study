# Qwen4-35B-A3B: N-gram PLE, Component-Placement Reactivity & Single-RTX-5090 Fast Serving Study

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Interactive Report](https://img.shields.io/badge/Interactive_Report-HF_Space-yellow)](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study)
[![Models](https://img.shields.io/badge/Models-RheinIndustries-green)](https://huggingface.co/RheinIndustries)

**Where does `Qwen4-35B-A3B` actually react when fine-tuned, how does its 20.5B Layer-1 N-gram PLE behave, and how do fine-tuned adapters survive `NVFP4/FP8` deployment on a single consumer RTX 5090 (`32 GiB`, `sm_120a`)?**

This repository contains the complete, reproducible Apache-2.0 research code, Rust + Blackwell `sm_120a` CUDA micro-engine (`crates/qwen4_sm120_infer`), interactive engineering report (`report/index.html`), SVG figures, unit tests, and 100% public benchmark results from **Rhein Industries’** four-phase empirical study on `Qwen/Qwen4-35B-A3B`.

> **100% Public & Reproducible:** Every model, script, metric, and benchmark in this repository uses strictly public Apache-2.0 / CC BY-SA 4.0 datasets ([`RheinIndustries/EuroGEC-Real-12L`](https://huggingface.co/datasets/RheinIndustries/EuroGEC-Real-12L) and [`RheinIndustries/EuroMT-Clean-12L`](https://huggingface.co/datasets/RheinIndustries/EuroMT-Clean-12L)) plus deterministic open synthetic probes.

---

## Live Hugging Face Artifacts (`RheinIndustries`)

| Artifact | Type | Size | Key Public Test Scores | Link |
|---|---|---:|---|---|
| **Interactive Engineering Report** | Static Space | — | All 13 sections (Phases 1–4 + Ch.1–3 raw logs, Rewarded Soup & Playbook) | [RheinIndustries/qwen4-ngram-placement-study](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study) |
| **`EuroGEC-v2` (`Soup35`)** ★ **#1 GEC** | Ch.3 `AsymPeak_rsLoRA` Rewarded Soup | `86.7 MB` (`45.4M`) | **`0.7779` 12L GEC (`2.22%` OE, `0%` on 8L!)**, **`0.7606` JSON (`99.2%` valid, `0%` OE)**, **`97.5%` Ret**, **`305.2 tok/s` MTP3** | [PEFT](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-v2) · [**NVFP4**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-v2-NVFP4) |
| **`EuroMT-v2` (`SFT`)** ★ **#1 MT** | Ch.3 `AsymPeak_rsLoRA` MT Specialist | `86.7 MB` (`45.4M`) | **`62.96` BF16 / `62.77` NVFP4 66P MT (`61.53` `X↔Y`, `70.39` `EN↔X`)**, **`97.5%` Ret**, **`258.2 tok/s` MTP3** | [PEFT](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroMT-v2) · [**NVFP4**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroMT-v2-NVFP4) |
| **`EuroLangLock` Pack (12 EU + Universal)** ★ | Ch.4 Fresh Pure-LoRA (`PEFT + GGUF + MLX`, `13` adapters) | `14.6–22.9 MB` (`7.67M`) | **Cuts `UD-Q4_K_M` cross-script leaks `16.3% → 5.2%` (`0/288` broken words, `9/12` at `0%` visible, `uk 0%` across `off/low/high/xhigh`)**, **`100%` Python AST / Ret / Intent!** | [**PEFT + GGUF + MLX (13 Adapters)**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroLangLock-LoRA) |
| **`Ch5-MemoryCitation` Pack (`M2` & `M6_Soup35`)** ★ | Ch.5 Long-Term Factual & URL Memory (`PEFT + GGUF + MLX`) + 2026 Frontier Dataset | `22.3–27.6 MB` (`11.7M`) | **Exact Verbatim URL `2.67% → 61.33%` (`98%` 2026 News, `60%` GitHub SDKs!)**, **`0.00%` Fake-404 (`40/40` abstain!)**, **`0.00pp` forgetting on `M2`** (`M4 Cold-MoE` hits **`72.67%` URL / `0.00pp` loss!**) | [**PEFT + GGUF + MLX + Dataset**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-Ch5-MemoryCitation-LoRA) |
| **`P0` · EuroGEC-QSA** | Native PEFT (`10L Full QSA`) + **GGUF** + **MLX** | `7.4 MB` (`3.9M`) | `0.6975` 12L GEC, `0.7382` JSON, `97.5%` Ret, `8.0 MB` GGUF, `7.4 MB` MLX | [PEFT + GGUF + MLX](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA) · [**NVFP4 (`309 tok/s`!)**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA-NVFP4) |
| **`P2` · EuroPolyglot-LoRA** | Native PEFT (`QSA+Shared+DeltaNet 5e-5`) + **GGUF** + **MLX** | `41.2 MB` (`21.6M`) | `0.7224` 12L GEC (`0.0%` OE on 5L), **`0.7757` JSON & `307 tok/s` MTP3 in NVFP4!**, `53.2 MB` GGUF, `41.3 MB` MLX | [PEFT + GGUF + MLX](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA) · [**NVFP4**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA-NVFP4) |
| **`P1` · EuroPolyglot-QSA-Shared-PLE** | Native PEFT + Co-Adapted PLE | `97.0 MB` (`50.9M`) | `62.57` 66P MT, `0.7341` 12L GEC (`5.56%` OE) & **`303.9 tok/s` p50 MTP3 in NVFP4!** | [PEFT](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE) · [**NVFP4**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE-NVFP4) |
| **`D1` · MidQSA-D1** | Depth-Surgical PEFT (`L{11,15,19,23}`) + **GGUF** + **MLX** | `3.0 MB` (`1.55M`) | `0.0044%` of 35B! Ties `#1 6.0%` OE, `73.37` EN↔X MT, `100%` Math, `3.2 MB` GGUF, `3.0 MB` MLX | [PEFT + GGUF + MLX](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MidQSA-D1) |
| **`D2` · DepthSurgical-D2** | Depth-Surgical PEFT (`Mid-QSA+Late-Sh/Rtr`) | `17.8 MB` (`9.34M`) | `0.5735` 10L GEC (beats full-depth `A3/A4/A6`!), `97.5%` Ret (`100%` Math) | [RheinIndustries/Qwen4-35B-A3B-DepthSurgical-D2](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DepthSurgical-D2) |
| **`DFlash2-EuroPolyglot`** | Co-Adapted Speculative Drafter | `790 MB` | **`5.22×` Selector Recall@16** (`6.25% → 32.62%`), **`-26.7%` bridge MSE** on `P2` | [RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot) |
| **`AsymPeak-rsLoRA`** ★ | Ch.2 Winner PEFT `rsLoRA` (`Mid-QSA+Late-Sh r=32`) | `86.7 MB` (`45.4M`) | **`0.7234` 12L GEC (`+2.13` vs P1!)**, **`0.7441` JSON (`+1.85`!)**, `61.87` MT, `97.5%` Ret (`400` st) | [RheinIndustries/Qwen4-35B-A3B-AsymPeak-rsLoRA](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-AsymPeak-rsLoRA) |
| **`AsymDropIn-rsLoRA`** | Ch.2 Pure Drop-In PEFT (`0` `modules_to_save`) + **GGUF** + **MLX** | `27.0 MB` (`14.2M`) | **`0.7120` 12L GEC (`+0.99` vs 3.6× larger P1!)**, `31.7 MB` GGUF, `62.2 MB` MLX + `vLLM`/`SGLang` ready | [PEFT + GGUF + MLX](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-AsymDropIn-rsLoRA) |
| **`EuroGEC-Real-12L`** | Public Dataset (`CC BY-SA 4.0`) | `29,851` rows | 12 European languages, minimal-edit + rule explanations | [RheinIndustries/EuroGEC-Real-12L](https://huggingface.co/datasets/RheinIndustries/EuroGEC-Real-12L) |
| **`EuroMT-Clean-12L`** | Public Dataset (`CC BY-SA 4.0`) | `272,693` rows | All `66/66` directed European translation pairs | [RheinIndustries/EuroMT-Clean-12L](https://huggingface.co/datasets/RheinIndustries/EuroMT-Clean-12L) |

---

## Chapters 1–3 Knowledge Base (Raw Engineering Logs & Cloud-Agent Docs)

Everything we discovered while training and serving `Qwen4-35B-A3B` on 100% public data — **the good, the bad, the broken, every OOM wall, every upstream SGLang bug, and every exact JSON** — is documented in clean Markdown for researchers and autonomous cloud agents:

- **[`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md)** — Fast orientation map for cloud agents & researchers
- **[`docs/RAW_ENGINEERING_LOG.md`](docs/RAW_ENGINEERING_LOG.md)** — Unfiltered engineering chronicle (all 12 major traps, failures, OOM/SIGKILL diagnoses, single-reference MT CPO negative result, `llama.cpp` Issue `#33843` fix, and causal proofs)
- **[`docs/TRAINING_SPEEDUPS_AND_DELTANET_LAW.md`](docs/TRAINING_SPEEDUPS_AND_DELTANET_LAW.md)** — **Chapter 1A:** DeltaNet sequence-packing bleed proof (`cosine=0.5662`), `2.44×–3.02×` lossless BF16 training speedup ladder, `-9.46 GB` chunked valid-token CE, and task-stratified bucketing
- **[`docs/SERVING_AND_SGLANG_PATCHES.md`](docs/SERVING_AND_SGLANG_PATCHES.md)** — **Chapter 1B:** Full `P0/P1/P2` + `v2` `MTP3` matrix (`305–309 tok/s`), patched `PLE+NGRAM` (`466.3 tok/s` p50 vs `58.3%` ring-desync parity catch), 4-layer upstream SGLang `DFlash2` `mHC` bug trace, `FP8 KV` gate, `n=4` voting, `llama.cpp` Issue `#33843` exact block-diagonal GGUF LoRA converter, and [`patches/sglang_qwen4_speed.patch`](patches/sglang_qwen4_speed.patch)
- **[`docs/ARCHITECTURE_AND_SPECIALIST_STUDY.md`](docs/ARCHITECTURE_AND_SPECIALIST_STUDY.md)** — **Chapters 2 & 3:** 7-arm controlled architecture ablation (`C2_AsymPeak_rsLoRA` winner + Dual-Mode Short-CoT), full-scale `EuroMT-v2` (`62.96` BF16 / `62.77` NVFP4, `97.5%` Ret) & `EuroGEC-v2` CPO Pareto Dial + **$0-cost Rewarded Soup breakthrough (`0.7779` 12L F0.5, `2.22%` OE, `99.2%` valid JSON, `97.5%` Ret!)**
- **[`docs/EUROLANGLOCK_STUDY.md`](docs/EUROLANGLOCK_STUDY.md)** — **Chapter 4:** Root-cause analysis of quantized `Qwen4-35B-A3B` cross-script leaks (`43%` non-Latin vocab, Cyrillic homoglyphs `<5K`, `16.3%`→`26.0%` `UD-Q4_K_M` leaks) & **13 fresh Quantization-Proof `EuroLangLock` Pure-LoRAs** (`PEFT + GGUF + MLX`, `0/288` broken words, `100%` Python AST / Retention / Intentional foreign preservation)
- **[`docs/CH5_MEMORY_PLACEMENT_STUDY.md`](docs/CH5_MEMORY_PLACEMENT_STUDY.md)** — **Chapter 5:** Long-term factual & verbatim web-citation memory placement on `Qwen4-35B-A3B` (`278` live 2026 GitHub SDK releases, Wikipedia news & zero-prior SDK docs ranked by Base Qwen4; 40-layer dual `fact_tokens` vs `url_tokens` gradient heatmap showing `2.40×` `L39` router URL spike vs `L14–16` MoE fact peak; 7-arm + Rewarded Soup ablation proving **Zero-Forgetting Cold-MoE Doc-Experts `M4`** hit **`72.67%` Exact URL / `0.00%` Fake-404 / `0.00pp` forgetting** and pure drop-in **`M6_Soup35`** hits **`61.33%` Exact URL** in `22.3 MB` PEFT+GGUF+MLX!)
- **[`docs/HF_COMPATIBILITY_AND_MODEL_INDEX.md`](docs/HF_COMPATIBILITY_AND_MODEL_INDEX.md)** — Complete 17-repo Hugging Face Hub compatibility matrix (`PEFT`, `Transformers`, `SGLang`, `vLLM`, `llama.cpp` GGUF LoRA, **Apple Silicon `mlx-lm` MLX LoRA** via [`scripts/v3/convert_qwen4_lora_to_mlx.py`](scripts/v3/convert_qwen4_lora_to_mlx.py), `Surgical NVFP4`, `rsLoRA`) & copy-paste commands

---

## Six Headline Empirical Findings

1. **The 20.5B Layer-1 N-gram PLE is load-bearing and hyper-specialized across 4 residual streams:**
   - Muting PLE (`0.0×`) collapses 66-pair MT by **`-30.45 chrF++`** (`63.50 → 33.05`) and drops general retention **`-17.5%`** (Code `90% → 40%`).
   - On live multimodal vision inputs (`model.model.visual`), visual tokens automatically silence lexical **Stream 1 by `-50.2%`** while opening normally-sealed **Stream 0 by `2.7×`**.
   - Solo PLE tuning (`A1a`) hijacks Stream 2 (`2.6×`) and hurts MT (`-1.10`); **joint co-adaptation (`A7` / `P1`, PLE LR `1.5e-5`)** keeps Stream 2 calm and wins #1 66-pair MT (`62.50`).

2. **Why freezing the 20.5B engram/N-gram table is non-negotiable (confirming & proving day-0 Unsloth guidance):**
   - Updating `2.88M` sparse N-gram buckets (`A1b`) drops direct non-English `X↔Y` MT by **`-2.03 chrF++`**.
   - Worse: under real `FP8 E4M3` quantization of the 20.5B N-gram table, **`95.5%` of 3-gram cosine** (`-29.4 dB` SNR) and **`93.1%` of 2-gram cosine** (`-23.8 dB` SNR) are erased!

3. **Universal `Layer 19` Global Peak across all 6 tested modalities & causal depth proof (`D1–D3`):**
   - Full QSA attention peaks identically at mid-network **Layer `19`** across **MT, GEC, Explained JSON, Multimodal Vision (`9.1×` vs `L35`), Writing Style (`8.3×`), and Code Repair (`14.1×`)**.
   - Tuning **only 4 mid-QSA layers `{11,15,19,23}` (`D1`, `1.55M` params / `3.1 MB` = `0.0044%` of 35B!)** ties the #1 `6.0%` 10L over-editing record and hits `73.37` `EN↔X` MT.
   - Moving the same parameter budget to early off-peak layers (`D3: QSA{3,7} + Shared{0..11}`) **collapses `EN↔X` MT by `-5.82 chrF++`** and drops Math retention **`100% → 70%`**.

4. **Split "Attention LoRA": Full QSA (10L) ≠ Linear DeltaNet (30L):**
   - Refining day-0 community guides ([Unsloth Qwen4 Fine-Tuning Guide](https://unsloth.ai/docs/models/qwen4/train)): across GEC, MT, Style, and Code, **Full QSA (`3.9M`)** is the surgical exact-span & restraint controller (#1 Code exact fix **`99.09%`**, `2×` Style clean-keep restraint, `97.5%` retention, **`5.7×`** parameter efficiency lead), whereas **Linear DeltaNet (`10.8–13.8M`)** drives global rewriting (`89.55` Style chrF++) but degrades retention (`92.5%`) and clean over-editing unless its LR is capped **`3×` lower (`5e-5`, `P2`)**.

5. **Zero-Quantization-Error Surgical NVFP4 Grafting on 1× Consumer RTX 5090 (`32 GiB`):**
   - `RadixArk/Qwen4-35B-A3B-NVFP4` quantizes *only* 40× `mlp.experts` (`NVFP4`) + 1× `ngram_embedding` (`FP8`), keeping **all QSA, DeltaNet, Shared Expert, Router, and Layer-1 PLE gate/conv tensors in pure BF16**.
   - Merging `P0`, `P1`, and `P2` directly into NVFP4 preserves **`6/11` shards SHA-256 byte-identical** (`41/41` quantized groups untouched, **`0%` quantization error**).
   - Live RTX 5090 evaluation across all **1,036 locked public test rows** runs in **`101.9–139.8 s`** (up to **`7.5×` faster than 96 GB BF16**) and matches or beats 70 GB BF16: **`P1-NVFP4`** hits **`0.7319` 12L GEC (#1 overall · `6.1%` OE · `99.2%` valid JSON)** and **`P2-NVFP4`** hits **`0.7757` Explained JSON (#1)**, `62.19` MT, and **`97.5%` retention**!
   - With native **`MTP3` (`NEXTN 3/1/4`)** on 1× RTX 5090 (`31.2–31.4 GiB` VRAM), **`P0-NVFP4` hits `309.0 tok/s` p50 GEC (`τ=2.58`, `7.62 ms` ITL)** and **`P2-NVFP4` hits `307.0 tok/s` GEC (`281.2 tok/s` warm 7.3K cache)** — while `NoSpec` scales batching (`C=8/16`) to **`340–382 tok/s` aggregate**.

6. **Perence-Inspired Rust + Blackwell `sm_120a` Micro-Engine (`crates/qwen4_sm120_infer`):**
   - **80-block 4-Stream Hyper-Connections (`B=8`):** `4,732.2 µs` (PyTorch eager) → **`65.6 µs`** (Fused + CUDA Graph + PDL = **`72.2×`**).
   - **30L DeltaNet SSM L2 Pinning (`30 MiB` in `96 MiB` L2):** `227.1 µs` PyTorch → **`43.9 µs`** (`5.18×`; `1.24×` vs cold L2).
   - **Cold-L2 5L `DFlash2` Drafter:** Block-16 FP4 (`961.5 µs`) runs **`1.90×` slower than FP8 (`506.3 µs`)** — independently confirming Perence V22.1.
   - **GDDR7 248K `lm_head`:** **`1,694.8 GB/s` (`94.6%` of `1,792.1 GB/s` peak)** in BF16; `302.2 µs` in FP8 (`93.9%`).
   - **Pinned Host-RAM PLE Gather (`16` heads):** **`2.35 µs`** (`0.05%` of a 5 ms verify pass).
   - **Zero-VRAM Rust Input-Span Drafter:** **`τ = 5.98`** (`91.8%` hit, `0.52 µs`) on EuroGEC-12L vs `τ = 1.05` on EuroMT-66P — proving why production engines need dual drafting (and why SGLang’s `NotImplementedError: Qwen4 PLE does not support NGRAM speculation` leaves huge GEC speed on the table).

---

## Repository Structure

```text
├── report/index.html                     # Interactive engineering report (light + dark, zero dependencies)
├── docs/
│   ├── HF_BLOG_QWEN4_NGRAM_PLACEMENT.md  # Part 1 write-up (Phase 1–3)
│   ├── HF_BLOG_QWEN4_PHASE4_FAST_STUDY.md # Part 2 write-up (Phase 4 & RTX 5090 Fast Study)
│   └── assets/*.svg                      # Publication SVG figures
├── results/                              # Clean public aggregate JSON results (zero raw text)
│   ├── phase1_2_public_summary.json
│   ├── phase3_production_public_test.json
│   ├── phase4a_depth_and_modalities.json
│   ├── phase4b_fp8_dflash2.json
│   └── fast_rtx5090_benchmarks.json
├── scripts/
│   ├── common/                           # Token-level GEC F0.5/OE scorer & public eval metrics
│   ├── study/                            # Public HF dataset builder, Phase 1 probes, A0-A7 + sparse CPU AdamW
│   ├── prod/                             # P0/P1/P2 recipes, native PEFT exporter, full-scale trainer
│   ├── phase4/                           # Depth-surgical D1-D3, Vision/Style/Code probes, cross-task & DPO
│   └── fast_rtx5090/                     # Surgical NVFP4 merger, DFlash2 co-adaptation, RTX 5090 serving bench
├── crates/qwen4_sm120_infer/             # Zero-Python Rust + Blackwell sm_120a CUDA micro-engine
└── tests/test_qwen4_public.py            # Offline unit test suite
```

---

## Quickstart

### 1. Run Offline Verification (Python + Rust)
```bash
python3 -m unittest discover -s tests -v
cd crates/qwen4_sm120_infer && cargo test
```

### 2. Zero-Error Surgical NVFP4 Merge (`P0` / `P1` / `P2`)
```bash
python3 scripts/fast_rtx5090/surgical_nvfp4_merge.py \
  --base-nvfp4 RadixArk/Qwen4-35B-A3B-NVFP4 \
  --adapter RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA \
  --out-dir ./merged_nvfp4/P2_NVFP4 \
  --verify-hashes
```

### 3. Build & Benchmark Rust + Blackwell `sm_120a` CUDA Micro-Engine (on RTX 5090)
```bash
cd crates/qwen4_sm120_infer
cargo build --release --features cuda
./target/release/qwen4_sm120_infer --gec-jsonl ../../data/public_qwen4/eval_gec_12l_test.jsonl
```

### 4. View the Interactive Report Locally
Open `report/index.html` directly in any browser (or visit the [live Hugging Face Space](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study)).

---

## Citation

```bibtex
@misc{rheinindustries2026qwen4placement,
  title   = {Where Does Qwen4-35B-A3B Actually React? N-gram PLE Mechanics, Component-Placement Laws, and Single-RTX-5090 Fast Serving},
  author  = {Rhein Industries Research},
  year    = {2026},
  url     = {https://github.com/Rhein-Industries/qwen4-ngram-placement-study}
}
```
