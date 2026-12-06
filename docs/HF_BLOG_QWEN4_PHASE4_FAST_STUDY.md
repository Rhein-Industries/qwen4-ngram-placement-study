# Where `Qwen4-35B-A3B` Reacts Across 6 Modalities — and How to Serve Fine-Tuned Adapters Losslessly at 300+ tok/s on a Single RTX 5090

*Follow-up to Rhein Industries’ Qwen4-35B-A3B N-gram PLE & Component-Placement Study · Interactive Report: [`RheinIndustries/qwen4-ngram-placement-study`](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study) · Code & Benchmarks: [`github.com/Rhein-Industries/qwen4-ngram-placement-study`](https://github.com/Rhein-Industries/qwen4-ngram-placement-study)*

In Part 1 of our study, we mapped every subsystem of `Qwen/Qwen4-35B-A3B` under matched pure-BF16 training and scaled the top three Pareto-frontier recipes (`P0`, `P1`, `P2`) onto 12-language European Grammar Correction (`RheinIndustries/EuroGEC-Real-12L`) and 66-pair European Translation (`RheinIndustries/EuroMT-Clean-12L`).

Since the Qwen4 launch ([Hugging Face Qwen4 blog](https://huggingface.co/blog/qwen4), [Unsloth Qwen4 Fine-Tuning Guide](https://unsloth.ai/docs/models/qwen4/train)) and [Perence’s Blackwell RTX 5090 systems deep-dive](https://business.pcific.ai/blogs/perence) (*198 → 1,083 tok/s on a single RTX 5090*), four urgent questions remained open:

1. **Does the Layer-19 Full QSA peak generalize beyond GEC & MT** — to **Multimodal Vision**, **Writing Style**, and **Code Repair** — and is depth placement *causally* responsible for performance?
2. **Do fine-tuned subsystems survive `NVFP4/FP8` quantization and speculative decoding (`DFlash2` / `MTP`)** on a single 32 GiB consumer GPU?
3. **Why does day-0 guidance ("start with attention LoRA; freeze experts & engram") work — and where does generic attention LoRA leave precision and retention on the table?**
4. **Can we reproduce Perence’s Blackwell `sm_120a` hardware laws in an open zero-Python Rust + CUDA micro-engine (`crates/qwen4_sm120_infer`) and verify lossless surgical NVFP4 serving on all 1,036 locked public test rows?**

Here are the live hardware measurements.

---

## 1. Universal `Layer 19` Peak Across All 6 Modalities — Plus Multimodal Vision Auto-Silencing of Layer-1 PLE

Running exact zero-training BF16 gradient probes across **Multimodal Vision** (`model.model.visual` live image inputs), **Writing Style**, and **Code Repair** alongside our Phase 1 tasks reveals a striking architectural invariant:

> **All 6 tested modalities peak identically at mid-network Full QSA Layer `19`** — `9.1×` hotter than Layer `35` on Vision, `8.3×` on Style, and `14.1×` on Code Repair!

Even more fascinating: probing Layer-1 PLE’s 4-stream gate activations `α[S0, S1, S2, S3]` on live multimodal image inputs (`3,136` vision patch tokens vs `688` text prompt tokens) shows that **Qwen4 automatically silences lexical N-gram Stream `1` by `-50.2%`** (`0.04026 → 0.02006`) on image patches while **opening normally-sealed Stream `0` by `2.7×`** (`0.00053 → 0.00141`) to route visual patch representations.

---

## 2. Causal Depth-Surgical Proof (`D1`, `D2`, `D3`): Only `1.55M` Params (`3.1 MB`) Ties the #1 Over-Edit Record

To prove our depth profile is *causal* rather than correlational, we trained three depth-surgical arms on the exact same matched 4,000-row public split (`250` steps × batch `16`, pure BF16):

| Arm | Surgical Layer Selection | Trainable Params | 10L GEC F0.5 ↑ | 10L OE ↓ | MT All ↑ | MT EN↔X ↑ | Retention ↑ | Math ↑ | Ret NLL ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | Frozen Base | `0.00M` | `0.3757` | `36.0%` | `61.91` | `69.90` | `75.0%` | `70%` | `1.653` |
| **`D1`** | **Mid-QSA ONLY `{11,15,19,23}`** | **`1.55M` (`3.1 MB`)** | `0.5506` | **`6.0%`** (#1 tie!) | `61.62` | **`73.37`** | `92.5%` | **`100%`** | `0.937` |
| **`D2`** | **Mid-QSA `{11..23}` + Late-Shared/Rtr `{28..39}`** | **`9.34M`** | **`0.5735`** | `8.0%` | `61.82` | `72.66` | **`97.5%`** | **`100%`** | **`0.882`** |
| **`D3`** | **Anti-Peak Control: Early-QSA `{3,7}` + Early-Shared `{0..11}`** | `8.56M` | `0.5478` | `10.0%` | **`59.96`** | **`67.55`** | `92.5%` | **`70%`** | **`1.033`** |
| `A3` | All 10 Full QSA (Ref) | `3.87M` | `0.5640` | **`6.0%`** | `62.38` | **`73.75`** | **`97.5%`** | **`100%`** | `0.880` |
| `A5` | All 40 Shared + Router (Ref) | `25.97M` | **`0.5952`** | `8.0%` | **`62.63`** | `72.52` | **`97.5%`** | **`100%`** | **`0.788`** |

- **`D1` (`0.0044%` of 35B!)** matches the full 10-layer QSA over-edit record (`6.0%`) and hits `73.37` `EN↔X` MT.
- **`D2` (`9.34M`)** beats full-depth `A3`, `A4`, *and* `21.7M` standard LoRA (`A6`) on 10-language EuroGEC (`0.5735`, `97.5%` retention).
- **Anti-peak `D3`** puts the *same* parameter budget into early layers — collapsing `EN↔X` MT by **`-5.82 chrF++`** (`73.37 → 67.55`) and crashing Math retention from **`100% → 70%`**.

---

## 3. Empirical Companion to Unsloth’s Day-0 Guide: Why You Must Split Full QSA vs Linear DeltaNet

Day-0 community guides ([Unsloth’s Qwen4 Fine-Tuning Guide](https://unsloth.ai/docs/models/qwen4/train)) give the right high-level starting point: *start with attention LoRA; keep routed experts, vision layers, and the 20.5B engram/N-gram table frozen.*

Our 4-arm cross-task verification on **Writing Style (`200` rows) + Code Repair (`160` rows) + General Retention (`40` items)** proves *why* — and reveals a crucial refinement: **Qwen4’s 10 Full QSA layers and 30 Linear DeltaNet layers act as opposite levers.**

| Arm | Trainable Subsystem | Params | Style chrF++ ↑ | Style Clean Keep ↑ | Code Bug Exact Fix ↑ | Code F0.5 ↑ | Retention ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `X_A0` | Frozen Base | `0.00M` | `64.40` | `12.5%` | `81.82%` | `0.9015` | `72.5%` |
| **`X_A3`** | **10L Full QSA Only** | **`3.87M`** | `81.18` | **`50.0%`** (`2×` restraint!) | **`99.09%`** (#1!) | **`0.9926`** (#1!) | **`97.5%`** (#1!) |
| **`X_A4`** | **30L Linear DeltaNet** | `10.81M` | **`89.55`** (#1 fluency!) | `25.0%` (`75%` OE) | `95.45%` | `0.9924` | **`92.5%`** (drops!) |
| **`X_A5`** | **40L Shared + Router** | `25.97M` | `75.82` | `25.0%` (`75%` OE) | `95.45%` | `0.9924` | **`97.5%`** (`100%` Code/Fact/Logic) |

**Practical takeaway:** Don’t apply a single uniform LR across "all attention." Use **Full QSA (`1.5e-4`)** for surgical exact-span tasks (GEC, code repair, JSON extraction); if you add **30L Linear DeltaNet** for global rewriting or polyglot coverage, **cap DeltaNet’s LR `3×` lower (`5e-5`, our `P2` recipe)** to prevent over-editing and retention loss.

---

## 4. Real `FP8` Quantization Erases 95.5% of Sparse N-gram Updates — While Surgical NVFP4 Grafting Has `0%` Quantization Error

Quantizing the real 20.5B `ngram_embedding` table (`base RMS = 0.2463`) with `A1b`-magnitude sparse updates into `FP8 E4M3` (as used in `Qwen4-35B-A3B-NVFP4` and compressed local serving):

- **`A1b` 3-gram updates (`RMS 4.0e-5`):** only **`4.5%` cosine survives** (`-29.4 dB` SNR — **`95.5%` erased!**)
- **`A1b` 2-gram updates (`RMS 9.0e-5`):** only **`6.9%` cosine survives** (`-23.8 dB` SNR — **`93.1%` erased!**)
- Even **`50×` stronger** updates (`4.5e-3`) only retain `54.0%` cosine (`-3.85 dB`).

By contrast, inspecting `RadixArk/Qwen4-35B-A3B-NVFP4` revealed a huge structural win: **it quantizes *only* the 40× routed `mlp.experts` (`NVFP4`) and 1× `ngram_embedding` (`FP8`), keeping ALL QSA, DeltaNet, Shared Expert, Router, and Layer-1 PLE gate/conv tensors in pure BF16.**

That means `P0`, `P1`, and `P2` graft directly onto `Qwen4-35B-A3B-NVFP4` via `scripts/fast_rtx5090/surgical_nvfp4_merge.py` in `48–177 s` with **`6/11` shards SHA-256 byte-identical**, **`41/41` quantized groups preserved untouched**, and **`0%` quantization error** on the adapted weights!

### Live RTX 5090 (`32 GiB`) Quality Survival Across All 1,036 Locked Public Test Rows

| Model & Precision | 12L EuroGEC F0.5 ↑ | 12L OE ↓ | Explained JSON F0.5 ↑ (Valid) | 66-Pair EuroMT ↑ (X↔Y / EN↔X) | Retention ↑ | RTX 5090 Speed (`C=1` GEC / JSON / MT · Batch) |
|---|---:|---:|---:|---:|---:|---|
| Base BF16 (`96 GB`) | `0.4276` | `37.2%` | `0.4910` (`73.3%`) | `60.76` (`59.85 / 65.49`) | `72.5%` | `521 s` BF16 eval |
| **Base NVFP4 (`NoSpec`, `32 GB`)** | `0.4375` | `40.6%` | `0.5405` (`83.3%`) | `60.59` (`59.59 / 65.81`) | `77.5%` | `102.6 s` · `171.8 / 169.0 / 171.5` · `C=8: 382.2` |
| **Base NVFP4 + `MTP3`** | *(lossless)* | — | — | — | — | **`303.0 / 278.5 / 245.5`** (`τ=2.70/2.53/2.13`) |
| `P0` Full BF16 (`96 GB`) | `0.6975` | `8.9%` | `0.7382` (`91.7%`) | `61.14` (`60.04 / 66.88`) | `97.5%` | `526 s` BF16 eval |
| **`P0-NVFP4` Surgical (`NoSpec`)** | **`0.7282`** | **`7.8%`** | **`0.7470` (`98.3%`)** | **`61.12` (`60.10 / 66.42`)** | `95.0%` | `130.5 s` · `174.2 / 171.5 / 173.4` · `C=16: 261.7` |
| **`P0-NVFP4` + `MTP3` (`31.2 GiB`)** | *(lossless)* | — | — | — | — | **`309.0 (#1!) / 265.9 / 265.1`** (`τ=2.58/2.38/2.15`, `7.62 ms` ITL) |
| `P1` Full BF16 (`96 GB`) | `0.7201` | `7.2%` | `0.6977` (`93.3%`) | `62.50` (`61.22 / 69.21`) | `95.0%` | `585 s` BF16 eval |
| **`P1-NVFP4` Surgical (`NoSpec`)** | **`0.7319` (#1!)** | **`6.1%` (#1!)** | **`0.7260` (`99.2%` #1!)** | **`62.17` (`60.89 / 68.88`)** | `95.0%` | `139.8 s` · `177.9 / 174.5 / 176.6` · `C=16: 341.5` |
| `P2` Full BF16 (`96 GB`) | `0.7224` | `6.7%` | `0.7106` (`95.0%`) | `62.27` (`61.21 / 67.85`) | `95.0%` | `766 s` BF16 eval |
| **`P2-NVFP4` Surgical (`NoSpec`)** | **`0.7216`** | `7.8%` | **`0.7757` (#1! `98.3%`)** | **`62.19` (`60.99 / 68.46`)** | **`97.5%`** | **`101.9 s` (`7.5×`!)** · `176.5 / 173.8 / 175.4` · `C=8: 340.3` |
| **`P2-NVFP4` + `MTP3` (`31.4 GiB`)** | *(lossless)* | — | — | — | — | **`307.0 / 265.2 / 255.5`** (`τ=2.38/2.33/2.18`, `281.2` warm) |

Two operational laws jump straight off that RTX 5090 table:
1. **QSA-only fine-tuning (`P0`) minimizes speculative drift:** Because `P0` adapts only `0.011%` of weights (10 QSA layers), its frozen native `MTP3` head keeps higher GEC acceptance (`τ = 2.58` vs `P2`’s `2.38`) and hits our **fastest single-user speed overall (`309.0 tok/s` p50 GEC, `7.62 ms` ITL; `265.1 tok/s` MT = `+19.6 tok/s` over Base!)**.
2. **Exact 32 GiB concurrency split (`C ≤ 4` vs `C ≥ 8`):** Under `MTP3` on 32 GiB (`31.2–31.4 GiB` VRAM), SGLang fits `max_mamba_cache_size = 5`, so interactive single/low-concurrency traffic (`C ≤ 4`) flies at **`265–309 tok/s` per user**, whereas high-concurrency batch workloads (`C ≥ 8`) should drop `MTP3` (`NoSpec`, `29.9 GiB`) to unlock **`340–382 tok/s` aggregate throughput** (`101.9 s` for 1,036 test rows!).

---

## 5. `DFlash2` Tap-Layer Co-Design & Perence-Inspired Rust + Blackwell `sm_120a` Micro-Engine

- **`DFlash2` Tap-Layer `[19,23,27,31,35]` Drift:** Compact QSA-only `P0` drifts least (`0.8089` cosine, `92.05%` top-1 agreement vs Base), ahead of `P1` (`0.7978`, `92.01%`) and `P2` (`0.7929`, `91.74%`). Co-adapting `RadixArk/Qwen4-35B-A3B-Dflash2` on `23,527` aligned `P2` tokens (`6.8 min` on 1× RTX PRO 6000) cuts bridge validation MSE by **`-26.7%`** (`0.1491 → 0.1092`, cosine `0.8522 → 0.8868`) and boosts `CandidateSelector` validation **Recall@16 by `5.22×` (`6.25% → 32.62%`)**.
- **Blackwell `sm_120a` Micro-Engine (`crates/qwen4_sm120_infer` on 1× RTX 5090 — `170 SMs`, `96 MiB L2`, `1,792.1 GB/s` peak):**
  - **80-block 4-stream Hyper-Connections (`B=8`):** `4,732.2 µs` PyTorch eager → `409.9 µs` unfused CUDA → `140.7 µs` fused → `94.2 µs` CUDA Graph → **`65.6 µs` Graph + PDL (`72.2×` vs PyTorch, `6.25×` vs unfused CUDA)**.
  - **30-Layer DeltaNet SSM L2 Pinning (`30 MiB` in `96 MiB` L2):** `227.1 µs` PyTorch → `54.6 µs` cold CUDA → **`43.9 µs` `cudaAccessPolicyWindow` pinned (`5.18×` vs PyTorch)**.
  - **Cold-L2 5-Layer `DFlash2` Drafter (post-128 MiB L2 flush):** BF16 `340.0 µs` · **FP8 `506.3 µs`** · **Block-16 FP4 `961.5 µs` (`1.90×` slower than FP8)** — independently reproducing Perence V22.1.
  - **GDDR7 248K `lm_head`:** BF16 **`600.1 µs` (`1,694.8 GB/s`, `94.6%` peak)** · FP8 **`302.2 µs` (`1,682.6 GB/s`, `93.9%` peak)**.
  - **Pinned Host-RAM PLE Gather (`16` heads):** **`2.35 µs`** (`HostGather+DMA`, `B=8` = `0.05%` of a 5 ms verify pass) vs `2.38 GB/s O_DIRECT` (`16.2 GB/s` buffered) NVMe offload.
  - **Zero-VRAM Rust Input-Span Drafter (`996` locked test rows):** **`τ = 5.98`** (`91.8%` hit, `0.52 µs`) on EuroGEC-12L · `τ = 1.77` (`0.25 µs`) on Explained JSON · `τ = 1.05` (`0.14 µs`) on EuroMT-66P.
- **Three Live SGLang RTX 5090 Findings:** Upstream SGLang currently throws `NotImplementedError("Qwen4 PLE does not support NGRAM speculation")` at `qwen4_exp.py:276` (directly motivating our zero-VRAM Rust GEC drafter!), hits a tuple-unpack bug under `DFlash2` at `qwen3_vl.py:1650`, and adds `+0.45 GB` weight reserve under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (which pushes 32 GiB `MTP3` below `max_mamba_cache_size=5`). Using default PyTorch allocation unlocks clean **`303–309 tok/s` `MTP3`** (`1.76×–1.77×` vs `NoSpec`) across Base, `P0-NVFP4`, and `P2-NVFP4` on a single 32 GiB RTX 5090!

---

## Try Everything Open-Source (Apache-2.0)

- **Clean Public GitHub Repo (Code + Rust/CUDA Engine + Tests + Report):** [github.com/Rhein-Industries/qwen4-ngram-placement-study](https://github.com/Rhein-Industries/qwen4-ngram-placement-study)
- **Live Interactive Engineering Report:** [huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study)
- **Ready-to-Serve RTX 5090 `NVFP4` Checkpoints (`0%` quant error on adapted weights):**
  - [`Qwen4-35B-A3B-EuroGEC-QSA-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA-NVFP4) (`P0-NVFP4` · `309.0 tok/s` MTP3)
  - [`Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE-NVFP4) (`P1-NVFP4` · `#1 0.7319` 12L GEC, `6.1%` OE, `99.2%` valid JSON)
  - [`Qwen4-35B-A3B-EuroPolyglot-LoRA-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA-NVFP4) (`P2-NVFP4` · `#1 0.7757` JSON, `97.5%` Ret, `307.0 tok/s` MTP3)
- **Depth-Surgical PEFT Adapters & Co-Adapted `DFlash2` Drafter:**
  - [`Qwen4-35B-A3B-MidQSA-D1`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MidQSA-D1) (`3.0 MB`, 4 Mid-QSA layers) · [`Qwen4-35B-A3B-DepthSurgical-D2`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DepthSurgical-D2) (`17.8 MB`, Mid-QSA + Late-Shared/Rtr) · [`Qwen4-35B-A3B-DFlash2-EuroPolyglot`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot) (`5.22×` R@16)
- **All Models & Datasets:** [huggingface.co/RheinIndustries](https://huggingface.co/RheinIndustries)
