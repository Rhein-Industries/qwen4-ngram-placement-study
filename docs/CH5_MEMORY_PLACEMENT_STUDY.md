# Chapter 5: Long-Term Factual & Verbatim Web-Citation Memory Placement on `Qwen4-35B-A3B`

> **Published Pure Drop-In Memory Adapter Pack (Apache-2.0):** [`RheinIndustries/Qwen4-35B-A3B-Ch5-MemoryCitation-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-Ch5-MemoryCitation-LoRA) (`M2_Shared_Peak_DropIn` & `M6_Soup35` in **PEFT + `llama.cpp` GGUF + Apple Silicon `mlx-lm`** + 100% public `qwen4_knowledge_frontier_2026.jsonl`)
> **Code:** `scripts/v3/ch5_gather_fresh_facts.py`, `scripts/v3/ch5_rank_and_augment.py`, `scripts/v3/ch5_memory_profiler.py`, `scripts/v3/ch5_train_and_eval_arms.py`
> **Aggregate JSONs:** `results/v3/ch5_memory_study/`
> **Offline Unit Tests:** `tests/test_ch5_memory_public.py` (`3/3` passing)

---

## 1. Research Question

**Where inside `Qwen4-35B-A3B` should you write brand-new documentation, 2026 SDK releases, and fresh world facts so the model both recalls them under unseen paraphrases *and* points directly to their exact verbatim canonical web URLs (`https://...`) — without fabricating 404 links or forgetting pre-existing knowledge?**

Unlike generic LoRA fine-tuning, `Qwen4-35B-A3B` offers **five distinct memory substrates**:
1. **Full QSA Attention (`10` layers, `L{3,7,11,...,39}`)** — global token retrieval
2. **Linear Gated DeltaNet (`30` layers)** — recurrent fixed-size state
3. **Dense Shared Expert FFN (`40` layers, always-on)** — dense key-value MLP memory
4. **Sparse 256-Expert Routed MoE (`32.2B` params, top-8/token)** — massive high-capacity slots, many of which fire on `0.00%` of general tokens
5. **Layer-1 20.5B N-gram PLE (`16` bigram/trigram heads on CPU RAM)** — surface-form lexical lookup table

---

## 2. Live 2026 Dataset & Base `Qwen4-35B-A3B` Knowledge-Frontier Ranking

Using `scripts/v3/ch5_gather_fresh_facts.py` + `scripts/v3/ch5_rank_and_augment.py`, we gathered **278 fresh 2026 facts + canonical URLs** across three strictly public tracks, plus **64 fabricated 404 abstention traps** (`24` train / `40` strictly held-out eval):

| Track | Source (100% Public) | Gathered | Base Qwen4 Greedy Refused | Base Qwen4 Exact URL = `0%` | Selected for Study |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`sdk_release`** | Live 2026 GitHub Releases (`bun`, `duckdb`, `mlx-lm`, `tailwindcss`, `llama.cpp`, `vllm`, `ruff`, etc.) | `98` | `91/98` (`92.9%`) | `84/98` (`85.7%`) | `50` |
| **`world_news_2026`** | Live 2026 Wikipedia Current Events / Science / Spaceflight / Computing (`CC BY-SA 4.0`) | `120` | `119/120` (`99.2%`) | `116/120` (`96.7%`) | `50` |
| **`synthetic_sdk_doc`** | Zero-prior controlled `RheinForge SDK v4.2` documentation (`https://docs.rheinforge.dev/v4/...`) | `60` | `60/60` (`100.0%`) | `60/60` (`100.0%`) | `50` |
| **Total** | **Base `Qwen4-35B-A3B` 3-Trial Knowledge-Frontier Ranking (`238.6s`)** | **`278`** | **`270/278` (`97.1%`)** | **`260/278` (`93.5%`)** | **`150`** |

- **Zero-Leakage Multi-View Augmentation (Allen-Zhu & Li 2024):** Each of the 150 unknown facts is expanded into **7 distinct training views** (direct Q&A, citation-only, reverse URL→concept, entity-release lookup, concise summary, `<think>` memory retrieval, and developer troubleshooting) plus general replay and 48 abstention rows (**`1,186` SFT rows** + **`144` Closed-World 404 CPO pairs**). Every one of the **150 unseen eval questions** and **40 held-out 404 traps** is verified disjoint from training (`zero_eval_leakage_verified: true`).

---

## 3. Experiment 5A–5C: Mechanistic Memory Profiling

### 3.1 Dual-Mask 40-Layer Memory Gradient Heatmap (`FACT_TOKENS` vs `VERBATIM_URL_TOKENS`)

We backpropagated two **strictly disjoint loss masks** on the same 24 balanced 2026 examples (`fact_tokens` = factual text before `Source: `; `url_tokens` = exact `https://...` string) across all 40 layers of BF16 `Qwen4-35B-A3B`:

| Subsystem | `FACT_TOKENS` Peak / RMS | `VERBATIM_URL_TOKENS` Peak / RMS | Mechanistic Finding |
| :--- | :--- | :--- | :--- |
| **Routed 256-Expert MoE** (`routed_experts`) | **Mid-Network `L15` (`2.90e-4`), `L14` (`2.88e-4`), `L16` (`2.53e-4`)**; Mid avg `2.15e-4` (`1.67×` Early) | `L14` (`2.33e-4`), `L15` (`2.24e-4`), **shifts up to `L37` (`2.23e-4`)**; `L39` **`1.41×`** stronger on URLs | **Facts live in Mid-Network MoE FFNs (`L14–L24`); URL strings recruit late `L37–L39` surface layers.** |
| **MoE Router Gate** (`router_gate`) | Mid-to-Late `L26` (`4.53e-3`), `L34` (`3.92e-3`), `L22–L24` | **Explodes at `L39` (`7.50e-3` = `2.40×` fact RMS!)**, `L37` (`4.00e-3`), `L38` (`3.33e-3`) | **Output-surface routing (`L37–L39`) is the verbatim URL character selector!** |
| **Dense Shared Expert** (`shared_expert`) | `L39` (`3.27e-3`), `L0` (`2.76e-3`), `L14` (`2.33e-3`) | **`L39` (`3.99e-3`, `+22%`)**, **`L14` (`2.63e-3`, `+13%`)**, `L38` (`1.82e-3`, `+21%`) | Mid-to-Late Shared FFN (`L12–L39`) spans both fact recall (`L14`) and verbatim URL projection (`L38–L39`). |
| **Layer-1 20.5B N-gram PLE** (`ple_ngram_active_trigram` & `ple_gate_conv`) | Trigram **`9.15e-4`** (`ple_gate_conv` `rel_grad = 0.1567`, #1 in model!) | Trigram **`3.83e-4`** (**`2.39×` weaker** than facts!) | **Layer-1 PLE acts as an input-side entity key detector**, not a URL character generator. |

### 3.2 256-Expert Cold Router Map & Zero-Collision PLE Buckets

- **256-Expert Cold Router Profile (`cold_experts_by_layer.json`):** Across 1,218 general coding/math/multilingual calibration tokens, Qwen4-35B-A3B (`Qwen4MoeTextExperts`, fused 3D `gate_up_proj [256, 1024, 2048]` + `down_proj [256, 2048, 512]`) exhibits **`median = 21` (min `4`, max `45`) completely unused (`0.000%`-hit) cold experts per layer** (e.g., Layer 19 cold experts `[1, 4, 5, 20]` hit `0.00%` while hot experts `[150, 210]` hit `28.5%` / `23.6%`).
- **Zero-Collision Layer-1 PLE Buckets (`domain_unique_ple_buckets.json`):** Out of `95,590` Layer-1 PLE N-gram buckets hit by our 150 new facts, **`94,576` (`98.94%`)** had **zero collisions** with general calibration text (`1,014` overlapped).

---

## 4. Experiment 5D: Controlled 7-Arm + Rewarded Soup Memory Placement Ablation

All SFT arms were trained for an identical **`280` optimizer steps (`eff_bs = 32`)** in BF16 on parallel `1× RTX PRO 6000 Server` (96 GB) GPUs (`~3.4–3.5 s/step`, ~16 min/arm) and evaluated greedily on all **150 unseen paraphrased memory questions**, **40 held-out 404 abstention traps**, and **24 general retention probes**:

| Arm | Memory Substrate | Trainable Params | Unseen Fact% | **Exact Verbatim URL%** | Domain+Slug% | **Both Fact+URL%** | **Fake-404 Rate%** | Clean Abstain% | **General Ret%** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Base`** | Zero-shot Base `Qwen4-35B-A3B` | `0` | `43.33%`* | **`2.67%`** | `4.00%` | **`2.00%`** | `20.00%` | `80.00%` | `95.83%` |
| **`M3_DeltaNet_Only`** | Linear DeltaNet `L12–39 r=24` + Mid-QSA | `14.8M` | `31.33%` | `36.00%` | `36.00%` | `28.67%` | **`0.00%`** | **`100.00%`** | **`95.83%`** |
| **`M1_QSA_Only`** | Full QSA `10L r=32` (Attention-only) | `6.9M` | `40.00%` | `40.67%` | `40.67%` | `35.33%` | **`0.00%`** | **`100.00%`** | `83.33%` (**`-12.5pp`**) |
| **`M5_Shared_Plus_SparsePLE`** | `M2` + Zero-Collision L1 PLE (`86,451` buckets) | `32.7M` + `86K` PLE | `50.67%` | `52.67%` | `52.67%` | `50.00%` | **`0.00%`** | **`100.00%`** | **`95.83%`** |
| **`M2_Shared_Peak_DropIn`** | **Pure Drop-In PEFT** (Shared `L12–39 r=48` + Mid-QSA) | **`11.7M`** (`22.3 MB`) | `58.00%` | **`56.67%`** | `56.67%` | **`55.33%`** | **`0.00%`** | **`100.00%`** | **`95.83%`** |
| **`M6_AbstentionCPO`** | Raw Stage-2 Closed-World CPO on `M2` (`90` steps) | `11.7M` | `48.67%` | `48.00%` | `50.67%` | `38.00%` | **`0.00%`** | **`100.00%`** | `87.50%` |
| **`M6_Soup35`** ★ **Best Drop-In** | **`$0` Rewarded Soup** (`0.65×M2 + 0.35×M6`, PEFT+GGUF+MLX) | **`11.7M`** (`22.3 MB`) | **`60.67%`** | **`61.33%`** | `61.33%` | **`59.33%`** | **`0.00%`** | **`100.00%`** | `91.67%` |
| **`M4_ColdMoE_Router`** 🏆 **#1 Overall** | **Zero-Forgetting Cold-MoE** (2 coldest experts/L × `L16–31` + Router + Mid-QSA; 254/256 hot experts bit-exact frozen!) | `9.8M` + `100.7M` Cold MoE | **`69.33%`** | **`72.67%`** (**`+70.0pp`**) | **`76.00%`** | **`61.33%`** (**`30.7×` Base**) | **`0.00%`** (**`-20.0pp`**) | **`100.00%`** | **`95.83%`** (**`0.00pp` loss**) |

*\*Note on `M0_Base` `Fact=43.33%`: on `sdk_release`, Base Qwen4 refused 93% of queries while echoing the prompt's repo name & version tag inside its refusal (`"I do not have a verified record of bun-v1.4.5 in oven-sh/bun"`), triggering 2/3 keyword tokens; its true grounded score is `ExactURL = 2.67%` and `Both Fact+URL = 2.00%`.*

### Per-Domain Breakdown (`Fact% / Exact Verbatim URL% / Both%`)

| Arm | `sdk_release` (50 Live 2026 GitHub Releases) | `synthetic_sdk_doc` (50 Zero-Prior `RheinForge v4.2` Docs) | `world_news_2026` (50 Live 2026 Wikipedia News) |
| :--- | :---: | :---: | :---: |
| **`M0_Base`** | `100%* / 4% / 4%` | `24% / 0% / 0%` | `6% / 4% / 2%` |
| **`M1_QSA_Only`** | `12% / 6% / 6%` | `20% / 22% / 18%` | `88% / 94% / 82%` |
| **`M3_DeltaNet_Only`** | `6% / 6% / 6%` | `10% / 10% / 10%` | `78% / 92% / 70%` |
| **`M2_Shared_Peak_DropIn`** | `48% / 42% / 42%` | `28% / 30% / 28%` | **`98% / 98% / 96%`** |
| **`M5_Shared_Plus_SparsePLE`** | `8% / 8% / 8%` | **`50% / 52% / 50%`** (**`+22pp` vs M2!**) | `94% / 98% / 92%` |
| **`M6_Soup35`** (**Best Drop-In**) | **`62% / 60% / 60%`** (**`+18pp` vs M2!**) | `24% / 26% / 24%` | **`96% / 98% / 94%`** |
| **`M4_ColdMoE_Router`** (**#1 Overall**) | **`64% / 56% / 56%`** | **`66% / 64% / 52%`** (**`2.1×` M2!**) | `78% / 98% / 76%` |

---

## 5. Four Mechanistic Laws of Long-Term Memory on `Qwen4-35B-A3B`

1. **Law 1 — Zero-Forgetting Cold-MoE Doc-Experts (`M4`) Break the Shared-FFN Superposition Wall (`72.67%` Exact URL, `0.00pp` Forgetting):**
   - Training ONLY the **2 coldest routed experts per layer across `L16–31`** (`32` experts = `100.7M` params = `0.31%` of MoE weights) via `SparseColdExpertAdamW` (using PyTorch `register_post_accumulate_grad_hook` with immediate `param.grad = None`, running in **`77.5 GB` VRAM** on a single 96 GB GPU!) leaves the other **254 hot experts/layer 100.00% bit-exact frozen**.
   - On high-interference novel SDK docs (`RheinForge SDK v4.2`), `M4` more than **doubles** `M2_Shared_Peak_DropIn` (`66%/64%` vs `28%/30%`), wins **#1 overall (`69.33%` Fact / `72.67%` Exact URL / `76.00%` Domain+Slug)**, achieves **`0.00%` Fake-404 URLs (`40/40` clean abstention)**, and preserves **`95.83%` general retention (`0.00pp` loss vs Base!)**.
2. **Law 2 — Mid-to-Late Dense Shared Expert (`L12–39`) + `$0` Rewarded Soup (`M6_Soup35`) Is the #1 Pure Drop-In Memory Adapter (`22.3 MB`, PEFT + GGUF + MLX):**
   - When you must ship a tiny drop-in LoRA (`0` `modules_to_save`) without modifying routed MoE weights, placing high-rank (`r=48`) `rsLoRA` on `mlp.shared_expert` `L12–39` + `r=16` on Mid-QSA `L{11,15,19,23}` (`M2`: `11.7M` params, `22.3 MB`) achieves **`98%` Fact / `98%` Exact URL / `96%` Both on live 2026 world news** with **`0.00%` Fake-404** and **`95.83%` (`0.00pp` loss) retention**.
   - Blending `0.65 × M2 + 0.35 × M6_AbstentionCPO` (`M6_Soup35`, `cos = 1.000`, `rel_err = 0.0029`) beats both parents simultaneously (`+18pp` on `sdk_release` URLs → **`61.33%` overall Exact URL**, **`59.33%` Both**, **`0.00%` Fake-404**), exporting losslessly (`cos = 1.000000`) to `22.31 MB` PEFT, `22.33 MB` `llama.cpp` GGUF, and `27.59 MB` Apple Silicon MLX!
3. **Law 3 — Attention-Only (`M1_QSA_Only`) Destroys Retention (`-12.5pp`), and Linear DeltaNet (`M3_DeltaNet_Only`) Fails at Verbatim Key-Value Lookup (`28.7%` Both):**
   - Cramming new facts into Full QSA alone (`M1`) hits only `35.33%` Both while eroding general retention from `95.83% → 83.33%`.
   - Linear DeltaNet (`M3`) preserves retention (`95.83%`) but is the weakest parametric key-value store (`31.33%` Fact / `28.67%` Both) — confirming Chapter 1–3's division of labor (FFNs store facts & URLs; QSA retrieves; DeltaNet tracks sequence state).
4. **Law 4 — Zero-Collision Layer-1 PLE (`M5`) Acts as an Exact Lexical Hash Table — Great for Unique Brand/API Names (`+22pp`), Dangerous When Prompt Tokens Overlap With Abstention Traps (`-34pp`):**
   - Updating `86,451` zero-collision Layer-1 N-gram buckets (`3,387,610` general-text collision hits skipped) boosted brand-new `RheinForge` SDK docs from **`28%/30% → 50%/52%` (`+22pp`)** with `0.00pp` general forgetting (`95.83%`).
   - However, because `sdk_release` prompts shared surface tokens (`release`, `GitHub`, version strings) with the 404 abstention training traps, Layer-1 PLE over-associated those surface N-grams with abstention, dropping `sdk_release` from `42% → 8%`! **Takeaway:** Only enable sparse PLE memory when domain vocabulary is lexically disjoint from refusal prompts (or exclude abstention rows from the PLE backward hook!).

---

## 6. Practical Production Playbook

| Scenario | Recommended Qwen4-35B-A3B Memory Architecture |
| :--- | :--- |
| **Massive Private/Enterprise Docs (`1,000+` pages, zero forgetting, own GPU/vLLM/SGLang deploy)** | **`M4_ColdMoE_Router`** (Profile 2–4 zero-hit cold experts/layer in `L14–31` + `L37–39` router/shared output head; freeze all 252+ hot experts bit-exact!) |
| **Portable Drop-In Doc/News Pack (`llama.cpp` GGUF, Apple Silicon MLX, multi-tenant LoRA)** | **`M2_Shared_Peak_DropIn` + `M6_Soup35`** (`22.3 MB` pure LoRA: Shared `L12–39 r=48` + Mid-QSA `L{11,15,19,23} r=16`, `rsLoRA`, 7-view Allen-Zhu SFT + Closed-World 404 CPO Soup) |
| **Strict Real-Time Dynamic URLs (changing hourly / high-stakes zero-404 SLA)** | Pair **`M2`/`M4` parametric conceptual memory** (learns SDK concepts, APIs & domain routes) with **RAG / live URL lookup** for volatile query parameters & commit hashes |
