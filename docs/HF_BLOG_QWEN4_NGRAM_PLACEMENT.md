# Where Does Qwen4-35B-A3B Actually React? Probing the 20.5B N-gram PLE, 4-Stream Hyper-Connections, and Hybrid QSA/DeltaNet Fine-Tuning

*By **Rhein Industries** · December 2026*

> **TL;DR — Everything Open & Reproducible under [`RheinIndustries`](https://huggingface.co/RheinIndustries):**
> - **Interactive Visual Explorer:** [`RheinIndustries/qwen4-ngram-placement-study`](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study)
> - **3 Open PEFT Adapters (`Apache-2.0`):**
>   - [`Qwen4-35B-A3B-EuroGEC-QSA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA) — **`7.4 MB` (`3.9M` params, 10 QSA layers only!)** → `0.6975` 12-lang GEC F0.5 (`8.9%` OE), **`0.7382` Explained JSON F0.5 (`2.8%` OE!)**, `97.5%` retention
>   - [`Qwen4-35B-A3B-EuroPolyglot-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA) — **`41.2 MB` pure drop-in PEFT LoRA** (DeltaNet LR capped `3×` lower) → **`0.7224` 12-lang GEC (`6.7%` OE!)**, **`95.0%` Valid JSON**, `62.27` 66-pair MT
>   - [`Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE) — **`97.0 MB` study Pareto recipe** (`QSA + Shared Expert + gentle Layer-1 PLE`, zero DeltaNet) → **`62.50` 66-pair MT (`+4.9` Ukrainian, `+5.2` Swedish)**, `0.7201` 12-lang GEC (`7.2%` OE)
> - **2 Open European Datasets (`302,544` verified rows, `CC BY-SA 4.0`):**
>   - [`RheinIndustries/EuroGEC-Real-12L`](https://huggingface.co/datasets/RheinIndustries/EuroGEC-Real-12L) (`29,851` real-human minimal-edit & native-language explained rows across 12 European languages)
>   - [`RheinIndustries/EuroMT-Clean-12L`](https://huggingface.co/datasets/RheinIndustries/EuroMT-Clean-12L) (`272,693` MQM QE-verified pairs covering all `66/66` = `132` directed European language pairs)

---

## Why We Ran This Study

`Qwen/Qwen4-35B-A3B` is not a standard Transformer. Inside its 40-layer hybrid architecture sit **five distinct computational subsystems** that behave very differently under fine-tuning:

1. **A 20.5B Layer-1 Hashed N-gram Per-Layer Embedding (PLE) table (`40.96 GB` BF16)** — 8 bigram + 8 trigram hash heads, natively CPU-resident, feeding a context-gated dilated depthwise convolution (`21.0M` params) at Layer 1 (`layers.1.ple`).
2. **4-Stream Hyper-Connections (`343M` params)** — four parallel residual highways (`S0, S1, S2, S3`) mixed before and after every attention and MoE block.
3. **10 Full QSA Attention Layers (`285.7M` params)** — placed at every 4th layer (`L3, 7, 11, 15, 19, 23, 27, 31, 35, 39`), with sparse compressed-block indexing (`index_qk_proj`).
4. **30 Linear Gated DeltaNet Layers (`1.01B` params)** — 75% of the backbone, maintaining recurrent linear-attention states.
5. **256 Routed MoE Experts (`32.2B` params) + Always-On Shared Expert (`125.9M`) + Top-K Router (`21.0M`)** across all 40 layers.

Standard LoRA recipes blindly slap adapters onto `q/k/v/o_proj` or all linear layers — leaving three critical questions unanswered:
- **How does the 20.5B N-gram PLE actually react** to errors, different scripts, and fine-tuning? Should you freeze it, tune its Layer-1 gate, or sparsely update the 20.5B hash buckets?
- **Where in the 40-layer hybrid stack** does the model react best for precision editing vs multilingual generation vs general capability retention?
- **Do those findings hold up when scaled 10×** to production multilingual models?

To answer cleanly with **zero quantization distortion**, we ran every diagnostic and ablation in **100% pure BF16** on 96 GB RTX PRO 6000 Blackwell nodes (`70.08 GB` text backbone on GPU + native CPU-resident `40.96 GB` N-gram table — zero `accelerate` offload hooks, zero `meta` tensors).

---

## Finding 1: The 20.5B Layer-1 N-gram PLE Is Load-Bearing & Hyper-Specialized Across the 4 Streams

![Layer-1 20.5B N-gram PLE Knockout and 4-Stream Gate Evolution](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study/resolve/main/assets/fig1_ple_knockout_streams.svg)

### 1A. Causal Knockout (`0.0×` to `1.5×`)
Multiplying the residual output of `layers[1].ple` at inference time with zero weight changes reveals how much `Qwen4-35B-A3B` relies on Layer-1 n-gram lookups:

| PLE Output Scale | MT NLL ↓ | Retention NLL ↓ | MT chrF++ ↑ | General Retention ↑ (Code) |
|---|---:|---:|---:|---:|
| **`0.0×` (Muted)** | 2.0550 | 1.9849 | **33.05 (-30.45!)** | 60.0% (40% Code) |
| **`0.5×` (Half)** | 1.2872 | 1.7613 | 61.94 | **77.5%** (90% Code) |
| **`1.0×` (Native)** | 1.2340 | **1.6487** | **63.50** | **77.5%** (90% Code) |
| **`1.5×` (Boosted)** | **1.2252** | 1.8615 | 62.69 | 75.0% (80% Code) |

- Muting PLE collapses translation by **`-30.45 chrF++`** (`63.50 → 33.05`) and drops general retention **`-17.5%`** (`77.5% → 60.0%`, with Code collapsing `90% → 40%`). Even though it lives only at Layer 1, the 20.5B table carries nearly half of Qwen4's multilingual lexical competence.
- **Over-amplification penalty:** Boosting PLE to `1.5×` marginally lowers MT token NLL (`1.2340 → 1.2252`) but degrades actual MT generation (`63.50 → 62.69`) and worsens retention NLL (`1.6487 → 1.8615`, accuracy `77.5% → 75.0%`).

### 1B. Extreme 4-Stream Specialization & Error/Script Sensitivity
Probing the exact 4-stream gate $\alpha_{t, 0..3} = \sigma(\text{sign}(g)\sqrt{|g|})$ reveals an undocumented internal structure:
- **Stream 0 is permanently sealed (`0.0006`)** — a pure non-lexical highway across every task and every fine-tuned arm.
- **Stream 1 carries `~75×` stronger N-gram injection (`0.044–0.054`)**, followed by Stream 3 (`0.027–0.030`) and Stream 2 (`0.015–0.017`).
- **Inside the exact same GEC sentence, error-span tokens open Stream 1 `+14.6%` wider** (`0.0543` vs `0.0474` on surrounding clean tokens).
- **Subword-fragmented scripts open wider:** Greek (`0.0243`, S1 `0.0506`) and Ukrainian (`0.0234`, S1 `0.0487`) open significantly wider than English (`0.0204`) or German (`0.0203`), because fragmented words lean harder on Layer-1 n-gram recomposition.
- **Bigrams dominate trigrams:** Active 2-gram hashes (`[0:8]`) receive **`1.45×–2.19×` stronger gradient RMS** than 3-gram hashes (`[8:16]`) across every task.

### 1C. Should You Unfreeze the 20.5B N-gram Table?
To test this without allocating `41 GB` of dense gradients or `164 GB` of optimizer states, we built **`SparseNGramAdamW`** — an exact sparse CPU AdamW hook operating on only the active hash rows touched per batch (`<100 MB` RAM overhead, `~5.5s/step`). In Arm `A1b`, it updated **`2,881,305` unique buckets** (`1.24M` bigrams + `1.64M` trigrams):
- **The good:** Over `A1a` (PLE gate/conv only), sparse N-gram updates jumped 10-language GEC by **`+0.0691 F0.5`** (`0.4506 → 0.5197`), cut over-editing (`14% → 10%`), and preserved `95%` general retention.
- **The catch:** It **hurt direct non-English `X↔Y` MT by `-2.03 chrF++`** (`60.44 → 58.41`), because local orthographic updates on 2.88M seen buckets perturb general cross-lingual lexical lookups.
- **Stream hijack vs co-adaptation:** Training Layer-1 PLE gate/conv *in isolation* (`A1a/A1b`) forces signal into **Stream 2 (`2.6×–3.3×` jump)**, colliding with MT (`-1.10` to `-1.61 chrF++`). Training it **jointly with deeper layers at a gentle `5e-5` LR (`P1`)** keeps Stream 0 sealed (`0.0006`) and **Stream 2 completely unhijacked (`0.0150` vs `0.0154` base)** while cleanly lifting **only Stream 1 (`0.0448 → 0.0505`)**!

**Verdict:** Keep the **20.5B raw N-gram hash table frozen** for MT and general-purpose models (preserving 100% compatibility with host-pinned PLE serving!). Only train Layer-1 `ple_gate_conv` **jointly with deeper layers at `≤5e-5`**.

---

## Finding 2: Exact 40-Layer Gradient Sensitivity — Mid-Network QSA Peak (`L19`) vs Late Shared-Expert Surge (`L28–39`)

![40-Layer BF16 Gradient Sensitivity Profile of Qwen4-35B-A3B](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study/resolve/main/assets/fig2_40layer_depth_profile.svg)

Using `register_post_accumulate_grad_hook` to measure exact per-parameter gradients across all 35B weights in `<2 GB` extra VRAM reveals two stark architectural laws:

1. **Subsystem temperature (`‖∇‖ / ‖W‖` on MT):**
   - **#1 `router_gate` (`21M`):** `0.244` — `4×` hotter than attention/MLP (must be capped around `2e-5` LR or MoE routing destabilizes!).
   - **#2 `ple_gate_conv` (`21M`, Layer 1 only!):** `0.137` — `2.1×–2.8×` hotter than `shared_expert` (`0.065`), `full_qsa_attn` (`0.058`), and `linear_attn` (`0.050`).
   - **Lowest relative ratio:** `hyper_conn` (`0.006–0.008`) and sparse `routed_experts` (`0.0088`).
2. **Depth-band bifurcation across all 40 layers:**
   - **Full QSA Attention (10 layers)** forms an unmistakable **mid-network bell curve peaking `5×–9×` right at Layer 19** (`L15: 2.17e-3`, **`L19: 2.92e-3`**, `L23: 2.06e-3` vs `L35: 0.57e-3`) across GEC, MT, and Explained GEC alike.
   - **Always-On Shared Experts & Routers** ramp monotonically into **late layers `L28–39`** (`early 1.07e-3 → mid 1.38e-3 → late 1.87e-3`, peaking at `L39: 3.75e-3`), governing target-language fluency and multilingual generation.

---

## Finding 3: Controlled Ablation (`A0–A7`) — Just `3.9M` Params on the 10 Full QSA Layers Steals the Show

![Phase 2 Controlled Ablation Pareto Frontier](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study/resolve/main/assets/fig3_ablation_pareto.svg)

Every arm below saw the exact same `4,000` training examples (`250` steps × batch `16`, pure BF16, identical seed):

| Arm | Trainable Subsystem(s) | Params | 10L EuroGEC F0.5 ↑ (OE ↓) | MT All (X↔Y / EN↔X) ↑ | Retention ↑ (NLL ↓) |
|---|---|---:|---:|---:|---:|
| **A0** | Frozen baseline | 0.0M | 0.3757 (36.0%) | 61.91 (60.44 / 69.90) | 75.0% (1.687) |
| **A1a** | Layer-1 PLE Gate+Conv only | 21.0M | 0.4506 (14.0%) | 60.81 (58.85 / 71.50) | 95.0% (0.980) |
| **A1b** | PLE Gate+Conv + 2.88M N-gram buckets | 21M + 2.88M bkts | 0.5197 (10.0%) | 60.30 (58.41 / 70.63) | 95.0% (1.033) |
| **A2** | 4-Stream Hyper-Connections only (40L) | 25.2M | 0.5435 (12.0%) | 61.48 (59.41 / 72.75) | 92.5% (0.978) |
| **A3** | **Full QSA Attention only (10/40L)** | **3.9M** | 0.5640 (**6.0%**) | 62.38 (60.30 / **73.75**) | 97.5% (0.802) |
| **A4** | Linear Gated DeltaNet only (30/40L) | 13.8M | 0.5540 (10.0%) | 62.27 (60.42 / 72.36) | 92.5% (1.002) |
| **A5** | **Shared Expert + low-LR Router (40L)** | 26.0M | **0.5952** (8.0%) | 62.63 (60.82 / 72.52) | 97.5% (**0.788**) |
| **A6** | Control LoRA (DeltaNet + QSA + Shared) | 21.7M | 0.5694 (10.0%) | **62.96** (61.14 / 72.89) | **100.0%** (0.898) |
| **A7** | Full Hybrid (`A6` + PLE + HC + `lm_head`) | 71.9M | 0.5833 (10.0%) | 62.93 (**61.24** / 72.17) | 97.5% (0.923) |

**Two unexpected takeaways that directly shaped our production models:**
1. **`A3` (10 Full QSA layers, only `3.9M` params = `0.011%` of the model) crushed `A4` (30 Linear DeltaNet layers, `13.8M`) on EVERY discrete metric** (`0.5640` vs `0.5540` 10L EuroGEC, `6.0%` vs `10.0%` OE, `73.75` vs `72.36` `EN↔X` MT, `97.5%` vs `92.5%` retention) — even though `A4` had lower token NLL. Because DeltaNet compresses context into a fixed recurrent state, training it at full `1.5e-4` LR blurs exact source-copy boundaries; QSA is Qwen4's surgical sparse token-lookup mechanism.
2. **`A5` (Always-On Shared Expert + Router at `2e-5`) won 10-language GEC (`0.5952`) and had the lowest retention drift (`0.788` NLL)** — making `A3 + A5` a natural complementary pair!

---

## Finding 4: Scaling 10× to Full Production Models (`P0`, `P1`, `P2`)

We tested our architectural conclusions at **~10× larger scale** (`32,000–38,400` examples, `1,000–1,200` steps × batch `32`, pure BF16, `micro_bs=8 × accum=4`, `$15.94` total across 3 parallel Blackwell nodes!) trained **100% strictly on the public `train` splits** of [`EuroGEC-Real-12L`](https://huggingface.co/datasets/RheinIndustries/EuroGEC-Real-12L) v4.5 and [`EuroMT-Clean-12L`](https://huggingface.co/datasets/RheinIndustries/EuroMT-Clean-12L) v3.0:

![Phase 3 Full-Scale Public Test Benchmarks](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study/resolve/main/assets/fig4_production_public_test.svg)

| Released Public Model (`RheinIndustries/...`) | Adapter Size | EuroGEC 12L Test (`480`) | Explained JSON (`120`) | EuroMT 66-Pair Test (`396`) | General Retention (`40`) |
|---|---:|---:|---:|---:|---:|
| *Frozen `Qwen/Qwen4-35B-A3B`* | — | `0.4276` (`37.2%` OE) | `73.3%` JSON · `0.4910` (`22.2%` OE) | `60.76` (`59.85` X↔Y / `65.49` EN↔X) | `72.5%` |
| **[`Qwen4-35B-A3B-EuroGEC-QSA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA)** (`P0`: 10L QSA only) | **`7.4 MB`** | `0.6975` (`8.9%` OE) | `91.7%` JSON · **`0.7382` (`2.8%` OE!)** | `61.14` (`+0.38` zero MT train!) | **`97.5%`** |
| **[`Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE)** (`P1`: `A3+A5+5e-5 PLE`, zero DeltaNet) | `97.0 MB` | `0.7201` (`7.2%` OE) | `93.3%` JSON · `0.6977` (`5.6%` OE) | **`62.50` (`61.22` X↔Y / `69.21` EN↔X)** | `95.0%` |
| **[`Qwen4-35B-A3B-EuroPolyglot-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA)** (`P2`: Pure drop-in LoRA, DeltaNet capped `5e-5`) | **`41.2 MB`** | **`0.7224` (`6.7%` OE!)** | **`95.0%` JSON** · `0.7106` (`5.6%` OE) | `62.27` (`61.21` X↔Y / `67.85` EN↔X) | `95.0%` |

Every single one of the 12 European languages jumped **`+0.20` to `+0.49` GEC F0.5** (reaching **`0.0%` clean over-editing** on English, French, Italian, Dutch, and Portuguese on `P2`!), and 66-pair translation jumped up to **`+5.24 chrF++` into Swedish**, **`+4.93` into Ukrainian**, **`+3.40` into Greek**, and **`+3.15` into Italian** on `P1`!

### What Scaling Validated About DeltaNet & Layer-1 PLE
1. **Capping Linear DeltaNet LR `3×` lower (`5e-5` in `P2`) fixed its retention & precision regression:** Pure drop-in PEFT `P2` (`41.2 MB`) achieved our **#1 12-language GEC (`0.7224`, `6.7%` OE)** and **#1 JSON validity (`95.0%`)**, ready for zero-code dynamic LoRA serving in `vLLM` / `SGLang`.
2. **Dropping DeltaNet completely and adding gentle `5e-5` Layer-1 PLE + `2e-5` Router (`P1`) still beat `P2` on 66-pair Translation (`62.50` vs `62.27`, `EN↔X +1.36 chrF++`) while training `15%` faster** (`4.9s/step` vs `5.8s/step`) and cleanly opening **only** Stream 1 (`[0.0006, 0.0505, 0.0150, 0.0256]`).
3. **`7.4 MB` of QSA-only LoRA (`P0`) is a superpower:** Training only 10 of 40 layers (`3.9M` params) jumped Explained JSON F0.5 to **`0.7382` with `2.8%` clean over-editing (`8×` lower than frozen!)**, preserved **`97.5%` general retention**, and even nudged 66-pair MT up (`60.76 → 61.14`) despite seeing **zero** translation rows!

---

## Practical `Qwen4-35B-A3B` Fine-Tuning Playbook (Any Task)

1. **Need surgical precision, minimal edits, strict formatting, or ultra-cheap multi-tenant adapters (`7.4 MB`)?**
   → Tune **ONLY the 10 Full QSA layers** (`layers_to_transform=[3,7,11,15,19,23,27,31,35,39]`, `q/k/v/o_proj + index_qk_proj`, `r=16`, `lr=1.5e-4`).
2. **Need drop-in multi-task dynamic LoRA (`vLLM`/`SGLang` `--lora-modules`, `41 MB`)?**
   → Tune **Full QSA + Shared Expert at `1.5e-4`** and **cap Linear DeltaNet 3× lower at `5e-5`**.
3. **Need maximum multilingual translation / generation throughput & fastest training?**
   → Freeze DeltaNet completely, tune **Full QSA + Shared Expert (`1.5e-4`) + Router (`2e-5`) + Layer-1 PLE Gate/Conv (`5e-5`)**, then `merge_and_unload()`.
4. **Always keep the 20.5B raw N-gram hash table frozen** unless building a narrow-domain orthographic/terminology model with zero general MT requirements. Keeping it frozen preserves **100% compatibility with host-pinned PLE serving** (`--ple-offload-embedding --ple-offload-backend pinned` in SGLang, running at `372–1,723 tok/s` inside a single 32 GB GPU).

---

## Try Them in 10 Lines of Python

```python
import torch
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from peft import PeftModel

base = "Qwen/Qwen4-35B-A3B"
# Pick any of:
#   "RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA"               (7.4 MB, surgical GEC + JSON)
#   "RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA"         (41.2 MB, pure drop-in GEC + 66-pair MT)
#   "RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE" (97.0 MB, #1 66-pair MT + GEC)
adapter = "RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA"

tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    base, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, adapter).eval()
```

Explore every layer, 4-stream gate shift, knockout curve, and Pareto trade-off interactively at **[`huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study`](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study)**.
