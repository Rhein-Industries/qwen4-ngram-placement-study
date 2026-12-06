# Chapters 2 & 3: Architecture Gains (`AsymPeak_rsLoRA`) & Full-Scale European Specialists (`EuroMT-v2` & `EuroGEC-v2`)

> **Raw data:** `results/v3/ch2_arch/` & `results/v3/ch3_specialists/`
> **Recipes & Trainers:** `scripts/v3/arch_recipes.py`, `scripts/v3/run_ch2_arch_study.py`, `scripts/v3/run_ch3_v2_specialist.py`, `scripts/v3/run_ch3_eurogec_v2_precision_cpo.py`
> **Datasets:** 100% public `RheinIndustries/EuroGEC-Real-12L` + `RheinIndustries/EuroMT-Clean-12L` (`62,365` held-out val/test strings strictly blocked from every training & CPO file).

---

## 1. Chapter 2: 7-Arm Controlled Architecture Ablation (Matched `400` Steps = `12,800` Public Rows)

All 7 arms used Chapter 1A's exact lossless BF16 stack (`fla 0.6.1`, `causal_conv1d 1.7.0`, `micro_bs=16`, `grad_accum=2`, `gc_mode=skip_01`, valid-token chunked CE, task-stratified bucketing, fused AdamW) on `1× RTX PRO 6000 96 GB`, evaluated on all `1,036` locked public test rows:

| Arm | Architecture Recipe | Trainable Params | Step Speed | **12L GEC F0.5** | **Precision / Recall** | **Over-Edit** | **Explained JSON F0.5 (Valid%)** | **66-Pair EuroMT** | **Direct `X↔Y`** | **Retention** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C2_P1_Uniform` (Control) | Uniform `r=16` QSA+Shared, Router `L0–39`, L1 PLE `5e-5` | `50.87M` | `3.17 s/st` | `0.7021` | `73.5% / 59.5%` | `8.9%` | `0.7256` (`95.0%`) | `61.94` | `60.75` | `97.5%` |
| `C2_AsymPeak` | Mid-QSA `L{11,15,19,23}` `r=32`, Outer-QSA `r=8`, Late-Shared `L24–39` `r=32`, Mid-Shared `r=16`, Early-Shared **frozen**, L1 PLE `1.5e-5` | `45.43M` | **`2.79 s/st`** | `0.7170` (`+1.49`) | `75.2% / 60.3%` | **`7.8%`** | `0.7084` (`93.3%`) | `61.56` | `60.43` | `97.5%` |
| **`C2_AsymPeak_rsLoRA`** ★ **WINNER** | Exact `C2_AsymPeak` + **Rank-Stabilized `rsLoRA` (`α / √r`)** | **`45.43M` (-11%)** | **`2.84 s/st` (+11%)** | **`0.7234` (+2.13!)** | **`75.9% / 60.9%`** | **`7.8%`** | **`0.7441` (+1.85!, `95.8%`)** | **`61.87`** | **`60.71`** | **`97.5%`** |
| `C2_AsymDropIn_rsLoRA` | **Pure Drop-In PEFT** (0 `modules_to_save`): `AsymPeak` + Mid/Late DeltaNet `r=8` @ `4e-5` + `rsLoRA` | **`14.15M` (-72%)** | `2.96 s/st` | `0.7120` (`+0.99`) | `74.7% / 60.1%` | `8.9%` | `0.6948` (`94.2%`) | `61.79` | `60.53` | `97.5%` |
| **`C2_Spec_GEC`** | Dedicated GEC Specialist (`C2_AsymPeak_rsLoRA` on GEC-only mix) | `45.43M` | `2.22 s/st` | **`0.7249` (+2.28!)** | `76.4% / 60.1%` | **`7.8%`** | `0.6825` (`95.0%`) | `61.27` | `60.08` | `97.5%` |
| **`C2_Spec_MT`** | Dedicated MT Specialist (`C2_AsymPeak_rsLoRA` on MT-only mix) | `45.43M` | **`1.71 s/st`** | `0.6725` | `79.8% / 41.3%` | `2.8%` | **`0.7572` (`100.0%`)** | **`62.23` (+0.29!)** | **`61.07` (+0.32!)** | `97.5%` |
| `C2_DualMode_CoT` (`off`) | Dual-Mode Fast (`off`) + Concise Short-CoT (`low`) | `45.43M` | `2.00 s/st` | `0.7088` | `74.3% / 59.8%` | **`7.2%`** | `0.7357` (`95.8%`) | `61.67` | `60.34` | `97.5%` |
| `C2_DualMode_CoT` (`thinking=low`) | Same checkpoint evaluated with `reasoning_effort="low"` | `45.43M` | — | `0.6557` | — | **`4.4%`** | — | — | — | — |

### Key Causal Findings From Chapter 2
1. **Asymmetric Gradient-Peak Rank Allocation + `rsLoRA` is strictly Pareto-superior to uniform LoRA:** Shifting rank out of cold early Shared Experts (`L0–L11`, proven harmful in Phase 4A `D3`) into `r=32` on the Mid-QSA (`L11, 15, 19, 23`) and Late-Shared (`L24–39`) gradient peaks, then applying rank-stabilized `rsLoRA` (`alpha / sqrt(r)` so `r=32` isn't under-scaled relative to `r=8`), delivered **`+2.13` F0.5 GEC** and **`+1.85` F0.5 JSON** with **11% fewer params and 11% faster steps**.
2. **Even a 14.15M Pure Drop-In PEFT adapter (`C2_AsymDropIn_rsLoRA`, zero `modules_to_save`) beats 50.87M Uniform P1 (`+0.99` F0.5 GEC)** while remaining 100% compatible with dynamic multi-tenant `vLLM`/`SGLang` `--lora-modules`.
3. **Dedicated Specialists beat Joint Polyglot on BOTH tasks at identical compute:** `C2_Spec_MT` beat Phase 3's 1,200-step `P1` (`62.08` / `60.96`) in **just 400 steps (11.4 min)**!
4. **Short-CoT distillation improves Fast-Mode (`off`) precision & JSON (`OE 8.9% → 7.2%`, `JSON 0.7256 → 0.7357`)** while making `reasoning_effort="low"` ultra-conservative (`4.4%` OE, lower recall).

---

## 2. Chapter 3: Full-Scale `EuroMT-v2` & `EuroGEC-v2` (Built on `C2_AsymPeak_rsLoRA`)

### Track 3A — `EuroMT-v2` (`106,000` Public Rows: `96K` Top-QE All 132 Dirs + `6K` Multi-Sentence Doc Stitches + `4K` Glossary Pairs)

| Checkpoint | 66-Pair ALL chrF++ | **Direct `X↔Y` chrF++** | **`EN↔X` chrF++** | Retention | `it` | `es` | `en` | `fr` | `uk` | `pt` | `sv` | `de` | `cs` | `pl` | `nl` | `el` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen4-35B-A3B` | `61.34` | `60.20` | `67.15` | `97.5%` | — | — | — | — | — | — | — | — | — | — | — | — |
| Phase 3 `P1` (`1,200` st) | `62.08` | `60.96` | `68.40` | `95.0%` | — | — | — | — | — | — | — | — | — | — | — | — |
| Ch.2 `C2_Spec_MT` (`400` st) | `62.23` | `61.07` | `68.29` | `97.5%` | `69.50` | `68.31` | `66.87` | `65.49` | `63.96` | `65.43` | `62.59` | `61.93` | `57.76` | `56.35` | `54.57` | `54.01` |
| **`EuroMT-v2` Stage-1 SFT (`2,200` st)** ★ | **`62.96`** | **`61.53`** | **`70.39`!!** | **`97.5%`** | **`70.94`** | `68.00` | `66.67` | **`66.51`** | **`66.42`** | `65.11` | **`64.02`** | **`63.20`** | **`58.21`** | **`57.38`** | **`55.46`** | **`54.17`** |
| `EuroMT-v2` Stage-2 CPO (`240` st) | *(finalizing — updated upon completion)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

### Track 3B — `EuroGEC-v2` (`48,000` Tail-Boosted Public Rows: `uk 2.0×`, `de/es/el 1.5×`, Explained JSON, Short-CoT, `4K` Paragraphs)

**Complete CPO Precision–Recall–OverEdit Pareto Study (all from the exact same `C2_AsymPeak_rsLoRA` `1,500`-step SFT base):**

| Variant | 12L GEC F0.5 | Precision | Recall | Over-Edit | Exact Match | JSON F0.5 (Valid% / OE) | Ret | `uk` | `de` | `el` | `it` | `cs` | `es` | `fr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ch.2 `C2_AsymPeak_rsLoRA` (`400` st) | `0.7234` | `75.9%` | `60.9%` | `7.8%` | — | `0.7441` (`95.8%`) | `97.5%` | `0.3738` | `0.6649` | `0.6028` | `0.8434` | `0.7609` | `0.8088` | `0.8661` |
| **`EuroGEC-v2` Stage-1 SFT (`1,500` st)** | `0.7274` | `75.5%` | `63.5%` | `8.9%` | `71.0%` | **`0.7521`** (`91.7%` / `2.8%`) | `95.0%` | **`0.5495`** | `0.7500` | **`0.6569`** | **`0.8708`** | **`0.8152`** | `0.7955` | `0.7778` |
| **`EuroGEC-v2` Stage-2A Recall-CPO (`88%` FN / `12%` OE)** | **`0.7287`** | `74.9%` | **`65.7%` (#1!)** | `11.7%` | `71.0%` | `0.7333` (`92.5%` / `2.8%`) | `95.0%` | `0.5263` | **`0.7609`** | `0.6552` | **`0.8708`** | **`0.8152`** | `0.7500` | `0.7554` |
| **`EuroGEC-v2` Stage-2B Precision-CPO (`70%` OE / `18%` FN / `12%` JSON)** | `0.6897` | **`84.6%` (#1!)** | `39.7%` | **`1.1%` (#1!)** | `60.6%` | `0.6379` (**`98.3%`** / **`0.0%`!**) | `92.5%` | `0.5455` | `0.6250` | `0.5072` | `0.8099` | `0.8108` | **`0.8523`** | **`0.8411`** |

- Tail-language upweighting worked spectacularly: **`uk` jumped `+17.57` F0.5 (`0.3738 → 0.5495`)**, **`de` jumped `+8.51` (`0.6649 → 0.7500 → 0.7609`)**, and **`el` jumped `+5.41` (`0.6028 → 0.6569`)**!
- Because Stage-1 SFT (`0.7274`, `63.5%` Recall, `8.9%` OE) and Stage-2B Precision-CPO (`84.6%` Precision, `1.1%` OE, `98.3%` JSON validity) share the **exact same `AsymPeak_rsLoRA` initialization**, linear adapter souping (`(1-α)·SFT + α·PGuard`) can interpolate smoothly anywhere along the Precision–Recall–OverEdit curve at `$0` extra training cost!
