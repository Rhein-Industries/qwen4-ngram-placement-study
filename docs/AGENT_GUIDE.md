# Cloud Agent & Researcher Guide (`qwen4-ngram-placement-study`)

> **Audience:** Autonomous cloud coding/research agents (Claude, Antigravity, Codex, etc.) and ML systems engineers reproducing, auditing, or building on the Rhein Industries **Qwen4-35B-A3B** public study.
> **License:** Apache 2.0 (code, models, patches, reports) · CC BY-SA 4.0 (all public training & evaluation datasets).
> **Data Purity Guarantee:** Every experiment, model checkpoint, benchmark score, and JSON file in this repository uses **100% public European datasets** (`RheinIndustries/EuroGEC-Real-12L` and `RheinIndustries/EuroMT-Clean-12L`) plus a 40-question public general retention suite (`code`, `fact`, `logic`, `math`).

---

## 1. Repository Map (Where Everything Lives)

| Path | Contents |
|---|---|
| `README.md` | High-level summary, key discoveries, and public Hugging Face model zoo links |
| `docs/AGENT_GUIDE.md` | This index — fast orientation for cloud agents |
| `docs/RAW_ENGINEERING_LOG.md` | **Complete unfiltered engineering log ("the good, the bad, and the broken")** across Phases 1–4 and Chapters 1–3: every failure, OOM wall, SIGKILL diagnosis, upstream SGLang bug, parity-gate catch, and CPO Pareto swing |
| `docs/TRAINING_SPEEDUPS_AND_DELTANET_LAW.md` | Chapter 1A: DeltaNet sequence-packing bleed proof (`cosine=0.5662`), exact Blackwell BF16 kernel stack, `2.44×–3.02×` lossless training speedup ladder, VRAM OOM boundaries, and task-stratified bucketing |
| `docs/SERVING_AND_SGLANG_PATCHES.md` | Chapter 1B & Fast Study: RTX 5090 `sm_120a` serving recipes, `MTP3` (`309 tok/s`), patched `PLE+NGRAM` (`466 tok/s` vs `58.3%` ring-desync catch), 4-layer upstream SGLang `DFlash2` `mHC` bug trace, `FP8 KV` gate, `n=4` voting, surgical zero-error NVFP4 merge |
| `docs/ARCHITECTURE_AND_SPECIALIST_STUDY.md` | Chapter 2 (7-arm controlled ablation: `C2_AsymPeak_rsLoRA` winner + `C2_AsymDropIn_rsLoRA` + Specialists + Dual-Mode CoT) & Chapter 3 (`EuroMT-v2` & `EuroGEC-v2` full-scale SFT vs CPO across all 12 EU languages) |
| `docs/HF_COMPATIBILITY_AND_MODEL_INDEX.md` | Complete Hugging Face model zoo compatibility matrix (`PEFT`, `Transformers`, `SGLang`, `vLLM`, `Surgical NVFP4`, `rsLoRA`, `modules_to_save`), exact YAML metadata conventions, and copy-paste loading/serving commands |
| `docs/HF_BLOG_QWEN4_NGRAM_PLACEMENT.md` | Part 1 deep-dive article (Phases 1–3: Layer-1 PLE anatomy, 4-stream `mHC` gating, 9-arm placement matrix, `P0/P1/P2` production models) |
| `docs/HF_BLOG_QWEN4_PHASE4_FAST_STUDY.md` | Part 2 deep-dive article (Phase 4 depth-surgical `D1/D2/D3`, 6-modality probes, `FP8` PLE survival, `DFlash2` co-adaptation, Rust+CUDA `sm_120a` micro-engine, Surgical NVFP4) |
| `patches/sglang_qwen4_speed.patch` | Exact `git diff` against upstream `sgl-project/sglang` `qwen4_exp.py` documenting the NGRAM unlock and DFlash2 `aux_hidden_states` / `capture_gathered` fixes |
| `report/index.html` | Interactive visual report (also deployed live on Hugging Face Spaces: `RheinIndustries/qwen4-ngram-placement-study`) |
| `results/*.json` & `results/v3/` | Machine-readable aggregate JSONs for **every single experiment** (Phases 1–4, Ch.1A, Ch.1B, Ch.2, Ch.3, and final NVFP4 verifications) |
| `scripts/` | Reproducible Python training, probing, evaluation, fast BF16 trainer, `rsLoRA`/asymmetric recipes, surgical NVFP4 merger, CPO engine, and serving benchmark code |
| `crates/qwen4_sm120_infer/` | Zero-Python Rust + Blackwell `sm_120a` CUDA micro-engine & kernel benchmarks (`FP4`, `INT8` PLE, `DeltaNet`, `QSA`) |
| `tests/` | Offline unit tests covering selectors, `FlexLoRA`/`rsLoRA`, chunked valid-token CE, DeltaNet-safe bucketing, Qwen4 special `</think>` tokenization, and SHA-256-verified surgical NVFP4 merges |

---

## 2. Locked Public Evaluation Suite (`1,036` Test Rows)

Every production, architecture-ablation, specialist, and NVFP4 model in this study is evaluated identically on the same zero-leakage locked public test suite built by `scripts/study/build_public_data.py`:

1. **`eval_gec_12l_test.jsonl` (`480` rows):** `40` rows × `12` European languages (`cs, de, el, en, es, fr, it, nl, pl, pt, sv, uk`; `25` error + `15` clean per language). Scored with edit-level **F0.5**, Precision, Recall, **Clean Over-Edit Rate (`OE`)**, and Exact Match.
2. **`eval_gec_explained_test.jsonl` (`120` rows):** `10` rows × `12` languages requiring strict JSON `{"corrected": ..., "edits": [{"rule_id", "wrong", "right", "explanation"}]}` with explanations in the input language. Scored on Valid JSON Rate, Corrected F0.5, Clean Over-Edit Rate, and Error Explanation Rate.
3. **`eval_mt_66p_test.jsonl` (`396` rows):** `6` rows × all **`66/66` unordered language pairs** (`132` directions; `330` Direct non-English `X↔Y` + `66` `EN↔X`). Scored with corpus **chrF++** (`sacrebleu`).
4. **`eval_retention.jsonl` (`40` rows):** `10` each of `code`, `fact`, `logic`, `math` to detect catastrophic forgetting.

---

## 3. Public Hugging Face Ecosystem (`RheinIndustries`)

### Datasets (`CC BY-SA 4.0`)
- [`RheinIndustries/EuroGEC-Real-12L`](https://huggingface.co/datasets/RheinIndustries/EuroGEC-Real-12L) (`29,851` rows across 12 EU languages)
- [`RheinIndustries/EuroMT-Clean-12L`](https://huggingface.co/datasets/RheinIndustries/EuroMT-Clean-12L) (`272,693` rows across all 66/66 European language pairs)

### Interactive Report Space
- [`RheinIndustries/qwen4-ngram-placement-study`](https://huggingface.co/spaces/RheinIndustries/qwen4-ngram-placement-study)

### Public Models (`Apache-2.0`)
See [`docs/HF_COMPATIBILITY_AND_MODEL_INDEX.md`](HF_COMPATIBILITY_AND_MODEL_INDEX.md) for full compatibility tables, exact YAML specs (`base_model_relation`), `1207` MTP upgrade notes, `vLLM #72149` FP8 thinking-loop workaround, and serving commands for every adapter, NVFP4 merge, and DFlash2 drafter.

### Companion Standalone Study
- **Long-Term Factual & Verbatim Web-Citation Memory Placement:** [`Rhein-Industries/qwen4-longterm-memory-study`](https://github.com/Rhein-Industries/qwen4-longterm-memory-study) (Zero-Forgetting Cold-MoE Doc-Experts `72.67%` Exact URL / `0.00pp` forgetting, 40L Fact-vs-URL gradient heatmap, and [`RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA)).

---

## 4. Quick Verification for Agents

```bash
# Run all offline unit tests (selectors, chunked CE, rsLoRA, Qwen4 </think> tokens, SHA-256 NVFP4 merge)
python3 -m unittest discover -s tests -v

# Inspect Chapter 1A lossless training speedup ladder & DeltaNet packing bleed proof
cat results/v3/ch1a_train_speed_report.json

# Inspect all 7 Chapter 2 controlled architecture ablation arms
ls results/v3/ch2_arch/

# Inspect Chapter 1B RTX 5090 serving, parity, and n=4 voting results
ls results/v3/ch1b_serve_speed/

# Inspect Chapter 3 full-scale EuroMT-v2 and EuroGEC-v2 SFT vs CPO reports
ls results/v3/ch3_specialists/
```
