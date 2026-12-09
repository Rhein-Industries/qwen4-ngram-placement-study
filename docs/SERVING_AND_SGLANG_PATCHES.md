# Chapter 1B & Fast Study: RTX 5090 Serving, Surgical Zero-Error NVFP4, SGLang Patches & `n=4` Voting

> **Raw data:** `results/fast_rtx5090_benchmarks.json` & `results/v3/ch1b_serve_speed/`
> **Patch artifact:** `patches/sglang_qwen4_speed.patch`
> **Hardware:** 1× NVIDIA GeForce RTX 5090 (`32 GB` GDDR7, `sm_120a`), host-pinned 20.5B Layer-1 PLE (`--ple-offload-embedding --ple-offload-backend pinned`).

---

## 1. Surgical Zero-Error NVFP4 Merging (Zero Re-Quantization Error!)

Because Qwen4's **routed MoE experts (`32.2B` params, 91% of GPU weights)** remain 100% frozen in all our recipes (`P0`, `P1`, `P2`, `D1`, `D2`, `AsymPeak-rsLoRA`, `EuroGEC-v2`, `EuroMT-v2`), every single trainable weight lives strictly in **unquantized BF16 tensors** (QSA attention, Shared Experts, DeltaNet, MoE routers, Layer-1 PLE gate/conv) inside `RadixArk/Qwen4-35B-A3B-NVFP4`!

`scripts/fast_rtx5090/surgical_nvfp4_merge.py` exploits this exact layout:
1. Reads `model.safetensors.index.json` of `RadixArk/Qwen4-35B-A3B-NVFP4` (`11` shards).
2. Verifies **zero overlap** with any quantized FP4/FP8 weight or scale tensor (`refuses to merge` if any overlap exists!).
3. Grafts LoRA deltas (`W + scale * (B @ A)` supporting standard `alpha/r`, per-module `rank_pattern`/`alpha_pattern`, and `use_rslora` `alpha / sqrt(r)`) and `modules_to_save` replacements in FP32 → BF16 ONLY on touched shards.
4. Copies all untouched quantized MoE shards byte-for-byte with **SHA-256 hash verification** (`6/11` shards byte-identical on `P0`!).

**Result:** **Zero calibration dataset, zero quantization degradation, ~45s on CPU/1 GPU.**

---

## 2. Complete RTX 5090 (`32 GB`) Serving & Quality-Survival Matrix

| Model & Serving Config (1× RTX 5090 `32 GB`) | VRAM | C=1 GEC tok/s (p50) | C=1 MT tok/s | 4K Prefix tok/s | C=16 Agg tok/s | **12L GEC F0.5 (OE)** | **Explained JSON F0.5 (Valid%)** | **66-Pair MT (X↔Y)** | **Lossless Gate?** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base `Qwen4-35B-A3B-NVFP4` (NoSpec) | `29.7 GiB` | `149.1` | `148.5` | `147.2` | `1,060.0` | `0.6761` (`7.2%`) | `0.6657` (`99.2%`) | `61.34` (`60.20`) | Baseline |
| Base `Qwen4-35B-A3B-NVFP4` + **`MTP3 NEXTN`** | `30.1 GiB` | `303.2` | `258.0` | `298.0` | — | — | — | — | **PASS** |
| **`P0-NVFP4`** (`EuroGEC-QSA`) + **`MTP3 NEXTN`** | `30.1 GiB` | **`309.0`** | — | — | — | `0.7192` (`5.6%`) | `0.7429` (`98.3%`) | `61.69` (`60.53`) | **PASS (100% lossless!)** |
| **`P1-NVFP4`** (`QSA-Shared-PLE`) + **`MTP3 + BF16 SSM`** ★ | **`30.1 GiB`** | **`296.5` (`303.9` p50, `τ=2.40`)** | **`254.4`** | — | `190.6` (`266` p50/u) | **`0.7341` (`5.6%`!)** | `0.6988` (`98.3%`) | **`62.57` (`61.36`)** | **PASS (+0.0022 vs BF16!)** |
| **`P2-NVFP4`** (`EuroPolyglot-LoRA`) + **`MTP3 NEXTN`** | `30.1 GiB` | **`307.0`** | — | — | — | `0.7220` (`7.8%`) | **`0.7757` (`99.2%`)** | `62.02` (`60.96`) | **PASS (100% lossless!)** |
| `P2-NVFP4` + `MTP3` + `BF16 SSM` + **`FP8 KV`** | `29.9 GiB` | `291.0` | `255.4` | — | `187.4` | `0.7111` (`8.3%`) | `0.7683` (`99.2%`) | — | **FAIL (`-1.09` F0.5 & slower)** |
| `P2-NVFP4` + **Patched `PLE+NGRAM` (`draft=4`)** | `31.0 GiB` | **`451.8` (`466.3` p50, `τ=3.43`)** | **`375.1` (`411.8` p50)** | **`461.7`** | **`667.3`** | — | — | — | **FAIL (`28/48 = 58.3%` parity!)** |
| `P0-NVFP4` + **Patched `PLE+NGRAM` (`draft=4`)** | `31.0 GiB` | `333.8` (`347.5` p50, `τ=2.83`) | `146.7` | `455.1` | `601.9` (`C8: 612.6`) | — | — | — | **FAIL (PLE ring desync)** |

---

## 3. Exact Proven Production RTX 5090 Launch Recipe (Zero OOM, Zero Quality Loss)

### Critical Environment Variables (Preventing FlashInfer SM120 `SIGKILL -9`)
On high-core machines (`NPROC >= 24`) with `<= 128 GB` host RAM, FlashInfer's Ninja JIT spawns `NPROC` parallel `cc1plus` compilers (`~2.5 GB` each = `60–80 GB`) *while* SGLang already holds `~40 GB` of pinned Qwen4 PLE weights — triggering the Linux OOM killer (`exit code: -9`) before `fused_moe_120.so` links. Always cap JIT parallelism:

```bash
export MAX_JOBS=4                  # Use 4 on 128GB host RAM; 12 on 256GB+ RAM
export FLASHINFER_JIT_MAX_JOBS=4
export TORCH_EXTENSIONS_MAX_JOBS=4
export CMAKE_BUILD_PARALLEL_LEVEL=4
```

### Exact `SGLang` Config Mirror Note (`qwen4_exp`)
As of SGLang `main` (Dec 2026), SGLang registers Qwen4 under `Qwen4ExpForConditionalGeneration` / `model_type: "qwen4_exp"` whereas Hugging Face Transformers checkpoints ship with `Qwen4MoeForConditionalGeneration` / `model_type: "qwen4_moe"`. Create a hardlinked mirror directory replacing only `config.json` (`architectures -> ["Qwen4ExpForConditionalGeneration"]`, `model_type -> "qwen4_exp"`, `text_config.model_type -> "qwen4_exp_text"`, `vision_config.model_type -> "qwen4_exp"`). All four fields are required: the `1207` MTP benchmarks below were run on exactly this mirror.

```python
import json, pathlib
cfg_p = pathlib.Path("/path/to/mirror/config.json")  # hardlinked copy of the NVFP4 repo, config.json replaced
cfg = json.loads(cfg_p.read_text())
cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["model_type"] = "qwen4_exp"
cfg["text_config"]["model_type"] = "qwen4_exp_text"
cfg["vision_config"]["model_type"] = "qwen4_exp"
cfg_p.write_text(json.dumps(cfg, indent=2))
```

### Exact Proven `MTP3 + BF16 Mamba SSM` Server Command (`303–309 tok/s`, Lossless)
```bash
python -m sglang.launch_server \
  --model-path /path/to/P1_NVFP4_SGLANG \
  --host 127.0.0.1 --port 30000 --tp-size 1 --trust-remote-code \
  --context-length 8192 --chunked-prefill-size 2048 \
  --mem-fraction-static 0.91 --max-running-requests 20 --cuda-graph-max-bs-decode 16 \
  --ple-offload-embedding --ple-offload-backend pinned \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --enable-metrics \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

---

## 4. `n=4` Batched Majority-Edit GEC Voting (`1` Greedy Anchor + `3` Sampled `T=0.35`)

Evaluated across all `480` locked 12L EuroGEC test rows on live RTX 5090 NVFP4 servers (`concurrency=12`, majority vote with clean-source tie-break on 2–2 splits):

| Model (`NVFP4`) | Greedy F0.5 | **Vote `n=4` F0.5** | **Δ F0.5** | Greedy OE | **Vote `n=4` OE** | **Δ OE** | Greedy EM | **Vote `n=4` EM** | Eff. Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P1-NVFP4` (`MTP3`)** | `0.7166` | **`0.7188`** | **`+0.0022`** | `6.67%` | **`5.00%`** | **`-1.67 pp`** | `70.42%` | **`70.63%`** | `728.7 ms/sent` |
| **`P2-NVFP4` (`NoSpec`)** | `0.7220` | `0.7170` | `-0.0050` | `7.78%` | **`6.67%`** | **`-1.11 pp`** | `69.79%` | **`70.00%`** | `458.2 ms/sent` |

**Takeaway:** `n=4` majority-edit voting reliably cuts clean Over-Edit by **`-1.1` to `-1.7 pp`** and raises Exact Match on both checkpoints, making it an effective zero-retraining safety dial for enterprise copy-editing pipelines where false edits carry high UX cost.

---

## 5. Upstream SGLang `qwen4_exp.py` Patch Analysis (`patches/sglang_qwen4_speed.patch`)

Our patch documents two separate upstream issues in `sglang/srt/models/qwen4_exp.py`:

1. **`PLE + NGRAM` (`_prepare_ple_batch:277`):** Removing the `NotImplementedError` guard unlocks `466.3 tok/s` p50 on GEC, **but** our 48-row parity check (`results/v3/ch1b_serve_speed/parity_P2_ngram4.json`) proved only **`28/48` (`58.3%`)** exact match against NoSpec greedy due to missing PLE ring-history rollback on partial NGRAM draft rejections. Included as a diagnostic reference for SGLang contributors implementing proper PLE NGRAM rollback.
2. **`DFlash2` (`Qwen4ExpModel` / `Qwen4ExpVLModel` / `Qwen4ExpLinearDecoderLayer`):** Fixed three stacked bugs (unreachable `aux_hidden_states` return at line 2450, missing `i in self.layers_to_capture` check at line 2417, and dropped `captured_last_layer_outputs` in `_prepare_attn_stage` at line 1937), which allowed SGLang to reach `dflash.py:1378` and expose the 4th architectural requirement: Qwen4's 4-stream `mHC` Hyper-Connections widen pre-mixed activations to `[N, 8192]` (`4 × 2048`), so upstream SGLang must apply `hc_mixer` to produce `[N, 2048]` per captured layer (`5 × 2048 = 10240`) before passing `aux_hidden_states` into DFlash2.

---

## 6. `llama.cpp` Native GGUF LoRA Conversion (Fixing Issue `#33843` + `rsLoRA` + `rank_pattern`)

Community testing requested `llama.cpp` GGUF versions of our pure-LoRA adapters. Inspecting `ggml-org/llama.cpp` `master` (`conversion/qwen4exp.py`, `conversion/qwen.py`, `src/models/qwen4exp.cpp`, `src/llama-adapter.cpp`) and live HF GGUF headers (`unsloth/Qwen4-35B-A3B-GGUF`, `ggml-org`, `bartowski`, `lmstudio-community`) exposed **three traps** in upstream `convert_lora_to_gguf.py`:

1. **Unmerged Shared-Input Tensors (`llama.cpp` Issue `#33843`):** Every live `Qwen4-35B-A3B` GGUF (`arch=qwen4exp`) fuses DeltaNet's `in_proj_qkv + in_proj_z` into `blk.{i}.attn_qkv_gate.weight` (`dims=(2048, 12288)`) and `in_proj_b + in_proj_a` into `blk.{i}.ssm_beta_alpha.weight` (`dims=(2048, 64)`, beta first, alpha second!). Because `conversion/qwen.py:527` checks `or hasattr(data, "get_lora_A_B")`, upstream `convert_lora_to_gguf.py` skips `_merge_shared_input` and writes unmerged `attn_qkv`/`attn_gate`/`ssm_beta`/`ssm_alpha`, crashing `llama_adapter_lora_init_impl` with `LoRA tensor does not exist in base model`.
2. **Exact Block-Diagonal Fusion + Rank-Scale Compensation (`scripts/v3/convert_qwen4_lora_to_gguf.py`):** Because `in_proj_qkv` and `in_proj_z` share the exact same input vector `x`, concatenating `A_cat = [A_1; A_2]` (`(r1+r2, d_in)`) and placing `B_cat = block_diag(c1·B_1, c2·B_2)` (`(d1+d2, r1+r2)`) where `c_k = s_true_k / (alpha_gguf / (r1 + r2))` reproduces `[s1·B1·A1; s2·B2·A2]` bit-exactly under `llama.cpp`'s `scale = alpha_gguf / b->ne[0]` formula (`src/llama-adapter.h:54`).
3. **V-Head Permutation, Indexer Split & Asymmetric `rsLoRA`:** Our standalone converter applies `_LinearAttentionVReorderBase` (`16` K-heads → `32` V-heads grouped→tiled) to `in_proj_qkv` (V slice), `in_proj_z`, `in_proj_b`, `in_proj_a`, and `out_proj` (columns of `A`), splits Full QSA `self_attn.indexer.index_qk_proj` (`640 = 512 + 128`) into `blk.{i}.indexer.q_proj` and `k_proj`, and folds `alpha / sqrt(r)` into `B` for `use_rslora=True` + asymmetric `rank_pattern` (`r=8/16/32`) adapters! All pure-LoRA GGUFs are verified against `llama.cpp`'s `GGUFReader` and live GGUF shapes with `max_err <= 5.5e-6` and `cosine 0.999999–1.000000`. Upstream `ggml-org/llama.cpp` PR `#33869` adopts this exact block-diagonal approach (and we flagged the `--base Qwen4-35B-A3B-FP8` `quantization_config` skip guard + one-sided LoRA drop edge cases on `#33869`).

---

## 7. December 7–8, 2026 Qwen4 Ecosystem Tracker & Official `1207` MTP Update

- **Official `1207` MTP Weights (`Qwen/Qwen4-35B-A3B@e45bb952` / `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103`):**
  - Updated all 31 `mtp.*` tensors (`26` in NVFP4 shard 10 + `5` in shard 11; `mean_mtp_delta_l2 = 7.835`) with zero changes to backbone weights.
  - Our zero-retraining surgical grafter (`scripts/fast_rtx5090/patch_nvfp4_mtp_1207.py`) patched **all 5 published `-NVFP4` HF repos** (`EuroGEC-v2-NVFP4`, `EuroMT-v2-NVFP4`, `EuroGEC-QSA-NVFP4`, `EuroPolyglot-LoRA-NVFP4`, `EuroPolyglot-QSA-Shared-PLE-NVFP4`), verifying **`21,204 / 21,204` (`100.00%`) non-MTP tensors in the rewritten shard 10 bit-exact identical** (shards 1–9 are not rewritten) (`results/v3/mtp_1207_upgrade/nvfp4_mtp_1207_patch_report.json`) alongside syncing updated `encoding_qwen4.py`/`tokenization_qwen4.py`/`tokenizer-compat/`.
- **Surgical grafting workflow (`patch_nvfp4_mtp_1207.py`):** (1) download shards 10 and 11 from `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103` and check that shard 11 contains only `mtp.*` keys (`5`); (2) download only shard 10 of each target repo and replace its `26` `mtp.*` tensors (all `26` actually changed), leaving shards 1–9 untouched on the Hub; (3) re-read the written shard and compare every non-MTP tensor with the original via `torch.equal` (`21,204 / 21,204` identical in all 5 repos); (4) upload the new shard 10, the source shard 11 and the updated tokenizer files.
- **Live RTX 5090 SGLang `MTP3` (`NEXTN 3/1/4`) before vs after `1207` (C=1, `24` requests, `results/v3/mtp_1207_upgrade/sglang_*_mtp1207.json` vs `results/v3/ch3_nvfp4_verify/bench_v2-*-nvfp4-mtp3.json`):**

| `NVFP4` model | Workload | Pre-`1207` p50 | **`1207` p50** | Δ | p50 ITL | p50 TTFT | `τ` | VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EuroGEC-v2-NVFP4` | GEC | `305.18` | **`429.84 tok/s`** | **`+40.8%`** | `2.33 ms` (was `8.98`) | `97.4 ms` (was `72.72`) | `3.45` (was `2.35`) | `30.15 GiB` |
| `EuroMT-v2-NVFP4` | MT | `258.23` | **`327.87 tok/s`** | **`+27.0%`** | `3.05 ms` (was `9.01`) | `69.1 ms` (was `75.12`) | `2.75` (was `2.25`) | `30.08 GiB` |

- **Live RTX 5090 (`32 GB`) `llama-server` `UD-Q4_K_M` (`1207` MTP) + GGUF LoRA Verification (`results/v3/mtp_1207_upgrade/`):**

| Config (`1× RTX 5090`, `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`) | VRAM | p50 Decode tok/s | MTP Draft Accept% | Live Quality Gate |
| :--- | :---: | :---: | :---: | :--- |
| Base `UD-Q4_K_M` (`NoSpec`) | `22.58 GiB` | `191.97` | `—` | `8.3%` visible cross-script leak |
| Base `UD-Q4_K_M` + **`--spec-type draft-mtp` (`1207`)** | `23.42 GiB` | **`207.92`** (`+8.3%`) | `45.51%` | `0.0%` visible leak (`12` EU prompts) |
| **`+ EuroLangLock-universal` GGUF + `draft-mtp`** | `23.44 GiB` | **`177.20`** | **`43.47%`** (`-2.0pp` vs Base) | **`0.0%` visible / `0.0%` any leaks (`12/12` clean)** |
| **`+ MemoryCitation M6_Soup35` GGUF + `draft-mtp`** | `23.46 GiB` | **`183.30`** | **`38.32%`** | **`4/5` (`80%`) exact verbatim 2026 GitHub URLs + clean abstain + `0` Fake-404s (`fake_404_pct = 0.0`)** |
- **Active Upstream Serving PRs & Warnings (Dec 8, 2026):**
  - **`SGLang` `#55489`:** CUDA verify conv + ReplaySSM tiled commit + verify fusion for Qwen4's 30 Gated DeltaNet layers (directly speeds up `MTP3` verification on RTX 5090).
  - **`SGLang` `#56398` & `#55481`:** `HiSparseGlobalLRUBuffer` for 1M-ctx QSA and FP4 HiCache KV pooling.
  - **`vLLM` `#72629` & `#71879`:** Stop reserving speculative state blocks for PLE short conv; native Python tokenizer without `trust_remote_code`.
  - **⚠️ `vLLM` Bug `#72149` (Open Dec 8):** `Qwen4-35B-A3B-FP8` can drop `reasoning_tokens` to `0` and loop infinitely in multi-turn tool calls when `reasoning_effort` is `low`/`high` (workaround: set `reasoning_effort="none"`/`"off"` or serve on SGLang).
  - **`llama.cpp` / Unsloth:** `--spec-type draft-mtp` enables `1207` MTP speculative decoding on GGUF + LoRAs, and Unsloth split GGUFs stream the 20B Engram table from NVMe SSD/RAM (`18–24 GB` hardware).
  - **`mlx-lm` PR `#2140` vs `mlx-vlm`/`oMLX`:** `mlx-lm` maps `model_type: "qwen4_moe"` → `qwen4_exp` (`model.layers.*`), whereas `mlx-vlm` / `oMLX` / `unsloth/Qwen4-35B-A3B-MLX-4bit` (`91a00557`) keep the nested VLM prefix (`language_model.model.layers.*`). Use `convert_qwen4_lora_to_mlx.py --runtime {mlx-lm,mlx-vlm}` to match either target cleanly.
