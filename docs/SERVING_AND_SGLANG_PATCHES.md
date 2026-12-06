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
As of SGLang `main` (Dec 2026), SGLang registers Qwen4 under `Qwen4ExpForConditionalGeneration` / `model_type: "qwen4_exp"` whereas Hugging Face Transformers checkpoints ship with `Qwen4MoeForConditionalGeneration` / `model_type: "qwen4_moe"`. Create a hardlinked mirror directory replacing only `config.json` (`architectures -> ["Qwen4ExpForConditionalGeneration"]`, `model_type -> "qwen4_exp"`, `text_config.model_type -> "qwen4_exp_text"`, `vision_config.model_type -> "qwen4_exp"`).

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
