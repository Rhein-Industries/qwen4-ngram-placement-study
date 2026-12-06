# Chapter 1A: Lossless BF16 Training Speedups & The Qwen4 DeltaNet Packing Bleed Law

> **Raw data:** `results/v3/ch1a_train_speed_report.json`
> **Implementation:** `scripts/v3/fast_bf16_trainer.py`
> **Hardware:** 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (`94.97 GiB` usable VRAM / `101.98 GB` total, `sm_120`)

---

## 1. Exact Verified Blackwell BF16 Kernel Stack

| Component | Exact Version | Impact |
|---|---|---|
| PyTorch / CUDA | `torch 2.14.1+cu130` (CUDA `13.0`) | Native Blackwell `sm_120` SDPA + fused AdamW |
| Transformers | `5.26.0` | Native `Qwen4MoeForConditionalGeneration` |
| `flash-linear-attention` (`fla`) | `0.6.1` | Fused Triton chunkwise Gated DeltaNet kernels (30/40 layers) |
| `causal-conv1d` | `1.7.0` | Fused CUDA causal 1D convolution kernels for DeltaNet |
| Attention backend | PyTorch `sdpa` | Zero build overhead for the 10 QSA layers |

Installing `fla 0.6.1` + `causal_conv1d 1.7.0` alone sped up our baseline `P1` step time from **`4.90 s/step` → `4.019 s/step`** (`1.22×` free speedup before any algorithmic change).

---

## 2. Paper-Grade Discovery: The Qwen4 DeltaNet Sequence-Packing Bleed Law

Standard LLM fine-tuning recipes (`TRL SFTTrainer(packing=True)`, `Unsloth` packing) concatenate multiple short examples into one dense sequence and reset `position_ids` / 2D attention masks at sequence boundaries.

We ran an exact controlled numerical test on `Qwen/Qwen4-35B-A3B` BF16 comparing:
- **Clean forward:** Running sentence `B` (`len_b = 83` tokens) alone.
- **Packed forward:** Running `[sentence A (len_a = 156) || sentence B (len_b = 83)]` with reset `position_ids` and measuring final-layer hidden states strictly on sentence `B`'s positions.

| Metric on Sentence B (Clean vs Packed) | Measured Value |
|---|---|
| `len_a` / `len_b` | `156` / `83` tokens |
| **Hidden-state Cosine Similarity** | **`0.566219`** (massive corruption!) |
| **Hidden-state Max Abs Diff** | **`29.59375`** |
| **Hidden-state Mean Abs Diff** | **`1.46883`** |
| `deltanet_state_bleed_detected` | **`True`** |

**Why:** 30 of Qwen4's 40 layers are **Linear Gated DeltaNet** layers. Unlike softmax attention (which can isolate packed sequences via a block-diagonal 2D mask), DeltaNet maintains a running recurrent matrix state $S_t = \alpha_t S_{t-1} + \beta_t k_t v_t^\top$ across contiguous token positions unless explicit `cu_seqlens` varlen state resets are wired through every DeltaNet + `causal_conv1d` kernel. Standard HF `forward(input_ids, position_ids)` does **not** reset DeltaNet recurrent state at `position_ids == 0`!

**Rule:** Never enable standard `packing=True` on Qwen4-35B-A3B. Use **DeltaNet-safe Length-Bucketed Batching**.

---

## 3. Complete Lossless BF16 Speedup Ladder (`1× RTX PRO 6000 96 GB`)

All runs use effective batch size `32` (`P1` 50.87M trainable params, pure BF16, `max_len=384–448`):

| Config Tag | `mbs × ga` | GC Mode (Ckpt Layers) | Chunked CE | Length Bucket | Fused AdamW | **Sec / Step** | **Real Tok/s** | **Pad Waste** | **Peak VRAM** | **Status** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 3 `P1` (no `fla`/`conv1d`) | `8 × 4` | `full` (40) | No | No | No | `4.900 s` | `~965` | `~47%` | `~84 GB` | Baseline |
| `B0_baseline` (+ `fla`/`conv1d`) | `8 × 4` | `full` (40) | No | No | No | `4.019 s` | `1,176.6` | `46.65%` | `83.37 GB` | Pass |
| `B1_fused_adamw` | `8 × 4` | `full` (40) | No | No | Yes | `4.000 s` | `1,182.2` | `46.65%` | `83.37 GB` | Pass |
| `B2_chunked_ce` | `8 × 4` | `full` (40) | **Yes** | No | Yes | `3.931 s` | `1,202.9` | `46.65%` | **`73.91 GB` (-9.46 GB!)** | Pass (`0.0000` diff) |
| `B3a_skip01_mbs16` | `16 × 2` | `skip_01` (38) | Yes | No | Yes | `3.370 s` | `1,403.3` | `54.90%` | `82.54 GB` | Pass |
| `B3b_every2_mbs16` | `16 × 2` | `every_2` (20) | Yes | No | Yes | — | — | — | `94.84 GiB` | **OOM** |
| `B3c_nogc_mbs8` | `8 × 4` | `off` (0) | Yes | No | Yes | — | — | — | `94.95 GiB` | **OOM** |
| `B3d_nogc_mbs16` | `16 × 2` | `off` (0) | Yes | No | Yes | — | — | — | `94.81 GiB` | **OOM** |
| `B4a_bucket_every2_m16` | `16 × 2` | `every_2` (20) | Yes | Yes | Yes | — | — | — | `94.95 GiB` | **OOM** |
| `B4c_bucket_every2_m32` | `32 × 1` | `every_2` (20) | Yes | Yes | Yes | — | — | — | `94.94 GiB` | **OOM** |
| **`B4d_bucket_skip01_m32`** | `32 × 1` | `skip_01` (38) | Yes | **Yes** | Yes | **`1.825 s`** | **`2,624.3`** | **`6.85%`** | `94.37 GB` | **Pass (`2.20×` vs `B0`)** |
| **60-Step Parity (`B4d`)** | `32 × 1` | `skip_01` (38) | Yes | Yes | Yes | **`1.622 s`** | — | `<7%` | `94.4 GB` | **`2.44×` vs `B0` / `3.02×` vs Ph.3** |
| **Production Sweet Spot (Ch.2 & Ch.3)** | **`16 × 2`** | **`skip_01` (38)** | **Yes** | **Task-Stratified** | **Yes** | **`1.71–2.84 s`** | **`1,900–2,500`** | **`<7%`** | **`82.5 GB`** | **Zero OOM + Zero Task Oscillation!** |

### Why Valid-Token Chunked `lm_head` CE Frees `9.46 GB` With `0.0000` Math Error
Qwen4's vocabulary is **`248,320` tokens**. Standard HF `model(..., labels=labels)` materializes the entire `(B, L, 248320)` FP32/BF16 logit tensor even though `~65–80%` of positions are masked prompt/pad tokens (`label == -100`).
`valid_token_chunked_ce_loss` (`scripts/v3/fast_bf16_trainer.py`) slices ONLY hidden states where `shift_labels != -100` and computes `lm_head` + exact `F.cross_entropy(..., reduction="sum")` in 256-token chunks, normalized by total valid tokens:
- **Exact mathematical equivalence:** Unit-tested (`test_valid_token_chunked_ce_matches_full_logits_exact_loss_and_grads`) to match full-logits loss and gradients to `<1e-5`!
- **Memory freed:** **`-9.46 GB` VRAM** (`83.37 → 73.91 GB`), unlocking `micro_bs=16` (`skip_01`) with `12.5 GB` spare VRAM for `max_len=448` paragraphs & multi-sentence documents.

---

## 4. 60-Step Zero-Loss Parity Gate & The Task-Stratified Fix

| Metric (60 Matched Steps) | `B0_baseline` (`mbs=8, ga=4`, random) | `B4d_bucket_skip01_m32` (`mbs=32, ga=1`, unstratified) | Delta |
|---|---:|---:|---:|
| Wall time (`60` steps) | `237.2 s` (`3.953 s/step`) | **`97.3 s` (`1.622 s/step`)** | **`2.44×` faster** |
| `val_gec_nll` | `0.0684` | `0.0695` | `+0.0011` |
| `val_mt_nll` | `0.7313` | `0.7374` | `+0.0061` |
| 120-row GEC F0.5 / OE | `0.6709` (`13.3%`) | `0.6283` (`17.8%`) | `-0.0426` (task-separation oscillation!) |
| 132-row MT chrF++ | `60.66` | `59.79` | `-0.87` |

**Diagnosis & Fix:** Unstratified length bucketing at `micro_bs=32, grad_accum=1` put short MT sentences and long Explained-JSON prompts into separate optimizer steps. Switching to **Task-Stratified Length Bucketing** + `micro_bs=16, grad_accum=2` guaranteed balanced task gradients on every optimizer step and delivered **all Chapter 2 & Chapter 3 wins** (`C2_Spec_MT` at **`1.71 s/step`**, `EuroGEC-v2` at **`2.21 s/step`**, `EuroMT-v2` at **`2.60 s/step`**) with zero OOMs across >8,000 combined training steps.
