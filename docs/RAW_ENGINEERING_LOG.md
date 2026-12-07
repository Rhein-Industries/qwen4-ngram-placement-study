# Raw Engineering Log: The Good, The Bad, and The Broken (Qwen4-35B-A3B Public Study)

> **Purpose:** Unfiltered, primary-source engineering record of everything we tried, what worked dramatically, what failed silently or loudly, and every subtle bug we caught on real Blackwell GPUs (`RTX PRO 6000 96 GB` & `RTX 5090 32 GB`) while training and serving **Qwen4-35B-A3B** exclusively on 100% public European datasets. Designed for human readers, editors, and autonomous cloud agents.

---

## Executive Summary of What Actually Happened

We ran a multi-phase empirical campaign on **Qwen4-35B-A3B** (`~35B` total / `~3B` active hybrid MoE + `20.5B` Layer-1 CPU-offloaded N-gram PLE table + 4-stream `mHC` Hyper-Connections + 30 Linear Gated DeltaNet layers + 10 Full QSA sparse attention layers + 2B MTP head):

1. **Phases 1–3 (Placement Study & Production `P0/P1/P2`):** Discovered where gradients concentrate in Qwen4 (`L11–L23` Mid-QSA, `L24–L39` Late Shared Experts, frozen 20.5B PLE hash table, gentle Layer-1 PLE gate/conv, low-LR DeltaNet), producing `P0` (`7.4 MB`), `P1` (`97 MB`, `#1` GEC `0.7319`), and `P2` (`41.2 MB` pure drop-in PEFT LoRA).
2. **Phase 4 & Fast Study:** Proved depth-surgical placement (`D1` `2.96 MB`, `D2` `17.83 MB`), invented **Surgical Zero-Error NVFP4 Merging** (`6/11` quantized MoE shards byte-identical by SHA-256; `0%` re-quantization error; `309 tok/s` native MTP3 on 1× RTX 5090), proved `FP8` PLE weight survival (`99.94%` cosine), and co-adapted `DFlash2` (`5.22×` Selector Recall@16 on `P2`).
3. **Chapter 1A (Lossless BF16 Training Speedups):** Proved **Qwen4 DeltaNet sequence-packing bleed (`cosine=0.5662`, `max_diff=29.59`)** — standard `packing=True` silently corrupts Qwen4! Built a lossless **DeltaNet-safe fast BF16 trainer** achieving **`2.44×–3.02×` faster steps** (`4.90s → 1.62–2.22 s/step`) with `fla 0.6.1 + causal_conv1d 1.7.0 + valid-token chunked CE (-9.46 GB VRAM, 0.0000 math diff) + skip_01 GC + task-stratified bucketing`.
4. **Chapter 1B (Lossless RTX 5090 Serving Speedups & Upstream SGLang Forensics):**
   - **The Good:** Completed the full `P0/P1/P2` `MTP3 + BF16 Mamba SSM` matrix (`P1-NVFP4 + MTP3`: **`303.86 tok/s` p50 GEC**, **`0.7341` 12L GEC**, **`62.57` 66-pair MT**, `30.1 GiB` VRAM). Proved **`n=4` majority-edit GEC voting** cuts Over-Edit by `-1.11 pp` on `P2` (`7.78% → 6.67%`) and **`-1.67 pp` + `+0.0022` F0.5** on `P1` (`6.67% → 5.00%`).
   - **The Bad (Caught by Our Zero-Loss Gate!):**
     1. Unlocking `PLE+NGRAM` in SGLang `qwen4_exp.py` hit a blistering **`466.28 tok/s` p50** (`3.03×` NoSpec) on `P2-NVFP4`, **BUT failed our 48-row greedy parity gate (`28/48 = 58.3%` exact match)** because rejected NGRAM draft prefixes silently desynchronize PLE's n-gram ring history!
     2. Enabling **`FP8 KV Cache` (`fp8_e4m3`)** freed VRAM (`29.94 GiB`) **but cost `-1.09` F0.5** (`0.7220 → 0.7111`) and was *slower* (`291 vs 307 tok/s`) than `BF16 KV` on 32 GB RTX 5090.
     3. Traced **all 4 layers of why upstream SGLang `DFlash2` fails on Qwen4** (dead-code return → missing `layers_to_capture` hook → dropped `captured_last_layer_outputs` in `Qwen4ExpLinearDecoderLayer` → 4-stream `mHC` widening `hidden_states` to `[N, 8192]` instead of `5 × 2048 = 10240`).
     4. Diagnosed a nasty real-world consumer GPU trap: **FlashInfer JIT `NPROC=32` parallel `cc1plus` compiling `fused_moe_120.so` (~80 GB CPU RAM) simultaneously with 40 GB pinned Qwen4 PLE** triggers Linux OOM killer (`SIGKILL -9`) even on 121 GB RAM machines unless `MAX_JOBS=4..12` is set!
5. **Chapter 2 (7-Arm Controlled Architecture Ablation):** Proved causally at matched 400 steps (`12,800` public rows) that **`C2_AsymPeak_rsLoRA`** (`Mid-QSA r=32`, `Late-Shared L24–39 r=32`, `Early-Shared frozen`, `rsLoRA alpha/sqrt(r)`) beats uniform `P1` by **`+2.13` F0.5 GEC (`0.7021 → 0.7234`)** and **`+1.85` F0.5 JSON (`0.7256 → 0.7441`)** while being **11% smaller (`45.43M vs 50.87M`) and 11% faster (`2.84 vs 3.17 s/step`)**. Also proved dedicated specialists (`C2_Spec_GEC`, `C2_Spec_MT`) decisively beat joint polyglot at identical compute, and that **Short-CoT distillation** acts as a precision/JSON regularizer for fast `off` mode (`OE 8.9% → 7.2%`, `JSON 0.7256 → 0.7357`) while `thinking=low` becomes ultra-conservative (`4.4%` OE).
6. **Chapter 3 (Full-Scale Specialists `EuroMT-v2` & `EuroGEC-v2`):**
   - **`EuroMT-v2` (`106K` top-QE 132-dir + doc + glossary, `C2_AsymPeak_rsLoRA`, 2,200 steps):** Smashed all-time records in Stage-1 SFT alone — **`62.96` 66-pair chrF++** (`+1.62` over Base, `+0.88` over `P1`), **`61.53` Direct `X↔Y`**, **`70.39` `EN↔X`**, Italian **`70.94`**, Ukrainian **`66.42` (`+2.82`)**, German **`63.20` (`+1.41`)**, **`97.5%` Retention**!
   - **`EuroGEC-v2` (`48K` tail-boosted `uk 2×, de/es/el 1.5×` + JSON + Short-CoT + paragraphs):** Lifted Ukrainian **`+17.57` F0.5 (`0.3738 → 0.5495`)**, German **`+8.51` (`0.6649 → 0.7500`)**, Greek **`+5.41` (`0.6028 → 0.6569`)**, Italian **`0.8708`**, Czech **`0.8152`**. Mapped the **complete CPO negative-pair Pareto frontier**:
     - Stage-1 SFT: `F0.5 = 0.7274`, `Recall = 63.5%`, `OE = 8.9%`, `JSON = 0.7521`
     - Stage-2A Recall-Heavy CPO (`88%` FN / `12%` OE): `F0.5 = 0.7287`, **all-time record `Recall = 65.7%`** (`de = 0.7609`, `en = 0.7554`), `OE = 11.7%`
     - Stage-2B Precision-Guarded CPO (`69.5%` OE-Guard / `18.5%` Recall / `12%` JSON): **all-time record `Precision = 84.6%`, `OE = 1.1%`, `JSON Valid = 98.3%`, `JSON OE = 0.0%`**, `es = 0.8523`, `fr = 0.8411`, `Recall = 39.7%`!

---

## Detailed Chronology of Every Trap, Failure, and Fix (Don't Repeat Our Mistakes!)

### Trap 1: Standard Sequence Packing Silently Corrupts Qwen4 (`cosine = 0.5662`)
- **What we tested:** Packed two independent sentences (`len_a=156`, `len_b=83`) into one sequence with reset `position_ids` (the standard `TRL` / `Unsloth` `packing=True` recipe) vs running sentence B cleanly by itself.
- **What happened:** Hidden-state cosine on sentence B collapsed to **`0.5662`** (`max_abs_diff = 29.59375`, `mean_abs_diff = 1.46883`).
- **Root cause:** Qwen4 has **30 Linear Gated DeltaNet layers** (`75%` of all 40 layers) whose recurrent state carries across packed sequence boundaries when only `position_ids` / 2D attention masks are reset!
- **Fix:** **NEVER use naïve sequence packing on Qwen4.** Use **DeltaNet-safe Length-Bucketed Batching** (`LengthBucketBatchSampler` in `scripts/v3/fast_bf16_trainer.py`), which cuts padding waste from `46.65% → 6.85%` (`2.27×` fewer padded tokens) with **0.0000 cross-sequence state contamination**.

### Trap 2: Pure Length Bucketing Without Task Stratification Causes Multi-Task Oscillation
- **What happened:** In our 60-step Chapter 1A parity gate (`B4d_bucket_skip01_m32`, `micro_bs=32`, `grad_accum=1`), pure length bucketing achieved `1.622 s/step` (`2.44×` speedup) and `val_gec_nll +0.0011`, **but** grouped short MT rows vs long Explained-JSON rows into completely separate optimizer steps, creating `-0.0426` F0.5 / `-0.87` chrF++ step-to-step oscillation at step 60.
- **Fix:** **Task-Stratified Length Bucketing** (`tasks=...` in `LengthBucketBatchSampler`) combined with `micro_bs=16, grad_accum=2, gc_mode=skip_01`. Every single optimizer step receives balanced GEC + MT micro-batches while preserving `<7%` padding waste and `~12 GB` VRAM safety headroom (`82.5 GiB` peak vs `95 GiB` cap).

### Trap 3: Selective Gradient Checkpointing `every_2` and `off` Both OOM on 96 GB VRAM
- **What we tested:** On 1× RTX PRO 6000 (`94.97 GiB` usable), `B0_baseline` (full 40-layer GC + full logits CE) peaked at `83.37 GiB`. Valid-token chunked CE (`chunk_size=256`) freed **`9.46 GiB`** (`83.37 → 73.91 GiB`) with **`0.0000` math diff** (verified by unit test!).
- **What failed:** Turning GC `off` (even at `micro_bs=8`) or `every_2` (20 uncheckpointed layers at `micro_bs=16`) immediately OOM'd at `94.95 GiB` because Qwen4's 4-stream `mHC` Hyper-Connections widen inter-layer activations by `4×`.
- **What worked:** `gc_mode="skip_01"` (leaving only Layer 0 and PLE Layer 1 uncheckpointed, checkpointing `L2..L39`) + `chunked_ce=True` + `micro_bs=16, grad_accum=2` fits comfortably at **`82.5 GiB`** even on `max_len=448` paragraph/document batches!
- **Bonus bug we fixed in `configure_selective_checkpointing`:** Wrapping `layer.forward` via `lambda *a: fn(*a, **kwargs)` hides tensor kwargs from `torch.utils.checkpoint` and breaks autograd; passing `_ckpt.checkpoint(fn, *args, use_reentrant=False, **kwargs)` directly is exact.

### Trap 4: `FrozenPLEPrefetcher` Hook Placement Caveat
- **Honest raw note:** In `ch1a_train_speed_report.json`, `ple_prefetch_stats` logged `0/0/0` hits/misses on live Qwen4 because `Qwen4`'s Layer-1 PLE accesses `ple_embedding.ngram_embedding` directly via `F.embedding(...)` rather than calling `ple_embedding.forward()`. Thus the verified **`2.44×–3.02×` BF16 training speedup** comes cleanly from `fla 0.6.1 + causal_conv1d 1.7.0 + valid-token chunked CE + skip_01 GC + DeltaNet-safe length bucketing + fused AdamW` (not async PLE prefetch). We kept this honest rather than overclaiming.

### Trap 5: Qwen4's Native `</think>` Is a Special Control Token (`encoding_qwen4.py`)
- **What we caught BEFORE burning GPU hours on `C2_DualMode_CoT` and `EuroGEC-v2`:**
  1. In `Qwen/Qwen4-35B-A3B`'s `tokenization_qwen4.py` / `encoding_qwen4.py`, `apply_chat_template(..., add_generation_prompt=True, reasoning_effort="low")` **already appends `<|im_start|>assistant\n<think>`** (no trailing newline!). Manually prepending `<think>\n` in training targets doubles the tag (`<think><think>`).
  2. Worse, `</think>` is a **special control token** (`allow_special=True`). Calling `tokenizer.encode("...</think>...", add_special_tokens=False)` splits `</think>` into literal BPE text pieces instead of the control token ID!
  3. Worst of all at inference: calling `tokenizer.decode(gen_ids, skip_special_tokens=True)` **erases the special `</think>` token**, fusing the chain-of-thought directly onto the final answer and wrecking regex stripping!
- **Fix (unit-tested in `tests/test_qwen4_v3_speedups.py`):** Always pass `reasoning_effort="low"` vs `"off"`, append `[think_close_id]` explicitly in token-ID space during training encoding, and split `gen_ids` on `think_close_id` in **token-ID space BEFORE `skip_special_tokens=True`**.

### Trap 6: FlashInfer SM120 JIT + 40 GB Pinned Qwen4 PLE = Silent Linux OOM Killer (`SIGKILL -9`)
- **What happened:** Twice on RTX 5090 servers (`62 GiB` host RAM and even `121 GiB` host RAM with `NPROC=32`), SGLang loaded all 11 NVFP4 shards cleanly in 20–30s, pinned `~40 GB` of Qwen4 PLE embeddings in host RAM, reached `Running FlashInfer autotune`, and died 40 seconds later with `RuntimeError: Rank 0 scheduler died during initialization (exit code: -9)`.
- **Root cause:** On Blackwell `sm_120`, FlashInfer 0.7.5.post1 JIT-compiles 20 giant CUTLASS `fused_moe_120` `.cuda.o` templates using `os.cpu_count()` parallel `nvcc`/`cc1plus` workers (`32 × ~2.5 GB = ~80 GB RAM`). `40 GB pinned PLE + 80 GB parallel cc1plus = 120+ GB` → Linux OOM killer kills the largest process (the SGLang scheduler holding the 40 GB pinned PLE table) **before `fused_moe_120.so` ever finishes linking**!
- **Second contributing trap:** Omitting `--context-length 8192 --chunked-prefill-size 2048 --max-running-requests 16 --cuda-graph-max-bs-decode 16` causes SGLang to default to Qwen4's native `1,048,576` context and `max_running_requests=48`, further inflating autotune and CUDA graph memory.
- **Bulletproof Fix:** Always set `export MAX_JOBS=4` (on 128 GB RAM) or `MAX_JOBS=12` (on 256+ GB RAM), pass `--context-length 8192 --chunked-prefill-size 2048 --max-running-requests 16 --cuda-graph-max-bs-decode 16 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16`, and allow `900–1200s` on the very first cold boot so `fused_moe_120.so` caches permanently on disk. Every subsequent server boots in **~120 seconds** with `0` OOMs.

### Trap 7: Deleting SGLang's `PLE + NGRAM` Guard Hits `466 tok/s` — But Fails Lossless Parity (`58.3%`)!
- **What we tested:** In `sglang/srt/models/qwen4_exp.py:277`, we bypassed `raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")`.
- **Speed result (jaw-dropping):** `P2-NVFP4` hit **`451.78 tok/s` weighted (`466.28 tok/s` p50, `tau=3.425`)** on GEC (`3.03×` NoSpec!), **`375.06 tok/s`** on MT, **`461.71 tok/s`** on 4K warm prefix, and **`667.28 agg tok/s`** at C=16 (`30.99 GiB` VRAM, 0 crashes).
- **Zero-Loss Parity Gate catch (CRITICAL):** Against `P2-NVFP4 NoSpec` greedy (`T=0.0`) on 48 locked GEC + MT prompts, patched `PLE+NGRAM` matched only **`28/48` (`58.33%`)**! Examples of silent drift: `"supr!" → "super!"`, `"může" → "mohou"`, `"lief" → "floh"`.
- **Root cause:** SGLang's `_prepare_ple_batch` ring history for Qwen4's Layer-1 N-gram PLE lookup is NOT rolled back cleanly when NGRAM draft tokens are partially rejected, feeding slightly stale n-gram context to subsequent tokens.
- **Verdict:** **DO NOT SHIP naïve NGRAM+PLE in production without implementing exact PLE ring rollback on draft rejection.** Use **native `MTP3 NEXTN` (`--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`)**, which uses Qwen4's native `Lossless GDN tuple cache` + exact PLE verification for **`303–309 tok/s` with 100% lossless quality survival** (`P1-NVFP4 + MTP3`: `0.7341` F0.5, `62.57` MT!).

### Trap 8: Complete 4-Layer Upstream SGLang `DFlash2` on Qwen4 Bug Trace
We dug all the way down into SGLang `main` (`qwen4_exp.py` + `qwen3_vl.py` + `dflash.py`) trying to run `RadixArk/Qwen4-35B-A3B-Dflash2` and our co-adapted `RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot` live on RTX 5090, uncovering **four stacked upstream bugs**:
1. **QSA Compress Ratio Cap (`qwen_sparse_attn_backend.py:426`):** `RadixArk/Qwen4-35B-A3B-Dflash2` ships with `"block_size": 8`, but SGLang's QSA backend raises `NotImplementedError: Qwen QSA requires speculative_num_draft_tokens <= the QSA compress ratio (4); got 8` unless `--speculative-num-draft-tokens 4` is passed.
2. **Dead-Code Return (`qwen4_exp.py:2450`):** `Qwen4ExpModel.forward` returned `(hidden_states, hc_hidden_states)` unconditionally before checking `aux_hidden_states` (lines 2453–2455 were unreachable dead code!), causing `qwen3_vl.py:1650` to fail unpacking `aux_hidden_states`.
3. **Never-Set Capture Flag + Dropped Kwarg (`qwen4_exp.py:1937, 2032, 2417`):** `Qwen4ExpModel` lacks `set_eagle3_layers_to_capture` (so `layer._is_layer_to_capture` remained `False` everywhere), AND `Qwen4ExpLinearDecoderLayer.forward` dropped `kwargs.get("captured_last_layer_outputs")` before calling `_prepare_attn_stage`, producing `ValueError: torch.cat(): expected a non-empty list of Tensors`.
4. **4-Stream `mHC` Hyper-Connection Width Mismatch (`dflash.py:1378`):** After fixing Bugs 1–3 (`patches/sglang_qwen4_speed.patch`), SGLang ran cleanly into `dflash.py:1378` and raised:
   `ValueError: DFLASH target_hidden feature dim mismatch. Expected shape [N, 10240] (num_context_features=5, hidden_size=2048), but got shape=(103, 8192).`
   Because Qwen4's **4-stream Hyper-Connections (`mHC`)** widen hidden states to `4 × 2048 = 8192`, `attn_boundary.prepare(capture_gathered=...)` captures pre-mixed 4-stream HC tensors instead of post-mixed `[N, 2048]` hidden states across the 5 target layers `[19, 23, 27, 31, 35]`. Supporting DFlash2 natively in SGLang `qwen4_exp.py` requires capturing post-`hc_mixer` `[N, 2048]` tensors at each `target_layer_id`.

### Trap 9: `FP8 KV Cache` (`fp8_e4m3`) on Qwen4 Is Neither Lossless Nor Faster on RTX 5090
- Testing `P2-NVFP4 + MTP3 + BF16 SSM + --kv-cache-dtype fp8_e4m3` freed ~0.2 GiB VRAM (`29.94 GiB`), **but** dropped 12L GEC by `-1.09` F0.5 (`0.7220 → 0.7111`, OE `7.8% → 8.3%`), dipped Explained JSON (`0.7757 → 0.7683`), and decoded slightly *slower* (`291.0 vs 307.0 tok/s`). Stick to **BF16 KV + BF16 Mamba SSM + MTP3**.

### Trap 10: Length-Normalized CPO (`beta=2.0`) Pair Balance Is a Razor-Sharp Pareto Dial
- On `EuroGEC-v2` Stage-1 SFT (`F0.5=0.7274, P=75.5%, R=63.5%, OE=8.9%`):
  - **88% False-Negative / 12% Clean-OE CPO** (`314` mined FN + `43` mined OE) pushed **Recall to an all-time record `65.7%`** (`F0.5=0.7287`) while raising `OE` to `11.7%`.
  - **69.5% Clean-OE / 18.5% Recall / 12% JSON CPO** (`76` mined OE upweighted `4×` + clean guards) swung the model to the exact opposite extreme: **Precision `84.6%`, `OE = 1.1%`, JSON Valid `98.3%`, JSON OE `0.0%`**, at `Recall = 39.7%` (`F0.5=0.6897`).
- **Lesson for future GEC preference tuning:** Never let mined negative counts dictate CPO class ratio blindly (errors outnumber clean OEs ~7:1 when probing!), AND avoid extreme `70/18` flips at `beta=2.0`; a moderate **`45–50%` Clean-OE / `40%` Recall / `10–15%` JSON** ratio (or weight-space model souping between SFT and Precision-Guarded CPO) hits the interior F0.5 optimum!

### Trap 11: Single-Reference On-Policy chrF++ CPO Hurts Already-Strong MT (`62.96 → 62.61`)
- **What we tested:** Starting from `EuroMT-v2` Stage-1 SFT (`62.96` 66P ALL, `61.53` Direct `X↔Y`, `70.39` `EN↔X`, `97.5%` Ret), we sampled on-policy `X↔Y` translations across 1,400 prompts, mined 1,334 pairs where the reference outscored the on-policy sample in chrF++, and trained 240 CPO steps (`beta=2.0, nll_alpha=0.45`, `3,857s`).
- **What happened:** CPO margin stayed stuck negative (`-0.2780 → -0.2712`, loss `1.2573 → 1.2430`) and test chrF++ **dropped `-0.35`** (`62.96 → 62.61` ALL, `61.53 → 61.26` `X↔Y`, `70.39 → 69.73` `EN↔X`).
- **Root cause:** Unlike GEC (where errors/over-edits are crisp discrete edits), translation has many equally valid paraphrases. Treating a strong SFT model's fluent paraphrase as a "rejected" negative solely because its surface wording differs from one single reference string injects destructive gradient noise. **Rule:** Always checkpoint and evaluate Stage-1 SFT before MT preference tuning, and only run MT CPO/DPO with a neural QE / reference-free COMET / multi-reference judge!

### Trap 12: Upstream `llama.cpp/convert_lora_to_gguf.py` Breaks All Live `Qwen4-35B-A3B` GGUFs (Issue `#33843`)
- **What we found:** When converting pure-LoRA adapters (`EuroPolyglot-LoRA`, `EuroGEC-QSA`, `MidQSA-D1`, `AsymDropIn-rsLoRA`) for `llama.cpp`, inspecting live `unsloth/Qwen4-35B-A3B-GGUF`, `ggml-org`, `bartowski`, and `lmstudio-community` headers proved 100% of them fuse DeltaNet's `in_proj_qkv + in_proj_z` into `blk.{i}.attn_qkv_gate.weight` (`2048 × 12288`) and `in_proj_b + in_proj_a` into `blk.{i}.ssm_beta_alpha.weight` (`2048 × 64`). Upstream `conversion/qwen.py:527` skips `_merge_shared_input` when `hasattr(data, "get_lora_A_B")`, producing unmerged tensor names that crash `llama-server --lora`.
- **Fix (`scripts/v3/convert_qwen4_lora_to_gguf.py`):** Exact block-diagonal fusion + grouped→tiled DeltaNet V-head permutation + `indexer.q_proj`/`k_proj` splitting + exact rank-scale compensation (`alpha / r` and `rsLoRA` `alpha / sqrt(r)`), cross-verified against `llama.cpp`'s own `GGUFReader` and live GGUF shapes (`max_err <= 3.7e-6`, `cosine 0.999999–1.000000`).
