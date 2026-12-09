# Chapter 4: Quantization-Proof Cross-Script & Language-Lock Pure LoRAs (`EuroLangLock`, 12 EU Languages + Universal)

> **Published Pack (Apache-2.0):** [`RheinIndustries/Qwen4-35B-A3B-EuroLangLock-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroLangLock-LoRA) (`13` pure-LoRA adapters × `4` formats = **PEFT + `llama.cpp` GGUF + Apple Silicon `mlx/` (`mlx-lm`) + `mlx_vlm/` (`mlx-vlm` / `oMLX`)**)
> **Code:** `scripts/v3/script_lock_vocab.py`, `scripts/v3/build_langlock_prompts.py`, `scripts/v3/train_langlock_lora.py`, `scripts/v3/eval_langlock_stress.py`, `scripts/v3/eval_gguf_pack_matrix.py`
> **Raw Eval JSON:** `results/eurolanglock_q4km_summary.json`

---

## 1. Root Cause: Why Quantized `Qwen4-35B-A3B` Leaks Across Scripts

1. **Vocabulary Anatomy (`248,320` tokens = `43%` non-Latin):**
   Inspecting `Qwen/Qwen4-35B-A3B`'s `tiktoken.model` reveals **`~106,000` non-Latin script tokens**:
   - `HAN_CJK`: `55,538` tokens (+ `344` raw CJK/Kana UTF-8 lead bytes `0xE3..0xE9`)
   - `CYRILLIC`: `18,580` tokens (+ `2` raw Cyrillic UTF-8 lead bytes `0xD0/D1`), including `1,716` Russian-only (`ы/э/ъ/ё`) tokens that never belong in Ukrainian
   - `ARABIC`: `8,826` | `HANGUL`: `6,807` (+ `135` raw bytes) | `THAI`: `5,741` | `KANA`: `5,455` | `GREEK`: `1,543` (`1,481` Greek words + `62` single STEM math symbols) | `DEVANAGARI`: `959` | `HEBREW`: `520` | `OTHER_NON_LATIN`: `2,194`
   - **Homoglyph & Punctuation Collision:** The very first Cyrillic tokens (`1403:'о'`, `1424:'а'`, `1450:'е'`) are literal Latin homoglyphs, and the first CJK tokens (`1710:'。'`, `3709:'，'`, `4960:'：'`) are fullwidth punctuation — all at ultra-high-frequency token IDs `<5,000`.
2. **Live Quantized Baseline Reproduction (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`, `T=0.8`):**
   - Across `288` held-out European stress prompts (trigger topics, coding, math/logic, prose chat, fast + `<think>`), Base `UD-Q4_K_M` leaked wrong-script tokens on **`16.32%`** of responses (**`10.07%`** visible answers; **`5.98`** leaked chars/10K), peaking at **`29.2%` in Greek** and **`25.0%` in German, Italian, and Czech** (`echten药效-Anteil`, `Python回收 wird`, `die предстояende`, `limiti跨区域`, `stav集群u`, `# 1. Α同步Η`, `(Budaе`).
   - Under **all 4 Qwen4 thinking levels (`off / low / high / xhigh`, up to 1,024 tokens)**, Base `UD-Q4_K_M` spiked to **`26.04%` any leak / `16.67%` visible answer leak / `20.83%` `<think>` leak**!

---

## 2. Method: Fresh On-Policy Self-Distillation + Quantization-Proof `6.0`-Logit Margin Moat

- **Fresh General-Purpose Training:** Started from pristine `Qwen/Qwen4-35B-A3B` BF16 (no GEC/MT bias) using clean script-verified on-policy general chat, coding, math/logic, and `<think>` rollouts across **all 4 Qwen4 reasoning effort levels (`off`, `low`, `high`, `xhigh`)** + clean public native prose continuations + ~5% unmasked intentional foreign-script guardrails.
- **Chunked Valid-Token Margin Script-Lock Loss (`script_lock_chunked_ce_loss`):**
  - Fused directly inside 256-token checkpointed `lm_head` CE (zero extra permanent VRAM; compact `728 KB` 3-row `[latin, uk, el]` forbidden-vocab bank).
  - Combines exact CE + `1.0 × (-log(1 - P_forb))` + `0.15 × softplus(lse_top8_forb - (z_target - 6.0))`, expanding the forbidden-script logit safety canyon to **`10.1–14.5` logits** while keeping **all 128 ASCII code/syntax characters (`0–127`) and single Greek STEM math symbols (`π`, `α`, `Δ`, `σ`, `Ω`) 100% unmasked**.
- **Pure-LoRA Surgical Placement (`LangLock_DropIn_rsLoRA`, `7.67M` params = `0.022%` of 35B, `0` `modules_to_save`, `index_qk_proj` omitted):**
  - Mid-QSA `L{11,15,19,23}` `r=16`, Outer-QSA `r=8`, Late-Shared `L{24..39}` `r=16`, Mid-Shared `L{12..23}` `r=8`, Late-DeltaNet `L{24..39}` `r=8` (`LR=4e-5`), `rsLoRA`, early `L{0..11}` & 20.5B N-gram PLE 100% frozen.
  - Every adapter exports cleanly to **`14.64 MB` PEFT**, **`16.92 MB` `llama.cpp` GGUF (`F16`, `min_cos = 0.9999997–1.0000000`)**, and **`22.94 MB` Apple Silicon `mlx-lm` (`BF16`, `min_cos = 0.9999980–0.9999986`)**.

---

## 3. Verified Live `UD-Q4_K_M` Results (12 EU Languages + Universal + All 4 Thinking Levels)

- **12-Language `UD-Q4_K_M` Matrix (`288` prompts, `T=0.8`):**
  - **Base `UD-Q4_K_M`:** `16.3%` any / `10.1%` visible (`5.98`/10K)
  - **`+ Universal`:** **`5.2%` any (`-68%`) / `4.2%` visible (`-59%`)**, `100%` intentional foreign preserved, `100%` retention
  - **`+ Per-Language LangLock`:** **`5.2%` any / `2.1%` visible (`-79%`)**, **`9/12` languages at `0.0%` visible leaks** (`en, de, nl, es, pl, cs, sv, el, uk`), **`0 / 288` accidental broken-word hallucinations** (every residual raw flag was an explicit parenthetical philological/cultural gloss, IPA symbol, or source quote), **`100%` intentional foreign preserved (`13/13`)**, **`100%` general retention**, and **`19/19` (`100%`) Python `ast.parse()` valid syntax**!
- **All-4-Thinking-Levels (`off / low / high / xhigh`, up to 1,024 tokens, `en/de/uk/el`):**
  - Base `UD-Q4_K_M`: `26.04%` any / `16.67%` visible / `20.83%` `<think>`
  - `+ Universal`: **`9.38%` any (`-64%`) / `6.25%` visible (`-62%`) / `6.25%` `<think>` (`-70%`)**, `9/9` (`100%`) Python AST
  - `+ LangLock-uk`: **`0.00%` any / `0.00%` visible / `0.00%` `<think>`**, `2/2` (`100%`) Python AST
  - `+ LangLock-en`: **`0.00%` visible** across all 4 thinking levels, `3/3` (`100%`) Python AST

---

## 4. December 2026 Update: `mlx_vlm/` Subfolder & Live `1207` MTP `llama-server`

- **Fourth format, `mlx_vlm/`:** next to `mlx/` (for `mlx-lm`, `model.layers.*` keys), the pack now ships `mlx_vlm/` with the same weights under `language_model.model.layers.*`, for `mlx-vlm`, `oMLX`, `unsloth/Qwen4-35B-A3B-MLX-4bit` and `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`. All `13` adapters were uploaded (`4,784` tensors; [`results/v3/mtp_1207_upgrade/mlx_vlm_publish_report.json`](../results/v3/mtp_1207_upgrade/mlx_vlm_publish_report.json)). Build your own with `scripts/v3/convert_qwen4_lora_to_mlx.py --runtime mlx-vlm`.
- **Live `1207` MTP on `llama-server`** (1× RTX 5090, `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`, `gguf/qwen4-langlock-universal.gguf`, `--spec-type draft-mtp`, `12` prompts; [`results/v3/mtp_1207_upgrade/llama_eurolanglock_mtp1207.json`](../results/v3/mtp_1207_upgrade/llama_eurolanglock_mtp1207.json)): **`177.20 tok/s` p50**, **`43.47%`** MTP draft acceptance, `23.44 GiB` VRAM, **`0.0%` visible / `0.0%` any cross-script leaks**. On the same probe the base model without speculation leaked on `8.3%` of prompts (`191.97 tok/s` p50), and the base with `draft-mtp` ran at `207.92 tok/s` (`45.51%` accept) and also showed `0.0%` leaks on this small `12`-prompt probe, so the `288`-prompt matrix in §3 remains the main evidence for the leak reduction.
