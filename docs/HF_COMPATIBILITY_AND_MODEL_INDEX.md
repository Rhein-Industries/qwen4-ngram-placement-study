# Hugging Face Model Zoo, Compatibility Matrix & Cloud-Agent Quick Start

All models below are published publicly under **Apache 2.0** under the [`RheinIndustries`](https://huggingface.co/RheinIndustries) organization and trained **100% on public CC BY-SA 4.0 datasets** (`RheinIndustries/EuroGEC-Real-12L` & `RheinIndustries/EuroMT-Clean-12L`).

---

## 1. Complete Runtime & Framework Compatibility Matrix

| Hugging Face Model Repo | Format / Size | `library_name` | `pipeline_tag` | `Transformers` + `PEFT` | `vLLM` / `SGLang` Dynamic LoRA | `SGLang` RTX 5090 NVFP4 (`MTP3`) | `modules_to_save` | Best Use Case |
|---|---|---|---|---|---|---|---|---|
| [`RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA) | PEFT LoRA (`7.4 MB`) | `peft` | `text-generation` | Native (`>=0.15`) | **Yes** (`--lora-modules`) | Merge via `surgical_nvfp4_merge.py` | None | Ultra-tiny 3.87M surgical GEC |
| [`RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA-NVFP4) | Surgical NVFP4 (`~32 GB`) | `transformers` (`ModelOpt`) | `image-text-to-text` | Native BF16/FP4 loader | Standalone | **Yes (`309.0 tok/s` MTP3!)** | Pre-merged | Fastest lossless GEC on 1× RTX 5090 |
| [`RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE) | PEFT + Router/PLE (`97 MB`) | `peft` | `text-generation` | Native (`>=0.15`) | Merge first (`merge_and_unload`) | Use `-NVFP4` twin | Router + L1 PLE | `#1` Phase-3 polyglot (`0.7319` GEC) |
| [`RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE-NVFP4) | Surgical NVFP4 (`~32 GB`) | `transformers` (`ModelOpt`) | `image-text-to-text` | Native | Standalone | **Yes (`303.9 tok/s` p50, `0.7341` GEC, `62.57` MT!)** | Pre-merged | `#1` All-in-one polyglot NVFP4 |
| [`RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA) | Pure PEFT LoRA (`41.2 MB`) | `peft` | `text-generation` | Native (`>=0.15`) | **Yes** (`--lora-modules`) | Use `-NVFP4` twin | None | Drop-in multi-tenant polyglot (`#1` JSON `0.7757`) |
| [`RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA-NVFP4) | Surgical NVFP4 (`~32 GB`) | `transformers` (`ModelOpt`) | `image-text-to-text` | Native | Standalone | **Yes (`307.0 tok/s` MTP3!)** | Pre-merged | Drop-in polyglot NVFP4 (`99.2%` valid JSON) |
| [`RheinIndustries/Qwen4-35B-A3B-MidQSA-D1`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MidQSA-D1) | Pure PEFT LoRA (`2.96 MB`) | `peft` | `text-generation` | Native (`>=0.15`) | **Yes** (`--lora-modules`) | Merge via `surgical_nvfp4_merge.py` | None | 4-layer Mid-QSA depth-surgical ablation |
| [`RheinIndustries/Qwen4-35B-A3B-DepthSurgical-D2`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DepthSurgical-D2) | PEFT + Late Router (`17.8 MB`) | `peft` | `text-generation` | Native (`>=0.15`) | Merge first | Merge via `surgical_nvfp4_merge.py` | Late Router | Depth-surgical peak-band ablation |
| [`RheinIndustries/Qwen4-35B-A3B-AsymPeak-rsLoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-AsymPeak-rsLoRA) | PEFT `rsLoRA` (`86.6 MB`) | `peft` | `text-generation` | Native (`>=0.15`, `use_rslora=True`) | Merge first | Merge via `surgical_nvfp4_merge.py` | Router + L1 PLE | Chapter 2 architecture winner (`+2.13` F0.5 vs P1) |
| [`RheinIndustries/Qwen4-35B-A3B-AsymDropIn-rsLoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-AsymDropIn-rsLoRA) | Pure PEFT `rsLoRA` (`27.0 MB`) | `peft` | `text-generation` | Native (`>=0.15`, `use_rslora=True`) | **Yes** (`--lora-modules`) | Merge via `surgical_nvfp4_merge.py` | None | `14.15M` pure drop-in `rsLoRA` (beats `50.9M` P1!) |
| [`RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-DFlash2-EuroPolyglot) | DFlash2 Drafter (`790 MB`) | `sglang` | `text-generation` | Custom (`train_dflash2_adapt.py`) | Pending upstream SGLang `mHC` fix | See `SERVING_AND_SGLANG_PATCHES.md` §5 | N/A | Co-adapted DFlash2 (`5.22×` Selector Recall@16) |
| [`RheinIndustries/Qwen4-35B-A3B-EuroGEC-v2`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-v2) (+ [`-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-v2-NVFP4)) | PEFT `rsLoRA` Soup35 (`86.7 MB`) + Surgical NVFP4 (`31` files) | `peft` / `transformers` | `text-generation` / `image-text-to-text` | Native (`>=0.15`) | Merge / Standalone | **Yes (`305.2 tok/s` p50 `MTP3`, `n=4` vote)** | Router + L1 PLE | **#1 Flagship 12L European GEC (`0.7779` F0.5, `2.22%` OE, `99.2%` JSON, `97.5%` Ret!)** |
| [`RheinIndustries/Qwen4-35B-A3B-EuroMT-v2`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroMT-v2) (+ [`-NVFP4`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroMT-v2-NVFP4)) | PEFT `rsLoRA` (`86.7 MB`) + Surgical NVFP4 (`31` files) | `peft` / `transformers` | `text-generation` / `image-text-to-text` | Native (`>=0.15`) | Merge / Standalone | **Yes (`258.2 tok/s` p50 `MTP3`, `94.0s` 1,036-row eval)** | Router + L1 PLE | **#1 Flagship 66-Pair European MT (`62.96` BF16 / `62.77` NVFP4, `61.53` `X↔Y`, `97.5%` Ret!)** |
| [`RheinIndustries/Qwen4-35B-A3B-EuroLangLock-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroLangLock-LoRA) | **13 Pure-LoRA Pack (`PEFT` `14.6 MB` + `GGUF` `16.9 MB` + `MLX` `22.9 MB`)** | `peft` | `text-generation` | Native (`>=0.15`, `subfolder=<lang>/peft`) | **Yes (`--lora-modules`) + `llama.cpp` + `mlx-lm`** | Zero-error merge or dynamic LoRA | None | **Eliminates quantized `UD-Q4_K_M` CJK/Cyrillic leaks across all 12 EU langs + universal (`100%` Python AST / Ret / Intent)** |
| [`RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA) | **Standalone Memory Pack (`M2` & `M6_Soup35`: `PEFT` `22.3 MB` + `GGUF` `22.3 MB` + `MLX` `27.6 MB`) + 2026 Dataset** | `peft` | `text-generation` | Native (`>=0.15`, `subfolder=peft/M6_Soup35`) | **Yes (`--lora-modules`) + `llama.cpp` + `mlx-lm`** | Zero-error merge or dynamic LoRA | None | **Companion study ([`qwen4-longterm-memory-study`](https://github.com/Rhein-Industries/qwen4-longterm-memory-study)): exact verbatim 2026 URL recall (`2.67% → 61.33%`, `0%` Fake-404)** |

---

## 2. Exact Minimum Versions & Compatibility Requirements

- **`transformers >= 5.26.0`** (with `trust_remote_code=True` for `Qwen4Tokenizer` / `Qwen4ChatEncoder`)
- **`peft >= 0.15.0`** (required for `rank_pattern`, `alpha_pattern`, `use_rslora=True`, and `modules_to_save` regex matching)
- **Training BF16 kernels (RTX PRO 6000 / H100 / B200):** `torch >= 2.14.1+cu130`, `flash-linear-attention >= 0.6.1`, `causal-conv1d >= 1.7.0`
- **Serving NVFP4 on 1× RTX 5090 (`32 GB`, `sm_120a`):** `sglang` `main` + `flashinfer >= 0.7.5.post1` + `export MAX_JOBS=4` (on 128 GB RAM) + `qwen4_exp` `config.json` mirror (until SGLang aliases `qwen4_moe` natively).
- **Important `Qwen4` Chat Template Note:** Always pass `reasoning_effort="off"` (or `enable_thinking=False`) for fast direct GEC/MT output, and `reasoning_effort="low"` for concise Short-CoT; remember `</think>` is a special control token — split in token-ID space *before* `skip_special_tokens=True`.
- **⚠️ Upstream `vLLM` Bug `#72149` (Dec 2026):** `Qwen4-35B-A3B-FP8` under `vLLM` can drop `reasoning_tokens` to `0` and enter infinite multi-turn tool-call loops when `reasoning_effort` is `low`/`high` (works cleanly with `reasoning_effort="none"`/`"off"`). Prefer `reasoning_effort="off"` or SGLang for agentic FP8/NVFP4 tool-calling until `#72149` merges.
- **Official Qwen4 `1207` MTP Update (`e45bb952` / `RadixArk@b5e5f103`, Dec 7–8, 2026):** Alibaba updated only the 31 `mtp.*` tensors (backbone weights bit-exact identical) for `+15–20%` faster speculative decoding (`+33%` on Apple Silicon MLX). All pure-LoRA GGUF/MLX adapters work zero-retraining on updated `1207` base checkpoints, and our `patch_nvfp4_mtp_1207.py` surgically grafts the 31 `mtp.*` tensors onto NVFP4 merges with SHA-256 bit-exact backbone verification.

---

## 3. Copy-Paste Quick Start

### Loading Any PEFT Adapter (`Transformers` + `PEFT`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
adapter_id = "RheinIndustries/Qwen4-35B-A3B-AsymPeak-rsLoRA"

tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, adapter_id)

msgs = [
    {"role": "system", "content": "You are a minimal-edit copy editor. Fix only clear spelling, grammar, punctuation, or syntax errors. Preserve the author's meaning, tone, and regional variant. If the text is already correct, return it unchanged. Output ONLY the corrected text."},
    {"role": "user", "content": "Language: German (de)\nText:\nIch habe gestern ein interessantes Buch gelest."},
]
ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="off", return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=128, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

### Running Pure-LoRA Adapters in `llama.cpp` (Verified `qwen4exp` GGUF LoRA — Fixes Issue `#33843`!)

All four pure-LoRA adapters (`0` `modules_to_save` full tensors) now include ready-to-run **`F16` GGUF LoRAs** directly inside their Hugging Face repos, verified against `llama.cpp`'s `GGUFReader` and live `unsloth/Qwen4-35B-A3B-GGUF` / `ggml-org` / `bartowski` / `lmstudio-community` base GGUF tensor layouts (`cosine 0.999999–1.000000` vs PyTorch FP32):

| Hugging Face Repo | Included `llama.cpp` GGUF LoRA | Size / Pairs | Verified Error vs PyTorch |
|---|---|---:|---:|
| [`Qwen4-35B-A3B-EuroPolyglot-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA) | `Qwen4-35B-A3B-EuroPolyglot-LoRA-f16.gguf` | `53.2 MB` / `270` | `max_err=0.0`, `cos=0.999999` |
| [`Qwen4-35B-A3B-EuroGEC-QSA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA) | `Qwen4-35B-A3B-EuroGEC-QSA-f16.gguf` | `8.0 MB` / `60` | `max_err=0.0`, `cos=1.000000` |
| [`Qwen4-35B-A3B-MidQSA-D1`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MidQSA-D1) | `Qwen4-35B-A3B-MidQSA-D1-f16.gguf` | `3.2 MB` / `24` | `max_err=0.0`, `cos=1.000000` |
| [`Qwen4-35B-A3B-AsymDropIn-rsLoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-AsymDropIn-rsLoRA) | `Qwen4-35B-A3B-AsymDropIn-rsLoRA-f16.gguf` | `31.7 MB` / `207` | `max_err=3.7e-6`, `cos=1.000000` |

```bash
# Run directly with llama.cpp + official 1207 MTP speculative decode & SSD/RAM Engram offload
llama-server \
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --lora Qwen4-35B-A3B-EuroPolyglot-LoRA-f16.gguf \
  --spec-type draft-mtp -ngl 99 -fa on --jinja --port 18080

# Or convert any custom pure-LoRA Qwen4-35B-A3B PEFT adapter (supports rsLoRA + rank_pattern + fused attn_qkv_gate!)
python scripts/v3/convert_qwen4_lora_to_gguf.py ./my_qwen4_peft_adapter \
  --outfile ./my_qwen4_adapter-f16.gguf --outtype f16
```

### Running Pure-LoRA Adapters on Apple Silicon (`mlx-lm` Native MLX LoRA)

All four pure-LoRA adapters also ship a **live Apple Silicon Metal-verified `mlx-lm` LoRA adapter** inside their **`mlx/`** subfolder (`mlx/adapter_config.json` + `mlx/adapters.safetensors`, kept separate from root `adapter_config.json` so PEFT and MLX never collide!). Works directly with `mlx-community/Qwen4-35B-A3B-4bit`, `unsloth/Qwen4-35B-A3B-MLX-4bit`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, `6bit`, and `8bit`:

| Hugging Face Repo | `mlx/` Subfolder (`BF16`) | Pairs / Rank / Scale | Verified Error vs PyTorch |
|---|---|---:|---:|
| [`Qwen4-35B-A3B-EuroPolyglot-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA/tree/main/mlx) | `mlx/adapters.safetensors` (`41.3 MB`) | `320` / `r=16` / `scale=2.0` | `max_err=0.0`, `cos=0.9999995` |
| [`Qwen4-35B-A3B-EuroGEC-QSA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-EuroGEC-QSA/tree/main/mlx) | `mlx/adapters.safetensors` (`7.4 MB`) | `50` / `r=16` / `scale=2.0` | `max_err=0.0`, `cos=1.000000` |
| [`Qwen4-35B-A3B-MidQSA-D1`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MidQSA-D1/tree/main/mlx) | `mlx/adapters.safetensors` (`3.0 MB`) | `20` / `r=16` / `scale=2.0` | `max_err=0.0`, `cos=1.000000` |
| [`Qwen4-35B-A3B-AsymDropIn-rsLoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-AsymDropIn-rsLoRA/tree/main/mlx) | `mlx/adapters.safetensors` (`62.2 MB`) | `239` / `r=32` (padded `rsLoRA`) / `scale=1.0` | `max_err=3.0e-5`, `cos=0.9999983` |

```bash
# Download only the mlx/ subfolder and hot-load with mlx-lm (no merge required!)
hf download RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-LoRA --include "mlx/*" --local-dir ./euro-lora
mlx_lm.generate --model mlx-community/Qwen4-35B-A3B-4bit --adapter-path ./euro-lora/mlx --prompt "..."

# Or convert any custom pure-LoRA Qwen4-35B-A3B PEFT adapter to MLX:
#   --runtime mlx-lm  -> model.layers.* (mlx-lm, PR #2140 qwen4_moe -> qwen4_exp)
#   --runtime mlx-vlm -> language_model.model.layers.* (mlx-vlm, oMLX, unsloth/Qwen4-35B-A3B-MLX-4bit)
python scripts/v3/convert_qwen4_lora_to_mlx.py ./my_qwen4_peft_adapter --out-dir ./my_qwen4_mlx --runtime mlx-lm
python scripts/v3/convert_qwen4_lora_to_mlx.py ./my_qwen4_peft_adapter --out-dir ./my_qwen4_mlx_vlm --runtime mlx-vlm
```

### Surgically Merging Any Adapter (Including `rsLoRA` + `rank_pattern`) Onto NVFP4
```bash
python scripts/fast_rtx5090/surgical_nvfp4_merge.py \
  --base-nvfp4 RadixArk/Qwen4-35B-A3B-NVFP4 \
  --adapter RheinIndustries/Qwen4-35B-A3B-AsymPeak-rsLoRA \
  --out-dir ./merged_nvfp4 \
  --verify-hashes
```
