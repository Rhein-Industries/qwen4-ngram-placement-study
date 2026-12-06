"""Production Qwen4-35B-A3B fine-tuning recipes (P0, P1, P2) and standard PEFT adapter export."""
from __future__ import annotations

import json
import re
from pathlib import Path

FULL_ATTN_LAYERS: list[int] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

PROD_RECIPES: dict[str, dict] = {
    "P0": {
        "repo_slug": "Qwen4-35B-A3B-EuroGEC-QSA",
        "title": "EuroGEC-QSA (3.9M Ultra-Compact 10-Layer Full QSA Specialist)",
        "train_file": "train_gec_only.jsonl",
        "steps": 1000,
        "mid_eval_step": 500,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"],
        "lora_path_regex": r"\.language_model\.layers\.\d+\.self_attn\.",
        "layers_to_transform": FULL_ATTN_LAYERS,
        "full_module_patterns": [],
        "lr_main": 1.5e-4,
        "lr_deltanet": 0.0,
        "lr_router": 0.0,
        "lr_ple": 0.0,
        "peft_modules_to_save": None,
        "pure_lora": True,
    },
    "P1": {
        "repo_slug": "Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE",
        "title": "EuroPolyglot-QSA-Shared-PLE (Study Pareto Recipe: A3 + A5 + Gentle Layer-1 PLE)",
        "train_file": "train_polyglot.jsonl",
        "steps": 1200,
        "mid_eval_step": 600,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "lora_path_regex": r"\.language_model\.layers\.\d+\.(self_attn|mlp\.shared_expert)\.",
        "layers_to_transform": None,
        "full_module_patterns": [
            r"\.language_model\.layers\.\d+\.mlp\.(shared_expert_gate|gate)$",
            r"\.language_model\.layers\.1\.ple\.(key_proj|value_proj|conv1d|norm_key|norm_query|norm_conv)$",
        ],
        "lr_main": 1.5e-4,
        "lr_deltanet": 0.0,
        "lr_router": 2.0e-5,
        "lr_ple": 5.0e-5,
        # Exact leaf suffixes so PEFT wraps ONLY these modules (NEVER ple_embedding.ngram_embedding!)
        "peft_modules_to_save": [
            "mlp.shared_expert_gate",
            "mlp.gate",
            "layers.1.ple.key_proj",
            "layers.1.ple.value_proj",
            "layers.1.ple.conv1d",
            "layers.1.ple.norm_key",
            "layers.1.ple.norm_query",
            "layers.1.ple.norm_conv",
        ],
        "pure_lora": False,
    },
    "P2": {
        "repo_slug": "Qwen4-35B-A3B-EuroPolyglot-LoRA",
        "title": "EuroPolyglot-LoRA (Pure Drop-In PEFT: QSA + Shared Expert + Gentle DeltaNet 5e-5)",
        "train_file": "train_polyglot.jsonl",
        "steps": 1200,
        "mid_eval_step": 600,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        "lora_path_regex": r"\.language_model\.layers\.\d+\.(self_attn|linear_attn|mlp\.shared_expert)\.",
        "layers_to_transform": None,
        "full_module_patterns": [],
        "lr_main": 1.5e-4,
        "lr_deltanet": 5.0e-5,
        "lr_router": 0.0,
        "lr_ple": 0.0,
        "peft_modules_to_save": None,
        "pure_lora": True,
    },
}


def select_recipe_modules(
    linear_module_names: list[str],
    all_module_names: list[str],
    recipe_key: str,
) -> tuple[list[str], list[str]]:
    """Return exact (lora_module_names, full_train_module_names) with zero vision/mtp/ngram_embedding leakage."""
    spec = PROD_RECIPES[recipe_key]
    targets = set(spec["lora_targets"])
    path_re = re.compile(spec["lora_path_regex"])
    lora_mods: list[str] = []
    for mname in linear_module_names:
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        leaf = mname.rsplit(".", 1)[-1]
        if leaf in targets and path_re.search(mname):
            lora_mods.append(mname)

    full_res = [re.compile(p) for p in spec["full_module_patterns"]]
    full_mods: list[str] = []
    for mname in all_module_names:
        if "visual." in mname or "mtp." in mname or ".ple_embedding." in mname:
            continue
        if any(r.search(mname) for r in full_res):
            full_mods.append(mname)

    return sorted(set(lora_mods)), sorted(set(full_mods))


def build_peft_adapter_config(recipe_key: str, base_model_id: str = "Qwen/Qwen4-35B-A3B") -> dict:
    """Build standard Hugging Face PEFT adapter_config.json matching our trained LoRA + optional modules_to_save."""
    spec = PROD_RECIPES[recipe_key]
    cfg: dict = {
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "exclude_modules": r".*(visual|mtp|ple_embedding).*",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": "layers" if spec["layers_to_transform"] is not None else None,
        "layers_to_transform": spec["layers_to_transform"],
        "lora_alpha": spec["lora_alpha"],
        "lora_bias": False,
        "lora_dropout": spec["lora_dropout"],
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": spec["peft_modules_to_save"],
        "peft_type": "LORA",
        "r": spec["lora_r"],
        "rank_pattern": {},
        "revision": None,
        "target_modules": list(spec["lora_targets"]),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    return cfg


def export_peft_adapter(
    model,
    lora_module_names: list[str],
    full_module_names: list[str],
    recipe_key: str,
    save_dir: Path,
    base_model_id: str = "Qwen/Qwen4-35B-A3B",
) -> dict:
    """Export trained LoRALinear + full-trained leaf modules into standard PEFT adapter_config.json + safetensors."""
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)
    mod_map = dict(model.named_modules())
    tensors: dict = {}

    for mname in lora_module_names:
        mod = mod_map[mname]
        tensors[f"base_model.model.{mname}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous()
        tensors[f"base_model.model.{mname}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous()

    for mname in full_module_names:
        mod = mod_map[mname]
        for pname, p in mod.named_parameters(recurse=False):
            # PEFT save_pretrained strips `.modules_to_save.<adapter_name>.` -> `base_model.model.<mname>.<pname>`
            tensors[f"base_model.model.{mname}.{pname}"] = p.detach().cpu().contiguous()

    cfg = build_peft_adapter_config(recipe_key, base_model_id=base_model_id)
    (save_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(tensors, str(save_dir / "adapter_model.safetensors"))

    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    return {
        "save_dir": str(save_dir),
        "n_tensors": len(tensors),
        "n_lora_modules": len(lora_module_names),
        "n_full_modules": len(full_module_names),
        "size_mb": round(total_bytes / (1024 * 1024), 2),
    }
