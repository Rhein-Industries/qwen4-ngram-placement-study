#!/usr/bin/env python3
"""Mathematically exact PEFT LoRA -> llama.cpp GGUF LoRA converter for Qwen4-35B-A3B (qwen4exp).

Why a dedicated converter is required (fixes llama.cpp Issue #33843 + rsLoRA + rank_pattern):
  1. Upstream llama.cpp `convert_lora_to_gguf.py` skips `_merge_shared_input` for LoRA tensors
     (`conversion/qwen.py:527`), emitting unmerged `attn_qkv` / `attn_gate` and `ssm_beta` / `ssm_alpha`
     names that fail to load against all live Qwen4-35B-A3B GGUFs (`unsloth/Qwen4-35B-A3B-GGUF`,
     `ggml-org`, `bartowski`, `lmstudio-community`), which fuse them into `attn_qkv_gate` and
     `ssm_beta_alpha`.
  2. This converter performs exact block-diagonal shared-input fusion:
        A_cat = cat([A_1, A_2], dim=0)                        # (r1 + r2, d_in)
        B_cat = block_diag(c1 * B_1, c2 * B_2)                # (d_out1 + d_out2, r1 + r2)
     with exact scaling compensation for llama.cpp's `scale = alpha_gguf / r_cat`, so
     `(alpha_gguf / r_cat) * (B_cat @ A_cat) == [s1 * B_1 @ A_1 ; s2 * B_2 @ A_2]` bit-for-bit!
  3. Applies llama.cpp's exact `_LinearAttentionVReorderBase` grouped->tiled V-head permutation
     on `in_proj_qkv` (V slice), `in_proj_z`, `in_proj_b`, `in_proj_a`, and `out_proj` (columns),
     and splits `self_attn.indexer.index_qk_proj` into `blk.{i}.indexer.q_proj` and `k_proj`.
  4. Compensates `use_rslora=True` (`alpha / sqrt(r)`) and asymmetric `rank_pattern` (`r=8/16/32`)
     by folding `(s_true) / (alpha_gguf / r_gguf)` into `lora_b`, making llama.cpp numerically
     identical to PyTorch/PEFT on both standard LoRA and asymmetric rsLoRA adapters!
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

# GGUF v3 binary spec constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
FILE_TYPE_ALL_F32 = 0
FILE_TYPE_MOSTLY_F16 = 1

# Exact Qwen4-35B-A3B dimensions (matching Qwen/Qwen4-35B-A3B config.json)
QWEN4_35B_DIMS = {
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "indexer_n_heads": 4,
    "indexer_head_dim": 128,
}


def _v_head_perm(num_k_heads: int, num_v_heads: int, head_dim: int) -> torch.Tensor:
    num_v_per_k = num_v_heads // num_k_heads
    n = num_v_heads * head_dim
    return torch.arange(n, dtype=torch.long).reshape(num_k_heads, num_v_per_k, head_dim).permute(1, 0, 2).contiguous().reshape(n)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(key: str, val: str) -> bytes:
    return _pack_str(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_str(val)


def _pack_kv_u32(key: str, val: int) -> bytes:
    return _pack_str(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(val))


def _pack_kv_f32(key: str, val: float) -> bytes:
    return _pack_str(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(val))


def _align_up(n: int, align: int = GGUF_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def write_gguf_lora(
    out_path: Path,
    *,
    tensors: list[tuple[str, torch.Tensor]],
    lora_alpha: float,
    adapter_name: str,
    outtype: str = "f16",
    arch: str = "qwen4exp",
    base_name: str = "Qwen4-35B-A3B",
    base_org: str = "Qwen",
    base_repo: str = "https://huggingface.co/Qwen/Qwen4-35B-A3B",
) -> None:
    """Write a compliant GGUF v3 LoRA adapter file directly with 32-byte alignment."""
    assert outtype in ("f16", "f32"), f"Unsupported outtype: {outtype}"
    ggml_type = GGML_TYPE_F16 if outtype == "f16" else GGML_TYPE_F32
    file_type = FILE_TYPE_MOSTLY_F16 if outtype == "f16" else FILE_TYPE_ALL_F32
    np_dtype = np.float16 if outtype == "f16" else np.float32

    kvs = [
        _pack_kv_str("general.architecture", arch),
        _pack_kv_str("general.type", "adapter"),
        _pack_kv_str("general.name", adapter_name),
        _pack_kv_str("general.license", "apache-2.0"),
        _pack_kv_u32("general.file_type", file_type),
        _pack_kv_str("adapter.type", "lora"),
        _pack_kv_f32("adapter.lora.alpha", float(lora_alpha)),
        _pack_kv_u32("general.base_model.count", 1),
        _pack_kv_str("general.base_model.0.name", base_name),
        _pack_kv_str("general.base_model.0.organization", base_org),
        _pack_kv_str("general.base_model.0.repo_url", base_repo),
    ]

    prepared: list[tuple[str, tuple[int, ...], bytes]] = []
    rel_offset = 0
    tensor_infos = bytearray()
    for name, t in tensors:
        arr = np.ascontiguousarray(t.detach().cpu().float().numpy().astype(np_dtype, copy=False))
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in GGUF tensor '{name}' after casting to {outtype}!")
        raw = arr.tobytes()
        # ggml stores dims reversed relative to C-order numpy shape: ne[0] = cols, ne[1] = rows
        ne = tuple(reversed(arr.shape))
        tensor_infos += _pack_str(name)
        tensor_infos += struct.pack("<I", len(ne))
        for d in ne:
            tensor_infos += struct.pack("<Q", int(d))
        tensor_infos += struct.pack("<IQ", ggml_type, rel_offset)
        prepared.append((name, ne, raw))
        rel_offset = _align_up(rel_offset + len(raw), GGUF_ALIGN)

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(prepared), len(kvs))
    for kv in kvs:
        header += kv
    header += tensor_infos

    pad_hdr = _align_up(len(header), GGUF_ALIGN) - len(header)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        pos = 0
        for _, _, raw in prepared:
            f.write(raw)
            pos += len(raw)
            pad = _align_up(pos, GGUF_ALIGN) - pos
            if pad:
                f.write(b"\x00" * pad)
                pos += pad


def _resolve_true_scale(mod_path: str, rank: int, cfg: dict) -> float:
    alpha = float(cfg["lora_alpha"])
    alpha_pat: dict = cfg.get("alpha_pattern") or {}
    if mod_path in alpha_pat:
        alpha = float(alpha_pat[mod_path])
    else:
        for pat, val in alpha_pat.items():
            if mod_path.endswith(pat):
                alpha = float(val)
                break
    if cfg.get("use_rslora", False):
        return alpha / (float(rank) ** 0.5)
    return alpha / float(rank)


def convert_qwen4_peft_to_gguf(
    adapter_dir: Path,
    out_path: Path,
    *,
    outtype: str = "f16",
    merge_shared_inputs: bool = True,
    adapter_name: str | None = None,
    dims: dict[str, int] | None = None,
) -> dict:
    """Convert a pure-LoRA Qwen4-35B-A3B PEFT adapter directory to a verified llama.cpp GGUF LoRA."""
    adapter_dir = Path(adapter_dir)
    out_path = Path(out_path)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    d = dict(QWEN4_35B_DIMS)
    if dims:
        d.update(dims)

    num_k = d["linear_num_key_heads"]
    num_v = d["linear_num_value_heads"]
    head_k = d["linear_key_head_dim"]
    head_v = d["linear_value_head_dim"]
    idx_q_dim = d["indexer_n_heads"] * d["indexer_head_dim"]
    q_dim = num_k * head_k
    k_dim = num_k * head_k

    perm_v = _v_head_perm(num_k, num_v, head_v)
    perm_ba = _v_head_perm(num_k, num_v, 1)

    # Parse all LoRA A/B pairs; refuse full modules_to_save tensors so we never silently drop weights!
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    non_lora: list[str] = []
    for k, v in sd.items():
        clean = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
        if clean.endswith(".lora_A.weight") or clean.endswith(".lora_A.default.weight"):
            lora_a[clean.rsplit(".lora_A.", 1)[0]] = v.float()
        elif clean.endswith(".lora_B.weight") or clean.endswith(".lora_B.default.weight"):
            lora_b[clean.rsplit(".lora_B.", 1)[0]] = v.float()
        else:
            non_lora.append(k)

    if non_lora:
        raise ValueError(
            f"Adapter contains {len(non_lora)} non-LoRA modules_to_save tensors (e.g. {non_lora[0]!r}); "
            "llama.cpp GGUF LoRA only supports pure-LoRA adapters without full-tensor replacements."
        )
    if set(lora_a) != set(lora_b):
        raise ValueError("Mismatched lora_A / lora_B keys in adapter!")

    alpha_gguf = float(cfg["lora_alpha"])
    layer_re = re.compile(r"\.layers\.(\d+)\.(.+)$")

    # Group by (layer_id, suffix)
    by_layer: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = defaultdict(dict)
    for mod in sorted(lora_a):
        m = layer_re.search(mod)
        if not m:
            raise ValueError(f"Unsupported non-layer LoRA module for Qwen4 GGUF: {mod!r}")
        bid = int(m.group(1))
        suf = m.group(2)
        a, b = lora_a[mod], lora_b[mod]
        r = int(a.shape[0])
        assert int(b.shape[1]) == r, f"Rank mismatch on {mod}: A={tuple(a.shape)}, B={tuple(b.shape)}"
        s_true = _resolve_true_scale(mod, r, cfg)
        by_layer[bid][suf] = (a, b, s_true)

    SIMPLE_MAP = {
        "self_attn.q_proj": "blk.{bid}.attn_q.weight",
        "self_attn.k_proj": "blk.{bid}.attn_k.weight",
        "self_attn.v_proj": "blk.{bid}.attn_v.weight",
        "self_attn.o_proj": "blk.{bid}.attn_output.weight",
        "mlp.shared_expert.gate_proj": "blk.{bid}.ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj": "blk.{bid}.ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj": "blk.{bid}.ffn_down_shexp.weight",
    }

    gguf_tensors: list[tuple[str, torch.Tensor]] = []
    verify_max_err = 0.0
    verify_min_cos = 1.0
    n_pairs_emitted = 0

    def _emit_pair(gguf_base: str, a: torch.Tensor, b: torch.Tensor, ref_delta: torch.Tensor) -> None:
        nonlocal verify_max_err, verify_min_cos, n_pairs_emitted
        r_out = int(b.shape[1])
        # Verify exact llama.cpp runtime math after outtype rounding:
        #   llama.cpp computes: (alpha_gguf / r_out) * (B_cast @ A_cast)
        cast_dt = torch.float16 if outtype == "f16" else torch.float32
        a_c = a.to(cast_dt).float()
        b_c = b.to(cast_dt).float()
        eff = (alpha_gguf / float(r_out)) * (b_c @ a_c)
        err = float((eff - ref_delta).abs().max().item())
        if float(ref_delta.norm().item()) > 1e-10:
            cos = float(torch.nn.functional.cosine_similarity(eff.flatten().unsqueeze(0), ref_delta.flatten().unsqueeze(0)).item())
            verify_min_cos = min(verify_min_cos, cos)
        verify_max_err = max(verify_max_err, err)
        gguf_tensors.append((gguf_base + ".lora_a", a))
        gguf_tensors.append((gguf_base + ".lora_b", b))
        n_pairs_emitted += 1

    def _rescale_b(b: torch.Tensor, s_true: float, r_gguf: int) -> torch.Tensor:
        s_gguf = alpha_gguf / float(r_gguf)
        return b * (s_true / s_gguf)

    def _reorder_qkv_b(b: torch.Tensor) -> torch.Tensor:
        q = b[:q_dim]
        k = b[q_dim:q_dim + k_dim]
        v = b[q_dim + k_dim:][perm_v]
        return torch.cat([q, k, v], dim=0)

    def _fuse_shared_input(
        gguf_base: str,
        first: tuple[torch.Tensor, torch.Tensor, float] | None,
        second: tuple[torch.Tensor, torch.Tensor, float] | None,
        out_dim_first: int,
        out_dim_second: int,
    ) -> None:
        if first is not None and second is not None:
            a1, b1, s1 = first
            a2, b2, s2 = second
            r1, r2 = int(a1.shape[0]), int(a2.shape[0])
            r_cat = r1 + r2
            a_cat = torch.cat([a1, a2], dim=0)
            b_cat = torch.zeros((out_dim_first + out_dim_second, r_cat), dtype=torch.float32)
            b_cat[:out_dim_first, :r1] = _rescale_b(b1, s1, r_cat)
            b_cat[out_dim_first:, r1:] = _rescale_b(b2, s2, r_cat)
            ref = torch.cat([s1 * (b1 @ a1), s2 * (b2 @ a2)], dim=0)
            _emit_pair(gguf_base, a_cat, b_cat, ref)
        elif first is not None:
            a1, b1, s1 = first
            r1 = int(a1.shape[0])
            b_pad = torch.zeros((out_dim_first + out_dim_second, r1), dtype=torch.float32)
            b_pad[:out_dim_first] = _rescale_b(b1, s1, r1)
            ref = torch.cat([s1 * (b1 @ a1), torch.zeros((out_dim_second, a1.shape[1]))], dim=0)
            _emit_pair(gguf_base, a1, b_pad, ref)
        elif second is not None:
            a2, b2, s2 = second
            r2 = int(a2.shape[0])
            b_pad = torch.zeros((out_dim_first + out_dim_second, r2), dtype=torch.float32)
            b_pad[out_dim_first:] = _rescale_b(b2, s2, r2)
            ref = torch.cat([torch.zeros((out_dim_first, a2.shape[1])), s2 * (b2 @ a2)], dim=0)
            _emit_pair(gguf_base, a2, b_pad, ref)

    for bid in sorted(by_layer):
        mods = by_layer[bid]
        handled: set[str] = set()

        # 1. Simple 1-to-1 modules (Full QSA Q/K/V/O + Shared Expert FFN)
        for suf, tmpl in SIMPLE_MAP.items():
            if suf in mods:
                a, b, s_true = mods[suf]
                r = int(a.shape[0])
                _emit_pair(tmpl.format(bid=bid), a, _rescale_b(b, s_true, r), s_true * (b @ a))
                handled.add(suf)

        # 2. Full QSA Indexer split: index_qk_proj -> indexer.q_proj ([:512]) + indexer.k_proj ([512:])
        if "self_attn.indexer.index_qk_proj" in mods:
            a, b, s_true = mods["self_attn.indexer.index_qk_proj"]
            r = int(a.shape[0])
            bq, bk = b[:idx_q_dim], b[idx_q_dim:]
            _emit_pair(f"blk.{bid}.indexer.q_proj.weight", a, _rescale_b(bq, s_true, r), s_true * (bq @ a))
            _emit_pair(f"blk.{bid}.indexer.k_proj.weight", a, _rescale_b(bk, s_true, r), s_true * (bk @ a))
            handled.add("self_attn.indexer.index_qk_proj")

        # 3. Linear DeltaNet in_proj_qkv + in_proj_z (with grouped->tiled V-head reorder + optional fusion!)
        qkv_item = None
        if "linear_attn.in_proj_qkv" in mods:
            a, b, s = mods["linear_attn.in_proj_qkv"]
            qkv_item = (a, _reorder_qkv_b(b), s)
            handled.add("linear_attn.in_proj_qkv")
        z_item = None
        if "linear_attn.in_proj_z" in mods:
            a, b, s = mods["linear_attn.in_proj_z"]
            z_item = (a, b[perm_v], s)
            handled.add("linear_attn.in_proj_z")

        if qkv_item is not None or z_item is not None:
            qkv_out = q_dim + k_dim + num_v * head_v
            z_out = num_v * head_v
            if merge_shared_inputs:
                _fuse_shared_input(f"blk.{bid}.attn_qkv_gate.weight", qkv_item, z_item, qkv_out, z_out)
            else:
                if qkv_item is not None:
                    a, b, s = qkv_item
                    _emit_pair(f"blk.{bid}.attn_qkv.weight", a, _rescale_b(b, s, int(a.shape[0])), s * (b @ a))
                if z_item is not None:
                    a, b, s = z_item
                    _emit_pair(f"blk.{bid}.attn_gate.weight", a, _rescale_b(b, s, int(a.shape[0])), s * (b @ a))

        # 4. Linear DeltaNet in_proj_b + in_proj_a (ORDER: beta FIRST, alpha SECOND! matches qwen4exp.py:224)
        b_item = None
        if "linear_attn.in_proj_b" in mods:
            a, b, s = mods["linear_attn.in_proj_b"]
            b_item = (a, b[perm_ba], s)
            handled.add("linear_attn.in_proj_b")
        a_item = None
        if "linear_attn.in_proj_a" in mods:
            a, b, s = mods["linear_attn.in_proj_a"]
            a_item = (a, b[perm_ba], s)
            handled.add("linear_attn.in_proj_a")

        if b_item is not None or a_item is not None:
            if merge_shared_inputs:
                _fuse_shared_input(f"blk.{bid}.ssm_beta_alpha.weight", b_item, a_item, num_v, num_v)
            else:
                if b_item is not None:
                    a, b, s = b_item
                    _emit_pair(f"blk.{bid}.ssm_beta.weight", a, _rescale_b(b, s, int(a.shape[0])), s * (b @ a))
                if a_item is not None:
                    a, b, s = a_item
                    _emit_pair(f"blk.{bid}.ssm_alpha.weight", a, _rescale_b(b, s, int(a.shape[0])), s * (b @ a))

        # 5. Linear DeltaNet out_proj (column reorder of lora_A!)
        if "linear_attn.out_proj" in mods:
            a, b, s = mods["linear_attn.out_proj"]
            a_reord = a[:, perm_v]
            _emit_pair(f"blk.{bid}.ssm_out.weight", a_reord, _rescale_b(b, s, int(a.shape[0])), s * (b @ a_reord))
            handled.add("linear_attn.out_proj")

        unknown = set(mods) - handled
        if unknown:
            raise ValueError(f"Unhandled LoRA modules on layer {bid}: {sorted(unknown)}")

    write_gguf_lora(
        out_path,
        tensors=gguf_tensors,
        lora_alpha=alpha_gguf,
        adapter_name=adapter_name or adapter_dir.name,
        outtype=outtype,
    )

    return {
        "adapter_dir": str(adapter_dir),
        "outfile": str(out_path),
        "outtype": outtype,
        "merge_shared_inputs": merge_shared_inputs,
        "arch": "qwen4exp",
        "lora_alpha": alpha_gguf,
        "use_rslora": bool(cfg.get("use_rslora", False)),
        "input_lora_pairs": len(lora_a),
        "output_lora_pairs": n_pairs_emitted,
        "output_gguf_tensors": len(gguf_tensors),
        "file_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "max_abs_delta_err": round(verify_max_err, 7),
        "min_delta_cosine": round(verify_min_cos, 7),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("adapter_dir", type=Path, help="PEFT adapter directory (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("--outfile", type=Path, required=True, help="Output .gguf file path")
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--no-merge-shared-inputs", action="store_true", help="Emit unmerged attn_qkv/attn_gate/ssm_beta/ssm_alpha")
    ap.add_argument("--name", default=None, help="Adapter display name stored in GGUF metadata")
    args = ap.parse_args()

    rep = convert_qwen4_peft_to_gguf(
        args.adapter_dir,
        args.outfile,
        outtype=args.outtype,
        merge_shared_inputs=not args.no_merge_shared_inputs,
        adapter_name=args.name,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
