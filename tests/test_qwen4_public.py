"""Offline unit tests for the public Qwen4-35B-A3B placement & fast-serving study."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from safetensors.torch import load_file, save_file


class TestQwen4PublicStudy(unittest.TestCase):
    def test_depth_surgical_selectors_exact_isolation(self) -> None:
        from scripts.phase4.run_phase4a import select_depth_surgical_modules

        class _FakeQwen4(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                layers = torch.nn.ModuleList()
                for li in range(40):
                    blk = torch.nn.Module()
                    if li % 4 == 3:
                        sa = torch.nn.Module()
                        for p in ("q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"):
                            setattr(sa, p, torch.nn.Linear(4, 4, bias=False))
                        blk.self_attn = sa
                    else:
                        la = torch.nn.Module()
                        for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                            setattr(la, p, torch.nn.Linear(4, 4, bias=False))
                        blk.linear_attn = la
                    mlp = torch.nn.Module()
                    se = torch.nn.Module()
                    for p in ("gate_proj", "up_proj", "down_proj"):
                        setattr(se, p, torch.nn.Linear(4, 4, bias=False))
                    mlp.shared_expert = se
                    mlp.gate = torch.nn.Linear(4, 4, bias=False)
                    mlp.shared_expert_gate = torch.nn.Linear(4, 1, bias=False)
                    blk.mlp = mlp
                    layers.append(blk)
                self.model.language_model.layers = layers

        m = _FakeQwen4()
        d1_l, d1_f = select_depth_surgical_modules(m, "D1")
        self.assertEqual(len(d1_l), 20)
        self.assertEqual(len(d1_f), 0)
        self.assertTrue(all(any(f".layers.{x}." in n for x in (11, 15, 19, 23)) for n in d1_l))

        d2_l, d2_f = select_depth_surgical_modules(m, "D2")
        self.assertEqual(len(d2_l), 20 + 12 * 3)
        self.assertEqual(len(d2_f), 24)

        d3_l, d3_f = select_depth_surgical_modules(m, "D3")
        self.assertEqual(len(d3_l), 10 + 12 * 3)
        self.assertEqual(len(d3_f), 24)
        self.assertTrue(set(d1_l).isdisjoint(set(d3_l)))

        xa3_l, _ = select_depth_surgical_modules(m, "X_A3")
        xa4_l, _ = select_depth_surgical_modules(m, "X_A4")
        xa5_l, xa5_f = select_depth_surgical_modules(m, "X_A5")
        self.assertEqual(len(xa3_l), 50)
        self.assertEqual(len(xa4_l), 90)
        self.assertEqual(len(xa5_l), 120)
        self.assertEqual(len(xa5_f), 80)

    def test_surgical_nvfp4_merge_preserves_quantized_shards_sha256_and_refuses_overlap(self) -> None:
        from scripts.fast_rtx5090.surgical_nvfp4_merge import surgical_merge_nvfp4

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_dir = td_p / "base_nvfp4"
            adp_dir = td_p / "adapter"
            out_dir = td_p / "merged"
            base_dir.mkdir()
            adp_dir.mkdir()

            q_w = torch.randint(0, 120, (16, 16), dtype=torch.uint8)
            q_s = torch.ones((16, 1), dtype=torch.float32)
            bf_w = torch.randn((8, 16), dtype=torch.bfloat16)

            s1 = base_dir / "model-00001-of-00002.safetensors"
            s2 = base_dir / "model-00002-of-00002.safetensors"
            save_file({"model.language_model.layers.0.mlp.experts.0.weight": q_w,
                       "model.language_model.layers.0.mlp.experts.0.weight_scale": q_s}, str(s1))
            save_file({"model.language_model.layers.19.self_attn.q_proj.weight": bf_w}, str(s2))
            idx = {
                "metadata": {},
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.0.weight": s1.name,
                    "model.language_model.layers.0.mlp.experts.0.weight_scale": s1.name,
                    "model.language_model.layers.19.self_attn.q_proj.weight": s2.name,
                },
            }
            (base_dir / "model.safetensors.index.json").write_text(json.dumps(idx))
            (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))

            lora_a = torch.randn((4, 16), dtype=torch.bfloat16)
            lora_b = torch.randn((8, 4), dtype=torch.bfloat16)
            save_file({
                "base_model.model.model.language_model.layers.19.self_attn.q_proj.lora_A.weight": lora_a,
                "base_model.model.model.language_model.layers.19.self_attn.q_proj.lora_B.weight": lora_b,
            }, str(adp_dir / "adapter_model.safetensors"))
            (adp_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))

            rep = surgical_merge_nvfp4(base_dir, adp_dir, out_dir, verify_hashes=True)
            self.assertEqual(rep["untouched_shards"], 1)
            self.assertEqual(rep["touched_shards"], 1)
            h_before = hashlib.sha256(s1.read_bytes()).hexdigest()
            h_after = hashlib.sha256((out_dir / s1.name).read_bytes()).hexdigest()
            self.assertEqual(h_before, h_after)

            merged_w = load_file(str(out_dir / s2.name))["model.language_model.layers.19.self_attn.q_proj.weight"]
            expected = (bf_w.float() + (8.0 / 4.0) * (lora_b.float() @ lora_a.float())).to(torch.bfloat16)
            self.assertTrue(torch.allclose(merged_w, expected, atol=1e-2, rtol=1e-2))

    def test_gec_edit_scorer(self) -> None:
        from scripts.common.metrics import score_gec

        res = score_gec(["I has a cat.", "She reads books."], ["I have a cat.", "She reads books."], ["I have a cat.", "She reads books."])
        self.assertAlmostEqual(res["f05"], 1.0, places=4)
        self.assertAlmostEqual(res["over_edit_rate"], 0.0, places=4)

    def test_public_results_json_integrity(self) -> None:
        for fn in (
            "phase1_2_public_summary.json",
            "phase3_production_public_test.json",
            "phase4a_depth_and_modalities.json",
            "phase4b_fp8_dflash2.json",
            "fast_rtx5090_benchmarks.json",
        ):
            data = json.loads((ROOT / "results" / fn).read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)


if __name__ == "__main__":
    unittest.main()
