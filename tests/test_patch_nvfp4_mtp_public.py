"""Offline unit test for zero-retraining surgical MTP 1207 shard graft."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fast_rtx5090.patch_nvfp4_mtp_1207 import surgical_graft_shard10_mtp


class TestPatchNvfp4Mtp1207(unittest.TestCase):
    def test_surgical_graft_updates_only_mtp_and_preserves_backbone_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tgt = tdp / "tgt_sh10.safetensors"
            src = tdp / "src_sh10.safetensors"
            out = tdp / "out_sh10.safetensors"

            # Target has fine-tuned L39 BF16 + NVFP4 uint8 weights + old MTP weights
            w_l39 = torch.randn((16, 16), dtype=torch.bfloat16)
            w_nvfp4 = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
            w_mtp_old = torch.zeros((8, 8), dtype=torch.bfloat16)
            w_mtp_new = torch.ones((8, 8), dtype=torch.bfloat16) * 2.5

            save_file(
                {
                    "model.language_model.layers.39.self_attn.q_proj.weight": w_l39,
                    "model.language_model.layers.39.mlp.experts.0.weight": w_nvfp4,
                    "mtp.fc_embedding.weight": w_mtp_old,
                },
                str(tgt),
                metadata={"format": "pt"},
            )
            save_file(
                {
                    "model.language_model.layers.39.self_attn.q_proj.weight": torch.zeros_like(w_l39),
                    "model.language_model.layers.39.mlp.experts.0.weight": torch.zeros_like(w_nvfp4),
                    "mtp.fc_embedding.weight": w_mtp_new,
                },
                str(src),
            )

            rep = surgical_graft_shard10_mtp(tgt, src, out)
            self.assertEqual(rep["non_mtp_keys_verified_bit_exact"], 2)
            self.assertEqual(rep["mtp_keys_grafted_shard10"], 1)
            self.assertEqual(rep["mtp_keys_actually_changed"], 1)

            loaded = load_file(str(out))
            self.assertTrue(torch.equal(loaded["model.language_model.layers.39.self_attn.q_proj.weight"], w_l39))
            self.assertTrue(torch.equal(loaded["model.language_model.layers.39.mlp.experts.0.weight"], w_nvfp4))
            self.assertTrue(torch.equal(loaded["mtp.fc_embedding.weight"], w_mtp_new))


if __name__ == "__main__":
    unittest.main()
