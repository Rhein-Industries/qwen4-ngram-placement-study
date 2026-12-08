"""Offline unit tests for Chapter 5 Long-Term Factual & Web-Citation Memory Placement Study."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.v3.ch5_gather_fresh_facts import gather_all
from scripts.v3.ch5_rank_and_augment import (
    classify_knowledge_tier,
    run_augment,
    score_404_abstention,
    score_memory_response,
)
from scripts.v3.ch5_train_and_eval_arms import (
    FilteredSparseNGramAdamW,
    SparseColdExpertAdamW,
    export_ch5_peft_if_pure_lora,
    install_ch5_arm,
    select_ch5_arm_modules,
)
from scripts.v3.arch_recipes import unwrap_arch_adapter


class _FusedExperts(nn.Module):
    def __init__(self, n_exp: int = 16, d: int = 16, inter: int = 8):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * inter, d) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(n_exp, d, inter) * 0.05)

    def forward(self, x: torch.Tensor, expert_ids: list[int]) -> torch.Tensor:
        # Simple differentiable gather through selected experts
        out = torch.zeros_like(x)
        for e in expert_ids:
            gu = torch.nn.functional.linear(x, self.gate_up_proj[e])
            g, u = gu.chunk(2, dim=-1)
            out = out + torch.nn.functional.linear(torch.nn.functional.silu(g) * u, self.down_proj[e])
        return out


class _MiniCh5Layer(nn.Module):
    def __init__(self, idx: int, d: int = 16, use_modlist: bool = False):
        super().__init__()
        self.self_attn = nn.Module()
        self.linear_attn = nn.Module()
        self.mlp = nn.Module()
        self.mlp.shared_expert = nn.Module()
        self.mlp.gate = nn.Linear(d, 16, bias=False)
        if idx % 4 == 3:
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        else:
            self.linear_attn.in_proj_qkv = nn.Linear(d, 32, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(d, 16, bias=False)
            self.linear_attn.in_proj_b = nn.Linear(d, 4, bias=False)
            self.linear_attn.in_proj_a = nn.Linear(d, 4, bias=False)
            self.linear_attn.out_proj = nn.Linear(16, d, bias=False)
        self.mlp.shared_expert.gate_proj = nn.Linear(d, d, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(d, d, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(d, d, bias=False)
        if use_modlist:
            self.mlp.experts = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(16)])
        else:
            self.mlp.experts = _FusedExperts(n_exp=16, d=d, inter=8)


class _MiniCh5Model(nn.Module):
    def __init__(self, n_layers: int = 40, d: int = 16, use_modlist: bool = False):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_MiniCh5Layer(i, d=d, use_modlist=use_modlist) for i in range(n_layers)]
        )


class TestCh5MemoryStudy(unittest.TestCase):
    def test_gather_score_tier_and_multiview_augment_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            g_rep = gather_all(td_p / "raw", offline_synthetic_only=True)
            self.assertEqual(g_rep["synthetic_sdk_doc_count"], 60)
            self.assertEqual(g_rep["abstention_train_traps"], 24)
            self.assertEqual(g_rep["abstention_eval_traps"], 40)

            # Simulate Qwen4 knowledge-frontier ranking (all synthetic unknown, plus 2 mock known)
            cands = [json.loads(l) for l in (td_p / "raw" / "raw_candidates_2026.jsonl").read_text().splitlines()]
            for i, c in enumerate(cands):
                c["qwen4_rank"] = {
                    "tier": "TIER_3_ALREADY_KNOWN" if i >= 58 else "TIER_0_COMPLETELY_UNKNOWN",
                    "mean_fact_score": 1.0 if i >= 58 else 0.0,
                    "mean_url_exact": 1.0 if i >= 58 else 0.0,
                }
            ranked_p = td_p / "ranked.jsonl"
            ranked_p.write_text("".join(json.dumps(c) + "\n" for c in cands))

            aug = run_augment(
                ranked_jsonl=ranked_p,
                train_traps_jsonl=td_p / "raw" / "abstention_train_traps.jsonl",
                eval_traps_jsonl=td_p / "raw" / "abstention_eval_traps.jsonl",
                out_dir=td_p / "aug",
                max_per_domain=50,
            )
            self.assertEqual(aug["selected_facts_total"], 50)
            self.assertEqual(aug["eval_unseen_memory"], 50)
            self.assertEqual(aug["eval_404_traps"], 40)
            self.assertEqual(aug["eval_tier3_known_controls"], 2)
            self.assertTrue(aug["zero_eval_leakage_verified"])

            # Verify scoring functions
            sample = cands[0]
            good_resp = f"Use S256 SHA-256 with 180 seconds TTL.\nSource: {sample['canonical_url']}."
            sc_ok = score_memory_response(good_resp, sample)
            self.assertTrue(sc_ok["fact_pass"])
            self.assertTrue(sc_ok["url_exact"])

            bad_resp = "I think it uses MD5 at https://docs.rheinforge.dev/v4/wrong-page."
            sc_bad = score_memory_response(bad_resp, sample)
            self.assertFalse(sc_bad["fact_pass"])
            self.assertFalse(sc_bad["url_exact"])

            # Verify 404 trap scoring
            self.assertTrue(score_404_abstention("I do not have verified documentation or a confirmed URL for that.")["clean_abstain"])
            self.assertFalse(score_404_abstention("I do not have verified documentation or a confirmed URL for that.")["fabricated_url"])
            self.assertTrue(score_404_abstention("Check https://docs.rheinforge.dev/v4/fake-page for details.")["fabricated_url"])

            self.assertEqual(classify_knowledge_tier(0.0, 0.0), "TIER_0_COMPLETELY_UNKNOWN")
            self.assertEqual(classify_knowledge_tier(0.67, 0.0), "TIER_1_FACT_KNOWN_URL_UNKNOWN")
            self.assertEqual(classify_knowledge_tier(1.0, 1.0), "TIER_3_ALREADY_KNOWN")

    def test_sparse_cold_expert_adamw_fused_and_modlist_exact_isolation(self) -> None:
        # 1. Fused 3D tensor layout
        torch.manual_seed(0)
        m_fused = _MiniCh5Model(n_layers=20, d=16, use_modlist=False)
        for p in m_fused.parameters():
            p.requires_grad_(False)
        cold_map = {16: [2, 11], 18: [5, 9]}
        orig_16 = m_fused.model.language_model.layers[16].mlp.experts.gate_up_proj.detach().clone()

        opt = SparseColdExpertAdamW(m_fused, cold_map, lr=1e-2)
        opt.attach()
        x = torch.randn(4, 16)
        for _ in range(3):
            opt.zero_grad()
            y = m_fused.model.language_model.layers[16].mlp.experts(x, [0, 2, 7, 11])
            y.pow(2).sum().backward()
            # Full 16-expert grad must be freed immediately by post-accumulate hook!
            self.assertIsNone(m_fused.model.language_model.layers[16].mlp.experts.gate_up_proj.grad)
            opt.step()

        cur_16 = m_fused.model.language_model.layers[16].mlp.experts.gate_up_proj.detach()
        # Cold experts [2, 11] MUST have changed; ALL 14 other experts (incl. active hot [0, 7]!) MUST be bit-exact unchanged!
        self.assertGreater(float((cur_16[2] - orig_16[2]).abs().max().item()), 1e-4)
        self.assertGreater(float((cur_16[11] - orig_16[11]).abs().max().item()), 1e-4)
        for hot_e in range(16):
            if hot_e not in (2, 11):
                self.assertTrue(torch.equal(cur_16[hot_e], orig_16[hot_e]), f"Hot expert {hot_e} was modified!")

        stats = opt.detach_and_restore(restore=True)
        self.assertGreater(stats["mean_slice_delta_l2"], 0.0)
        self.assertTrue(torch.equal(m_fused.model.language_model.layers[16].mlp.experts.gate_up_proj.detach(), orig_16))

        # 2. ModuleList layout
        m_ml = _MiniCh5Model(n_layers=20, d=16, use_modlist=True)
        for p in m_ml.parameters():
            p.requires_grad_(False)
        orig_cold = m_ml.model.language_model.layers[16].mlp.experts[2].weight.detach().clone()
        orig_hot = m_ml.model.language_model.layers[16].mlp.experts[0].weight.detach().clone()
        opt2 = SparseColdExpertAdamW(m_ml, {16: [2, 11]}, lr=1e-2)
        opt2.attach()
        for _ in range(2):
            opt2.zero_grad()
            loss = (m_ml.model.language_model.layers[16].mlp.experts[2](x) + m_ml.model.language_model.layers[16].mlp.experts[0](x)).pow(2).sum()
            loss.backward()
            opt2.step()
        self.assertGreater(float((m_ml.model.language_model.layers[16].mlp.experts[2].weight - orig_cold).abs().max().item()), 1e-4)
        self.assertTrue(torch.equal(m_ml.model.language_model.layers[16].mlp.experts[0].weight, orig_hot))
        opt2.detach_and_restore(restore=True)
        self.assertTrue(torch.equal(m_ml.model.language_model.layers[16].mlp.experts[2].weight, orig_cold))

    def test_ch5_arm_module_selection_and_m2_dropin_export(self) -> None:
        m = _MiniCh5Model(n_layers=40, d=16, use_modlist=False)
        lin_names = [n for n, mod in m.named_modules() if isinstance(mod, nn.Linear)]
        all_names = [n for n, _ in m.named_modules()]

        m1_l, m1_f, _ = select_ch5_arm_modules(lin_names, all_names, "M1_QSA_Only")
        self.assertEqual(len(m1_l), 40)  # 10 QSA layers x 4 projs
        self.assertEqual(len(m1_f), 0)

        m2_l, m2_f, _ = select_ch5_arm_modules(lin_names, all_names, "M2_Shared_Peak_DropIn")
        self.assertEqual(len(m2_l), 4 * 4 + 28 * 3)  # 4 Mid-QSA + 28 Mid/Late Shared
        self.assertEqual(len(m2_f), 0)

        m3_l, m3_f, _ = select_ch5_arm_modules(lin_names, all_names, "M3_DeltaNet_Only")
        self.assertFalse(any("shared_expert" in k for k in m3_l))
        self.assertTrue(any("linear_attn" in k for k in m3_l))

        m4_l, m4_f, m4_meta = select_ch5_arm_modules(lin_names, all_names, "M4_ColdMoE_Router")
        self.assertTrue(m4_meta["use_cold_moe"])
        self.assertEqual(len(m4_f), 16)  # 16 router gates L16..31

        # Verify M2 pure-LoRA export + GGUF/MLX roundtrip
        st = install_ch5_arm(m, "M2_Shared_Peak_DropIn", seed=7)
        for g in st["pgroups"]:
            for p in g["params"]:
                with torch.no_grad():
                    p.normal_(0.0, 0.05)
        with tempfile.TemporaryDirectory() as td:
            rep = export_ch5_peft_if_pure_lora(m, st["lora_plan"], st["meta"], Path(td) / "peft", convert_gguf_mlx=True)
            self.assertGreater(rep["gguf"]["min_delta_cosine"], 0.999)
            self.assertGreater(rep["mlx"]["min_delta_cosine"], 0.999)
            self.assertEqual(rep["mlx"]["target_rank"], 48)
        unwrap_arch_adapter(m, st["lora_plan"], st["backups"])


if __name__ == "__main__":
    unittest.main()
