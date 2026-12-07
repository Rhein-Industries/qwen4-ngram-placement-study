"""Offline unit tests for the Qwen4-35B-A3B EuroLangLock pipeline (zero GPU required)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.v3.build_langlock_prompts import build_prompt_suites
from scripts.v3.convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf
from scripts.v3.convert_qwen4_lora_to_mlx import convert_qwen4_peft_to_mlx
from scripts.v3.script_lock_vocab import (
    EURO_LANGS,
    analyze_script_leaks,
    classify_token_bytes,
    detect_prompt_allowed_scripts,
)
from scripts.v3.train_langlock_lora import (
    export_langlock_peft,
    install_langlock_adapter,
    script_lock_chunked_ce_loss,
    select_langlock_modules,
)
from scripts.v3.arch_recipes import unwrap_arch_adapter


class _MiniQwen4Layer(nn.Module):
    def __init__(self, idx: int, d: int = 32):
        super().__init__()
        self.self_attn = nn.Module()
        self.linear_attn = nn.Module()
        self.mlp = nn.Module()
        self.mlp.shared_expert = nn.Module()
        if idx % 4 == 3:
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.self_attn.indexer = nn.Module()
            self.self_attn.indexer.index_qk_proj = nn.Linear(d, d, bias=False)
        else:
            # Dimensions compatible with tiny GGUF test dims: num_k=2, num_v=4, head_k=4, head_v=4
            self.linear_attn.in_proj_qkv = nn.Linear(d, 32, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(d, 16, bias=False)
            self.linear_attn.in_proj_b = nn.Linear(d, 4, bias=False)
            self.linear_attn.in_proj_a = nn.Linear(d, 4, bias=False)
            self.linear_attn.out_proj = nn.Linear(16, d, bias=False)
        self.mlp.shared_expert.gate_proj = nn.Linear(d, d, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(d, d, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(d, d, bias=False)


class _MiniQwen4Model(nn.Module):
    def __init__(self, n_layers: int = 40, d: int = 32):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_MiniQwen4Layer(i, d) for i in range(n_layers)])


class TestEuroLangLock(unittest.TestCase):
    def test_script_leak_and_homoglyph_detection(self) -> None:
        # 1. Clean Latin + European diacritics + standalone Greek math symbols + Python code -> ZERO leaks!
        clean_de = "Für Zürich gilt: Fläche = π * r^2, Δx = 2α. `def f(x): return x + 1` (übermäßig schön!)"
        r_clean = analyze_script_leaks(clean_de, "de")
        self.assertFalse(r_clean["has_any_leak"], r_clean)

        # 2. Sneaky Cyrillic homoglyph inside English word ('о' U+043E) -> caught!
        homoglyph = "The server runs Hell\u043e world smoothly."
        r_homo = analyze_script_leaks(homoglyph, "en")
        self.assertTrue(r_homo["has_answer_leak"])
        self.assertEqual(r_homo["counts"]["cyrillic"], 1)
        self.assertEqual(r_homo["counts"]["homoglyph_mixed"], 1)

        # 3. CJK leak strictly inside <think> vs visible answer
        think_cjk = "<think>Let's analyze 这个问题 carefully.</think>Here is the clean English answer."
        r_thk = analyze_script_leaks(think_cjk, "en")
        self.assertTrue(r_thk["has_any_leak"])
        self.assertTrue(r_thk["has_think_leak"])
        self.assertFalse(r_thk["has_answer_leak"])
        self.assertEqual(r_thk["counts"]["cjk"], 4)

        # 4. Ukrainian allows native Cyrillic + ASCII code, blocks Russian-only 'ы'/'э' AND Kanji!
        uk_ok = "Київ — це столиця України (їжак, ґанок, єдність). Код: `for i in range(10): pass`"
        self.assertFalse(analyze_script_leaks(uk_ok, "uk")["has_any_leak"])

        uk_ru_leak = "Київ — это столиця, вы знаєте 漢字."
        r_uk = analyze_script_leaks(uk_ru_leak, "uk")
        self.assertTrue(r_uk["has_any_leak"])
        self.assertEqual(r_uk["counts"]["ru_only_in_uk"], 2)  # э, ы
        self.assertEqual(r_uk["counts"]["cjk"], 2)

        # 5. Greek allows Greek script, blocks Cyrillic & CJK
        el_ok = "Η φιλοσοφία και η Python (UTF-8) λειτουργούν άψογα."
        self.assertFalse(analyze_script_leaks(el_ok, "el")["has_any_leak"])
        el_bad = "Η φιλοσοφία работает，测试."
        r_el = analyze_script_leaks(el_bad, "el")
        self.assertTrue(r_el["has_any_leak"])
        self.assertGreater(r_el["counts"]["cyrillic"], 0)
        self.assertGreater(r_el["counts"]["cjk"], 0)

        # 6. Raw incomplete UTF-8 lead bytes caught cleanly
        self.assertIn("RAW_CYR_BYTE", classify_token_bytes(bytes([0xD0])))
        self.assertIn("RAW_CJK_KANA_BYTE", classify_token_bytes(bytes([0xE4])))
        self.assertIn("RAW_HANGUL_BYTE", classify_token_bytes(bytes([0xEA])))

        # 7. Prompt intentional script detection
        allowed = detect_prompt_allowed_scripts("How do you say 'Good morning' in Japanese?")
        self.assertIn("KANA", allowed)
        self.assertIn("HAN_CJK", allowed)

    def test_script_lock_chunked_loss_exact_grads_and_moat_convergence(self) -> None:
        torch.manual_seed(0)
        B, T, D, V = 4, 9, 16, 64
        h = torch.randn(B, T, D, requires_grad=True)
        lm_head = nn.Linear(D, V, bias=False)
        for p in lm_head.parameters():
            p.requires_grad_(False)

        labels = torch.randint(0, 20, (B, T))
        labels[:, :3] = -100  # Prompt tokens masked out

        # 3-row forbidden mask bank (e.g. latin, uk, el)
        bank = torch.zeros(3, V, dtype=torch.bool)
        bank[0, 32:64] = True  # latin forbids [32..63]
        bank[1, 48:64] = True  # uk forbids [48..63]
        bank[2, 24:48] = True  # el forbids [24..47]

        sample_mids = torch.tensor([0, 1, 2, 0], dtype=torch.long)
        sample_active = torch.tensor([True, True, False, True], dtype=torch.bool)  # sample 2 = intentional foreign!

        # Compare chunked (chunk_size=5) against unchunked (chunk_size=1000)
        h_ref = h.detach().clone().requires_grad_(True)
        loss_chunk, st_c = script_lock_chunked_ce_loss(
            h, lm_head, labels, bank, sample_mids, sample_active,
            lambda_unlik=1.0, lambda_margin=0.2, margin_logits=6.0, topk_forb=4, chunk_size=5,
        )
        loss_ref, st_r = script_lock_chunked_ce_loss(
            h_ref, lm_head, labels, bank, sample_mids, sample_active,
            lambda_unlik=1.0, lambda_margin=0.2, margin_logits=6.0, topk_forb=4, chunk_size=1000,
        )
        loss_chunk.backward()
        loss_ref.backward()

        self.assertAlmostEqual(float(loss_chunk.item()), float(loss_ref.item()), places=5)
        self.assertLess(float((h.grad - h_ref.grad).abs().max().item()), 1e-5)
        self.assertAlmostEqual(st_c["gap"], st_r["gap"], places=4)

        # Verify optimization builds a >= 6.0-logit moat against forbidden tokens and crushes p_forb!
        h_opt = nn.Parameter(torch.randn(B, T, D))
        opt = torch.optim.Adam([h_opt], lr=0.15)
        _, st0 = script_lock_chunked_ce_loss(
            h_opt, lm_head, labels, bank, sample_mids, sample_active,
            lambda_unlik=1.0, lambda_margin=0.2, margin_logits=6.0, topk_forb=4, chunk_size=16,
        )
        for _ in range(90):
            opt.zero_grad()
            l_val, st_last = script_lock_chunked_ce_loss(
                h_opt, lm_head, labels, bank, sample_mids, sample_active,
                lambda_unlik=1.0, lambda_margin=0.2, margin_logits=6.0, topk_forb=4, chunk_size=16,
            )
            l_val.backward()
            opt.step()
        self.assertLess(st_last["p_forb"], 0.005)
        self.assertGreater(st_last["gap"], 6.0)
        self.assertGreater(st_last["gap"], st0["gap"] + 4.0)

    def test_langlock_pure_lora_export_gguf_and_mlx_roundtrip(self) -> None:
        m = _MiniQwen4Model(n_layers=40, d=32)
        orig_w = m.model.language_model.layers[19].self_attn.q_proj.weight.detach().clone()
        lora_plan, pgroups = install_langlock_adapter(m, seed=7)

        # Verify zero index_qk_proj, zero early L0-11 shared/deltanet, exact Mid-QSA r=16
        self.assertFalse(any("index_qk_proj" in k for k in lora_plan))
        self.assertFalse(any(".layers.5.mlp.shared_expert" in k for k in lora_plan))
        self.assertFalse(any(".layers.14.linear_attn" in k for k in lora_plan))
        self.assertEqual(lora_plan["model.language_model.layers.19.self_attn.q_proj"][0], 16)
        self.assertEqual(lora_plan["model.language_model.layers.3.self_attn.q_proj"][0], 8)
        self.assertEqual(lora_plan["model.language_model.layers.30.mlp.shared_expert.down_proj"][0], 16)
        self.assertEqual(lora_plan["model.language_model.layers.30.linear_attn.in_proj_qkv"][0], 8)
        self.assertEqual(len(pgroups), 3)

        # Put non-zero weights into lora_B so delta verification tests real non-trivial matrices!
        torch.manual_seed(99)
        for g in pgroups:
            for p in g["params"]:
                with torch.no_grad():
                    p.normal_(0.0, 0.05)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            peft_dir = td_p / "peft"
            meta = export_langlock_peft(m, lora_plan, peft_dir)
            self.assertEqual(meta["n_full_modules"], 0)
            cfg = json.loads((peft_dir / "adapter_config.json").read_text())
            self.assertIsNone(cfg["modules_to_save"])
            self.assertTrue(cfg["use_rslora"])

            # Verify GGUF conversion (with tiny synthetic head dims matching _MiniQwen4Layer)
            gguf_rep = convert_qwen4_peft_to_gguf(
                peft_dir,
                td_p / "test.gguf",
                outtype="f16",
                dims={
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 4,
                    "linear_value_head_dim": 4,
                    "indexer_n_heads": 1,
                    "indexer_head_dim": 4,
                },
            )
            self.assertGreater(gguf_rep["min_delta_cosine"], 0.999)

            # Verify Apple Silicon MLX conversion
            mlx_rep = convert_qwen4_peft_to_mlx(peft_dir, td_p / "mlx", dtype="bf16")
            self.assertGreater(mlx_rep["min_delta_cosine"], 0.999)
            self.assertEqual(mlx_rep["target_rank"], 16)

        unwrap_arch_adapter(m, lora_plan, {})
        self.assertTrue(torch.equal(m.model.language_model.layers[19].self_attn.q_proj.weight, orig_w))

    def test_prompt_suites_disjoint_all_12_langs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rep = build_prompt_suites(td_p, train_per_lang=80, use_hf_seeds=False)
            self.assertEqual(len(rep["train_counts"]), 13)  # 12 EU + universal
            eval_rows = [json.loads(l) for l in (td_p / "eval_langlock_stress.jsonl").read_text().splitlines()]
            eval_set = {(r["lang"], r["prompt"]) for r in eval_rows}
            for lang in EURO_LANGS:
                tr_rows = [json.loads(l) for l in (td_p / f"train_prompts_{lang}.jsonl").read_text().splitlines()]
                self.assertGreater(len(tr_rows), 30)
                for r in tr_rows:
                    self.assertNotIn((r["lang"], r["prompt"]), eval_set)


if __name__ == "__main__":
    unittest.main()
