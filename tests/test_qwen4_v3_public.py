"""Offline unit tests for Chapter 1 lossless BF16 training speedups."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.v3.fast_bf16_trainer import (
    FrozenPLEPrefetcher,
    LengthBucketBatchSampler,
    configure_selective_checkpointing,
    restore_selective_checkpointing,
    valid_token_chunked_ce_loss,
)


class TestQwen4V3Speedups(unittest.TestCase):
    def test_valid_token_chunked_ce_matches_full_logits_exact_loss_and_grads(self) -> None:
        torch.manual_seed(123)
        bs, seq, dim, vocab = 4, 48, 32, 512
        h_ref = torch.randn((bs, seq, dim), dtype=torch.float32, requires_grad=True)
        h_fast = h_ref.detach().clone().requires_grad_(True)

        lm_ref = nn.Linear(dim, vocab, bias=False)
        lm_fast = nn.Linear(dim, vocab, bias=False)
        lm_fast.weight.data.copy_(lm_ref.weight.data)

        # Typical SFT mask: 70% prompt/padding (-100), 30% supervised target tokens
        labels = torch.randint(0, vocab, (bs, seq))
        labels[:, :32] = -100
        labels[2, 40:] = -100

        # Reference full-logits CE
        logits = lm_ref(h_ref)
        loss_ref = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss_ref.backward()

        # Chunked valid-token-only CE (tiny chunk_size=7 to force multiple checkpointed chunks!)
        loss_fast, n_valid = valid_token_chunked_ce_loss(h_fast, lm_fast, labels, chunk_size=7)
        loss_fast.backward()

        self.assertEqual(n_valid, int((labels[:, 1:] != -100).sum().item()))
        self.assertAlmostEqual(float(loss_ref.item()), float(loss_fast.item()), places=5)
        self.assertTrue(torch.allclose(h_ref.grad, h_fast.grad, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(lm_ref.weight.grad, lm_fast.weight.grad, atol=1e-5, rtol=1e-4))

    def test_length_bucket_sampler_cuts_padding_and_preserves_coverage(self) -> None:
        # Realistic GEC/MT/Explained-JSON sequence length distribution (64 to 384 tokens)
        lengths = [64 + ((i * 73) % 320) for i in range(1024)]
        sampler = LengthBucketBatchSampler(lengths, micro_bs=16, grad_accum=2, mega_mult=32, seed=42)
        stats = sampler.pad_efficiency_stats()
        self.assertEqual(stats["n_microbatches"], 1024 // 16)
        self.assertLess(stats["bucketed_pad_ratio"], 0.05)
        self.assertGreater(stats["random_pad_ratio"], 0.25)
        self.assertGreater(stats["token_reduction_factor"], 1.30)

        mbs = sampler.iter_epoch_microbatches()
        flat = [i for mb in mbs for i in mb]
        self.assertEqual(len(flat), 1024)
        self.assertEqual(len(set(flat)), 1024)

        # Task-stratified bucketing: every grad_accum=2 step must contain 1 GEC and 1 MT micro-batch!
        tasks = ["gec" if i < 512 else "mt" for i in range(1024)]
        t_sampler = LengthBucketBatchSampler(lengths, micro_bs=16, grad_accum=2, mega_mult=16, seed=42, tasks=tasks)
        t_mbs = t_sampler.iter_epoch_microbatches()
        self.assertEqual(len(t_mbs), 64)
        for st in range(0, len(t_mbs), 2):
            fams = {("mt" if tasks[mb[0]] == "mt" else "gec") for mb in (t_mbs[st], t_mbs[st + 1])}
            self.assertEqual(fams, {"gec", "mt"})

    def test_frozen_ple_prefetcher_deduplicates_checkpoint_reentry_bit_exact(self) -> None:
        calls = {"n": 0}

        class _FakePLEEmb(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(256, 16)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                calls["n"] += 1
                return self.emb(input_ids.cpu())

        ple = _FakePLEEmb()
        pre = FrozenPLEPrefetcher(ple, target_device="cpu", pin_memory=False)
        pre.attach()
        try:
            ids1 = torch.randint(0, 256, (4, 32))
            ids2 = torch.randint(0, 256, (4, 32))
            ref1 = ple.emb(ids1).detach().clone()
            ref2 = ple.emb(ids2).detach().clone()

            # Prefetch batch 1 -> consume in forward -> re-enter in simulated backward checkpoint!
            pre.submit(ids1)
            out1_fwd = ple(ids1)
            out1_bwd = ple(ids1)  # Must hit cache without calling underlying CPU lookup again!
            self.assertTrue(torch.equal(out1_fwd, ref1))
            self.assertTrue(torch.equal(out1_bwd, ref1))
            self.assertEqual(calls["n"], 1)
            self.assertEqual(pre.prefetch_hits, 1)
            self.assertEqual(pre.cache_hits, 1)

            # Prefetch batch 2 -> switch cleanly
            pre.submit(ids2)
            out2 = ple(ids2)
            self.assertTrue(torch.equal(out2, ref2))
            self.assertEqual(calls["n"], 2)
            self.assertEqual(pre.prefetch_hits, 2)
        finally:
            pre.detach()

    def test_selective_checkpointing_never_wraps_layers_0_1(self) -> None:
        class _DummyBlk(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin(x)

        class _DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                self.model.language_model.layers = nn.ModuleList([_DummyBlk() for _ in range(10)])

            def gradient_checkpointing_disable(self) -> None:
                pass

            def gradient_checkpointing_enable(self, **kwargs) -> None:
                pass

        m = _DummyModel()
        info = configure_selective_checkpointing(m, mode="every_2")
        self.assertEqual(info["indices"], [2, 4, 6, 8])
        x = torch.randn((2, 8), requires_grad=True)
        for blk in m.model.language_model.layers:
            x = blk(x)
        x.sum().backward()
        restore_selective_checkpointing(m)
        self.assertFalse(hasattr(m.model.language_model.layers[2], "_orig_unckpt_forward"))

    def test_arch_recipes_asymmetric_peak_and_rslora_nvfp4_merge(self) -> None:
        import json, tempfile
        from safetensors.torch import load_file, save_file
        from scripts.fast_rtx5090.surgical_nvfp4_merge import surgical_merge_nvfp4
        from scripts.v3.arch_recipes import (
            export_flex_peft_adapter,
            install_arch_adapter,
            select_arch_modules,
            unwrap_arch_adapter,
        )

        class _FakeQwen4(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                layers = nn.ModuleList()
                for li in range(40):
                    blk = nn.Module()
                    if li % 4 == 3:
                        sa = nn.Module()
                        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                            setattr(sa, p, nn.Linear(16, 16, bias=False))
                        ind = nn.Module()
                        ind.index_qk_proj = nn.Linear(16, 16, bias=False)
                        sa.indexer = ind
                        blk.self_attn = sa
                    else:
                        la = nn.Module()
                        for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                            setattr(la, p, nn.Linear(16, 16, bias=False))
                        blk.linear_attn = la
                    mlp = nn.Module()
                    se = nn.Module()
                    for p in ("gate_proj", "up_proj", "down_proj"):
                        setattr(se, p, nn.Linear(16, 16, bias=False))
                    mlp.shared_expert = se
                    mlp.gate = nn.Linear(16, 8, bias=False)
                    mlp.shared_expert_gate = nn.Linear(16, 1, bias=False)
                    blk.mlp = mlp
                    if li == 1:
                        ple = nn.Module()
                        ple.key_proj = nn.Linear(16, 16, bias=False)
                        ple.ple_embedding = nn.Module()
                        ple.ple_embedding.ngram_embedding = nn.Embedding(32, 16)
                        blk.ple = ple
                    layers.append(blk)
                self.model.language_model.layers = layers

        m = _FakeQwen4()
        lin_n = [n for n, mod in m.named_modules() if isinstance(mod, nn.Linear)]
        all_n = [n for n, _ in m.named_modules()]
        lp, fp = select_arch_modules(lin_n, all_n, "C2_AsymPeak_rsLoRA")
        # Mid-QSA L19 must get r=32; early QSA L3 gets r=8; early shared L0 frozen; late shared L39 gets r=32
        self.assertEqual(lp["model.language_model.layers.19.self_attn.q_proj"][0], 32)
        self.assertEqual(lp["model.language_model.layers.3.self_attn.q_proj"][0], 8)
        self.assertNotIn("model.language_model.layers.0.mlp.shared_expert.gate_proj", lp)
        self.assertEqual(lp["model.language_model.layers.39.mlp.shared_expert.gate_proj"][0], 32)
        self.assertTrue(all("ngram_embedding" not in x[0] for x in fp))

        # Verify install -> export -> surgical_merge_nvfp4 exact rsLoRA scaling on r=32 & r=8!
        lp2, fp2, bk, _ = install_arch_adapter(m, "C2_AsymPeak_rsLoRA", seed=7)
        with torch.no_grad():
            m.model.language_model.layers[19].self_attn.q_proj.lora_B.fill_(0.25)
            m.model.language_model.layers[3].self_attn.q_proj.lora_B.fill_(0.5)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ad_dir = td_p / "adp"
            base_dir = td_p / "base"
            out_dir = td_p / "merged"
            base_dir.mkdir()
            export_flex_peft_adapter(m, lp2, fp2, "C2_AsymPeak_rsLoRA", ad_dir)
            unwrap_arch_adapter(m, lp2, bk)

            w19 = m.model.language_model.layers[19].self_attn.q_proj.weight.detach().to(torch.bfloat16)
            w3 = m.model.language_model.layers[3].self_attn.q_proj.weight.detach().to(torch.bfloat16)
            # Test just those 2 tensors via minimal mock NVFP4 + adapter subset
            sd_full = load_file(str(ad_dir / "adapter_model.safetensors"))
            sd_sub = {k: v for k, v in sd_full.items() if ".layers.19.self_attn.q_proj." in k or ".layers.3.self_attn.q_proj." in k}
            save_file(sd_sub, str(ad_dir / "adapter_model.safetensors"))
            s1 = base_dir / "model-00001-of-00002.safetensors"
            s2 = base_dir / "model-00002-of-00002.safetensors"
            save_file({"model.language_model.layers.0.mlp.experts.0.weight": torch.randint(0, 120, (8, 8), dtype=torch.uint8)}, str(s1))
            save_file({
                "model.language_model.layers.19.self_attn.q_proj.weight": w19,
                "model.language_model.layers.3.self_attn.q_proj.weight": w3,
            }, str(s2))
            (base_dir / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {},
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.0.weight": s1.name,
                    "model.language_model.layers.19.self_attn.q_proj.weight": s2.name,
                    "model.language_model.layers.3.self_attn.q_proj.weight": s2.name,
                },
            }))
            (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
            rep = surgical_merge_nvfp4(base_dir, ad_dir, out_dir, verify_hashes=True)
            self.assertEqual(rep["untouched_shards"], 1)
            self.assertEqual(rep["merged_lora_tensors"], 2)
            merged = load_file(str(out_dir / s2.name))
            a19 = sd_sub["base_model.model.model.language_model.layers.19.self_attn.q_proj.lora_A.weight"].float()
            b19 = sd_sub["base_model.model.model.language_model.layers.19.self_attn.q_proj.lora_B.weight"].float()
            exp19 = (w19.float() + (32.0 / (32.0 ** 0.5)) * (b19 @ a19)).to(torch.bfloat16)
            self.assertTrue(torch.allclose(merged["model.language_model.layers.19.self_attn.q_proj.weight"], exp19, atol=1e-2, rtol=1e-2))

    def test_qwen4_dual_mode_special_think_token_encode_and_decode(self) -> None:
        from scripts.v3.run_ch2_arch_study import decode_strip_thinking, encode_dual_mode_example

        class _MockQwen4Tok:
            eos_token_id = 999
            pad_token_id = 998
            unk_token_id = -1
            special_tokens = {"<think>": 900, "</think>": 901, "<|im_end|>": 999}

            def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="off"):
                return [1, 2, 900] if reasoning_effort != "off" else [1, 2, 900, 901]

            def encode(self, text, add_special_tokens=False):
                return [10 + (ord(c) % 50) for c in text]

            def decode(self, ids, skip_special_tokens=True):
                if skip_special_tokens:
                    ids = [i for i in ids if i < 900]
                return "".join(chr(65 + (i % 26)) for i in ids)

        tok = _MockQwen4Tok()
        row = {"system": "S", "user": "U", "assistant": "OK", "thought": "T", "enable_thinking": True}
        ids, labels = encode_dual_mode_example(tok, row)
        self.assertEqual(ids.count(900), 1)
        self.assertEqual(ids.count(901), 1)
        self.assertEqual(labels[:3], [-100, -100, -100])
        self.assertIn(901, labels[3:])
        decoded = decode_strip_thinking(tok, [11, 12, 901, 20, 21, 999])
        self.assertEqual(decoded, tok.decode([20, 21], skip_special_tokens=True))

    def test_soup_peft_adapters_and_v2_hf_card_generation(self) -> None:
        import json, tempfile
        from safetensors.torch import load_file, save_file
        from scripts.v3.soup_peft_adapters import soup_peft_adapters
        from scripts.v3.build_v2_hf_cards import write_cards

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ad_a, ad_b, ad_soup = root / "a", root / "b", root / "soup"
            for d in (ad_a, ad_b):
                d.mkdir(parents=True, exist_ok=True)
                (d / "adapter_config.json").write_text(json.dumps({
                    "r": 16, "lora_alpha": 16, "use_rslora": True,
                    "rank_pattern": {"layers.19.self_attn.q_proj": 32}, "alpha_pattern": {},
                }))
            torch.manual_seed(7)
            a1 = torch.randn(32, 16, dtype=torch.bfloat16)
            b1 = torch.randn(16, 32, dtype=torch.bfloat16)
            # Small CPO perturbation from a1/b1
            a2 = (a1.float() + 0.02 * torch.randn_like(a1.float())).to(torch.bfloat16)
            b2 = (b1.float() + 0.02 * torch.randn_like(b1.float())).to(torch.bfloat16)
            save_file({"base_model.model.layers.19.self_attn.q_proj.lora_A.weight": a1,
                       "base_model.model.layers.19.self_attn.q_proj.lora_B.weight": b1}, str(ad_a / "adapter_model.safetensors"))
            save_file({"base_model.model.layers.19.self_attn.q_proj.lora_A.weight": a2,
                       "base_model.model.layers.19.self_attn.q_proj.lora_B.weight": b2}, str(ad_b / "adapter_model.safetensors"))

            rep = soup_peft_adapters(ad_a, ad_b, ad_soup, alpha=0.35)
            self.assertGreater(rep["mean_effective_delta_cosine"], 0.999)
            sd_s = load_file(str(ad_soup / "adapter_model.safetensors"))
            exp_a = (0.65 * a1.float() + 0.35 * a2.float()).to(torch.bfloat16)
            self.assertTrue(torch.allclose(sd_s["base_model.model.layers.19.self_attn.q_proj.lora_A.weight"], exp_a))

            # Verify HF compatibility card generation
            g_nv, m_ad, m_nv = root / "g_nv", root / "m_ad", root / "m_nv"
            for d in (g_nv, m_ad, m_nv):
                d.mkdir(parents=True, exist_ok=True)
            dummy_q = {
                "quality": {
                    "gec_12l_test": {"f05": 0.745, "precision": 0.80, "recall": 0.60, "clean_over_edit_rate": 0.04, "exact_match": 0.72},
                    "gec_explained_test": {"corrected_f05": 0.76, "valid_json_rate": 0.96, "clean_over_edit_rate": 0.02},
                    "mt_66p_test": {"all_chrfpp": 62.96, "direct_xy_chrfpp": 61.53, "en_x_chrfpp": 70.39},
                    "retention": {"accuracy": 0.975},
                },
                "speed": {"c1_gec_t0": {"decode_tok_s_weighted": 304.1, "decode_tok_s_p50": 307.2}, "c1_mt_t0": {"decode_tok_s_weighted": 255.0}, "batch": {"c16": {"agg_tok_s": 550.0}}},
                "hardware": {"vram_used_gib": 30.1},
            }
            (root / "win.json").write_text(json.dumps({
                "winner": "EuroGEC_v2_Soup35", "winner_desc": "0.65*SFT + 0.35*PGuard",
                "candidates": [{"name": "EuroGEC_v2_Soup35", "desc": "0.65*SFT+0.35*PGuard", "gec_f05": 0.745, "precision": 0.80, "recall": 0.60, "clean_oe": 0.04, "json_f05": 0.76, "json_valid": 0.96, "retention": 0.975}],
            }))
            (root / "bench.json").write_text(json.dumps(dummy_q))
            (root / "merge.json").write_text(json.dumps({"untouched_shards": 5, "total_shards": 6, "merged_lora_tensors": 160, "merged_replace_tensors": 19, "mean_rel_delta_norm": 0.008}))
            (root / "vote.json").write_text(json.dumps({"greedy": {"f05": 0.745, "clean_over_edit_rate": 0.04}, "vote_n4": {"f05": 0.749, "clean_over_edit_rate": 0.028}}))
            write_cards(
                gec_adapter_dir=ad_soup, gec_nvfp4_dir=g_nv, mt_adapter_dir=m_ad, mt_nvfp4_dir=m_nv,
                gec_winner_json=root / "win.json", gec_bench_nospec=root / "bench.json", gec_bench_mtp3=root / "bench.json",
                gec_merge_json=root / "merge.json", gec_vote_json=root / "vote.json",
                mt_bench_nospec=root / "bench.json", mt_bench_mtp3=root / "bench.json", mt_merge_json=root / "merge.json",
                mt_source_tag="EuroMT-v2 Stage-1 SFT",
            )
            g_nv_md = (g_nv / "README.md").read_text(encoding="utf-8")
            self.assertIn("pipeline_tag: image-text-to-text", g_nv_md)
            self.assertIn("base_model_relation: quantized", g_nv_md)
            self.assertIn("MAX_JOBS=4", g_nv_md)
            self.assertIn("EuroGEC_v2_Soup35", g_nv_md)
            m_ad_md = (m_ad / "README.md").read_text(encoding="utf-8")
            self.assertIn("library_name: peft", m_ad_md)
            self.assertIn("62.96", m_ad_md)

    def test_convert_qwen4_lora_to_gguf_fused_rslora_and_v_reorder(self) -> None:
        import json, struct, tempfile
        from safetensors.torch import save_file
        from scripts.v3.convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ad = root / "adp"
            ad.mkdir()
            # Tiny synthetic Qwen4 dims: num_k=2, num_v=4, head_k=4, head_v=4, idx_q=4*2=8, idx_k=4, d_in=8
            dims = {
                "linear_num_key_heads": 2, "linear_num_value_heads": 4,
                "linear_key_head_dim": 4, "linear_value_head_dim": 4,
                "indexer_n_heads": 2, "indexer_head_dim": 4,
            }
            (ad / "adapter_config.json").write_text(json.dumps({
                "r": 4, "lora_alpha": 16.0, "use_rslora": True,
                "rank_pattern": {"layers.0.linear_attn.in_proj_qkv": 2, "layers.0.linear_attn.in_proj_z": 4},
                "alpha_pattern": {},
            }))
            torch.manual_seed(99)
            sd = {
                # qkv out = 2*4 + 2*4 + 4*4 = 32; z out = 4*4 = 16
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": torch.randn(2, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": torch.randn(32, 2) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_A.weight": torch.randn(4, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_B.weight": torch.randn(16, 4) * 0.1,
                # beta/alpha out = 4 each
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.lora_A.weight": torch.randn(4, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.lora_B.weight": torch.randn(4, 4) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_A.weight": torch.randn(4, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_B.weight": torch.randn(4, 4) * 0.1,
                # out_proj in = 16, out = 8
                "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight": torch.randn(4, 16) * 0.1,
                "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight": torch.randn(8, 4) * 0.1,
                # indexer split: 8 + 4 = 12
                "base_model.model.model.language_model.layers.3.self_attn.indexer.index_qk_proj.lora_A.weight": torch.randn(4, 8) * 0.1,
                "base_model.model.model.language_model.layers.3.self_attn.indexer.index_qk_proj.lora_B.weight": torch.randn(12, 4) * 0.1,
            }
            save_file(sd, str(ad / "adapter_model.safetensors"))
            out_gguf = root / "test_lora.gguf"
            rep = convert_qwen4_peft_to_gguf(ad, out_gguf, outtype="f32", merge_shared_inputs=True, dims=dims)
            self.assertEqual(rep["output_lora_pairs"], 5)  # attn_qkv_gate, ssm_beta_alpha, ssm_out, indexer.q_proj, indexer.k_proj
            self.assertLess(rep["max_abs_delta_err"], 1e-5)
            self.assertGreater(rep["min_delta_cosine"], 0.99999)
            raw = out_gguf.read_bytes()
            self.assertEqual(raw[:4], b"GGUF")
            ver, n_t, n_kv = struct.unpack_from("<IQQ", raw, 4)
            self.assertEqual(ver, 3)
            self.assertEqual(n_t, 10)

    def test_convert_qwen4_lora_to_mlx_transpose_and_rslora_padding(self) -> None:
        import json, tempfile
        from safetensors.torch import load_file, save_file
        from scripts.v3.convert_qwen4_lora_to_mlx import convert_qwen4_peft_to_mlx

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ad, out = root / "adp", root / "mlx"
            ad.mkdir()
            (ad / "adapter_config.json").write_text(json.dumps({
                "r": 4, "lora_alpha": 16.0, "use_rslora": True,
                "rank_pattern": {"layers.11.self_attn.q_proj": 8, "layers.3.self_attn.q_proj": 4},
                "alpha_pattern": {},
            }))
            torch.manual_seed(11)
            a11, b11 = torch.randn(8, 16) * 0.1, torch.randn(32, 8) * 0.1
            a3, b3 = torch.randn(4, 16) * 0.1, torch.randn(32, 4) * 0.1
            save_file({
                "base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight": a11,
                "base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_B.weight": b11,
                "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": a3,
                "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight": b3,
            }, str(ad / "adapter_model.safetensors"))
            rep = convert_qwen4_peft_to_mlx(ad, out, dtype="f32")
            self.assertEqual(rep["target_rank"], 8)
            self.assertEqual(rep["mlx_scale"], 1.0)
            self.assertLess(rep["max_abs_delta_err"], 1e-5)
            self.assertGreater(rep["min_delta_cosine"], 0.99999)
            cfg = json.loads((out / "adapter_config.json").read_text())
            self.assertEqual(cfg["fine_tune_type"], "lora")
            self.assertEqual(cfg["lora_parameters"]["keys"], ["self_attn.q_proj"])
            sd = load_file(str(out / "adapters.safetensors"))
            self.assertEqual(tuple(sd["model.layers.3.self_attn.q_proj.lora_a"].shape), (16, 8))
            self.assertEqual(tuple(sd["model.layers.3.self_attn.q_proj.lora_b"].shape), (8, 32))
            self.assertTrue(torch.allclose(sd["model.layers.3.self_attn.q_proj.lora_a"][:, 4:], torch.zeros(16, 4)))

            # Verify mlx-vlm / oMLX / unsloth Qwen4-35B-A3B-MLX-4bit nested language_model prefix
            out_vlm = root / "mlx_vlm"
            rep_vlm = convert_qwen4_peft_to_mlx(ad, out_vlm, dtype="f32", runtime="mlx-vlm")
            self.assertEqual(rep_vlm["layer_prefix"], "language_model.model.layers")
            sd_vlm = load_file(str(out_vlm / "adapters.safetensors"))
            self.assertIn("language_model.model.layers.3.self_attn.q_proj.lora_a", sd_vlm)
            self.assertIn("language_model.model.layers.11.self_attn.q_proj.lora_b", sd_vlm)
            self.assertLess(rep_vlm["max_abs_delta_err"], 1e-5)


if __name__ == "__main__":
    unittest.main()
