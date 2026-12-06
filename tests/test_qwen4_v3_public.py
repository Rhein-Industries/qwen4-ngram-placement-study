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


if __name__ == "__main__":
    unittest.main()
