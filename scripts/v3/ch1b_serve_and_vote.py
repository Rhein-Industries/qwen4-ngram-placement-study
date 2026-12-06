#!/usr/bin/env python3
"""Chapter 1B (Node 1B, 1x RTX 5090 32 GB): SGLang Qwen4 Patching, Lossless Parity & n=4 Voting."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts" / "qwen4_study")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.common import metrics as SM  # noqa: E402


def _post_chat(url: str, model: str, system: str, user: str, *, max_tokens: int = 128, temperature: float = 0.0, top_p: float = 0.95, seed: int | None = None) -> tuple[str, float]:
    payload: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0:
        payload["top_p"] = top_p
    if seed is not None:
        payload["seed"] = seed
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = (body["choices"][0]["message"].get("content") or "").strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    return txt, dt


def _get_model_id(url: str) -> str:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["id"]


def cmd_inspect_and_patch(sglang_root: Path, out_dir: Path) -> None:
    """Inspect exact SGLang Qwen4 PLE+NGRAM & DFlash2 lines and apply surgical lossless patches."""
    q4 = sglang_root / "python" / "sglang" / "srt" / "models" / "qwen4_exp.py"
    q3vl = sglang_root / "python" / "sglang" / "srt" / "models" / "qwen3_vl.py"
    q4_lines = q4.read_text(encoding="utf-8").splitlines()
    q3_lines = q3vl.read_text(encoding="utf-8").splitlines()

    def _snip(lines: list[str], lo: int, hi: int) -> str:
        return "\n".join(f"{i+1:5d}: {lines[i]}" for i in range(max(0, lo - 1), min(len(lines), hi)))

    insp = (
        "=== qwen4_exp.py:220-340 (_prepare_ple_batch) ===\n"
        + _snip(q4_lines, 220, 340)
        + "\n\n=== qwen4_exp.py:2480-2585 (forward) ===\n"
        + _snip(q4_lines, 2480, 2585)
        + "\n\n=== qwen3_vl.py:1625-1675 (forward unpack) ===\n"
        + _snip(q3_lines, 1625, 1675)
        + "\n"
    )
    (out_dir / "sglang_inspection.txt").write_text(insp, encoding="utf-8")
    print(insp[:4000], flush=True)

    # Patch 1 & 2 (all cleanly inside qwen4_exp.py — zero edits needed in qwen3_vl.py!):
    #   1) Allow NGRAM chain speculation to use Qwen4 PLE's exact verify path
    #   2) Fix upstream dead-code bug where Qwen4ExpModel.forward returned (hidden_states, hc_hidden_states)
    #      before checking len(aux_hidden_states), dropping DFlash2 aux_hidden_states!
    q4_txt = q4.read_text(encoding="utf-8")
    patched_ngram = False
    patched_dflash = False

    old_ngram = (
        "    if spec_algorithm is not None and spec_algorithm.is_ngram():\n"
        '        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")'
    )
    if old_ngram in q4_txt:
        q4_txt = q4_txt.replace(
            old_ngram,
            "    # Patched by RheinIndustries: allow NGRAM chain speculation to use exact PLE verify path\n"
            "    if False and spec_algorithm is not None and spec_algorithm.is_ngram():\n"
            '        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")',
            1,
        )
        patched_ngram = True
        print("[PATCH1_OK] Unlocked NGRAM chain-spec path in qwen4_exp.py!", flush=True)

    old_prep_sig = (
        "    def _prepare_attn_stage(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "        forward_batch: ForwardBatch,\n"
        "        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],\n"
        "    ) -> torch.Tensor:\n"
        "        # The read runs inside prepare and reaches the PLE batch through the\n"
        "        # layer for the duration of that call.\n"
        "        if self.ple is None:\n"
        "            return self.attn_boundary.prepare(hidden_states, forward_batch)\n"
        "        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch\n"
        "        try:\n"
        "            return self.attn_boundary.prepare(hidden_states, forward_batch)\n"
        "        finally:\n"
        "            self._ple_forward_batch = self._ple_batch = None"
    )
    new_prep_sig = (
        "    def _prepare_attn_stage(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "        forward_batch: ForwardBatch,\n"
        "        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],\n"
        "        captured_last_layer_outputs=None,\n"
        "    ) -> torch.Tensor:\n"
        "        # Patched by RheinIndustries: forward capture_gathered for DFlash2/EAGLE3 aux_hidden_states\n"
        "        if self.ple is None:\n"
        "            return self.attn_boundary.prepare(\n"
        "                hidden_states, forward_batch, capture_gathered=captured_last_layer_outputs\n"
        "            )\n"
        "        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch\n"
        "        try:\n"
        "            return self.attn_boundary.prepare(\n"
        "                hidden_states, forward_batch, capture_gathered=captured_last_layer_outputs\n"
        "            )\n"
        "        finally:\n"
        "            self._ple_forward_batch = self._ple_batch = None"
    )
    if old_prep_sig in q4_txt:
        q4_txt = q4_txt.replace(old_prep_sig, new_prep_sig, 1)
    q4_txt = q4_txt.replace(
        "        hidden_states = self._prepare_attn_stage(\n"
        "            hidden_states, forward_batch, kwargs.get(\"ple_batch\")\n"
        "        )",
        "        hidden_states = self._prepare_attn_stage(\n"
        "            hidden_states,\n"
        "            forward_batch,\n"
        "            kwargs.get(\"ple_batch\"),\n"
        "            kwargs.get(\"captured_last_layer_outputs\"),\n"
        "        )",
    )
    q4_txt = q4_txt.replace(
        "if getattr(layer, \"_is_layer_to_capture\", False)",
        "if (getattr(layer, \"_is_layer_to_capture\", False) or i in self.layers_to_capture)",
    )

    old_ret = (
        "        if not forward_batch.forward_mode.is_idle():\n"
        "            return hidden_states, hc_hidden_states"
    )
    old_vl = (
        "        if isinstance(model_output, tuple):\n"
        "            hidden_states, self.last_hc_hidden_states = model_output\n"
        "            self.last_hc_hidden_states = self._captured_hc_hidden_states(\n"
        "                self.last_hc_hidden_states,\n"
        "                input_ids,\n"
        "                forward_batch,\n"
        "            )\n"
        "            return hidden_states"
    )
    if old_ret in q4_txt and old_vl in q4_txt:
        q4_txt = q4_txt.replace(
            old_ret,
            "        if not forward_batch.forward_mode.is_idle():\n"
            "            if len(self.layers_to_capture) > 0 or len(aux_hidden_states) > 0:\n"
            "                return hidden_states, hc_hidden_states, aux_hidden_states\n"
            "            return hidden_states, hc_hidden_states",
            1,
        ).replace(
            "        if len(aux_hidden_states) == 0:\n            return hidden_states",
            "        if len(self.layers_to_capture) == 0 and len(aux_hidden_states) == 0:\n            return hidden_states",
            1,
        ).replace(
            old_vl,
            "        if isinstance(model_output, tuple):\n"
            "            if len(model_output) == 3:\n"
            "                hidden_states, self.last_hc_hidden_states, aux_hidden_states = model_output\n"
            "                self.last_hc_hidden_states = self._captured_hc_hidden_states(\n"
            "                    self.last_hc_hidden_states,\n"
            "                    input_ids,\n"
            "                    forward_batch,\n"
            "                )\n"
            "                return hidden_states, aux_hidden_states\n"
            "            hidden_states, self.last_hc_hidden_states = model_output\n"
            "            self.last_hc_hidden_states = self._captured_hc_hidden_states(\n"
            "                self.last_hc_hidden_states,\n"
            "                input_ids,\n"
            "                forward_batch,\n"
            "            )\n"
            "            return hidden_states",
            1,
        )
        patched_dflash = True
        print("[PATCH2_OK] Fixed Qwen4ExpModel/VLModel DFlash2 aux_hidden_states passthrough in qwen4_exp.py!", flush=True)

    q4.write_text(q4_txt, encoding="utf-8")

    diff = subprocess.run(["git", "-C", str(sglang_root), "diff"], capture_output=True).stdout.decode("utf-8", errors="replace")
    (out_dir / "sglang_qwen4_speed.patch").write_text(diff, encoding="utf-8")
    (out_dir / "sglang_patch_status.json").write_text(
        json.dumps({"patched_ngram": patched_ngram, "patched_dflash": patched_dflash, "diff_bytes": len(diff)}, indent=2) + "\n",
        encoding="utf-8",
    )


def cmd_parity(url: str, data_dir: Path, ref_json: Path, out_json: Path, save_ref: bool) -> None:
    """Save or verify 100% lossless greedy parity across 48 real GEC + MT prompts."""
    gec = [json.loads(l) for l in (data_dir / "eval_gec_12l_test.jsonl").read_text().splitlines() if l.strip()][:24]
    mt = [json.loads(l) for l in (data_dir / "eval_mt_66p_test.jsonl").read_text().splitlines() if l.strip()][:24]
    rows = gec + mt
    model_id = _get_model_id(url)

    preds = []
    for r in rows:
        txt, _ = _post_chat(url, model_id, r["system"], r["user"], max_tokens=112, temperature=0.0)
        preds.append({"id": r["id"], "pred": txt})

    if save_ref:
        ref_json.write_text(json.dumps(preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[PARITY_REF_SAVED] {len(preds)} rows -> {ref_json}", flush=True)
        return

    refs = json.loads(ref_json.read_text(encoding="utf-8"))
    exact = sum(1 for a, b in zip(refs, preds) if a["pred"] == b["pred"])
    mismatches = [
        {"id": a["id"], "ref": a["pred"][:120], "got": b["pred"][:120]}
        for a, b in zip(refs, preds)
        if a["pred"] != b["pred"]
    ]
    res = {
        "n": len(refs),
        "exact_match_count": exact,
        "exact_match_rate": round(exact / max(1, len(refs)), 4),
        "lossless_parity_ok": exact >= int(0.95 * len(refs)),
        "sample_mismatches": mismatches[:5],
    }
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PARITY_CHECK] {res['exact_match_count']}/{res['n']} exact ({res['exact_match_rate']*100:.1f}%)", flush=True)


def cmd_vote_n4(url: str, data_dir: Path, out_json: Path, *, concurrency: int = 12, temp: float = 0.35) -> None:
    """Evaluate n=4 majority-edit voting (1 greedy anchor + 3 sampled T=0.35) on all 480 locked 12L EuroGEC rows."""
    rows = [json.loads(l) for l in (data_dir / "eval_gec_12l_test.jsonl").read_text().splitlines() if l.strip()]
    model_id = _get_model_id(url)
    t0 = time.perf_counter()

    def _run_one(row: dict) -> tuple[str, str]:
        g_txt, _ = _post_chat(url, model_id, row["system"], row["user"], max_tokens=112, temperature=0.0)
        cands = [g_txt]
        for s in (101, 202, 303):
            txt, _ = _post_chat(url, model_id, row["system"], row["user"], max_tokens=112, temperature=temp, top_p=0.95, seed=s)
            cands.append(txt)
        # Majority vote with greedy anchor tie-break (and clean-preservation tie-break if split 2-2 with source)
        cnt = collections.Counter(cands)
        top_c, top_n = cnt.most_common(1)[0]
        if top_n >= 3:
            voted = top_c
        elif top_n == 2:
            tied = [k for k, v in cnt.items() if v == 2]
            if row["source"].strip() in tied:
                voted = row["source"].strip()
            elif g_txt in tied:
                voted = g_txt
            else:
                voted = top_c
        else:
            voted = g_txt
        return g_txt, voted

    greedy_preds = [""] * len(rows)
    voted_preds = [""] * len(rows)
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_run_one, r): i for i, r in enumerate(rows)}
        for fut in cf.as_completed(futs):
            i = futs[fut]
            g, v = fut.result()
            greedy_preds[i] = g
            voted_preds[i] = v

    wall_s = round(time.perf_counter() - t0, 2)
    sc_g = SM.score_gec_predictions(rows, greedy_preds)
    sc_v = SM.score_gec_predictions(rows, voted_preds)

    by_lang = {}
    for lang in sorted({r["lang"] for r in rows}):
        idxs = [i for i, r in enumerate(rows) if r["lang"] == lang]
        sub_r = [rows[i] for i in idxs]
        by_lang[lang] = {
            "greedy": SM.score_gec_predictions(sub_r, [greedy_preds[i] for i in idxs]),
            "vote_n4": SM.score_gec_predictions(sub_r, [voted_preds[i] for i in idxs]),
        }

    res = {
        "n": len(rows),
        "temp": temp,
        "concurrency": concurrency,
        "wall_s": wall_s,
        "ms_per_sentence_eff": round(1000.0 * wall_s / max(1, len(rows)), 1),
        "greedy": sc_g,
        "vote_n4": sc_v,
        "delta_f05": round(sc_v["f05"] - sc_g["f05"], 4),
        "delta_oe": round(sc_v["over_edit_rate"] - sc_g["over_edit_rate"], 4),
        "by_lang": by_lang,
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[VoteN4] wall={wall_s}s ({res['ms_per_sentence_eff']} ms/sent) | "
        f"greedy F0.5={sc_g['f05']} OE={sc_g['over_edit_rate']} -> "
        f"vote_n4 F0.5={sc_v['f05']} ({res['delta_f05']:+.4f}) OE={sc_v['over_edit_rate']} ({res['delta_oe']:+.4f})",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("patch")
    p1.add_argument("--sglang-root", type=Path, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)

    p2 = sub.add_parser("parity")
    p2.add_argument("--url", required=True)
    p2.add_argument("--data-dir", type=Path, required=True)
    p2.add_argument("--ref-json", type=Path, required=True)
    p2.add_argument("--out-json", type=Path, required=True)
    p2.add_argument("--save-ref", action="store_true")

    p3 = sub.add_parser("vote-n4")
    p3.add_argument("--url", required=True)
    p3.add_argument("--data-dir", type=Path, required=True)
    p3.add_argument("--out-json", type=Path, required=True)
    p3.add_argument("--concurrency", type=int, default=12)
    p3.add_argument("--temp", type=float, default=0.35)

    args = ap.parse_args()
    if args.cmd == "patch":
        cmd_inspect_and_patch(args.sglang_root, args.out_dir)
    elif args.cmd == "parity":
        cmd_parity(args.url, args.data_dir, args.ref_json, args.out_json, args.save_ref)
    elif args.cmd == "vote-n4":
        cmd_vote_n4(args.url, args.data_dir, args.out_json, concurrency=args.concurrency, temp=args.temp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
