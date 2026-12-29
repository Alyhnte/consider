#!/usr/bin/env python3
"""Head-to-Head 10-Metric Sealed Blind Holdout Evaluator for WSL2 ROCm `v10-final` (163M) vs `v10-si1` (81M).

Uses the EXACT pre-registered sealed blind holdout slices from `eval_v10_8arm_stage3_blind.py`:
  - Blind_Doc200  : val.jsonl single-doc <=512, docs [500:700]
  - Blind_512     : val.jsonl packed seq_len=512, chunks [200:350]
  - Blind_1024    : val.jsonl packed seq_len=1024, chunks [100:200]
  - Blind_2048    : val.jsonl packed seq_len=2048, chunks [100:150]
  - Blind_GSM8K   : gsm8k_test.jsonl rows [150:250]
  - Blind_BBH     : bbh.jsonl rows [150:250]
  - HE_164        : humaneval.jsonl rows [0:164]
  - ARC_C_acc     : arc_challenge.jsonl rows [0:200]
  - MMLU_Pro_acc  : mmlu_pro.jsonl rows [0:150]
  - MTP_exact/acc : lossless greedy MTP self-speculative check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_5models import eval_arc, eval_mmlu_pro  # noqa: E402
from benchmark_v5_v6 import eval_mtp_speculative_greedy  # noqa: E402
from consider_hf.modeling_consider import load_consider_lm_safetensors  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from eval_v10_8arm_stage1 import eval_packed_ppl  # noqa: E402
from eval_v10_8arm_stage3_blind import eval_cond_slice_ppl, eval_doc_slice_ppl  # noqa: E402
from train_slm_v2 import load_val_sequences  # noqa: E402


def parse_wsl_log(log_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"avg_tok_s": None, "elapsed_sec": None, "peak_vram_gb": None, "final_val_ppl": None}
    if not log_path.is_file():
        return out
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    vrams = [float(m.group(1)) for m in re.finditer(r"VRAM=[0-9.]+/([0-9.]+)GB", txt)]
    if vrams:
        out["peak_vram_gb"] = round(max(vrams), 2)
    m = re.search(r"COMPLETE:\s*(\{.*\})", txt)
    if m:
        try:
            d = json.loads(m.group(1))
            out["avg_tok_s"] = round(float(d.get("avg_tok_s", 0.0)), 1)
            out["elapsed_sec"] = round(float(d.get("elapsed_sec", 0.0)), 2)
            out["final_val_ppl"] = round(float(d.get("final_val_ppl", 0.0)), 2)
            out["params"] = int(d.get("params", 0))
        except Exception:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/root/consider_data"))
    ap.add_argument("--run-root", type=Path, default=Path("/root/consider_runs_wsl"))
    ap.add_argument("--win-ref-dir", type=Path, default=Path("/mnt/b/consider_runs_mini/ablation/run_V10_8arm_stage3_combo_s42"))
    ap.add_argument("--win-ref-log", type=Path, default=Path("/mnt/b/consider_runs_mini/ablation/v10_8arm_logs/stage3-combo-s42.log"))
    ap.add_argument("--out-json", type=Path, default=Path("/root/consider_runs_wsl/v10_final_vs_si1_benchmark.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = PyMorphBpeTokenizer(args.data_root / "tokenizer.json")
    val_jsonl = args.data_root / "val.jsonl"
    eval_root = args.data_root / "eval"

    print("[BENCH] Loading pre-registered SEALED BLIND HOLDOUT slices...", flush=True)
    blind_512 = load_val_sequences(tok, val_jsonl, seq_len=512, max_seqs=350)[200:350]
    blind_1024 = load_val_sequences(tok, val_jsonl, seq_len=1024, max_seqs=200)[100:200]
    blind_2048 = load_val_sequences(tok, val_jsonl, seq_len=2048, max_seqs=150)[100:150]
    assert len(blind_512) == 150 and len(blind_1024) == 100 and len(blind_2048) == 50

    models = [
        ("v10-final-win (163M, ref s42)", args.win_ref_dir, args.win_ref_log),
        ("v10-final-wsl (163M, ROCm+Flex+AITER)", args.run_root / "run_v10_final_400_s42", args.run_root / "v10_final_400_s42.log"),
        ("v10-si1-wsl (81M, 20Lx512 ROCm+Flex+AITER)", args.run_root / "run_v10_si1_400_s42", args.run_root / "v10_si1_400_s42.log"),
    ]

    results: list[dict[str, Any]] = []
    for label, ckpt_dir, log_path in models:
        if not (ckpt_dir / "model.safetensors").is_file():
            print(f"[SKIP] Missing checkpoint: {ckpt_dir}", flush=True)
            continue
        print(f"\n=== [BLIND BENCH] {label} ===", flush=True)
        model = load_consider_lm_safetensors(ckpt_dir).to(device).eval()
        total_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
        b_doc = eval_doc_slice_ppl(model, tok, val_jsonl, device, 500, 700)
        b_512 = eval_packed_ppl(model, blind_512, device, bos_id=tok.BOS)
        b_1024 = eval_packed_ppl(model, blind_1024, device, bos_id=tok.BOS)
        b_2048 = eval_packed_ppl(model, blind_2048, device, bos_id=tok.BOS)
        b_gsm = eval_cond_slice_ppl(model, tok, eval_root / "gsm8k_test.jsonl", "question", "answer", device, 150, 250)
        b_bbh = eval_cond_slice_ppl(model, tok, eval_root / "bbh.jsonl", "input", "target", device, 150, 250)
        b_he = eval_cond_slice_ppl(model, tok, eval_root / "humaneval.jsonl", "prompt", "canonical_solution", device, 0, 164)
        b_arc = eval_arc(model, tok, eval_root / "arc_challenge.jsonl", device, max_q=200)["acc_pct"]
        b_mmlu = eval_mmlu_pro(model, tok, eval_root / "mmlu_pro.jsonl", device, max_q=150)["acc_pct"]
        mtp = eval_mtp_speculative_greedy(model, tok, device, max_new=64)
        lstats = parse_wsl_log(log_path)

        rec = {
            "label": label,
            "params_m": round(total_params / 1e6, 2),
            "avg_tok_s": lstats.get("avg_tok_s"),
            "elapsed_sec": lstats.get("elapsed_sec"),
            "peak_vram_gb": lstats.get("peak_vram_gb"),
            "val_ppl_step400": lstats.get("final_val_ppl"),
            "Blind_Doc200": b_doc,
            "Blind_512": b_512,
            "Blind_1024": b_1024,
            "Blind_2048": b_2048,
            "Blind_GSM8K": b_gsm,
            "Blind_BBH": b_bbh,
            "HE_164": b_he,
            "ARC_C_acc": b_arc,
            "MMLU_Pro_acc": b_mmlu,
            "MTP_accept_pct": mtp["mtp_accept_pct"],
            "MTP_exact": mtp["lossless_exact_match"],
        }
        print(json.dumps(rec, indent=2), flush=True)
        results.append(rec)
        del model
        torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[BENCH] Saved full report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
