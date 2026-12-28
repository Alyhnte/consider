"""Stage-1 statistical evaluator for the strict single-variable 8-arm ablation on v10-rope10k-ssmax.

Evaluates all 3 baseline seeds (42, 1337, 2026) + 8 single-variable arms on identical selection sets:
  - Val48  (packed seq_len=512, 48 chunks, doc_mask)
  - Val100 (single-doc <=512, 100 docs)
  - Val1024 (packed seq_len=1024, 16 chunks, doc_mask)
  - Val2048 (packed seq_len=2048, 24 chunks, doc_mask, 4x extrap)
  - Secondary diagnostics: GSM8K PPL, HumanEval PPL, BBH PPL, Lossless Greedy MTP (3/3 parity)
  - Log telemetry: ar_rms_max, ar_clip_pct (Arm 4), mean tok/s

NEVER touches the sealed Stage-3 blind holdout slices!
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_5models import eval_conditional_ppl, eval_val_ppl  # noqa: E402
from benchmark_v5_v6 import eval_long_context_ppl, eval_mtp_speculative_greedy  # noqa: E402
from consider_hf.modeling_consider import ConsiderForOmniLM, load_consider_lm_safetensors  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from train_slm_v2 import evaluate_val_loss, load_val_sequences  # noqa: E402

SIGMA_FLOOR = 0.03


def parse_train_log(log_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"ar_rms_max": None, "ar_clip_pct_final": None, "ar_clip_pct_mean": None, "tok_s_step400": None}
    if not log_path.is_file():
        return out
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    rms_vals = [float(m) for m in re.findall(r"ar_rms_max=([0-9.]+)", txt)]
    clip_vals = [float(m) for m in re.findall(r"ar_clip=([0-9.]+)%", txt)]
    tps_vals = [float(m.replace(",", "")) for m in re.findall(r"\|\s*([0-9,]+)\s*tok/s", txt)]
    if rms_vals:
        out["ar_rms_max"] = round(max(rms_vals), 2)
        out["ar_rms_final"] = round(rms_vals[-1], 2)
    if clip_vals:
        out["ar_clip_pct_final"] = round(clip_vals[-1], 2)
        out["ar_clip_pct_mean"] = round(sum(clip_vals) / len(clip_vals), 2)
    if tps_vals:
        out["tok_s_step400"] = int(round(tps_vals[-1]))
    return out


@torch.no_grad()
def eval_packed_ppl(
    model: ConsiderForOmniLM,
    seqs: list[list[int]],
    device: torch.device,
    bos_id: int = 1,
) -> float:
    sw = int(getattr(model.config, "sliding_window", 0))
    nll_sum, tok_cnt = 0.0, 0
    for s in seqs:
        inp = torch.tensor([s[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([s[1:]], dtype=torch.long, device=device)
        g, w, is_flex = ConsiderForOmniLM.build_doc_masks(inp, bos_id=bos_id, sliding_window=sw)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(inp, attn_mask=g, window_attn_mask=w, is_flex_mask=is_flex, compute_audio=False)["logits"][0].float()
            nll_sum += float(F.cross_entropy(lg, tgt[0], reduction="sum").item())
        tok_cnt += inp.shape[1]
    return round(math.exp(min(nll_sum / max(1, tok_cnt), 20.0)), 3)


def main() -> None:
    device = torch.device("cuda")
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    tok = PyMorphBpeTokenizer(Path(r"B:\consider_runs_1b\tokenizer.json"))
    val_jsonl = Path(r"B:\consider_data_1b\text\val.jsonl")
    eval_root = Path(r"B:\consider_data_1b\eval")
    abl_root = Path(r"B:\consider_runs_mini\ablation")
    log_dir = abl_root / "v10_8arm_logs"

    # Pre-load exact selection slices (NEVER touching blind holdout!)
    seqs48 = load_val_sequences(tok, val_jsonl, seq_len=512, max_seqs=48)
    seqs2048 = load_val_sequences(tok, val_jsonl, seq_len=2048, max_seqs=24)

    runs: list[tuple[str, str, Path, Path]] = [
        ("base-s42", "baseline", abl_root / "run_V10_rope10k_ssmax", log_dir / "base-s42.log"),
        ("base-s1337", "baseline", abl_root / "run_V10_8arm_base_s1337", log_dir / "base-s1337.log"),
        ("base-s2026", "baseline", abl_root / "run_V10_8arm_base_s2026", log_dir / "base-s2026.log"),
        ("arm1-wsd-linear", "standard", abl_root / "run_V10_8arm_arm1_wsd_linear", log_dir / "arm1-wsd-linear.log"),
        ("arm2-wo002", "standard", abl_root / "run_V10_8arm_arm2_wo002", log_dir / "arm2-wo002.log"),
        ("arm3-canon-a", "standard", abl_root / "run_V10_8arm_arm3_canon_a", log_dir / "arm3-canon-a.log"),
        ("arm4-clamped-norm", "standard", abl_root / "run_V10_8arm_arm4_clamped_norm", log_dir / "arm4-clamped-norm.log"),
        ("arm5-phase-4812", "standard", abl_root / "run_V10_8arm_arm5_phase_4812", log_dir / "arm5-phase-4812.log"),
        ("arm6-activity-periln", "standard", abl_root / "run_V10_8arm_arm6_activity_periln", log_dir / "arm6-activity-periln.log"),
        ("arm7-sink-coscale", "long_context", abl_root / "run_V10_8arm_arm7_sink_coscale", log_dir / "arm7-sink-coscale.log"),
        ("arm8-valres", "standard", abl_root / "run_V10_8arm_arm8_valres", log_dir / "arm8-valres.log"),
    ]

    results: list[dict[str, Any]] = []
    for name, gate, ckpt_dir, log_path in runs:
        if not (ckpt_dir / "model.safetensors").is_file():
            print(f"[SKIP] Missing checkpoint: {ckpt_dir}")
            continue
        print(f"\n=== Evaluating {name} ({ckpt_dir.name}) ===")
        model = load_consider_lm_safetensors(ckpt_dir).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        _, val48 = evaluate_val_loss(model, seqs48, device, use_bf16=True, doc_mask=True)
        _, val100 = eval_val_ppl(model, tok, val_jsonl, device, max_docs=100)
        val1024 = eval_long_context_ppl(model, tok, val_jsonl, device, seq_len=1024, max_seqs=16)
        val2048 = eval_packed_ppl(model, seqs2048, device, bos_id=tok.BOS)
        gsm = eval_conditional_ppl(model, tok, eval_root / "gsm8k_test.jsonl", "question", "answer", device, max_q=150)
        he = eval_conditional_ppl(model, tok, eval_root / "humaneval.jsonl", "prompt", "canonical_solution", device, max_q=164)
        bbh = eval_conditional_ppl(model, tok, eval_root / "bbh.jsonl", "input", "target", device, max_q=150)
        mtp = eval_mtp_speculative_greedy(model, tok, device, max_new=64)

        summary_json = ckpt_dir / "run_summary.json"
        run_sum = json.loads(summary_json.read_text(encoding="utf-8-sig")) if summary_json.is_file() else {}
        log_stats = parse_train_log(log_path)

        rec = {
            "name": name,
            "gate": gate,
            "params_m": round(n_params / 1e6, 2),
            "Val48": round(float(val48), 3),
            "Val100": round(float(val100), 3),
            "Val1024": round(float(val1024), 3),
            "Val2048": round(float(val2048), 3),
            "GSM8K_PPL": gsm["ppl"],
            "HE_PPL": he["ppl"],
            "BBH_PPL": bbh["ppl"],
            "MTP_accept_pct": mtp["accept_rate_pct"],
            "MTP_exact": mtp["exact_match_prompts"],
            "tok_s": log_stats["tok_s_step400"] or run_sum.get("tokens_per_sec"),
            "ar_rms_max": log_stats["ar_rms_max"],
            "ar_clip_pct_mean": log_stats["ar_clip_pct_mean"],
            "ar_clip_pct_final": log_stats["ar_clip_pct_final"],
        }
        print(
            f"  Val48={rec['Val48']:.3f} | Val100={rec['Val100']:.3f} | Val1024={rec['Val1024']:.3f} | "
            f"Val2048={rec['Val2048']:.3f} | GSM8K={rec['GSM8K_PPL']:.2f} | HE={rec['HE_PPL']:.2f} | "
            f"BBH={rec['BBH_PPL']:.2f} | MTP={rec['MTP_exact']} ({rec['MTP_accept_pct']}%) | clip={rec['ar_clip_pct_mean']}"
        )
        results.append(rec)
        del model
        torch.cuda.empty_cache()

    # Compute 3-seed baseline noise floor (mu, sigma, sigma_eff)
    base_rows = [r for r in results if r["gate"] == "baseline"]
    metrics = ["Val48", "Val100", "Val1024", "Val2048"]
    noise_floor: dict[str, dict[str, float]] = {}
    for m in metrics:
        vals = [r[m] for r in base_rows]
        mu = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        sd_eff = max(sd, SIGMA_FLOOR)
        noise_floor[m] = {"mean": round(mu, 4), "std": round(sd, 4), "sigma_eff": round(sd_eff, 4), "values": vals}

    # Evaluate pre-registered Stage-1 gates
    decisions: list[dict[str, Any]] = []
    for r in results:
        if r["gate"] == "baseline":
            continue
        # Positive z = IMPROVEMENT (lower PPL than baseline mean)
        z = {m: round((noise_floor[m]["mean"] - r[m]) / noise_floor[m]["sigma_eff"], 2) for m in metrics}
        d = {m: round(r[m] - noise_floor[m]["mean"], 3) for m in metrics}
        no_reg_std = (z["Val48"] >= -1.0) and (z["Val1024"] >= -1.0) and (z["Val2048"] >= -1.0)
        std_pass = ((z["Val100"] >= 2.0) or (z["Val48"] >= 2.0 and z["Val100"] >= 1.5)) and no_reg_std
        lc_pass = (z["Val2048"] >= 2.0) and (z["Val48"] >= -1.0) and (z["Val100"] >= -1.0) and (z["Val1024"] >= -1.0)
        passed = (std_pass or lc_pass) if r["gate"] == "long_context" else std_pass
        decisions.append({**r, "deltas": d, "z_scores": z, "stage1_pass": passed})

    report = {
        "protocol": "v10-8arm-strict-single-variable-v1",
        "baseline_seeds": base_rows,
        "noise_floor": noise_floor,
        "arms": decisions,
        "stage1_winners": [x["name"] for x in decisions if x["stage1_pass"]],
    }
    out_path = abl_root / "v10_8arm_stage1_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ STAGE-1 NOISE FLOOR (3-SEED BASELINE) ================")
    for m in metrics:
        nf = noise_floor[m]
        print(f"  {m:7s}: mean={nf['mean']:.3f}  std={nf['std']:.3f}  sigma_eff={nf['sigma_eff']:.3f}  raw={nf['values']}")

    print("\n================ STAGE-1 8-ARM SCORECARD ================")
    hdr = f"{'Arm':22s} | {'Val48':>7s} ({'z':>5s}) | {'Val100':>7s} ({'z':>5s}) | {'Val1024':>7s} ({'z':>5s}) | {'Val2048':>7s} ({'z':>5s}) | {'GSM8K':>6s} | {'Pass'}"
    print(hdr)
    print("-" * len(hdr))
    for x in decisions:
        z = x["z_scores"]
        tag = "PASS -> Stage2" if x["stage1_pass"] else "FAIL"
        print(
            f"{x['name']:22s} | {x['Val48']:7.3f} ({z['Val48']:+5.2f}) | {x['Val100']:7.3f} ({z['Val100']:+5.2f}) | "
            f"{x['Val1024']:7.3f} ({z['Val1024']:+5.2f}) | {x['Val2048']:7.3f} ({z['Val2048']:+5.2f}) | {x['GSM8K_PPL']:6.2f} | {tag}"
        )
    print(f"\nStage-1 Winners -> Stage-2 (+2 seeds): {report['stage1_winners']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
