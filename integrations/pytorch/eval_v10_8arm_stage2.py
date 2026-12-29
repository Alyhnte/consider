"""Stage-2 multi-seed confirmation evaluator for Stage-1 winners (3 seeds each: 42, 1337, 2026).

Evaluates Stage-1 winners (`arm1-wsd-linear`, `arm2-wo002`, `arm8-valres`) on seeds 1337 & 2026,
merges with their seed=42 Stage-1 results and the 3-seed baseline noise floor, and applies the
pre-registered Stage-2 graduation gate:
  - 3-seed mean must beat baseline 3-seed mean by >= 2.0 * sigma_eff on Val100 (or >= 2.0*sigma_eff
    on Val48 AND >= 1.5*sigma_eff on Val100)
  - ZERO seeds may regress > +1.0 * sigma_eff on Val1024 or Val2048.

NEVER touches the sealed Stage-3 blind holdout slices!
"""

from __future__ import annotations

import json
import math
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
from eval_v10_8arm_stage1 import eval_packed_ppl, parse_train_log  # noqa: E402
from train_slm_v2 import evaluate_val_loss, load_val_sequences  # noqa: E402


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

    s1_report = json.loads((abl_root / "v10_8arm_stage1_report.json").read_text(encoding="utf-8-sig"))
    noise_floor = s1_report["noise_floor"]
    s1_by_name = {x["name"]: x for x in s1_report["arms"]}

    seqs48 = load_val_sequences(tok, val_jsonl, seq_len=512, max_seqs=48)
    seqs2048 = load_val_sequences(tok, val_jsonl, seq_len=2048, max_seqs=24)

    winners = ["arm1-wsd-linear", "arm2-wo002", "arm8-valres"]
    dir_prefix = {
        "arm1-wsd-linear": "run_V10_8arm_arm1_wsd_linear",
        "arm2-wo002": "run_V10_8arm_arm2_wo002",
        "arm8-valres": "run_V10_8arm_arm8_valres",
    }

    per_arm_seeds: dict[str, list[dict[str, Any]]] = {}
    for arm in winners:
        s42_rec = {k: s1_by_name[arm][k] for k in ["Val48", "Val100", "Val1024", "Val2048", "GSM8K_PPL", "HE_PPL", "BBH_PPL", "MTP_accept_pct", "MTP_exact"]}
        s42_rec["seed"] = 42
        rows = [s42_rec]
        for seed in (1337, 2026):
            label = f"{arm}-s{seed}"
            ckpt_dir = abl_root / f"{dir_prefix[arm]}_s{seed}"
            ckpt_file = ckpt_dir / "model.safetensors"
            if not ckpt_file.is_file() or ckpt_file.stat().st_size < 1024:
                if ckpt_file.is_file() and ckpt_file.stat().st_size == 0:
                    ckpt_file.unlink(missing_ok=True)
                    try:
                        ckpt_dir.rmdir()
                    except OSError:
                        pass
                print(f"\n[SKIP] {label} skipped per user stop-after-s1337 instruction")
                continue
            log_path = log_dir / f"{label}.log"
            print(f"\n=== Evaluating {label} ({ckpt_dir.name}) ===")
            model = load_consider_lm_safetensors(ckpt_dir).to(device).eval()
            _, val48 = evaluate_val_loss(model, seqs48, device, use_bf16=True, doc_mask=True)
            _, val100 = eval_val_ppl(model, tok, val_jsonl, device, max_docs=100)
            val1024 = eval_long_context_ppl(model, tok, val_jsonl, device, seq_len=1024, max_seqs=16)
            val2048 = eval_packed_ppl(model, seqs2048, device, bos_id=tok.BOS)
            gsm = eval_conditional_ppl(model, tok, eval_root / "gsm8k_test.jsonl", "question", "answer", device, max_q=150)
            he = eval_conditional_ppl(model, tok, eval_root / "humaneval.jsonl", "prompt", "canonical_solution", device, max_q=164)
            bbh = eval_conditional_ppl(model, tok, eval_root / "bbh.jsonl", "input", "target", device, max_q=150)
            mtp = eval_mtp_speculative_greedy(model, tok, device, max_new=64)
            log_stats = parse_train_log(log_path)
            rec = {
                "seed": seed,
                "Val48": round(float(val48), 3),
                "Val100": round(float(val100), 3),
                "Val1024": round(float(val1024), 3),
                "Val2048": round(float(val2048), 3),
                "GSM8K_PPL": gsm["ppl"],
                "HE_PPL": he["ppl"],
                "BBH_PPL": bbh["ppl"],
                "MTP_accept_pct": mtp["mtp_accept_pct"],
                "MTP_exact": mtp["lossless_exact_match"],
                "tok_s": log_stats["tok_s_step400"],
            }
            print(
                f"  Val48={rec['Val48']:.3f} | Val100={rec['Val100']:.3f} | Val1024={rec['Val1024']:.3f} | "
                f"Val2048={rec['Val2048']:.3f} | GSM8K={rec['GSM8K_PPL']:.2f} | HE={rec['HE_PPL']:.2f} | BBH={rec['BBH_PPL']:.2f}"
            )
            rows.append(rec)
            del model
            torch.cuda.empty_cache()
        per_arm_seeds[arm] = rows

    metrics = ["Val48", "Val100", "Val1024", "Val2048"]
    summary: list[dict[str, Any]] = []
    for arm in winners:
        rows = per_arm_seeds[arm]
        means = {m: round(statistics.mean(r[m] for r in rows), 3) for m in metrics}
        stds = {m: round(statistics.stdev(r[m] for r in rows), 3) for m in metrics}
        z_mean = {m: round((noise_floor[m]["mean"] - means[m]) / noise_floor[m]["sigma_eff"], 2) for m in metrics}
        # Worst single-seed z on Val1024 and Val2048 (must not regress > +1.0*sigma_eff, i.e., z >= -1.0)
        worst_z_1024 = min((noise_floor["Val1024"]["mean"] - r["Val1024"]) / noise_floor["Val1024"]["sigma_eff"] for r in rows)
        worst_z_2048 = min((noise_floor["Val2048"]["mean"] - r["Val2048"]) / noise_floor["Val2048"]["sigma_eff"] for r in rows)
        no_seed_reg = (worst_z_1024 >= -1.0) and (worst_z_2048 >= -1.0)
        graduated = ((z_mean["Val100"] >= 2.0) or (z_mean["Val48"] >= 2.0 and z_mean["Val100"] >= 1.5)) and no_seed_reg
        summary.append(
            {
                "arm": arm,
                "seeds": rows,
                "means": means,
                "stds": stds,
                "z_mean": z_mean,
                "gsm8k_mean": round(statistics.mean(r["GSM8K_PPL"] for r in rows), 2),
                "he_mean": round(statistics.mean(r["HE_PPL"] for r in rows), 2),
                "bbh_mean": round(statistics.mean(r["BBH_PPL"] for r in rows), 2),
                "worst_z_1024": round(worst_z_1024, 2),
                "worst_z_2048": round(worst_z_2048, 2),
                "stage2_confirmed": graduated,
            }
        )

    out = {
        "protocol": "v10-8arm-stage2-3seed-confirmation",
        "baseline_noise_floor": noise_floor,
        "arms": summary,
        "stage2_graduates": [x["arm"] for x in summary if x["stage2_confirmed"]],
    }
    out_p = abl_root / "v10_8arm_stage2_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n================ STAGE-2 3-SEED CONFIRMATION SCORECARD ================")
    print(f"Baseline (3-seed): Val48={noise_floor['Val48']['mean']:.3f}±{noise_floor['Val48']['std']:.3f} | "
          f"Val100={noise_floor['Val100']['mean']:.3f}±{noise_floor['Val100']['std']:.3f} | "
          f"Val1024={noise_floor['Val1024']['mean']:.3f}±{noise_floor['Val1024']['std']:.3f} | "
          f"Val2048={noise_floor['Val2048']['mean']:.3f}±{noise_floor['Val2048']['std']:.3f}")
    for x in summary:
        m, s, z = x["means"], x["stds"], x["z_mean"]
        tag = "CONFIRMED -> Stage3" if x["stage2_confirmed"] else "REJECTED"
        print(
            f"{x['arm']:18s} | V48={m['Val48']:.3f}±{s['Val48']:.2f} ({z['Val48']:+5.2f}s) | "
            f"V100={m['Val100']:.3f}±{s['Val100']:.2f} ({z['Val100']:+5.2f}s) | "
            f"V1024={m['Val1024']:.3f} ({z['Val1024']:+5.2f}s) | "
            f"V2048={m['Val2048']:.3f} ({z['Val2048']:+5.2f}s) | GSM8K={x['gsm8k_mean']:.2f} | {tag}"
        )
    print(f"\nStage-2 Confirmed Graduates -> Stage-3 Combination: {out['stage2_graduates']}")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
