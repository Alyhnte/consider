"""Stage-3 Final Decision Evaluator: Opens the PRE-REGISTERED SEALED BLIND HOLDOUT.

Compares 3 contenders on identical seeds (paired s42 & s1337, plus s2026 where available):
  1. `v10-rope10k-ssmax`         (previous #1 champion, 1-sqrt WSD, no V0)
  2. `v10 + arm8-valres`         (Value Residual V0 +13 scalars, 1-sqrt WSD)
  3. `v10 + arm8-valres + wsd_linear` (Combined Stage-2 winners)

Evaluates ONLY ONCE at Stage 3 on the strictly unseen sealed blind holdout splits locked in
`v10_8arm_protocol.json`:
  - Blind_Doc200  : val.jsonl single-doc <=512, docs [500:700]   (selection used [0:100])
  - Blind_512     : val.jsonl packed seq_len=512, chunks [200:350] (selection used [0:48])
  - Blind_1024    : val.jsonl packed seq_len=1024, chunks [100:200] (selection used [0:16])
  - Blind_2048    : val.jsonl packed seq_len=2048, chunks [100:150] (selection used [0:24])
  - Blind_GSM8K   : gsm8k_test.jsonl rows [150:250]               (selection used [0:150])
  - Blind_BBH     : bbh.jsonl rows [150:250]                      (selection used [0:150])
  - Blind_ARC_C   : arc_challenge.jsonl rows [0:200]              (never touched in S1/S2)
  - Blind_MMLUPro : mmlu_pro.jsonl rows [0:150]                   (never touched in S1/S2)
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
from benchmark_5models import conditional_nll, eval_arc, eval_mmlu_pro  # noqa: E402
from benchmark_v5_v6 import eval_mtp_speculative_greedy  # noqa: E402
from consider_hf.modeling_consider import ConsiderForOmniLM, load_consider_lm_safetensors  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from eval_v10_8arm_stage1 import eval_packed_ppl, parse_train_log  # noqa: E402
from train_slm_v2 import load_val_sequences  # noqa: E402


@torch.no_grad()
def eval_doc_slice_ppl(
    model: ConsiderForOmniLM,
    tok: PyMorphBpeTokenizer,
    val_path: Path,
    device: torch.device,
    start_doc: int,
    end_doc: int,
) -> float:
    nll_sum, tok_cnt = 0.0, 0
    with val_path.open("r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            if idx < start_doc:
                continue
            if idx >= end_doc:
                break
            text = json.loads(line).get("text", "")
            ids = [tok.BOS] + tok.encode(text) + [tok.EOS]
            if len(ids) < 2:
                continue
            seq = ids[:512]
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, compute_audio=False)["logits"][0].float()
            nll_sum += float(F.cross_entropy(lg, tgt[0], reduction="sum").item())
            tok_cnt += inp.shape[1]
    return round(math.exp(min(nll_sum / max(1, tok_cnt), 20.0)), 3)


@torch.no_grad()
def eval_cond_slice_ppl(
    model: ConsiderForOmniLM,
    tok: PyMorphBpeTokenizer,
    path: Path,
    p_key: str,
    t_key: str,
    device: torch.device,
    start_row: int,
    end_row: int,
) -> float:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()][start_row:end_row]
    nll_sum, tok_cnt = 0.0, 0
    for row in rows:
        p_ids = [tok.BOS] + tok.encode(str(row[p_key]))
        t_ids = tok.encode("\n" + str(row[t_key])) + [tok.EOS]
        nll, cnt = conditional_nll(model, p_ids, t_ids, device)
        nll_sum += nll
        tok_cnt += cnt
    return round(math.exp(min(nll_sum / max(1, tok_cnt), 20.0)), 2)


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

    # Load ONLY the pre-registered sealed blind holdout slices!
    print("[Stage-3] Loading SEALED BLIND HOLDOUT slices (never touched in Stage 1 or Stage 2)...")
    blind_512 = load_val_sequences(tok, val_jsonl, seq_len=512, max_seqs=350)[200:350]
    blind_1024 = load_val_sequences(tok, val_jsonl, seq_len=1024, max_seqs=200)[100:200]
    blind_2048 = load_val_sequences(tok, val_jsonl, seq_len=2048, max_seqs=150)[100:150]
    assert len(blind_512) == 150 and len(blind_1024) == 100 and len(blind_2048) == 50, (
        len(blind_512), len(blind_1024), len(blind_2048)
    )
    print(f"  -> Blind_Doc200=[500:700], Blind_512={len(blind_512)}, Blind_1024={len(blind_1024)}, Blind_2048={len(blind_2048)}")

    # Contenders (paired s42 + s1337 across all 3; plus s2026 for base & valres)
    contenders: dict[str, list[tuple[int, Path, Path]]] = {
        "v10-base": [
            (42, abl_root / "run_V10_rope10k_ssmax", log_dir / "base-s42.log"),
            (1337, abl_root / "run_V10_8arm_base_s1337", log_dir / "base-s1337.log"),
            (2026, abl_root / "run_V10_8arm_base_s2026", log_dir / "base-s2026.log"),
        ],
        "v10+valres (1-sqrt)": [
            (42, abl_root / "run_V10_8arm_arm8_valres", log_dir / "arm8-valres.log"),
            (1337, abl_root / "run_V10_8arm_arm8_valres_s1337", log_dir / "arm8-valres-s1337.log"),
            (2026, abl_root / "run_V10_8arm_arm8_valres_s2026", log_dir / "arm8-valres-s2026.log"),
        ],
        "v10+valres+wsd_linear": [
            (42, abl_root / "run_V10_8arm_stage3_combo_s42", log_dir / "stage3-combo-s42.log"),
            (1337, abl_root / "run_V10_8arm_stage3_combo_s1337", log_dir / "stage3-combo-s1337.log"),
        ],
    }

    all_rows: dict[str, list[dict[str, Any]]] = {}
    for group_name, entries in contenders.items():
        grp_rows: list[dict[str, Any]] = []
        for seed, ckpt_dir, log_path in entries:
            print(f"\n=== [BLIND EVAL] {group_name} | seed={seed} ({ckpt_dir.name}) ===")
            model = load_consider_lm_safetensors(ckpt_dir).to(device).eval()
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
            log_stats = parse_train_log(log_path)

            rec = {
                "seed": seed,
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
                "tok_s": log_stats["tok_s_step400"],
            }
            print(
                f"  BlindDoc={b_doc:.3f} | B512={b_512:.3f} | B1024={b_1024:.3f} | B2048={b_2048:.3f} | "
                f"BGSM={b_gsm:.2f} | BBBH={b_bbh:.2f} | HE={b_he:.2f} | ARC={b_arc:.1f}% | MMLU={b_mmlu:.1f}% | MTP={rec['MTP_exact']} ({rec['MTP_accept_pct']}%)"
            )
            grp_rows.append(rec)
            del model
            torch.cuda.empty_cache()
        all_rows[group_name] = grp_rows

    # Compute paired (s42, s1337) summaries and 3-seed baseline sigma on blind metrics
    blind_ppl_metrics = ["Blind_Doc200", "Blind_512", "Blind_1024", "Blind_2048", "Blind_GSM8K", "Blind_BBH", "HE_164"]
    acc_metrics = ["ARC_C_acc", "MMLU_Pro_acc"]

    base_3s = all_rows["v10-base"]
    base_sigma = {
        m: round(max(statistics.stdev([r[m] for r in base_3s]), 0.03), 4)
        for m in ["Blind_Doc200", "Blind_512", "Blind_1024", "Blind_2048"]
    }

    def summarize(rows: list[dict[str, Any]], seeds_filter: set[int]) -> dict[str, float]:
        sub = [r for r in rows if r["seed"] in seeds_filter]
        out: dict[str, float] = {}
        for m in blind_ppl_metrics + acc_metrics:
            out[m] = round(statistics.mean(r[m] for r in sub), 3)
        return out

    paired_2s = {g: summarize(rows, {42, 1337}) for g, rows in all_rows.items()}
    full_all = {g: summarize(rows, {42, 1337, 2026}) for g, rows in all_rows.items()}

    # Paired seed-matched deltas (combo - valres) and (winner - base)
    by_seed = {g: {r["seed"]: r for r in rows} for g, rows in all_rows.items()}
    paired_deltas: dict[str, dict[str, list[float]]] = {}
    for pair_label, a_grp, b_grp in [
        ("valres_vs_base", "v10+valres (1-sqrt)", "v10-base"),
        ("combo_vs_base", "v10+valres+wsd_linear", "v10-base"),
        ("combo_vs_valres", "v10+valres+wsd_linear", "v10+valres (1-sqrt)"),
    ]:
        paired_deltas[pair_label] = {}
        for m in ["Blind_Doc200", "Blind_512", "Blind_1024", "Blind_2048", "Blind_GSM8K"]:
            paired_deltas[pair_label][m] = [
                round(by_seed[a_grp][s][m] - by_seed[b_grp][s][m], 3) for s in (42, 1337)
            ]

    # Pick final winner strictly on paired 2-seed blind 4-metric geometric/mean PPL
    def blind_4_mean(d: dict[str, float]) -> float:
        return round((d["Blind_Doc200"] + d["Blind_512"] + d["Blind_1024"] + d["Blind_2048"]) / 4.0, 3)

    scores_4 = {g: blind_4_mean(paired_2s[g]) for g in contenders}
    winner_name = min(scores_4, key=scores_4.get)

    report = {
        "protocol": "v10-8arm-stage3-sealed-blind-holdout",
        "blind_slices": {
            "Blind_Doc200": "val.jsonl single-doc <=512 [500:700]",
            "Blind_512": "val.jsonl packed 512 [200:350]",
            "Blind_1024": "val.jsonl packed 1024 [100:200]",
            "Blind_2048": "val.jsonl packed 2048 [100:150]",
            "Blind_GSM8K": "gsm8k_test.jsonl [150:250]",
            "Blind_BBH": "bbh.jsonl [150:250]",
            "ARC_C": "arc_challenge.jsonl [0:200]",
            "MMLU_Pro": "mmlu_pro.jsonl [0:150]",
        },
        "base_3seed_blind_sigma": base_sigma,
        "raw_by_group": all_rows,
        "paired_2seed_means_s42_s1337": paired_2s,
        "all_available_seed_means": full_all,
        "paired_seed_deltas": paired_deltas,
        "blind_4metric_avg": scores_4,
        "final_blind_winner": winner_name,
    }
    out_p = abl_root / "v10_8arm_stage3_blind_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ STAGE-3 SEALED BLIND HOLDOUT (PAIRED s42 & s1337) ================")
    print(f"Base 3-seed blind sigma: {base_sigma}")
    for g in contenders:
        d = paired_2s[g]
        print(
            f"{g:24s} | Doc200={d['Blind_Doc200']:.3f} | B512={d['Blind_512']:.3f} | "
            f"B1024={d['Blind_1024']:.3f} | B2048={d['Blind_2048']:.3f} | "
            f"BGSM={d['Blind_GSM8K']:.2f} | HE={d['HE_164']:.2f} | ARC={d['ARC_C_acc']:.1f}% | MMLU={d['MMLU_Pro_acc']:.1f}%"
        )
    print("\nPaired seed deltas (negative = better PPL) [s42, s1337]:")
    for k, v in paired_deltas.items():
        print(f"  {k:18s}: {v}")
    print(f"\n>>> FINAL SEALED BLIND HOLDOUT WINNER: {winner_name} (4-metric avg={scores_4[winner_name]:.3f}) <<<")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
