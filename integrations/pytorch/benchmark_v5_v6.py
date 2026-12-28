"""Benchmarks `mini-v5-speed` & `mini-v6-math` across all 6 real evaluation stages
PLUS Lossless Native MTP Self-Speculative Decoding (`t+1` + `t+2` 2-token verification),
then merges into the complete 11-mode comparison scorecard (`benchmark_all11_results.json`)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_5models import (  # noqa: E402
    eval_arc,
    eval_conditional_ppl,
    eval_live_generation,
    eval_mmlu_pro,
    eval_val_ppl,
    load_any_model,
)
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


@torch.no_grad()
def _truncate_kv_cache(pkv: list[tuple[torch.Tensor, torch.Tensor] | None], keep_len: int) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    out = []
    for item in pkv:
        if item is None:
            out.append(None)
        else:
            out.append((item[0][:, :, :keep_len, :].contiguous(), item[1][:, :, :keep_len, :].contiguous()))
    return out


@torch.no_grad()
def eval_mtp_speculative_greedy(
    model: torch.nn.Module,
    tok: PyMorphBpeTokenizer,
    device: torch.device,
    max_new: int = 80,
) -> dict[str, Any]:
    """Benchmarks exact 100%-lossless greedy decoding: Standard KV-Cache vs Native MTP Self-Speculative."""
    prompts = [
        "Explain photosynthesis in simple terms:\n",
        "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime.\"\"\"\n",
        "Solve for x: 3x + 7 = 22.\nStep 1:",
    ]

    # 1. Baseline greedy KV-cache
    base_toks, base_sec = 0, 0.0
    base_outputs: list[list[int]] = []
    for pr in prompts:
        p_ids = [tok.BOS] + tok.encode(pr)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, compute_audio=False)
        pkv = out["past_key_values"]
        nxt = int(torch.argmax(out["logits"][0, -1]).item())
        gen = [nxt]
        while len(gen) < max_new and nxt != tok.EOS:
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=nxt_t, past_key_values=pkv, use_cache=True, compute_audio=False)
            pkv = out["past_key_values"]
            nxt = int(torch.argmax(out["logits"][0, -1]).item())
            gen.append(nxt)
        torch.cuda.synchronize()
        base_toks += len(gen)
        base_sec += time.perf_counter() - t0
        base_outputs.append(gen)

    # 2. Lossless MTP Self-Speculative greedy (drafts t+2 via MTP head, verifies [t+1, t+2] in 1 forward!)
    spec_toks, spec_sec = 0, 0.0
    accepted_drafts, total_drafts = 0, 0
    exact_matches = 0
    for idx, pr in enumerate(prompts):
        p_ids = [tok.BOS] + tok.encode(pr)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        cur_kv_len = len(p_ids)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, compute_audio=False)
        pkv = out["past_key_values"]
        last_h = out["hidden_states"][:, -1:, :]
        t1 = int(torch.argmax(out["logits"][0, -1]).item())
        gen = [t1]
        while len(gen) < max_new and t1 != tok.EOS:
            # Draft t2 using MTP head from (last_h, embed(t1)) — zero backbone forward!
            t1_t = torch.tensor([[t1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                next_e = model.text_embed(t1_t)
                if getattr(model, "mtp_h_norm", None) is not None:
                    f_m = model.mtp_proj(torch.cat([model.mtp_h_norm(last_h), model.mtp_e_norm(next_e)], dim=-1))
                    mtp_h = model.mtp_norm(f_m + model.mtp_down(F.silu(model.mtp_gate(f_m)) * model.mtp_up(f_m)))
                else:
                    mtp_h = model.mtp_norm(model.mtp_proj(torch.cat([last_h, next_e], dim=-1)))
                mtp_logits = model.lm_head(mtp_h)
                if model.config.logit_softcap > 0.0:
                    cap = model.config.logit_softcap
                    mtp_logits = cap * torch.tanh(mtp_logits / cap)
            d2 = int(torch.argmax(mtp_logits[0, -1]).item())
            total_drafts += 1

            # Verify [t1, d2] in a SINGLE 2-token backbone forward!
            pair_t = torch.tensor([[t1, d2]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_out = model(input_ids=pair_t, past_key_values=pkv, use_cache=True, compute_audio=False)
            v_t2 = int(torch.argmax(v_out["logits"][0, 0]).item())
            if v_t2 == d2:
                # ACCEPTED! Both d2 and bonus token v_t3 are valid!
                accepted_drafts += 1
                gen.append(d2)
                cur_kv_len += 2
                pkv = v_out["past_key_values"]
                if d2 == tok.EOS or len(gen) >= max_new:
                    break
                v_t3 = int(torch.argmax(v_out["logits"][0, 1]).item())
                gen.append(v_t3)
                last_h = v_out["hidden_states"][:, 1:2, :]
                t1 = v_t3
            else:
                # REJECTED: keep exact v_t2, roll back KV cache by 1 token
                gen.append(v_t2)
                cur_kv_len += 1
                pkv = _truncate_kv_cache(v_out["past_key_values"], cur_kv_len)
                last_h = v_out["hidden_states"][:, 0:1, :]
                t1 = v_t2
        torch.cuda.synchronize()
        spec_toks += len(gen)
        spec_sec += time.perf_counter() - t0
        if gen[: len(base_outputs[idx])] == base_outputs[idx][: len(gen)]:
            exact_matches += 1

    return {
        "greedy_base_tok_s": round(base_toks / max(base_sec, 1e-4), 1),
        "greedy_mtp_spec_tok_s": round(spec_toks / max(spec_sec, 1e-4), 1),
        "mtp_spec_speedup": round((spec_toks / max(spec_sec, 1e-4)) / max(1e-4, base_toks / max(base_sec, 1e-4)), 2),
        "mtp_accept_pct": round(100.0 * accepted_drafts / max(1, total_drafts), 1),
        "lossless_exact_match": f"{exact_matches}/{len(prompts)}",
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-json", type=Path, default=Path(r"B:\consider_runs_mini\ablation\benchmark_all9_results.json"))
    parser.add_argument("--out-json", type=Path, default=Path(r"B:\consider_runs_mini\ablation\benchmark_all11_results.json"))
    parser.add_argument("--target", action="append", default=None, help="name=ckpt_dir (repeatable)")
    args = parser.parse_args()

    device = torch.device("cuda")
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    tok = PyMorphBpeTokenizer(Path(r"B:\consider_runs_1b\tokenizer.json"))
    eval_root = Path(r"B:\consider_data_1b\eval")
    val_jsonl = Path(r"B:\consider_data_1b\text\val.jsonl")
    abl_root = Path(r"B:\consider_runs_mini\ablation")

    existing = json.loads(args.base_json.read_text(encoding="utf-8-sig"))
    if args.target:
        targets = []
        for spec_str in args.target:
            n, d = spec_str.split("=", 1)
            targets.append((n.strip(), Path(d.strip())))
    else:
        targets = [
            ("mini-v5-speed", abl_root / "run_H_v5_speed_attnres"),
            ("mini-v6-math", abl_root / "run_I_v6_math_synergy"),
        ]

    new_results: list[dict[str, Any]] = []
    for name, ckpt_dir in targets:
        print(f"\n==================== EVALUATING {name} ====================", flush=True)
        run_meta = json.loads((ckpt_dir / "run_summary.json").read_text(encoding="utf-8-sig"))
        m = load_any_model(ckpt_dir, device)
        val_loss, val_ppl = eval_val_ppl(m, tok, val_jsonl, device, max_docs=100)
        arc = eval_arc(m, tok, eval_root / "ai2_arc.jsonl", device, max_q=200)
        mmlu = eval_mmlu_pro(m, tok, eval_root / "mmlu-pro.jsonl", device, max_q=150)
        bbh = eval_conditional_ppl(m, tok, eval_root / "bbh.jsonl", "input", "target", device, max_q=150)
        gsm = eval_conditional_ppl(m, tok, eval_root / "gsm8k.jsonl", "question", "answer", device, max_q=150)
        he = eval_conditional_ppl(m, tok, eval_root / "openai_humaneval.jsonl", "prompt", "canonical_solution", device, max_q=164)
        gen = eval_live_generation(m, tok, device)
        spec = eval_mtp_speculative_greedy(m, tok, device, max_new=80)

        res = {
            "name": name,
            "params_m": round(run_meta["params"] / 1e6, 2),
            "train_tok_s": run_meta["avg_tok_s"],
            "train_sec": run_meta["elapsed_sec"],
            "runtime_loops": 1,
            "val100_loss": val_loss,
            "val100_ppl": val_ppl,
            "arc_acc_pct": arc["acc_pct"],
            "mmlu_pro_acc_pct": mmlu["acc_pct"],
            "bbh_ppl": bbh["ppl"],
            "gsm8k_ppl": gsm["ppl"],
            "humaneval_ppl": he["ppl"],
            "infer_tok_s": gen["infer_tok_s"],
            "unique_3gram_pct": gen["unique_3gram_pct"],
            "mtp_spec": spec,
            "samples": gen["samples"],
        }
        new_results.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2), flush=True)
        del m
        torch.cuda.empty_cache()

    merged = existing + new_results
    out_path = args.out_json
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved unified {len(merged)}-mode benchmark scorecard -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
