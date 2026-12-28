"""Evaluates runtime-toggleable dual-loop models (`mini-lean-vr` & `mini-v4-plus`)
in BOTH `loops=1` (KAPALI / Fast) and `loops=2` (AÇIK / Deep Thinking) modes,
then merges with the existing 5-model benchmark results into a unified scorecard."""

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
from benchmark_5models import load_any_model  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


@torch.no_grad()
def conditional_nll_loop(
    model: torch.nn.Module,
    prompt_ids: list[int],
    target_ids: list[int],
    device: torch.device,
    num_loops: int,
    max_len: int = 512,
) -> tuple[float, int]:
    full = prompt_ids + target_ids
    if len(full) > max_len:
        keep_p = max(1, max_len - len(target_ids))
        prompt_ids = prompt_ids[-keep_p:]
        full = (prompt_ids + target_ids)[:max_len]
    if len(full) < 2:
        return 0.0, 0
    tgt_start = max(1, len(prompt_ids))
    if tgt_start >= len(full):
        return 0.0, 0

    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=inp, compute_audio=False, num_core_loops=num_loops)
    logits = out["logits"][0].float()
    s_logits = logits[tgt_start - 1 :]
    s_tgt = tgt[0, tgt_start - 1 :]
    nll = F.cross_entropy(s_logits, s_tgt, reduction="sum").item()
    return float(nll), int(s_tgt.numel())


@torch.no_grad()
def eval_model_at_loop(
    label: str,
    ckpt_dir: Path,
    num_loops: int,
    tok: PyMorphBpeTokenizer,
    device: torch.device,
    eval_root: Path,
    val_jsonl: Path,
) -> dict[str, Any]:
    run_meta = json.loads((ckpt_dir / "run_summary.json").read_text(encoding="utf-8-sig"))
    m = load_any_model(ckpt_dir, device)

    # 1. val.jsonl (100 docs)
    nll_sum, tok_cnt = 0.0, 0
    with val_jsonl.open("r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            if idx >= 100:
                break
            ids = [tok.BOS] + tok.encode(json.loads(line).get("text", "")) + [tok.EOS]
            if len(ids) < 2:
                continue
            seq = ids[:512]
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(input_ids=inp, compute_audio=False, num_core_loops=num_loops)
            nll_sum += float(F.cross_entropy(out["logits"][0].float(), tgt[0], reduction="sum").item())
            tok_cnt += inp.shape[1]
    val_loss = round(nll_sum / max(1, tok_cnt), 4)
    val_ppl = round(math.exp(min(val_loss, 20.0)), 2)

    # 2. AI2-ARC (200 Qs)
    arc_rows = [json.loads(l) for l in (eval_root / "ai2_arc.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:200]
    arc_c, arc_t = 0, 0
    for row in arc_rows:
        ch = row["choices"]
        ans = str(row["answerKey"]).strip()
        if ans not in ch["label"]:
            continue
        gold = ch["label"].index(ans)
        p_ids = [tok.BOS] + tok.encode(f"Question: {row['question'].strip()}\nAnswer:")
        scores = []
        for c_text in ch["text"]:
            nll, cnt = conditional_nll_loop(m, p_ids, tok.encode(" " + str(c_text).strip()), device, num_loops)
            scores.append(nll / max(1, cnt))
        if int(min(range(len(scores)), key=lambda i: scores[i])) == gold:
            arc_c += 1
        arc_t += 1

    # 3. MMLU-Pro (150 Qs)
    mmlu_rows = [json.loads(l) for l in (eval_root / "mmlu-pro.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:150]
    mm_c, mm_t = 0, 0
    for row in mmlu_rows:
        opts = row["options"]
        gold = int(row["answer_index"])
        if not (0 <= gold < len(opts)):
            continue
        p_ids = [tok.BOS] + tok.encode(f"Question: {row['question'].strip()}\nAnswer:")
        scores = []
        for opt in opts:
            nll, cnt = conditional_nll_loop(m, p_ids, tok.encode(" " + str(opt).strip()), device, num_loops)
            scores.append(nll / max(1, cnt))
        if int(min(range(len(scores)), key=lambda i: scores[i])) == gold:
            mm_c += 1
        mm_t += 1

    # 4 & 5. BBH, GSM8K, HumanEval conditional PPL
    def cond_ppl(fn: str, pk: str, tk: str, limit: int) -> float:
        rows = [json.loads(l) for l in (eval_root / fn).read_text(encoding="utf-8").splitlines() if l.strip()][:limit]
        ns, tc = 0.0, 0
        for r in rows:
            nll, cnt = conditional_nll_loop(
                m, [tok.BOS] + tok.encode(str(r[pk])), tok.encode("\n" + str(r[tk])) + [tok.EOS], device, num_loops
            )
            ns += nll
            tc += cnt
        return round(math.exp(min(ns / max(1, tc), 20.0)), 2)

    bbh_ppl = cond_ppl("bbh.jsonl", "input", "target", 150)
    gsm_ppl = cond_ppl("gsm8k.jsonl", "question", "answer", 150)
    he_ppl = cond_ppl("openai_humaneval.jsonl", "prompt", "canonical_solution", 164)

    # 6. Live KV-Cache Generation
    prompts = [
        "Explain photosynthesis in simple terms:\n",
        "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime.\"\"\"\n",
        "Solve for x: 3x + 7 = 22.\nStep 1:",
    ]
    total_gen, total_sec = 0, 0.0
    tri_ratios: list[float] = []
    samples: list[str] = []
    for pr in prompts:
        torch.manual_seed(42)
        p_ids = [tok.BOS] + tok.encode(pr)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(input_ids=inp, use_cache=True, compute_audio=False, num_core_loops=num_loops)
        pkv = out["past_key_values"]
        logits = out["logits"][0, -1].float()
        gen_ids: list[int] = []
        recent = list(p_ids[-64:])
        for _ in range(80):
            logits[0] = -1e9
            logits[1] = -1e9
            for tid in set(recent[-48:]):
                logits[tid] = logits[tid] / 1.12 if logits[tid] > 0 else logits[tid] * 1.12
            probs = F.softmax(logits / 0.6, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            sp[cdf - sp > 0.9] = 0.0
            sp /= sp.sum()
            nxt = int(si[torch.multinomial(sp, 1)].item())
            gen_ids.append(nxt)
            recent.append(nxt)
            if nxt == tok.EOS:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(input_ids=nxt_t, past_key_values=pkv, use_cache=True, compute_audio=False, num_core_loops=num_loops)
            pkv = out["past_key_values"]
            logits = out["logits"][0, -1].float()
        torch.cuda.synchronize()
        total_gen += len(gen_ids)
        total_sec += time.perf_counter() - t0
        if len(gen_ids) >= 3:
            tris = [tuple(gen_ids[i : i + 3]) for i in range(len(gen_ids) - 2)]
            tri_ratios.append(len(set(tris)) / len(tris))
        samples.append(tok.decode(gen_ids).replace("\n", " ")[:110])

    res = {
        "name": label,
        "params_m": round(run_meta["params"] / 1e6, 2),
        "train_tok_s": run_meta["avg_tok_s"],
        "train_sec": run_meta["elapsed_sec"],
        "runtime_loops": num_loops,
        "val100_loss": val_loss,
        "val100_ppl": val_ppl,
        "arc_acc_pct": round(100.0 * arc_c / max(1, arc_t), 2),
        "mmlu_pro_acc_pct": round(100.0 * mm_c / max(1, mm_t), 2),
        "bbh_ppl": bbh_ppl,
        "gsm8k_ppl": gsm_ppl,
        "humaneval_ppl": he_ppl,
        "infer_tok_s": round(total_gen / max(total_sec, 1e-4), 1),
        "unique_3gram_pct": round(100.0 * sum(tri_ratios) / max(1, len(tri_ratios)), 1),
        "samples": samples,
    }
    print(f"\n=== {label} ===")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2), flush=True)
    del m
    torch.cuda.empty_cache()
    return res


def main() -> None:
    device = torch.device("cuda")
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    tok = PyMorphBpeTokenizer(Path(r"B:\consider_runs_1b\tokenizer.json"))
    eval_root = Path(r"B:\consider_data_1b\eval")
    val_jsonl = Path(r"B:\consider_data_1b\text\val.jsonl")
    abl_root = Path(r"B:\consider_runs_mini\ablation")

    existing = json.loads((abl_root / "benchmark_5models_results.json").read_text(encoding="utf-8-sig"))
    new_targets = [
        ("mini-lean-vr (Loop=1 OFF)", abl_root / "run_F_lean_vr_dualloop", 1),
        ("mini-lean-vr (Loop=2 ON)", abl_root / "run_F_lean_vr_dualloop", 2),
        ("mini-v4-plus (Loop=1 OFF)", abl_root / "run_G_v4_plus_dualloop", 1),
        ("mini-v4-plus (Loop=2 ON)", abl_root / "run_G_v4_plus_dualloop", 2),
    ]
    new_results = [
        eval_model_at_loop(lbl, d, lp, tok, device, eval_root, val_jsonl)
        for lbl, d, lp in new_targets
    ]
    merged = existing + new_results
    out_path = abl_root / "benchmark_all9_results.json"
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved unified 9-mode benchmark scorecard -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
