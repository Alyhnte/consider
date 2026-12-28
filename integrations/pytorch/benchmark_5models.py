"""Multi-Stage Real-World Benchmark Suite for Comparing `consider` Mini Architectures
(`mini-v1`, `mini-v2`, `mini-lean`, `mini-v3`, `mini-v4`).

Evaluates every model on identical held-out datasets under identical tokenization & BF16 rules:
- Stage 1: Held-Out General English/Code/Math Perplexity (`val.jsonl`, 100 docs)
- Stage 2: AI2-ARC Science Multiple-Choice 0-shot Accuracy (`ai2_arc.jsonl`, 200 Qs, 4-way, random=25%)
- Stage 3: MMLU-Pro Hard Multiple-Choice 0-shot Accuracy (`mmlu-pro.jsonl`, 150 Qs, 10-way, random=10%)
- Stage 4: Big-Bench Hard (BBH) Conditional Answer PPL (`bbh.jsonl`, 150 Qs)
- Stage 5: GSM8K Math Solution PPL (`gsm8k.jsonl`, 150 Qs) & HumanEval Python Code PPL (`openai_humaneval.jsonl`, 164 Qs)
- Stage 6: Live KV-Cache Generation Speed (`tok/s`), Anti-Repetition (Unique 3-gram %), Training Speed & Peak VRAM
"""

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
from consider_hf import load_consider_lm_safetensors  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from experimental.modeling_consider_v4_dense import load_v4_dense_safetensors  # noqa: E402


def load_any_model(ckpt_dir: Path, device: torch.device) -> torch.nn.Module:
    cfg_raw = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8-sig"))
    if cfg_raw.get("engine") == "v4-pure-dense-allneurons":
        m = load_v4_dense_safetensors(ckpt_dir)
    else:
        m = load_consider_lm_safetensors(ckpt_dir)
    m.use_grad_checkpointing = False
    return m.to(device=device, dtype=torch.bfloat16).eval()


@torch.no_grad()
def conditional_nll(
    model: torch.nn.Module, prompt_ids: list[int], target_ids: list[int], device: torch.device, max_len: int = 512
) -> tuple[float, int]:
    """Computes exact sum NLL ONLY over `target_ids` conditioned on `prompt_ids`."""
    full = prompt_ids + target_ids
    if len(full) > max_len:
        # Preserve target tokens by trimming prompt from the left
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
        out = model(input_ids=inp, compute_audio=False)
    logits = out["logits"][0].float()
    # Target token at index j in `full` is predicted at position j-1 in `logits`
    s_logits = logits[tgt_start - 1 :]
    s_tgt = tgt[0, tgt_start - 1 :]
    nll = F.cross_entropy(s_logits, s_tgt, reduction="sum").item()
    return float(nll), int(s_tgt.numel())


@torch.no_grad()
def eval_val_ppl(model: torch.nn.Module, tok: PyMorphBpeTokenizer, val_path: Path, device: torch.device, max_docs: int = 100) -> tuple[float, float]:
    nll_sum = 0.0
    tok_cnt = 0
    with val_path.open("r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            if idx >= max_docs:
                break
            text = json.loads(line).get("text", "")
            ids = [tok.BOS] + tok.encode(text) + [tok.EOS]
            if len(ids) < 2:
                continue
            seq = ids[:512]
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, compute_audio=False)
            nll = F.cross_entropy(out["logits"][0].float(), tgt[0], reduction="sum").item()
            nll_sum += float(nll)
            tok_cnt += inp.shape[1]
    avg = nll_sum / max(1, tok_cnt)
    return round(avg, 4), round(math.exp(min(avg, 20.0)), 2)


@torch.no_grad()
def eval_arc(model: torch.nn.Module, tok: PyMorphBpeTokenizer, path: Path, device: torch.device, max_q: int = 200) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()][:max_q]
    correct = 0
    total = 0
    for row in rows:
        q = row["question"].strip()
        ch = row["choices"]
        texts, labels = ch["text"], ch["label"]
        ans = str(row["answerKey"]).strip()
        if ans not in labels:
            continue
        gold = labels.index(ans)
        p_ids = [tok.BOS] + tok.encode(f"Question: {q}\nAnswer:")
        best_i = 0
        best_score = float("inf")
        for ci, c_text in enumerate(texts):
            c_ids = tok.encode(" " + str(c_text).strip())
            nll, cnt = conditional_nll(model, p_ids, c_ids, device)
            score = nll / max(1, cnt)
            if score < best_score:
                best_score = score
                best_i = ci
        if best_i == gold:
            correct += 1
        total += 1
    return {"acc_pct": round(100.0 * correct / max(1, total), 2), "correct": correct, "total": total}


@torch.no_grad()
def eval_mmlu_pro(model: torch.nn.Module, tok: PyMorphBpeTokenizer, path: Path, device: torch.device, max_q: int = 150) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()][:max_q]
    correct = 0
    total = 0
    for row in rows:
        q = row["question"].strip()
        opts = row["options"]
        gold = int(row["answer_index"])
        if not (0 <= gold < len(opts)):
            continue
        p_ids = [tok.BOS] + tok.encode(f"Question: {q}\nAnswer:")
        best_i = 0
        best_score = float("inf")
        for ci, opt in enumerate(opts):
            c_ids = tok.encode(" " + str(opt).strip())
            nll, cnt = conditional_nll(model, p_ids, c_ids, device)
            score = nll / max(1, cnt)
            if score < best_score:
                best_score = score
                best_i = ci
        if best_i == gold:
            correct += 1
        total += 1
    return {"acc_pct": round(100.0 * correct / max(1, total), 2), "correct": correct, "total": total}


@torch.no_grad()
def eval_conditional_ppl(
    model: torch.nn.Module, tok: PyMorphBpeTokenizer, path: Path, p_key: str, t_key: str, device: torch.device, max_q: int = 150
) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()][:max_q]
    nll_sum = 0.0
    tok_cnt = 0
    for row in rows:
        p_ids = [tok.BOS] + tok.encode(str(row[p_key]))
        t_ids = tok.encode("\n" + str(row[t_key])) + [tok.EOS]
        nll, cnt = conditional_nll(model, p_ids, t_ids, device)
        nll_sum += nll
        tok_cnt += cnt
    avg = nll_sum / max(1, tok_cnt)
    return {"nll": round(avg, 4), "ppl": round(math.exp(min(avg, 20.0)), 2), "tokens": tok_cnt}


@torch.no_grad()
def eval_live_generation(
    model: torch.nn.Module, tok: PyMorphBpeTokenizer, device: torch.device
) -> dict[str, Any]:
    prompts = [
        "Explain photosynthesis in simple terms:\n",
        "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime.\"\"\"\n",
        "Solve for x: 3x + 7 = 22.\nStep 1:",
    ]
    total_gen = 0
    total_sec = 0.0
    trigram_ratios: list[float] = []
    samples: list[str] = []

    for pr in prompts:
        torch.manual_seed(42)
        p_ids = [tok.BOS] + tok.encode(pr)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, compute_audio=False)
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
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            sorted_p[cdf - sorted_p > 0.9] = 0.0
            sorted_p /= sorted_p.sum()
            nxt = int(sorted_i[torch.multinomial(sorted_p, 1)].item())
            gen_ids.append(nxt)
            recent.append(nxt)
            if nxt == tok.EOS:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=nxt_t, past_key_values=pkv, use_cache=True, compute_audio=False)
            pkv = out["past_key_values"]
            logits = out["logits"][0, -1].float()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total_gen += len(gen_ids)
        total_sec += dt
        if len(gen_ids) >= 3:
            trigrams = [tuple(gen_ids[i : i + 3]) for i in range(len(gen_ids) - 2)]
            trigram_ratios.append(len(set(trigrams)) / len(trigrams))
        samples.append(tok.decode(gen_ids).replace("\n", " ")[:110])

    return {
        "infer_tok_s": round(total_gen / max(total_sec, 1e-4), 1),
        "unique_3gram_pct": round(100.0 * sum(trigram_ratios) / max(1, len(trigram_ratios)), 1),
        "samples": samples,
    }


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

    models = [
        ("mini-v1", abl_root / "run_A_v1_adamw"),
        ("mini-v2", abl_root / "run_B_v2_muon_mhc_cms"),
        ("mini-lean", abl_root / "run_C_lean_muon_swiglu"),
        ("mini-v3", abl_root / "run_D_v3_valres_gate_engram"),
        ("mini-v4", abl_root / "run_E_v4_pure_dense_allneurons"),
    ]

    all_results: list[dict[str, Any]] = []
    for name, ckpt_dir in models:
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

        res = {
            "name": name,
            "params_m": round(run_meta["params"] / 1e6, 2),
            "train_tok_s": run_meta["avg_tok_s"],
            "train_sec": run_meta["elapsed_sec"],
            "val100_loss": val_loss,
            "val100_ppl": val_ppl,
            "arc_acc_pct": arc["acc_pct"],
            "mmlu_pro_acc_pct": mmlu["acc_pct"],
            "bbh_ppl": bbh["ppl"],
            "gsm8k_ppl": gsm["ppl"],
            "humaneval_ppl": he["ppl"],
            "infer_tok_s": gen["infer_tok_s"],
            "unique_3gram_pct": gen["unique_3gram_pct"],
            "samples": gen["samples"],
        }
        all_results.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2), flush=True)
        del m
        torch.cuda.empty_cache()

    out_path = abl_root / "benchmark_5models_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full 5-model benchmark results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
