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
def _rollback_rejected_draft(
    prev_pkv: list[tuple[torch.Tensor, torch.Tensor] | None],
    v_pkv: list[tuple[torch.Tensor, torch.Tensor] | None],
    model: torch.nn.Module,
    runtime_loops: int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Exact KV rollback after rejecting draft token d2 in a 2-token `[t1, d2]` verify pass.
    Works bit-exact for BOTH global layers and sliding-window layers (even when past_len > window).
    """
    cfg = model.config
    eff_loops = max(1, int(runtime_loops if runtime_loops is not None else getattr(cfg, "core_loops", 1)))
    c_start = min(getattr(cfg, "core_start", 0), len(model.blocks))
    c_end = min(max(getattr(cfg, "core_end", 0), c_start), len(model.blocks))
    if getattr(cfg, "kv_cache_mode", "per_loop") == "last_loop":
        blk_indices = list(range(len(model.blocks)))
    elif eff_loops > 1 and c_end > c_start:
        blk_indices = list(range(0, c_start)) + list(range(c_start, c_end)) * eff_loops + list(range(c_end, len(model.blocks)))
    else:
        blk_indices = list(range(len(model.blocks)))

    out: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for idx, (p_item, v_item) in enumerate(zip(prev_pkv, v_pkv)):
        if p_item is None or v_item is None:
            out.append(None)
            continue
        # Trailing metadata entries: Engram token history or ("canon_a", [...]) / ("msar", [...])
        if idx >= len(blk_indices):
            if (
                isinstance(p_item, tuple)
                and len(p_item) == 2
                and p_item[0] == "canon_a"
                and isinstance(v_item, tuple)
                and len(v_item) == 2
                and v_item[0] == "canon_a"
            ):
                rolled = []
                for pb, vb in zip(p_item[1], v_item[1]):
                    if pb is None or vb is None:
                        rolled.append(pb)
                    elif vb.shape[1] >= 2:
                        # prev=[..., h_{n-1}], verify=[..., h_{t1}, h_{d2}] -> accept t1, drop d2
                        rolled.append(torch.cat([pb[:, 1:, :], vb[:, -2:-1, :]], dim=1).contiguous())
                    else:
                        rolled.append(pb)
                out.append(("canon_a", rolled))
            else:
                out.append(p_item)
            continue
        blk = model.blocks[blk_indices[idx]]
        w = int(getattr(blk, "sliding_window", 0))
        k_t1 = v_item[0][:, :, -2:-1, :]
        v_t1 = v_item[1][:, :, -2:-1, :]
        k_new = torch.cat([p_item[0], k_t1], dim=2)
        v_new = torch.cat([p_item[1], v_t1], dim=2)
        if w > 0 and k_new.shape[2] > w:
            k_new = k_new[:, :, -w:, :]
            v_new = v_new[:, :, -w:, :]
        out.append((k_new.contiguous(), v_new.contiguous()))
    return out


def _top_p_probs(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.9) -> torch.Tensor:
    """Computes exact target sampling distribution `p = softmax(logits / T)` after top-p nucleus filtering."""
    scaled = logits.float() / max(float(temperature), 1e-5)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        remove = (cdf - sorted_p) >= top_p
        remove[..., 0] = False
        sorted_p = sorted_p.masked_fill(remove, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_p)
    return probs


def _draft_mtp_logits(model: torch.nn.Module, last_h: torch.Tensor, t1_id: int, device: torch.device) -> torch.Tensor:
    t1_t = torch.tensor([[t1_id]], dtype=torch.long, device=device)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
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
    return mtp_logits[0, -1]


def _draft_mtp_token(model: torch.nn.Module, last_h: torch.Tensor, t1_id: int, device: torch.device) -> int:
    return int(torch.argmax(_draft_mtp_logits(model, last_h, t1_id, device)).item())


@torch.no_grad()
def eval_mtp_speculative_greedy(
    model: torch.nn.Module,
    tok: PyMorphBpeTokenizer,
    device: torch.device,
    max_new: int = 80,
    runtime_loops: int | None = None,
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
            out = model(input_ids=inp, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
        pkv = out["past_key_values"]
        nxt = int(torch.argmax(out["logits"][0, -1]).item())
        gen = [nxt]
        while len(gen) < max_new and nxt != tok.EOS:
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=nxt_t, past_key_values=pkv, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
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
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
        pkv = out["past_key_values"]
        last_h = out["hidden_states"][:, -1:, :]
        t1 = int(torch.argmax(out["logits"][0, -1]).item())
        gen = [t1]
        while len(gen) < max_new and t1 != tok.EOS:
            d2 = _draft_mtp_token(model, last_h, t1, device)
            total_drafts += 1

            pair_t = torch.tensor([[t1, d2]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_out = model(input_ids=pair_t, past_key_values=pkv, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
            v_t2 = int(torch.argmax(v_out["logits"][0, 0]).item())
            if v_t2 == d2:
                accepted_drafts += 1
                gen.append(d2)
                pkv = v_out["past_key_values"]
                if d2 == tok.EOS or len(gen) >= max_new:
                    break
                v_t3 = int(torch.argmax(v_out["logits"][0, 1]).item())
                gen.append(v_t3)
                last_h = v_out["hidden_states"][:, 1:2, :]
                t1 = v_t3
            else:
                gen.append(v_t2)
                pkv = _rollback_rejected_draft(pkv, v_out["past_key_values"], model, runtime_loops=runtime_loops)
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


@torch.no_grad()
def eval_mtp_speculative_sampling(
    model: torch.nn.Module,
    tok: PyMorphBpeTokenizer,
    device: torch.device,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_new: int = 80,
    runtime_loops: int | None = None,
    seed: int = 123,
    draft_mode: str = "sampled",
) -> dict[str, Any]:
    """Benchmarks EXACT lossless speculative sampling (temperature + top-p) + zero-cost Risk = 1 - p(u_hat):
      - draft_mode='sampled' (default, Leviathan/Chen): sample u_hat ~ q = top_p(z_mtp/T),
        accept w.p. min(1, p(u_hat) / q(u_hat)), else sample from norm(max(0, p - q)).
      - draft_mode='greedy': u_hat = argmax z_mtp, accept w.p. p(u_hat), else p(y)/(1-p(u_hat)) for y != u_hat.
      - Zero-cost continuous uncertainty metric: Risk(t) = 1 - p(u_hat).
    """
    prompts = [
        "Explain photosynthesis in simple terms:\n",
        "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime.\"\"\"\n",
        "Solve for x: 3x + 7 = 22.\nStep 1:",
    ]

    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(seed)

    # 1. Standard KV-cached sampling
    base_toks, base_sec = 0, 0.0
    for pr in prompts:
        p_ids = [tok.BOS] + tok.encode(pr)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
        pkv = out["past_key_values"]
        p0 = _top_p_probs(out["logits"][0, -1], temperature, top_p)
        nxt = int(torch.multinomial(p0, 1, generator=g_rng).item())
        gen = [nxt]
        while len(gen) < max_new and nxt != tok.EOS:
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=nxt_t, past_key_values=pkv, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
            pkv = out["past_key_values"]
            p_cur = _top_p_probs(out["logits"][0, -1], temperature, top_p)
            nxt = int(torch.multinomial(p_cur, 1, generator=g_rng).item())
            gen.append(nxt)
        torch.cuda.synchronize()
        base_toks += len(gen)
        base_sec += time.perf_counter() - t0

    # 2. Lossless MTP Speculative Sampling + continuous Risk = 1 - p(u_hat)
    g_rng.manual_seed(seed)
    spec_toks, spec_sec = 0, 0.0
    accepted_drafts, total_drafts = 0, 0
    risk_sum = 0.0
    risk_acc_sum, risk_rej_sum = 0.0, 0.0
    ent_list: list[float] = []
    risk_list: list[float] = []
    for pr in prompts:
        p_ids = [tok.BOS] + tok.encode(pr)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
        pkv = out["past_key_values"]
        last_h = out["hidden_states"][:, -1:, :]
        p0 = _top_p_probs(out["logits"][0, -1], temperature, top_p)
        t1 = int(torch.multinomial(p0, 1, generator=g_rng).item())
        gen = [t1]
        while len(gen) < max_new and t1 != tok.EOS:
            q_logits = _draft_mtp_logits(model, last_h, t1, device)
            if draft_mode == "sampled":
                q_dist = _top_p_probs(q_logits, temperature, top_p)
                u_hat = int(torch.multinomial(q_dist, 1, generator=g_rng).item())
            else:
                q_dist = None
                u_hat = int(torch.argmax(q_logits).item())
            total_drafts += 1

            pair_t = torch.tensor([[t1, u_hat]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_out = model(input_ids=pair_t, past_key_values=pkv, use_cache=True, compute_audio=False, num_core_loops=runtime_loops)
            p_t2 = _top_p_probs(v_out["logits"][0, 0], temperature, top_p)
            p_u = float(p_t2[u_hat].item())
            risk = 1.0 - p_u
            risk_sum += risk
            risk_list.append(risk)
            p_nz = p_t2[p_t2 > 0]
            ent_list.append(float(-(p_nz * p_nz.log()).sum().item()))

            if draft_mode == "sampled" and q_dist is not None:
                q_u = max(float(q_dist[u_hat].item()), 1e-12)
                accept_prob = min(1.0, p_u / q_u)
            else:
                accept_prob = p_u

            u_rand = float(torch.rand((), device=device, generator=g_rng).item())
            if u_rand < accept_prob:
                accepted_drafts += 1
                risk_acc_sum += risk
                gen.append(u_hat)
                pkv = v_out["past_key_values"]
                if u_hat == tok.EOS or len(gen) >= max_new:
                    break
                p_t3 = _top_p_probs(v_out["logits"][0, 1], temperature, top_p)
                t3 = int(torch.multinomial(p_t3, 1, generator=g_rng).item())
                gen.append(t3)
                last_h = v_out["hidden_states"][:, 1:2, :]
                t1 = t3
            else:
                risk_rej_sum += risk
                if draft_mode == "sampled" and q_dist is not None:
                    p_res = torch.clamp(p_t2 - q_dist, min=0.0)
                else:
                    p_res = p_t2.clone()
                    p_res[u_hat] = 0.0
                denom = float(p_res.sum().item())
                if denom <= 1e-12:
                    t2 = u_hat
                else:
                    p_res = p_res / denom
                    t2 = int(torch.multinomial(p_res, 1, generator=g_rng).item())
                gen.append(t2)
                pkv = _rollback_rejected_draft(pkv, v_out["past_key_values"], model, runtime_loops=runtime_loops)
                last_h = v_out["hidden_states"][:, 0:1, :]
                t1 = t2
        torch.cuda.synchronize()
        spec_toks += len(gen)
        spec_sec += time.perf_counter() - t0

    acc_rate = accepted_drafts / max(1, total_drafts)
    rej_cnt = max(1, total_drafts - accepted_drafts)
    risk_ent_corr = 0.0
    if len(risk_list) >= 3:
        r_t = torch.tensor(risk_list, dtype=torch.float64)
        e_t = torch.tensor(ent_list, dtype=torch.float64)
        r_std, e_std = float(r_t.std().item()), float(e_t.std().item())
        if r_std > 1e-9 and e_std > 1e-9:
            risk_ent_corr = float(((r_t - r_t.mean()) * (e_t - e_t.mean())).mean().item() / (r_std * e_std))
    return {
        "draft_mode": draft_mode,
        "temp": temperature,
        "top_p": top_p,
        "sample_base_tok_s": round(base_toks / max(base_sec, 1e-4), 1),
        "sample_mtp_spec_tok_s": round(spec_toks / max(spec_sec, 1e-4), 1),
        "sample_spec_speedup": round((spec_toks / max(spec_sec, 1e-4)) / max(1e-4, base_toks / max(base_sec, 1e-4)), 2),
        "sample_accept_pct": round(100.0 * acc_rate, 1),
        "theoretical_ceiling_x": round(1.0 + acc_rate, 2),
        "mean_risk_1_minus_p": round(risk_sum / max(1, total_drafts), 4),
        "risk_on_accept": round(risk_acc_sum / max(1, accepted_drafts), 4),
        "risk_on_reject": round(risk_rej_sum / rej_cnt, 4),
        "risk_entropy_corr": round(risk_ent_corr, 3),
    }


@torch.no_grad()
def eval_long_context_ppl(
    model: torch.nn.Module,
    tok: PyMorphBpeTokenizer,
    val_jsonl: Path,
    device: torch.device,
    seq_len: int = 1024,
    max_seqs: int = 16,
    runtime_loops: int | None = None,
) -> float:
    """Measures held-out PPL on packed long-context sequences (e.g. T=1024) to test SWA vs Global."""
    buf: list[int] = []
    seqs: list[list[int]] = []
    with val_jsonl.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if len(seqs) >= max_seqs:
                break
            text = json.loads(line).get("text", "")
            if not text:
                continue
            buf.extend([tok.BOS] + tok.encode(text) + [tok.EOS])
            while len(buf) >= seq_len + 1 and len(seqs) < max_seqs:
                seqs.append(buf[: seq_len + 1])
                buf = buf[seq_len + 1 :]
    if not seqs:
        return float("nan")
    sw = int(getattr(model.config, "sliding_window", 0))
    nll_sum, tok_cnt = 0.0, 0
    for s in seqs:
        inp = torch.tensor([s[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([s[1:]], dtype=torch.long, device=device)
        g_m, w_m, is_flex = model.build_doc_masks(inp, bos_id=tok.BOS, sliding_window=sw)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                input_ids=inp,
                attn_mask=g_m,
                window_attn_mask=w_m,
                is_flex_mask=is_flex,
                compute_audio=False,
                num_core_loops=runtime_loops,
            )
            loss = F.cross_entropy(out["logits"][0].float(), tgt[0], reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += inp.shape[1]
    return round(math.exp(min(nll_sum / max(1, tok_cnt), 20.0)), 2)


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

    existing = json.loads(args.base_json.read_text(encoding="utf-8-sig")) if args.base_json.is_file() else []
    if args.target:
        targets: list[tuple[str, Path, int | None]] = []
        for spec_str in args.target:
            n, rest = spec_str.split("=", 1)
            loops_ov: int | None = None
            if "::loops=" in rest:
                d_str, lp_str = rest.split("::loops=", 1)
                loops_ov = int(lp_str.strip())
            else:
                d_str = rest
            targets.append((n.strip(), Path(d_str.strip()), loops_ov))
    else:
        targets = [
            ("mini-v5-speed", abl_root / "run_H_v5_speed_attnres", None),
            ("mini-v6-math", abl_root / "run_I_v6_math_synergy", None),
        ]

    new_results: list[dict[str, Any]] = []
    for name, ckpt_dir, loops_ov in targets:
        print(f"\n==================== EVALUATING {name} ====================", flush=True)
        run_meta = json.loads((ckpt_dir / "run_summary.json").read_text(encoding="utf-8-sig"))
        m = load_any_model(ckpt_dir, device)
        if loops_ov is not None:
            m.config.core_loops = loops_ov
        eff_lp = int(getattr(m.config, "core_loops", 1))
        val_loss, val_ppl = eval_val_ppl(m, tok, val_jsonl, device, max_docs=100)
        val1024_ppl = eval_long_context_ppl(m, tok, val_jsonl, device, seq_len=1024, max_seqs=16, runtime_loops=eff_lp)
        arc = eval_arc(m, tok, eval_root / "ai2_arc.jsonl", device, max_q=200)
        mmlu = eval_mmlu_pro(m, tok, eval_root / "mmlu-pro.jsonl", device, max_q=150)
        bbh = eval_conditional_ppl(m, tok, eval_root / "bbh.jsonl", "input", "target", device, max_q=150)
        gsm = eval_conditional_ppl(m, tok, eval_root / "gsm8k.jsonl", "question", "answer", device, max_q=150)
        he = eval_conditional_ppl(m, tok, eval_root / "openai_humaneval.jsonl", "prompt", "canonical_solution", device, max_q=164)
        gen = eval_live_generation(m, tok, device)
        spec_g = eval_mtp_speculative_greedy(m, tok, device, max_new=80, runtime_loops=eff_lp)
        spec_s = eval_mtp_speculative_sampling(m, tok, device, temperature=0.8, top_p=0.9, max_new=80, runtime_loops=eff_lp)

        res = {
            "name": name,
            "params_m": round(run_meta["params"] / 1e6, 2),
            "train_tok_s": run_meta["avg_tok_s"],
            "train_sec": run_meta["elapsed_sec"],
            "runtime_loops": eff_lp,
            "val100_loss": val_loss,
            "val100_ppl": val_ppl,
            "val1024_ppl": val1024_ppl,
            "arc_acc_pct": arc["acc_pct"],
            "mmlu_pro_acc_pct": mmlu["acc_pct"],
            "bbh_ppl": bbh["ppl"],
            "gsm8k_ppl": gsm["ppl"],
            "humaneval_ppl": he["ppl"],
            "infer_tok_s": gen["infer_tok_s"],
            "unique_3gram_pct": gen["unique_3gram_pct"],
            "mtp_spec": spec_g,
            "mtp_spec_sampling": spec_s,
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
