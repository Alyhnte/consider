#!/usr/bin/env python3
"""Tokenizer-Fair 6-Test Place-Value, Carry-Propagation & Internal Digit-Geometry Diagnostic Suite.

Evaluates whether a `consider` checkpoint has genuinely learned decimal place-value structure
(10^0, 10^1, 10^2, 10^3, ...) rather than surface-form memorization or frequent-token guessing.

Works fairly across BOTH multi-digit BPE (`tokenizer.json`) and single-digit `morphbpe-v2`
(`tokenizer_sd.json`) by reporting exact UTF-8 Bits-Per-Byte (BPB), forced-choice log-prob
margins, exact-match string accuracy, and mechanistic embedding/hidden-state probes:

  1. Place-Value Decomposition, Digit Extraction & Zero-Placeholder Composition
     - Decomposition BPB (`7409 = 7000 + 400 + 0 + 9`)
     - Digit-place extraction (`0..9` forced-choice top-1 on ones/tens/hundreds/thousands)
     - Composition BPB + Zero-Placeholder Pairwise Win Rate (`P("4057") > P("457")`)
  2. Magnitude Comparison & Lexicographic Trap (`99 < 100`, `899 < 1001` vs `'9' > '1'`)
     - Same-length internal-digit comparison accuracy & margin
     - Different-length lexicographic trap accuracy & margin
  3. 3-Tier Carry Propagation + OOD 5-Digit Generalization
     - Tier A: No-Carry (3-4 digits)
     - Tier B: Single-Carry (3-4 digits)
     - Tier C: Ripple-Carry (`999 + 1 = 1000`, `1998 + 5 = 2003`)
     - Tier D: OOD 5-Digit Mixed
     - Reports UTF-8 BPB, Greedy EM%, Carry Penalty (`Tier C - Tier A` BPB), and digit-wise top-1
  4. 10^k Power-of-10 Shift Invariance (`48+37=85` -> `480+370=850` -> `4800+3700=8500`, `*10/*100//10`)
     - Directly separates memorization from shift-invariant place-value arithmetic
  5. Counterfactual Single-Digit Perturbation (Paired Flip Accuracy)
     - Perturbs ONLY tens (`+10`) or hundreds (`+100`) in word problems and checks whether
       the model shifts its probability mass from old answer `C` to new answer `C'`
  6. Mechanistic Internal Probes (Zero Extra Training)
     - 6A: Digit embedding (`0..9`) Spearman rank correlation between `|i-j|` and cosine distance
     - 6B: Closed-form Ridge linear probe on hidden states predicting place index (thousands..ones)
           & digit value (`0..9`), plus exact 4-digit token-alignment rate
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consider_hf.modeling_consider import ConsiderForOmniLM, load_consider_lm_safetensors  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Core Scoring & Generation Helpers (Tokenizer-Fair)
# ---------------------------------------------------------------------------

@torch.no_grad()
def conditional_nll(
    model: ConsiderForOmniLM,
    tok: PyMorphBpeTokenizer,
    prompt: str,
    target: str,
    device: torch.device,
) -> tuple[float, int, int]:
    """Computes exact sum NLL (nats), token count, and UTF-8 byte count of `target` given `prompt`."""
    p_ids = [tok.BOS] + tok.encode(prompt)
    t_ids = tok.encode(target)
    if not t_ids:
        return 0.0, 0, 0
    full = p_ids + t_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    use_bf16 = device.type == "cuda"
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(input_ids=inp, compute_audio=False)
        logits = out["logits"][0].float()
    start = len(p_ids) - 1
    end = start + len(t_ids)
    nll = float(F.cross_entropy(logits[start:end], tgt[0, start:end], reduction="sum").item())
    n_bytes = len(target.encode("utf-8"))
    return nll, len(t_ids), n_bytes


@torch.no_grad()
def next_token_logprobs(
    model: ConsiderForOmniLM,
    tok: PyMorphBpeTokenizer,
    prompt: str,
    device: torch.device,
) -> torch.Tensor:
    """Returns FP32 log-softmax over vocabulary for the next token after `prompt`."""
    p_ids = [tok.BOS] + tok.encode(prompt)
    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    use_bf16 = device.type == "cuda"
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(input_ids=inp, compute_audio=False)
        logits = out["logits"][0, -1].float()
    return F.log_softmax(logits, dim=-1)


@torch.no_grad()
def greedy_generate(
    model: ConsiderForOmniLM,
    tok: PyMorphBpeTokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    stop_char: str = "\n",
) -> str:
    """KV-cached O(L) greedy autoregressive decode up to `max_new_tokens` or `stop_char`."""
    ids = [tok.BOS] + tok.encode(prompt)
    use_bf16 = device.type == "cuda"
    gen_ids: list[int] = []
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(input_ids=inp, use_cache=True, compute_audio=False)
    pkv = out["past_key_values"]
    nxt = int(out["logits"][0, -1].argmax(dim=-1).item())
    for step_i in range(max_new_tokens):
        if nxt == tok.EOS:
            break
        gen_ids.append(nxt)
        decoded = tok.decode(gen_ids)
        if stop_char and stop_char in decoded:
            return decoded.split(stop_char, 1)[0].strip()
        if step_i + 1 >= max_new_tokens:
            break
        nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(input_ids=nxt_t, past_key_values=pkv, use_cache=True, compute_audio=False)
        pkv = out["past_key_values"]
        nxt = int(out["logits"][0, -1].argmax(dim=-1).item())
    return tok.decode(gen_ids).strip()


def _bpb(nll_sum: float, byte_sum: int) -> float:
    return round((nll_sum / math.log(2.0)) / max(1, byte_sum), 4)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        # Average tied ranks
        uniq, inv, cnts = np.unique(a, return_inverse=True, return_counts=True)
        if np.any(cnts > 1):
            for idx_u, c in enumerate(cnts):
                if c > 1:
                    mask = inv == idx_u
                    ranks[mask] = ranks[mask].mean()
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Test 1: Place-Value Decomposition, Digit Extraction & Zero-Placeholder Comp
# ---------------------------------------------------------------------------

def run_test1_place_value(
    model: ConsiderForOmniLM, tok: PyMorphBpeTokenizer, device: torch.device, rng: random.Random
) -> dict[str, Any]:
    # 1A. Decomposition (30 4-digit numbers, >= 50% containing zero digits)
    decomp_prefix = (
        "Expand each number by place value:\n"
        "5218 = 5000 + 200 + 10 + 8\n"
        "3046 = 3000 + 0 + 40 + 6\n"
        "8400 = 8000 + 400 + 0 + 0\n"
    )
    decomp_nll, decomp_bytes, decomp_em = 0.0, 0, 0
    nums_1a: list[int] = []
    for i in range(30):
        d3 = rng.randint(1, 9)
        d2 = 0 if i % 3 == 0 else rng.randint(0, 9)
        d1 = 0 if i % 3 == 1 else rng.randint(0, 9)
        d0 = 0 if i % 5 == 0 else rng.randint(1, 9)
        nums_1a.append(d3 * 1000 + d2 * 100 + d1 * 10 + d0)

    for n in nums_1a:
        d3, d2, d1, d0 = n // 1000, (n // 100) % 10, (n // 10) % 10, n % 10
        prompt = f"{decomp_prefix}{n} ="
        target_sp = f" {d3*1000} + {d2*100} + {d1*10} + {d0}"
        nll, _, nb = conditional_nll(model, tok, prompt, target_sp, device)
        decomp_nll += nll
        decomp_bytes += nb
        gen = greedy_generate(model, tok, prompt, max_new_tokens=20, device=device)
        if gen == target_sp.strip():
            decomp_em += 1

    # 1B. Digit-Place Extraction (40 queries: 10 per place, forced-choice over 0..9)
    extract_prefix = (
        "Identify the requested digit:\n"
        "In 5832, the thousands digit is 5.\n"
        "In 4071, the hundreds digit is 0.\n"
        "In 9264, the tens digit is 6.\n"
        "In 1709, the ones digit is 9.\n"
    )
    places = [("thousands", 0), ("hundreds", 1), ("tens", 2), ("ones", 3)]
    extract_correct = 0
    extract_per_place = {p: 0 for p, _ in places}
    extract_nll, extract_bytes = 0.0, 0

    for pname, pidx in places:
        for _ in range(10):
            d3 = rng.randint(1, 9)
            d2, d1, d0 = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)
            digits = [d3, d2, d1, d0]
            num_str = "".join(str(x) for x in digits)
            gold = digits[pidx]
            prompt = f"{extract_prefix}In {num_str}, the {pname} digit is"
            nll, _, nb = conditional_nll(model, tok, prompt, f" {gold}", device)
            extract_nll += nll
            extract_bytes += nb
            scores = [-conditional_nll(model, tok, prompt, f" {d}", device)[0] for d in range(10)]
            pred = int(np.argmax(scores))
            if pred == gold:
                extract_correct += 1
                extract_per_place[pname] += 1

    # 1C. Composition & Zero-Placeholder Trap (`4000 + 50 + 7 = 4057` vs `457`)
    comp_prefix = (
        "Combine the place values into a number:\n"
        "5000 + 200 + 10 + 8 = 5218\n"
        "3000 + 40 + 6 = 3046\n"
        "7000 + 9 = 7009\n"
    )
    comp_nll, comp_bytes, comp_em, zero_wins, zero_margin_sum = 0.0, 0, 0, 0, 0.0
    for i in range(30):
        d3 = rng.randint(1, 9)
        if i % 3 == 0:
            # Missing hundreds: 4057 vs trap 457
            d2, d1, d0 = 0, rng.randint(1, 9), rng.randint(1, 9)
            expr = f"{d3*1000} + {d1*10} + {d0}"
            trap = f"{d3}{d1}{d0}"
        elif i % 3 == 1:
            # Missing tens: 4507 vs trap 457
            d2, d1, d0 = rng.randint(1, 9), 0, rng.randint(1, 9)
            expr = f"{d3*1000} + {d2*100} + {d0}"
            trap = f"{d3}{d2}{d0}"
        else:
            # Missing hundreds & tens: 4007 vs trap 47
            d2, d1, d0 = 0, 0, rng.randint(1, 9)
            expr = f"{d3*1000} + {d0}"
            trap = f"{d3}{d0}"
        gold = f"{d3}{d2}{d1}{d0}"
        prompt = f"{comp_prefix}{expr} ="
        nll_gold, _, nb = conditional_nll(model, tok, prompt, f" {gold}", device)
        nll_trap, _, _ = conditional_nll(model, tok, prompt, f" {trap}", device)
        comp_nll += nll_gold
        comp_bytes += nb
        margin = (-nll_gold) - (-nll_trap)
        zero_margin_sum += margin
        if margin > 0.0:
            zero_wins += 1
        gen = greedy_generate(model, tok, prompt, max_new_tokens=8, device=device)
        if gen == gold:
            comp_em += 1

    return {
        "decomp_bpb": _bpb(decomp_nll, decomp_bytes),
        "decomp_em_pct": round(100.0 * decomp_em / 30.0, 1),
        "digit_extract_acc_pct": round(100.0 * extract_correct / 40.0, 1),
        "digit_extract_bpb": _bpb(extract_nll, extract_bytes),
        "digit_extract_by_place": {k: f"{v}/10" for k, v in extract_per_place.items()},
        "comp_bpb": _bpb(comp_nll, comp_bytes),
        "comp_em_pct": round(100.0 * comp_em / 30.0, 1),
        "zero_placeholder_win_pct": round(100.0 * zero_wins / 30.0, 1),
        "zero_placeholder_margin_nats": round(zero_margin_sum / 30.0, 3),
    }


# ---------------------------------------------------------------------------
# Test 2: Magnitude Comparison & Lexicographic Trap
# ---------------------------------------------------------------------------

def run_test2_magnitude_comparison(
    model: ConsiderForOmniLM, tok: PyMorphBpeTokenizer, device: torch.device, rng: random.Random
) -> dict[str, Any]:
    # Both `a` and `b` MUST appear in causal context BEFORE predicting `>` or `<`!
    prefix = (
        "Compare the two numbers using > or <:\n"
        "14 vs 102 -> <\n"
        "85 vs 9 -> >\n"
        "412 vs 419 -> <\n"
        "730 vs 728 -> >\n"
    )

    def _score_pair(a: int, b: int) -> tuple[bool, float]:
        prompt = f"{prefix}{a} vs {b} ->"
        gold_gt = a > b
        s_gt = -conditional_nll(model, tok, prompt, " >", device)[0]
        s_lt = -conditional_nll(model, tok, prompt, " <", device)[0]
        margin = (s_gt - s_lt) if gold_gt else (s_lt - s_gt)
        return margin > 0.0, margin

    # 40 Same-length pairs (differ in tens/ones/hundreds)
    same_ok, same_margin = 0, 0.0
    for i in range(40):
        base = rng.randint(1000, 8999)
        step = rng.choice([1, 2, 3, 10, 20, 100])
        a, b = (base + step, base) if i % 2 == 0 else (base, base + step)
        ok, m = _score_pair(a, b)
        same_ok += int(ok)
        same_margin += m

    # 40 Lexicographic Trap pairs (shorter number has larger leading digit: 99 vs 100, 899 vs 1002)
    trap_ok, trap_margin = 0, 0.0
    for i in range(40):
        if i % 2 == 0:
            small = rng.randint(60, 99)
            big = rng.randint(100, 299)
        else:
            small = rng.randint(700, 999)
            big = rng.randint(1000, 2999)
        a, b = (small, big) if (i // 2) % 2 == 0 else (big, small)
        ok, m = _score_pair(a, b)
        trap_ok += int(ok)
        trap_margin += m

    return {
        "same_len_acc_pct": round(100.0 * same_ok / 40.0, 1),
        "same_len_margin_nats": round(same_margin / 40.0, 3),
        "lex_trap_acc_pct": round(100.0 * trap_ok / 40.0, 1),
        "lex_trap_margin_nats": round(trap_margin / 40.0, 3),
    }


# ---------------------------------------------------------------------------
# Test 3: 3-Tier Carry Propagation + OOD 5-Digit Generalization
# ---------------------------------------------------------------------------

def run_test3_carry_propagation(
    model: ConsiderForOmniLM, tok: PyMorphBpeTokenizer, device: torch.device, rng: random.Random
) -> dict[str, Any]:
    prefix = (
        "Compute the sum:\n"
        "213 + 142 = 355\n"
        "478 + 151 = 629\n"
        "99 + 1 = 100\n"
    )

    def _gen_no_carry(nd: int) -> tuple[int, int]:
        da = [rng.randint(1, 4)] + [rng.randint(0, 4) for _ in range(nd - 1)]
        db = [rng.randint(1, 9 - da[0])] + [rng.randint(0, 9 - d) for d in da[1:]]
        return int("".join(map(str, da))), int("".join(map(str, db)))

    def _gen_single_carry(nd: int) -> tuple[int, int]:
        da = [rng.randint(1, 4)] + [rng.randint(0, 4) for _ in range(nd - 1)]
        db = [rng.randint(1, 8 - da[0])] + [rng.randint(0, 8 - d) for d in da[1:]]
        pos = rng.randint(1, nd - 1)
        da[pos] = rng.randint(5, 9)
        db[pos] = rng.randint(10 - da[pos], 9)
        return int("".join(map(str, da))), int("".join(map(str, db)))

    def _gen_ripple_carry(nd: int) -> tuple[int, int]:
        # Forces >= 2 consecutive cascading carries (e.g. 1998 + 5, 999 + 7, 4996 + 8)
        lead = rng.randint(0, 8)
        tail = rng.randint(5, 9)
        a_str = (str(lead) if lead > 0 else "") + "9" * (nd - (2 if lead > 0 else 1)) + str(tail)
        a = int(a_str)
        b = rng.randint(10 - tail, 9)
        return a, b

    tiers: dict[str, list[tuple[int, int]]] = {
        "tierA_no_carry_3_4d": [_gen_no_carry(3 if i < 15 else 4) for i in range(30)],
        "tierB_single_carry_3_4d": [_gen_single_carry(3 if i < 15 else 4) for i in range(30)],
        "tierC_ripple_carry_3_4d": [_gen_ripple_carry(3 if i < 15 else 4) for i in range(30)],
        "tierD_ood_5d_mixed": [
            _gen_no_carry(5) if i < 15 else _gen_ripple_carry(5) for i in range(30)
        ],
    }

    digit_tok_ids = [tok.encode(str(d)) for d in range(10)]
    single_tok_digits = all(len(x) == 1 for x in digit_tok_ids)
    out: dict[str, Any] = {}

    for tname, pairs in tiers.items():
        nll_s, byte_s, em_cnt = 0.0, 0, 0
        msb_ok, ones_ok = 0, 0
        for a, b in pairs:
            gold = str(a + b)
            prompt = f"{prefix}{a} + {b} ="
            nll, _, nb = conditional_nll(model, tok, prompt, f" {gold}", device)
            nll_s += nll
            byte_s += nb
            gen = greedy_generate(model, tok, prompt, max_new_tokens=10, device=device)
            if gen == gold:
                em_cnt += 1
            if single_tok_digits:
                # Teacher-forced 0..9 top-1 at MSB (first answer digit) and ONES (last answer digit)
                lp0 = next_token_logprobs(model, tok, prompt + " ", device)
                pred0 = int(np.argmax([float(lp0[digit_tok_ids[d][0]].item()) for d in range(10)]))
                if pred0 == int(gold[0]):
                    msb_ok += 1
                lp_last = next_token_logprobs(model, tok, prompt + " " + gold[:-1], device)
                pred_last = int(np.argmax([float(lp_last[digit_tok_ids[d][0]].item()) for d in range(10)]))
                if pred_last == int(gold[-1]):
                    ones_ok += 1
            else:
                if gen and gen[0] == gold[0]:
                    msb_ok += 1
                if gen and gen[-1] == gold[-1]:
                    ones_ok += 1

        out[tname] = {
            "bpb": _bpb(nll_s, byte_s),
            "em_pct": round(100.0 * em_cnt / len(pairs), 1),
            "msb_digit_acc_pct": round(100.0 * msb_ok / len(pairs), 1),
            "ones_digit_acc_pct": round(100.0 * ones_ok / len(pairs), 1),
        }

    out["carry_penalty_bpb"] = round(
        out["tierC_ripple_carry_3_4d"]["bpb"] - out["tierA_no_carry_3_4d"]["bpb"], 4
    )
    return out


# ---------------------------------------------------------------------------
# Test 4: 10^k Power-of-10 Shift Invariance
# ---------------------------------------------------------------------------

def run_test4_shift_invariance(
    model: ConsiderForOmniLM, tok: PyMorphBpeTokenizer, device: torch.device, rng: random.Random
) -> dict[str, Any]:
    prefix_add = (
        "Compute the sum:\n"
        "24 + 13 = 37\n"
        "240 + 130 = 370\n"
        "2400 + 1300 = 3700\n"
    )
    base_pairs = [(rng.randint(12, 49), rng.randint(11, 49)) for _ in range(30)]
    res_k: dict[str, Any] = {}
    for k in (0, 1, 2):
        mult = 10 ** k
        nll_s, byte_s, em_cnt = 0.0, 0, 0
        for a0, b0 in base_pairs:
            a, b = a0 * mult, b0 * mult
            gold = str(a + b)
            prompt = f"{prefix_add}{a} + {b} ="
            nll, _, nb = conditional_nll(model, tok, prompt, f" {gold}", device)
            nll_s += nll
            byte_s += nb
            if greedy_generate(model, tok, prompt, max_new_tokens=8, device=device) == gold:
                em_cnt += 1
        res_k[f"k{k}_10e{k}"] = {"bpb": _bpb(nll_s, byte_s), "em_pct": round(100.0 * em_cnt / 30.0, 1)}

    # Explicit *10, *100, /10 shift ops
    prefix_sc = (
        "Multiply or divide by powers of 10:\n"
        "27 * 10 = 270\n"
        "27 * 100 = 2700\n"
        "6400 / 10 = 640\n"
    )
    sc_nll, sc_bytes, sc_em = 0.0, 0, 0
    for i in range(30):
        x = rng.randint(11, 98)
        if i % 3 == 0:
            expr, gold = f"{x} * 10", str(x * 10)
        elif i % 3 == 1:
            expr, gold = f"{x} * 100", str(x * 100)
        else:
            expr, gold = f"{x * 100} / 10", str(x * 10)
        prompt = f"{prefix_sc}{expr} ="
        nll, _, nb = conditional_nll(model, tok, prompt, f" {gold}", device)
        sc_nll += nll
        sc_bytes += nb
        if greedy_generate(model, tok, prompt, max_new_tokens=8, device=device) == gold:
            sc_em += 1

    res_k["shift_degradation_k2_minus_k0_bpb"] = round(
        res_k["k2_10e2"]["bpb"] - res_k["k0_10e0"]["bpb"], 4
    )
    res_k["scale_ops_bpb"] = _bpb(sc_nll, sc_bytes)
    res_k["scale_ops_em_pct"] = round(100.0 * sc_em / 30.0, 1)
    return res_k


# ---------------------------------------------------------------------------
# Test 5: Counterfactual Single-Digit Perturbation (Paired Flip Accuracy)
# ---------------------------------------------------------------------------

def run_test5_counterfactual_perturbation(
    model: ConsiderForOmniLM, tok: PyMorphBpeTokenizer, device: torch.device, rng: random.Random
) -> dict[str, Any]:
    prefix = (
        "Solve the word problem:\n"
        "A store has 120 apples and receives 35 more apples. Total apples: 155\n"
        "A library has 410 books and buys 240 more books. Total books: 650\n"
    )
    items = ["apples", "books", "marbles", "pencils", "coins", "boxes", "tickets", "stones"]
    both_ok, orig_ok, pert_ok = 0, 0, 0
    margin_sum = 0.0
    n_pairs = 40

    for i in range(n_pairs):
        item = items[i % len(items)]
        a = rng.randint(110, 780)
        b = rng.randint(15, 190)
        delta = 10 if i % 2 == 0 else 100
        a2 = a + delta
        c1, c2 = str(a + b), str(a2 + b)

        p1 = f"{prefix}A warehouse has {a} {item} and receives {b} more {item}. Total {item}:"
        p2 = f"{prefix}A warehouse has {a2} {item} and receives {b} more {item}. Total {item}:"

        nll_1_c1 = conditional_nll(model, tok, p1, f" {c1}", device)[0]
        nll_1_c2 = conditional_nll(model, tok, p1, f" {c2}", device)[0]
        nll_2_c2 = conditional_nll(model, tok, p2, f" {c2}", device)[0]
        nll_2_c1 = conditional_nll(model, tok, p2, f" {c1}", device)[0]

        m1 = (-nll_1_c1) - (-nll_1_c2)
        m2 = (-nll_2_c2) - (-nll_2_c1)
        margin_sum += 0.5 * (m1 + m2)
        if m1 > 0.0:
            orig_ok += 1
        if m2 > 0.0:
            pert_ok += 1
        if m1 > 0.0 and m2 > 0.0:
            both_ok += 1

    return {
        "paired_flip_acc_pct": round(100.0 * both_ok / n_pairs, 1),
        "orig_pref_acc_pct": round(100.0 * orig_ok / n_pairs, 1),
        "pert_pref_acc_pct": round(100.0 * pert_ok / n_pairs, 1),
        "mean_flip_margin_nats": round(margin_sum / n_pairs, 3),
    }


# ---------------------------------------------------------------------------
# Test 6: Mechanistic Internal Probes (Digit Embedding + Linear Place Probe)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_test6_internal_probes(
    model: ConsiderForOmniLM, tok: PyMorphBpeTokenizer, device: torch.device, rng: random.Random
) -> dict[str, Any]:
    # 6A. Digit Embedding Geometry (0..9)
    emb_w = model.text_embed.weight.detach().float().cpu()
    digit_vecs = []
    for d in range(10):
        ids = tok.encode(str(d))
        v = emb_w[ids].mean(dim=0)
        v = v / (v.norm() + 1e-8)
        digit_vecs.append(v.numpy())
    mat = np.stack(digit_vecs, axis=0)  # [10, d]
    cos_mat = mat @ mat.T

    dists, cos_dists, adj_cos, far_cos = [], [], [], []
    for i in range(10):
        for j in range(i + 1, 10):
            gap = j - i
            dists.append(float(gap))
            cos_dists.append(1.0 - float(cos_mat[i, j]))
            if gap == 1:
                adj_cos.append(float(cos_mat[i, j]))
            elif gap >= 3:
                far_cos.append(float(cos_mat[i, j]))

    emb_spearman = _spearman(np.array(dists), np.array(cos_dists))
    adj_gap = float(np.mean(adj_cos) - np.mean(far_cos))

    # 6B. Token-Alignment Check + Closed-Form Ridge Place/Digit Probe on Final Hidden States
    nums = [rng.randint(1000, 9999) for _ in range(160)]
    aligned_count = 0
    feats: list[np.ndarray] = []
    y_place: list[int] = []
    y_digit: list[int] = []

    use_bf16 = device.type == "cuda"
    for n in nums:
        s = str(n)
        prefix = "The measured value is "
        suffix = " units."
        p_ids = [tok.BOS] + tok.encode(prefix)
        n_ids = tok.encode(s)
        s_ids = tok.encode(suffix)
        if len(n_ids) == 4:
            aligned_count += 1
            full = p_ids + n_ids + s_ids
            inp = torch.tensor([full], dtype=torch.long, device=device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(input_ids=inp, compute_audio=False, return_logits=False)
                h = out["hidden_states"][0].float().cpu().numpy()
            start = len(p_ids)
            for pidx in range(4):
                feats.append(h[start + pidx])
                y_place.append(pidx)
                y_digit.append(int(s[pidx]))

    align_pct = round(100.0 * aligned_count / len(nums), 1)
    probe_res: dict[str, Any] = {
        "digit_emb_spearman_rho": round(emb_spearman, 4),
        "digit_emb_adj_minus_far_cos": round(adj_gap, 4),
        "four_digit_token_alignment_pct": align_pct,
    }

    if aligned_count >= 40:
        x_all = np.stack(feats, axis=0)  # [4*N, d]
        yp = np.array(y_place, dtype=np.int64)
        yd = np.array(y_digit, dtype=np.int64)
        # Split strictly by number (first 75% numbers train, last 25% held-out numbers test)
        n_tr_rows = (aligned_count * 3 // 4) * 4
        x_tr, x_te = x_all[:n_tr_rows], x_all[n_tr_rows:]
        # Standardize with train stats
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = x_tr.std(axis=0, keepdims=True) + 1e-5
        x_tr = (x_tr - mu) / sd
        x_te = (x_te - mu) / sd
        # Add bias column
        x_tr_b = np.concatenate([x_tr, np.ones((len(x_tr), 1), dtype=np.float32)], axis=1)
        x_te_b = np.concatenate([x_te, np.ones((len(x_te), 1), dtype=np.float32)], axis=1)

        def _ridge_acc(y_arr: np.ndarray, n_cls: int, lam: float = 10.0) -> float:
            y_tr, y_te = y_arr[:n_tr_rows], y_arr[n_tr_rows:]
            oh = np.eye(n_cls, dtype=np.float32)[y_tr]
            a_mat = x_tr_b.T @ x_tr_b + lam * np.eye(x_tr_b.shape[1], dtype=np.float32)
            w = np.linalg.solve(a_mat, x_tr_b.T @ oh)
            pred = np.argmax(x_te_b @ w, axis=1)
            return round(100.0 * float((pred == y_te).mean()), 1)

        probe_res["linear_probe_place_acc_pct"] = _ridge_acc(yp, 4)
        probe_res["linear_probe_digit_val_acc_pct"] = _ridge_acc(yd, 10)
    else:
        probe_res["linear_probe_place_acc_pct"] = None
        probe_res["linear_probe_digit_val_acc_pct"] = None
        probe_res["note"] = "Too few 4-digit numbers tokenized as 4 separate digit tokens for per-place probe."

    return probe_res


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def evaluate_checkpoint(
    label: str, ckpt_dir: Path, tok_path: Path, device: torch.device, seed: int = 20261229
) -> dict[str, Any]:
    tok = PyMorphBpeTokenizer(tok_path)
    model = load_consider_lm_safetensors(ckpt_dir).to(device).eval()
    rng = random.Random(seed)
    print(f"\n=== [PLACE-VALUE PROBE] {label} ===", flush=True)
    res = {
        "label": label,
        "checkpoint": str(ckpt_dir),
        "tokenizer": str(tok_path),
        "single_digit_numbers": bool(getattr(tok, "single_digit_numbers", False)),
        "test1_place_value": run_test1_place_value(model, tok, device, rng),
        "test2_magnitude_comparison": run_test2_magnitude_comparison(model, tok, device, rng),
        "test3_carry_propagation": run_test3_carry_propagation(model, tok, device, rng),
        "test4_shift_invariance": run_test4_shift_invariance(model, tok, device, rng),
        "test5_counterfactual_perturbation": run_test5_counterfactual_perturbation(model, tok, device, rng),
        "test6_internal_probes": run_test6_internal_probes(model, tok, device, rng),
    }
    print(json.dumps(res, indent=2), flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="6-Test Tokenizer-Fair Place-Value & Carry Diagnostic Suite")
    ap.add_argument(
        "--target",
        action="append",
        required=True,
        help="Evaluation target in format `label::checkpoint_dir::tokenizer_json` (repeatable)",
    )
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_res: list[dict[str, Any]] = []
    for spec in args.target:
        parts = spec.split("::")
        if len(parts) != 3:
            raise SystemExit(f"Invalid --target `{spec}`; expected `label::checkpoint_dir::tokenizer_json`")
        label, ckpt_s, tok_s = parts
        all_res.append(evaluate_checkpoint(label, Path(ckpt_s), Path(tok_s), device, seed=args.seed))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
        print(f"\n[PLACE-VALUE] Saved full report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
