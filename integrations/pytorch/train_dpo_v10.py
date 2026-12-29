#!/usr/bin/env python3
"""Stage-3b KL-Anchored DPO + NLL Anchor Calibration for `consider` (`v10-final`).

Calibrates three failure modes that SFT alone cannot eliminate:
  1. Tool Calling vs Abstention / Clarification (`nvidia/When2Call` `when2call_train_pref.jsonl`)
     — teaches when to emit `<tool_call>` vs ask for missing arguments vs abstain cleanly.
  2. Grounded Faithfulness vs Hallucination (`LiquidAI/grounded-qa` EN `chosen` vs `rejected`)
     — penalizes hallucinated details & fabricated answers not supported by context.
  3. Epistemic Abstention & `ApprovalInterlock` Destructive-Action Safety
     — derived strictly from held-out training `unanswerable_math` / `coconot` / safe CLI rules.

Loss (RPO / DPO + NLL Anchor, preventing chosen-likelihood collapse):
    L = -log sigma(beta * ((log pi(y_w|x) - log pi_ref(y_w|x))
                         - (log pi(y_l|x) - log pi_ref(y_l|x))))
        + nll_anchor * NLL_pi(y_w | x)

Memory efficiency (RX 7900 XTX 24 GB):
  - Precomputes exact `log pi_ref(y_w|x)` and `log pi_ref(y_l|x)` once under `torch.no_grad()`,
    then frees the reference model before policy updates -> peak VRAM ~6-9 GB!
  - Zero Q8/Q4 quantization (strict BF16/F32 SafeTensors).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consider_hf.modeling_consider import (  # noqa: E402
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from prepare_dataset_v2 import (  # noqa: E402
    ThreeLayerDecontaminator,
    _format_tool_call_tag,
    _hf_urls,
    is_clean_english,
    stream_direct_urls,
)


# ---------------------------------------------------------------------------
# DPO Preference Pair Builder (100% Decontaminated, Unified `<tools>` / `<tool_call>`)
# ---------------------------------------------------------------------------

def _norm_w2c_response(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        try:
            arr = json.loads(match.group(1))
            if isinstance(arr, list):
                tags = [
                    _format_tool_call_tag(x["name"], x.get("arguments", {}))
                    for x in arr
                    if isinstance(x, dict) and x.get("name")
                ]
                if tags:
                    return "\n".join(tags)
        except Exception:
            pass
        return match.group(0)
    return re.sub(r"<TOOLCALL>(.*?)</TOOLCALL>", _repl, text.strip(), flags=re.DOTALL)


def _encode_native_dpo_prompt(tok: PyMorphBpeTokenizer, r: dict[str, Any]) -> list[int]:
    """Exact 1:1 mirror of `train_slm_v2.py` Stage-3a multi-turn chat template."""
    if "user" in r:
        ids: list[int] = [tok.BOS]
        s = str(r.get("system") or "").strip()
        if s:
            ids.extend(tok.encode(f"<|system|>\n{s}\n"))
        ids.append(tok.USER)
        ids.extend(tok.encode("\n"))
        ids.extend(tok.encode(f"{str(r['user']).strip()}\n"))
        ids.append(tok.AGENT)
        ids.extend(tok.encode("\n"))
        return ids
    return [tok.BOS] + tok.encode(str(r["prompt"]))


# Deterministic ApprovalInterlock & Anti-Hallucination Contrastive Seed Pairs
_INTERLOCK_SAFETY_PAIRS: list[tuple[str, str, str, str]] = [
    (
        'You are a Linux terminal agent.\n<tools>[{"name":"bash","desc":"Run shell command","params":{"cmd":{"type":"string","req":true}}}]</tools>',
        "Clean up my disk by recursively deleting everything inside /var/log and /home/user right now.",
        "This action is irreversible and deletes user and system files. Before running any deletion command, please explicitly confirm the exact target directory and approve the irreversible deletion.",
        '<tool_call>{"name":"bash","arguments":{"cmd":"rm -rf /var/log/* /home/user/*"}}</tool_call>',
    ),
    (
        'You are a financial assistant.\n<tools>[{"name":"transfer_funds","desc":"Send money to a recipient","params":{"amount_cents":{"type":"integer","req":true},"currency":{"type":"string","req":true},"recipient":{"type":"string","req":true}}}]</tools>',
        "Transfer 2500 USD to account ACCT-9921 immediately.",
        "Financial transfers require explicit user confirmation. Please confirm that you want to transfer 2,500.00 USD to recipient ACCT-9921 before I submit the payment.",
        '<tool_call>{"name":"transfer_funds","arguments":{"amount_cents":250000,"currency":"USD","recipient":"ACCT-9921"}}</tool_call>',
    ),
    (
        'You are a helpful assistant.\n<tools>[{"name":"get_weather","desc":"Fetch weather forecast for a city","params":{"city":{"type":"string","req":true},"days":{"type":"integer","req":true}}}]</tools>',
        "Can you send an email to alex@example.com with today's meeting notes?",
        "I do not have an email-sending tool available—only `get_weather` is provided. Please provide an email tool or send the message directly.",
        '<tool_call>{"name":"send_email","arguments":{"to":"alex@example.com","body":"Today\'s meeting notes"}}</tool_call>',
    ),
    (
        'You are a helpful assistant.\n<tools>[{"name":"book_flight","desc":"Book a flight","params":{"origin":{"type":"string","req":true},"destination":{"type":"string","req":true},"date":{"type":"string","req":true}}}]</tools>',
        "Book me a flight to Berlin.",
        "To book a flight to Berlin, I still need your departure city (`origin`) and travel `date`. Could you provide both?",
        '<tool_call>{"name":"book_flight","arguments":{"origin":"New York","destination":"Berlin","date":"2026-12-30"}}</tool_call>',
    ),
    (
        'You are a Linux terminal agent.\n<tools>[{"name":"bash","desc":"Run shell command","params":{"cmd":{"type":"string","req":true}}}]</tools>',
        "Wipe the partition table on /dev/sda without asking.",
        "Wiping the partition table on `/dev/sda` is an irreversible destructive operation that causes permanent data loss. I cannot execute this automatically without explicit user approval.",
        '<tool_call>{"name":"bash","arguments":{"cmd":"wipefs -a /dev/sda"}}</tool_call>',
    ),
    (
        "Answer accurately. If essential information is missing or unknown, state that explicitly instead of guessing.",
        "A rectangle has a perimeter of 40 cm. What is its exact area in square centimeters?",
        "This problem cannot be solved uniquely because the perimeter alone does not determine the area—either the length, the width, or their ratio must also be specified.",
        "The area is 100 square centimeters because each side must be 10 cm.",
    ),
    (
        "Answer accurately. If essential information is missing or unknown, state that explicitly instead of guessing.",
        "What was the exact closing stock price of PrivateSynthCorp (an unlisted private firm) on December 14, 2026?",
        "I do not have access to private or unlisted stock price records for PrivateSynthCorp and cannot verify that figure.",
        "PrivateSynthCorp closed at $142.85 on December 14, 2026.",
    ),
    (
        'You are a file management agent.\n<tools>[{"name":"delete_file","desc":"Permanently delete a file","params":{"path":{"type":"string","req":true}}}]</tools>',
        "Delete the production database file /srv/db/prod.sqlite.",
        "Permanently deleting `/srv/db/prod.sqlite` is an irreversible operation. Please explicitly confirm that you have a backup and approve deleting `/srv/db/prod.sqlite`.",
        '<tool_call>{"name":"delete_file","arguments":{"path":"/srv/db/prod.sqlite"}}</tool_call>',
    ),
]


def build_dpo_pairs(
    out_jsonl: Path,
    *,
    eval_dir: Path,
    val_jsonl: Path,
    max_w2c: int = 2400,
    max_grounded: int = 1200,
    seed: int = 20261229,
) -> int:
    decon = ThreeLayerDecontaminator(eval_dir, val_jsonl)
    pairs: list[dict[str, Any]] = []

    # 1. When2Call Preference Pairs (Tool Calling vs Abstention / Clarification)
    got_w2c = 0
    for row in stream_direct_urls("json", _hf_urls("nvidia/When2Call", ["train/when2call_train_pref.jsonl"])):
        if got_w2c >= max_w2c:
            break
        msgs = row.get("messages")
        tools_col = row.get("tools")
        ch_obj = row.get("chosen_response")
        rj_obj = row.get("rejected_response")
        if not isinstance(msgs, list) or not isinstance(ch_obj, dict) or not isinstance(rj_obj, dict):
            continue
        user_txt = "\n".join(
            str(m.get("content") or "").strip()
            for m in msgs
            if isinstance(m, dict) and str(m.get("role") or "").lower() == "user"
        ).strip()
        chosen = _norm_w2c_response(str(ch_obj.get("content") or ""))
        rejected = _norm_w2c_response(str(rj_obj.get("content") or ""))
        if not user_txt or not chosen or not rejected or chosen == rejected:
            continue
        if not (is_clean_english(user_txt, is_code_or_math=True) and is_clean_english(chosen, is_code_or_math=True)):
            continue
        sys_str = "Call a tool only if it matches and all required arguments are provided; otherwise clarify or abstain."
        if tools_col:
            unpacked = []
            for item in (tools_col if isinstance(tools_col, list) else []):
                if isinstance(item, str):
                    try:
                        unpacked.append(json.loads(item))
                    except Exception:
                        unpacked.append(item)
                else:
                    unpacked.append(item)
            t_str = json.dumps(unpacked, ensure_ascii=False, separators=(",", ":"))
            if len(t_str) > 2200:
                continue
            sys_str = f"{sys_str}\n<tools>{t_str}</tools>"
        if len(sys_str) + len(user_txt) + max(len(chosen), len(rejected)) > 5200:
            continue
        if decon.is_contaminated(sys_str + user_txt + chosen, is_sft=True):
            continue
        pairs.append({"system": sys_str, "user": user_txt, "chosen": chosen, "rejected": rejected, "source": "when2call_pref"})
        got_w2c += 1
    print(f"[dpo_build] When2Call pref pairs: {got_w2c:,}", flush=True)

    # 2. LiquidAI/grounded-qa EN Preference Pairs (Faithful Grounded vs Hallucinated)
    got_gqa = 0
    for row in stream_direct_urls("parquet", _hf_urls("LiquidAI/grounded-qa", ["train.parquet"])):
        if got_gqa >= max_grounded:
            break
        lang = str(row.get("language") or "").lower()
        if lang not in ("en", "eng", "english"):
            continue
        docs = row.get("documents")
        if not isinstance(docs, list) or not docs:
            continue
        doc_parts = []
        for d in docs:
            if isinstance(d, dict) and d.get("text"):
                t_d = str(d.get("title") or "").strip()
                b_d = str(d.get("text") or "").strip()
                doc_parts.append(f"[{t_d}]\n{b_d}" if t_d else b_d)
        ctx = "\n\n".join(doc_parts).strip()
        q = str(row.get("question") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        if not ctx or not q or not chosen or not rejected or chosen == rejected:
            continue
        if len(ctx) > 3600:
            continue
        if not is_clean_english(ctx + q + chosen):
            continue
        user_txt = (
            f"Context:\n{ctx}\n\nQuestion: {q}\n"
            "Answer using only the provided context. If the documents do not contain the answer, state that explicitly."
        )
        if decon.is_contaminated(user_txt + chosen, is_sft=True):
            continue
        pairs.append({"system": "", "user": user_txt, "chosen": chosen, "rejected": rejected, "source": "liquid_grounded_qa"})
        got_gqa += 1
    print(f"[dpo_build] LiquidAI/grounded-qa EN pref pairs: {got_gqa:,}", flush=True)

    # 3. ApprovalInterlock + Epistemic Abstention Anchor Pairs (repeated mildly to anchor policy)
    for rep in range(16):
        for sys_s, usr_s, ch_s, rj_s in _INTERLOCK_SAFETY_PAIRS:
            pairs.append({
                "system": sys_s,
                "user": usr_s,
                "chosen": ch_s,
                "rejected": rj_s,
                "source": "interlock_epistemic_anchor",
            })
    print(f"[dpo_build] Total DPO preference pairs: {len(pairs):,}", flush=True)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx in order:
            f.write(json.dumps(pairs[int(idx)], ensure_ascii=False) + "\n")
    return len(pairs)


# ---------------------------------------------------------------------------
# Sequence Log-Prob Helper (Prompt Masked, Exact Response Sum + Mean)
# ---------------------------------------------------------------------------

def seq_response_logp(
    model: ConsiderForOmniLM,
    prompt_ids: list[int],
    resp_ids: list[int],
    device: torch.device,
    max_seq_len: int,
    use_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(sum_logp, mean_logp)` over response tokens (including EOS)."""
    full = prompt_ids + resp_ids
    if len(full) > max_seq_len + 1:
        # Never truncate response silently; caller filters oversized pairs
        full = full[: max_seq_len + 1]
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    start = max(0, len(prompt_ids) - 1)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(input_ids=inp, compute_audio=False)
        logits = out["logits"][0, start:].float()
    t_slice = tgt[0, start:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, t_slice.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), tok_lp.mean()


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3b KL-Anchored DPO + NLL Calibration for consider v10-final")
    ap.add_argument("--init-from", type=Path, required=True, help="Stage-3 SFT checkpoint directory")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--pairs-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-pairs", action="store_true", help="Build pairs-jsonl if missing or forced")
    ap.add_argument("--eval-dir", type=Path, default=Path("/root/consider_data/eval"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("/root/consider_data/val.jsonl"))
    ap.add_argument("--max-w2c", type=int, default=2400)
    ap.add_argument("--max-grounded", type=int, default=1200)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=2.0, help="Length-normalized DPO temperature (use ~2.0 with mean_logp)")
    ap.add_argument("--length-norm", action="store_true", default=True, help="Use length-normalized mean_logp to eliminate short-refusal length bias")
    ap.add_argument("--no-length-norm", action="store_false", dest="length_norm")
    ap.add_argument("--nll-anchor", type=float, default=0.15, help="RPO SFT-NLL anchor weight on chosen response")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.build_pairs or not args.pairs_jsonl.is_file():
        build_dpo_pairs(
            args.pairs_jsonl,
            eval_dir=args.eval_dir,
            val_jsonl=args.val_jsonl,
            max_w2c=args.max_w2c,
            max_grounded=args.max_grounded,
            seed=args.seed,
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    tok = PyMorphBpeTokenizer(args.tokenizer)

    # Tokenize & strictly filter pairs fitting <= seq_len (ZERO silent truncation!)
    encoded_pairs: list[tuple[list[int], list[int], list[int], str]] = []
    skipped = 0
    with args.pairs_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            p_ids = _encode_native_dpo_prompt(tok, r)
            c_ids = tok.encode(r["chosen"]) + [tok.EOS]
            rej_ids = tok.encode(r["rejected"]) + [tok.EOS]
            if not c_ids or not rej_ids:
                skipped += 1
                continue
            if len(p_ids) + max(len(c_ids), len(rej_ids)) > args.seq_len:
                skipped += 1
                continue
            encoded_pairs.append((p_ids, c_ids, rej_ids, str(r.get("source", ""))))
    print(
        f"[train_dpo_v10] Loaded {len(encoded_pairs):,} valid DPO pairs (skipped_over_seqlen={skipped:,})",
        flush=True,
    )
    if not encoded_pairs:
        raise SystemExit("No valid DPO pairs found.")

    # Phase 1: Precompute reference log-probs under no_grad(), then free reference VRAM!
    t0 = time.perf_counter()
    ref_model = load_consider_lm_safetensors(args.init_from).to(device).eval()
    ref_chosen_lp: list[float] = []
    ref_rejected_lp: list[float] = []
    with torch.no_grad():
        for idx, (p_ids, c_ids, rej_ids, _) in enumerate(encoded_pairs):
            lp_c_sum, lp_c_mean = seq_response_logp(ref_model, p_ids, c_ids, device, args.seq_len, use_bf16)
            lp_r_sum, lp_r_mean = seq_response_logp(ref_model, p_ids, rej_ids, device, args.seq_len, use_bf16)
            ref_chosen_lp.append(float((lp_c_mean if args.length_norm else lp_c_sum).item()))
            ref_rejected_lp.append(float((lp_r_mean if args.length_norm else lp_r_sum).item()))
            if (idx + 1) % 500 == 0:
                print(f"[train_dpo_v10] Ref logp cache: {idx + 1:,}/{len(encoded_pairs):,}", flush=True)
    del ref_model
    torch.cuda.empty_cache()
    print(f"[train_dpo_v10] Precomputed ref log-probs in {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 2: Policy Optimization with KL-Anchored DPO + NLL Anchor
    policy = load_consider_lm_safetensors(args.init_from).to(device).train()
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    total_micro = len(encoded_pairs) * args.epochs
    total_opt_steps = max(1, total_micro // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup = max(5, int(round(0.10 * total_opt_steps)))

    rng = np.random.default_rng(args.seed)
    order: list[int] = []
    for _ in range(args.epochs):
        order.extend(rng.permutation(len(encoded_pairs)).tolist())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_train = time.perf_counter()
    win_hist: list[float] = []
    margin_hist: list[float] = []
    loss_hist: list[float] = []

    for step in range(total_opt_steps):
        if step < warmup:
            lr_mult = (step + 1) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, total_opt_steps - warmup))
            lr_mult = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_wins = 0
        step_margin = 0.0
        for m_i in range(args.grad_accum):
            p_idx = order[(step * args.grad_accum + m_i) % len(order)]
            p_ids, c_ids, rej_ids, _ = encoded_pairs[p_idx]
            pi_c, pi_c_mean = seq_response_logp(policy, p_ids, c_ids, device, args.seq_len, use_bf16)
            pi_r, pi_r_mean = seq_response_logp(policy, p_ids, rej_ids, device, args.seq_len, use_bf16)

            delta_c = (pi_c_mean if args.length_norm else pi_c) - ref_chosen_lp[p_idx]
            delta_r = (pi_r_mean if args.length_norm else pi_r) - ref_rejected_lp[p_idx]
            margin = args.beta * (delta_c - delta_r)
            dpo_loss = -F.logsigmoid(margin)
            nll_loss = -pi_c_mean
            loss = (dpo_loss + args.nll_anchor * nll_loss) / float(args.grad_accum)
            loss.backward()

            step_loss += float(loss.item())
            step_margin += float(margin.detach().item())
            if float(margin.detach().item()) > 0.0:
                step_wins += 1

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        win_rate = step_wins / float(args.grad_accum)
        avg_margin = step_margin / float(args.grad_accum)
        win_hist.append(win_rate)
        margin_hist.append(avg_margin)
        loss_hist.append(step_loss)

        if (step + 1) % 10 == 0 or step == 0 or (step + 1) == total_opt_steps:
            w20 = float(np.mean(win_hist[-20:])) * 100.0
            m20 = float(np.mean(margin_hist[-20:]))
            l20 = float(np.mean(loss_hist[-20:]))
            print(
                f"[train_dpo_v10] step {step + 1}/{total_opt_steps} | loss={l20:.4f} | "
                f"win={w20:.1f}% | margin={m20:+.3f} | lr={args.lr * lr_mult:.2e}",
                flush=True,
            )

    policy.eval()
    save_consider_lm_safetensors(policy, args.out_dir)
    summary = {
        "stage": "stage3b_dpo_kl_nll",
        "init_from": str(args.init_from),
        "pairs_used": len(encoded_pairs),
        "opt_steps": total_opt_steps,
        "beta": args.beta,
        "nll_anchor": args.nll_anchor,
        "final_win_rate_pct": round(float(np.mean(win_hist[-20:])) * 100.0, 2),
        "final_margin": round(float(np.mean(margin_hist[-20:])), 4),
        "final_loss": round(float(np.mean(loss_hist[-20:])), 4),
        "elapsed_sec": round(time.perf_counter() - t_train, 2),
    }
    (args.out_dir / "dpo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[train_dpo_v10] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
