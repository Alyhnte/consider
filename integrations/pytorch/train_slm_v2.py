"""2026-Frontier Data-Efficient SLM/Omni-LM Trainer for `consider` (ROCm / CUDA BF16).

Implements the full 2025-2026 small-model data-efficiency stack:
- **Muon + AdamW Hybrid Optimizer:** Newton-Schulz 5-step orthogonalized Nesterov momentum
  with Kimi Moonlight `0.2 * sqrt(max(M, N))` RMS scaling + decoupled weight decay on all
  2D hidden Transformer matrices; AdamW on embeddings, LM head, norms, biases, and scalars.
- **WSD (Warmup-Stable-Decay)** & Cosine LR schedules.
- **Document-Boundary Causal Attention Masking** (blocks cross-document leakage across `<|bos|>`).
- **Multi-Token Prediction (MTP, `t+2`)** auxiliary head for planning & anti-repetition.
- **Assistant-Only SFT Loss Masking (`ignore_index=-100`)** on `### Solution / Reasoning\\n`.
- **Deterministic Shuffled Global Stream Sampling** over packed `.tokbin` caches.
- **Modality Separation (`audio_prob`)** with scaled audio embeddings (`audio_embed_scale`)
  so pure-text reasoning is never drowned out by audio noise.
- **Atomic SafeTensors + BLAKE3 + Train-State Checkpointing** with cross-stage safe resume.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consider_hf import (  # noqa: E402
    ConsiderConfig,
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Muon Optimizer (Newton-Schulz Orthogonalized Momentum, Moonlight RMS Scaling)
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Computes approximate orthogonal polar factor `U V^T` of 2D matrix `g` in BF16."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden Transformer weight matrices (Keller Jordan / Moonlight)."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        nesterov: bool = True,
        cautious_wd: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            cautious_wd=cautious_wd,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            cautious = group["cautious_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                upd = g.lerp(buf, beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                # Moonlight RMS scaling matches AdamW effective update scale across shapes
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0.0:
                    if cautious:
                        # Cautious Weight Decay (2025/2026): decay only coordinates aligned with update
                        mask = (orth.to(p.dtype) * p) >= 0
                        p.sub_(p * mask.to(p.dtype), alpha=lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)
        return loss


@torch.no_grad()
def clamp_qk_norm_gamma(model: nn.Module, max_gamma: float = 0.0) -> None:
    """Bounds QK-Norm per-head scale gamma (the ONLY learnable logit-scale source under QK-Norm).
    Note: Rescaling W_Q/W_K (QK-Clip) is a no-op before RMSNorm because RMSNorm(h*s*W) = RMSNorm(h*W).
    """
    if max_gamma <= 0.0:
        return
    for blk in getattr(model, "blocks", []):
        for norm_name in ("q_norm", "k_norm"):
            nm = getattr(blk, norm_name, None)
            if nm is None:
                continue
            if getattr(nm, "zero_centered", False):
                nm.gamma.clamp_(min=-(max_gamma + 1.0), max=max_gamma - 1.0)
            else:
                nm.gamma.clamp_(min=-max_gamma, max=max_gamma)


def build_optimizers(
    model: ConsiderForOmniLM,
    opt_kind: str,
    lr: float,
    muon_lr_mult: float,
    weight_decay: float,
    cautious_wd: bool = False,
) -> list[tuple[torch.optim.Optimizer, float]]:
    """Returns `[(optimizer, base_lr), ...]` supporting pure AdamW or Muon+AdamW hybrid.

    Strict routing invariant:
    - Embeddings, RMSNorm gammas, AttnRes queries (`q_b`), `slot_bias` (`beta`),
      `loop_scales` (`s_{l,p}`), and all 1D/bias scalars ALWAYS go to AdamW with `weight_decay=0.0`.
    - Only 2D hidden Transformer weight matrices in `blocks.*` go to Muon.
    """
    def _is_nodecay(name: str, p: nn.Parameter) -> bool:
        if p.ndim < 2:
            return True
        if (
            "embed" in name
            or name.endswith(".gamma")
            or name.endswith(".bias")
            or "attn_res" in name
            or "loop_scales" in name
            or "loop_mix" in name
            or "v_res_logit" in name
            or "mhc" in name
        ):
            return True
        return False

    if opt_kind == "adamw":
        decay_p: list[nn.Parameter] = []
        nodecay_p: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if _is_nodecay(name, p):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": weight_decay},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        print(
            f"[train_slm_v2] Param routing (adamw): decay={len(decay_p)} tensors, no_decay={len(nodecay_p)} tensors",
            flush=True,
        )
        return [(opt, lr)]

    # Hybrid Muon (strictly 2D hidden Transformer weights) + AdamW (embeddings, heads, norms, queries, scales)
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if _is_nodecay(name, p):
            adam_nodecay.append(p)
        elif p.ndim == 2 and name.startswith("blocks.") and "attn_gate" not in name:
            muon_params.append(p)
        else:
            adam_decay.append(p)

    print(
        f"[train_slm_v2] Param routing (muon+adamw): muon_2d={len(muon_params)}, "
        f"adam_decay={len(adam_decay)}, adam_nodecay={len(adam_nodecay)}",
        flush=True,
    )
    muon_lr = lr * muon_lr_mult
    muon_opt = Muon(
        muon_params,
        lr=muon_lr,
        momentum=0.95,
        weight_decay=0.01,
        ns_steps=5,
        cautious_wd=cautious_wd,
    )
    adam_opt = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    return [(muon_opt, muon_lr), (adam_opt, lr)]


# ---------------------------------------------------------------------------
# Learning Rate Schedules (WSD & Cosine)
# ---------------------------------------------------------------------------

def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    schedule: str,
    min_lr_ratio: float = 0.05,
    decay_frac: float = 0.20,
) -> float:
    if total_steps <= 1:
        return 1.0
    w = min(warmup_steps, max(1, total_steps // 4))
    if step < w:
        return float(step + 1) / float(w)
    if schedule == "cosine":
        prog = min(1.0, max(0.0, (step - w) / max(1, total_steps - w)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    # WSD (Warmup-Stable-Decay) with 1-sqrt cooldown tail
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(w, total_steps - decay_steps)
    if step < stable_end:
        return 1.0
    prog = min(1.0, max(0.0, (step - stable_end) / max(1, total_steps - stable_end)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(prog))


# ---------------------------------------------------------------------------
# Held-Out Validation & Assistant-Only SFT Dataset Builders
# ---------------------------------------------------------------------------

def load_val_sequences(
    tok: PyMorphBpeTokenizer, val_jsonl: Path, seq_len: int, max_seqs: int = 48
) -> list[list[int]]:
    seqs: list[list[int]] = []
    if not val_jsonl.is_file():
        return seqs
    buf: list[int] = []
    with val_jsonl.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if len(seqs) >= max_seqs:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            if not text:
                continue
            buf.extend([tok.BOS] + tok.encode(text) + [tok.EOS])
            while len(buf) >= seq_len + 1 and len(seqs) < max_seqs:
                seqs.append(buf[: seq_len + 1])
                buf = buf[seq_len + 1 :]
    return seqs


@torch.no_grad()
def evaluate_val_loss(
    model: ConsiderForOmniLM,
    val_seqs: list[list[int]],
    device: torch.device,
    use_bf16: bool,
    doc_mask: bool,
) -> tuple[float, float]:
    if not val_seqs:
        return float("nan"), float("nan")
    was_training = model.training
    model.eval()
    nll_sum = 0.0
    tok_cnt = 0
    sw = int(getattr(model.config, "sliding_window", 0))
    for seq in val_seqs:
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
        if doc_mask:
            g_mask, w_mask, is_flex = ConsiderForOmniLM.build_doc_masks(inp, bos_id=1, sliding_window=sw)
        else:
            g_mask, w_mask, is_flex = None, None, False
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                input_ids=inp,
                attn_mask=g_mask,
                window_attn_mask=w_mask,
                is_flex_mask=is_flex,
                compute_audio=False,
            )
            loss = F.cross_entropy(out["logits"][0].float(), tgt[0], reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += inp.shape[1]
    if was_training:
        model.train()
    avg_nll = nll_sum / max(1, tok_cnt)
    return avg_nll, math.exp(min(avg_nll, 20.0))


def build_assistant_masked_sft_pack(
    tok: PyMorphBpeTokenizer,
    sft_jsonl: Path,
    seq_len: int,
    marker: str = "### Solution / Reasoning\n",
    max_docs: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Packs SFT examples into fixed `(N, seq_len)` `(inputs, labels)` arrays where prompt
    tokens are masked with `-100` so loss applies ONLY to the assistant response + `<|eos|>`."""
    in_blocks: list[list[int]] = []
    lb_blocks: list[list[int]] = []
    cur_in: list[int] = []
    cur_lb: list[int] = []

    kept = 0
    with sft_jsonl.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if max_docs > 0 and kept >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text", "")
            pos = text.find(marker)
            if pos < 0:
                continue
            prompt_str = text[: pos + len(marker)]
            ans_str = text[pos + len(marker) :].strip()
            if len(ans_str) < 8:
                continue
            p_ids = [tok.BOS] + tok.encode(prompt_str)
            a_ids = tok.encode(ans_str) + [tok.EOS]
            full = p_ids + a_ids
            if len(full) > seq_len + 1:
                full = full[: seq_len + 1]
                ans_start = min(len(p_ids), len(full))
            else:
                ans_start = len(p_ids)
            if ans_start >= len(full) - 1:
                continue

            # For next-token prediction: input=full[:-1], target=full[1:]
            # Mask target positions corresponding to prompt tokens (target index < ans_start - 1)
            ex_in = full[:-1]
            ex_lb = [
                (-100 if j < ans_start - 1 else full[j + 1])
                for j in range(len(ex_in))
            ]

            if len(cur_in) + len(ex_in) > seq_len:
                if cur_in:
                    pad = seq_len - len(cur_in)
                    cur_in.extend([0] * pad)
                    cur_lb.extend([-100] * pad)
                    in_blocks.append(cur_in)
                    lb_blocks.append(cur_lb)
                    cur_in, cur_lb = [], []
            cur_in.extend(ex_in)
            cur_lb.extend(ex_lb)
            kept += 1

    if cur_in:
        pad = seq_len - len(cur_in)
        cur_in.extend([0] * pad)
        cur_lb.extend([-100] * pad)
        in_blocks.append(cur_in)
        lb_blocks.append(cur_lb)

    print(
        f"[train_slm_v2] Packed {kept:,} assistant-masked SFT docs -> {len(in_blocks):,} blocks of len={seq_len}",
        flush=True,
    )
    return (
        np.asarray(in_blocks, dtype=np.int32),
        np.asarray(lb_blocks, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="2026-Frontier SLM/Omni-LM Trainer for `consider`")
    parser.add_argument("--token-cache", type=Path, default=None, help="Packed int32 .tokbin pretraining stream")
    parser.add_argument("--sft-jsonl", type=Path, default=None, help="Clean SFT JSONL (assistant-only loss masking)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="MorphBPE tokenizer.json")
    parser.add_argument("--val-jsonl", type=Path, default=None, help="Held-out validation JSONL for PPL tracking")
    parser.add_argument("--val-seqs", type=int, default=48)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--preset", type=str, default="mini-v2")
    parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"])
    parser.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr-mult", type=float, default=8.0, help="Muon LR = lr * muon_lr_mult")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--mtp-weight", type=float, default=0.25)
    parser.add_argument("--mtp-kl-weight", type=float, default=0.0, help="MTP soft-KL weight kappa in (1-kappa)*CE + kappa*KL(sg(p1_{t+1})||p2_t)")
    parser.add_argument("--z-loss", type=float, default=0.0, help="OLMo Z-loss weight (e.g. 0, 1e-5, 1e-4)")
    parser.add_argument("--cautious-wd", action="store_true", help="Enable Cautious Weight Decay in Muon")
    parser.add_argument("--qk-gamma-cap", type=float, default=0.0, help="Optional cap on QK-Norm per-head gamma (only learnable logit-scale source under QK-Norm)")
    parser.add_argument("--loop-aux-weight", type=float, default=0.3, help="Pass-1 auxiliary CE weight when training with core_loops >= 2")
    parser.add_argument("--ema-cooldown", action="store_true", help="Maintain EMA weight average during WSD cooldown")
    parser.add_argument("--ema-decay", type=float, default=0.96)
    parser.add_argument("--no-doc-mask", action="store_true")
    parser.add_argument("--dual-loop-train", action="store_true", help="Alternate loops=1 and loops=2 across micro-batches so both runtime modes work natively")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-max-docs", type=int, default=0)
    args = parser.parse_args()

    if args.token_cache is None and args.sft_jsonl is None:
        raise SystemExit("Provide either --token-cache (pretraining) or --sft-jsonl (assistant-masked SFT).")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if use_bf16 and getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    tok = PyMorphBpeTokenizer(args.tokenizer)
    doc_mask = not args.no_doc_mask

    if args.preset == "mini-v4":
        from experimental.modeling_consider_v4_dense import (
            ConsiderV4DenseConfig,
            ConsiderV4PureDenseLM,
            load_v4_dense_safetensors,
            save_v4_dense_safetensors,
        )
        if args.resume is not None and (args.resume / "model.safetensors").is_file():
            model = load_v4_dense_safetensors(args.resume)
            cfg = model.config
            print(f"[train_slm_v2] Resumed isolated v4-pure-dense weights from `{args.resume}`", flush=True)
        else:
            cfg = ConsiderV4DenseConfig(vocab_size=tok.vocab_size)
            model = ConsiderV4PureDenseLM(cfg)
        save_fn = save_v4_dense_safetensors
    else:
        if args.resume is not None and (args.resume / "model.safetensors").is_file():
            model = load_consider_lm_safetensors(args.resume)
            cfg = model.config
            print(f"[train_slm_v2] Resumed weights from `{args.resume}`", flush=True)
        else:
            cfg = ConsiderConfig.preset(args.preset, vocab_size=tok.vocab_size)
            model = ConsiderForOmniLM(cfg)
        save_fn = save_consider_lm_safetensors

    model.use_grad_checkpointing = args.grad_ckpt
    model = model.to(device)
    total_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    print(
        f"[train_slm_v2] device={device} ({torch.cuda.get_device_name(0) if use_bf16 else 'CPU'}) "
        f"| preset={args.preset} | params={total_params/1e6:.2f}M "
        f"(d={cfg.d_model}, L={cfg.num_layers}, H={cfg.num_heads}, kv={cfg.num_kv_heads}, "
        f"ffn={cfg.ffn_dim}, mhc={getattr(cfg, 'mhc_streams', 1)}, cms={getattr(cfg, 'use_cms', False)}, "
        f"qknorm={getattr(cfg, 'use_qk_norm', True)}, tied={cfg.tie_word_embeddings}, "
        f"softcap={cfg.logit_softcap}, mtp={cfg.use_mtp}, "
        f"valres={getattr(cfg, 'use_value_residual', True)}, gate={getattr(cfg, 'use_gated_attn', False)}, "
        f"engram={getattr(cfg, 'engram_buckets', 0)}, loops={getattr(cfg, 'core_loops', 1)}) "
        f"| opt={args.optimizer} sched={args.schedule} doc_mask={doc_mask} grad_ckpt={args.grad_ckpt}",
        flush=True,
    )

    val_seqs = (
        load_val_sequences(tok, args.val_jsonl, args.seq_len, max_seqs=args.val_seqs)
        if args.val_jsonl
        else []
    )
    if val_seqs:
        print(f"[train_slm_v2] Loaded {len(val_seqs)} held-out validation chunks (len={args.seq_len})", flush=True)

    tokens = None
    chunk_perm = None
    sft_in = None
    sft_lb = None
    if args.sft_jsonl is not None:
        sft_in, sft_lb = build_assistant_masked_sft_pack(
            tok, args.sft_jsonl, args.seq_len, max_docs=args.sft_max_docs
        )
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(sft_in))
        sft_in = sft_in[perm]
        sft_lb = sft_lb[perm]
    else:
        assert args.token_cache is not None
        tokens = np.memmap(args.token_cache, dtype="<i4", mode="r")
        n_chunks = (int(tokens.shape[0]) - 2) // args.seq_len
        rng = np.random.default_rng(args.seed)
        chunk_perm = rng.permutation(n_chunks)
        print(
            f"[train_slm_v2] Memory-mapped {int(tokens.shape[0]):,} tokens -> {n_chunks:,} shuffled chunks of len={args.seq_len}",
            flush=True,
        )

    opts = build_optimizers(
        model,
        args.optimizer,
        args.lr,
        args.muon_lr_mult,
        args.weight_decay,
        cautious_wd=args.cautious_wd,
    )
    ema_state: dict[str, torch.Tensor] | None = None
    ema_start_step = max(args.warmup_steps, int(args.steps * (1.0 - args.decay_frac)))

    same_stage_resume = args.resume is not None and args.resume.resolve() == args.out_dir.resolve()
    start_step = 0
    if same_stage_resume and args.resume is not None:
        state_json = args.resume / "train_state.json"
        if state_json.is_file():
            try:
                start_step = int(json.loads(state_json.read_text(encoding="utf-8-sig")).get("step", 0))
            except Exception as exc:
                print(f"[train_slm_v2] Warning: failed to read train_state.json: {exc}", flush=True)
        opt_pt = args.resume / "optimizer_state.pt"
        if opt_pt.is_file():
            try:
                ckpt = torch.load(opt_pt, map_location="cpu", weights_only=True)
                saved_opts = ckpt.get("optimizers", [])
                if len(saved_opts) == len(opts):
                    for (opt, _), sd in zip(opts, saved_opts):
                        opt.load_state_dict(sd)
                    start_step = max(start_step, int(ckpt.get("step", 0)))
                    print(f"[train_slm_v2] Restored optimizer states at step {start_step}", flush=True)
            except Exception as exc:
                print(f"[train_slm_v2] Warning: could not restore optimizer_state.pt ({exc}); continuing from step {start_step}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(step_num: int, save_opt: bool = True) -> None:
        save_fn(model, args.out_dir)
        tmp_st = args.out_dir / "train_state.json.tmp"
        tmp_st.write_text(json.dumps({"step": step_num}, indent=2), encoding="utf-8")
        os.replace(tmp_st, args.out_dir / "train_state.json")
        if save_opt:
            tmp_opt = args.out_dir / "optimizer_state.pt.tmp"
            torch.save(
                {"step": step_num, "optimizers": [opt.state_dict() for opt, _ in opts]},
                tmp_opt,
            )
            os.replace(tmp_opt, args.out_dir / "optimizer_state.pt")

    model.train()
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    print(
        f"[train_slm_v2] Starting {args.steps - start_step} steps "
        f"({toks_per_step:,} tok/step -> {(args.steps - start_step)*toks_per_step/1e6:.2f}M total tokens)",
        flush=True,
    )
    t0 = time.perf_counter()
    last_val_loss = float("nan")
    last_val_ppl = float("nan")

    for step in range(start_step, args.steps):
        mult = lr_multiplier(step, args.steps, args.warmup_steps, args.schedule, decay_frac=args.decay_frac)
        for opt, base_lr in opts:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * mult
            opt.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_mtp = 0.0

        for micro in range(args.grad_accum):
            micro_idx = step * args.grad_accum + micro
            full_doc_ids = None
            if sft_in is not None and sft_lb is not None:
                n_blk = len(sft_in)
                idxs = [(micro_idx * args.batch_size + bi) % n_blk for bi in range(args.batch_size)]
                in_t = torch.from_numpy(sft_in[idxs].astype(np.int64)).to(device, non_blocking=True)
                tgt_t = torch.from_numpy(sft_lb[idxs].astype(np.int64)).to(device, non_blocking=True)
                mtp_next = None
                mtp_tgt = None
            else:
                assert tokens is not None and chunk_perm is not None
                n_ch = len(chunk_perm)
                seq_rows = np.empty((args.batch_size, args.seq_len + 2), dtype=np.int64)
                for bi in range(args.batch_size):
                    c_id = int(chunk_perm[(micro_idx * args.batch_size + bi) % n_ch])
                    off = c_id * args.seq_len
                    seq_rows[bi] = tokens[off : off + args.seq_len + 2]
                seq_t = torch.from_numpy(seq_rows).to(device, non_blocking=True)
                in_t = seq_t[:, : args.seq_len]
                tgt_t = seq_t[:, 1 : args.seq_len + 1]
                mtp_next = tgt_t if cfg.use_mtp and args.mtp_weight > 0 else None
                mtp_tgt = seq_t[:, 2 : args.seq_len + 2] if mtp_next is not None else None
                full_doc_ids = torch.cumsum((seq_t == tok.BOS).long(), dim=1) if mtp_next is not None else None

            if doc_mask:
                g_mask, w_mask, is_flex = ConsiderForOmniLM.build_doc_masks(
                    in_t, bos_id=tok.BOS, sliding_window=int(getattr(cfg, "sliding_window", 0))
                )
            else:
                g_mask, w_mask, is_flex = None, None, False
            loop_override = (1 if (micro % 2 == 0) else 2) if args.dual_loop_train else None
            eff_loops_step = loop_override if loop_override is not None else int(getattr(cfg, "core_loops", 1))
            want_pass1 = (eff_loops_step >= 2) and (args.loop_aux_weight > 0.0) and (not args.dual_loop_train)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    input_ids=in_t,
                    attn_mask=g_mask,
                    window_attn_mask=w_mask,
                    is_flex_mask=is_flex,
                    compute_audio=False,
                    mtp_next_ids=mtp_next,
                    num_core_loops=loop_override,
                    return_pass1_logits=want_pass1,
                )
                ce_loss = F.cross_entropy(
                    out["logits"].reshape(-1, cfg.vocab_size),
                    tgt_t.reshape(-1),
                    ignore_index=-100,
                )
                loss = ce_loss
                if out.get("pass1_logits") is not None and args.loop_aux_weight > 0.0:
                    p1_ce = F.cross_entropy(
                        out["pass1_logits"].reshape(-1, cfg.vocab_size),
                        tgt_t.reshape(-1),
                        ignore_index=-100,
                    )
                    loss = loss + args.loop_aux_weight * p1_ce
                if args.z_loss > 0.0:
                    lse = torch.logsumexp(out["logits"], dim=-1).float()
                    valid_m = (tgt_t != -100)
                    z_pen = (lse[valid_m].pow(2).mean()) if valid_m.any() else lse.pow(2).mean()
                    loss = loss + args.z_loss * z_pen
                mtp_val = 0.0
                if out["mtp_logits"] is not None and mtp_tgt is not None and full_doc_ids is not None:
                    # Strictly enforce t <= T-2 (0-indexed t <= T-3 so t+2 stays in-window and p1_{t+1} exists)
                    # AND same document D_t == D_{t+2} with no EOS crossing
                    t_len = in_t.shape[1]
                    mtp_valid = (full_doc_ids[:, :t_len] == full_doc_ids[:, 2 : t_len + 2]) & (in_t != tok.EOS) & (tgt_t != tok.EOS)
                    if t_len >= 2:
                        mtp_valid[:, -2:] = False
                    else:
                        mtp_valid.zero_()
                    mtp_labels = mtp_tgt.masked_fill(~mtp_valid, -100)
                    mtp_ce = F.cross_entropy(
                        out["mtp_logits"].reshape(-1, cfg.vocab_size),
                        mtp_labels.reshape(-1),
                        ignore_index=-100,
                    )
                    kappa = float(args.mtp_kl_weight)
                    if kappa > 0.0 and t_len >= 3:
                        # Free KL(stopgrad(p^(1)_{t+1}) || p^(2)_t) — p^(1)_{t+1} is already in out["logits"][:, 1:]!
                        z1_next = out["logits"][:, 1:, :].detach().float()
                        z2_cur = out["mtp_logits"][:, :-1, :].float()
                        v_kl = mtp_valid[:, :-1]
                        if v_kl.any():
                            log_p2 = F.log_softmax(z2_cur[v_kl], dim=-1)
                            p1 = F.softmax(z1_next[v_kl], dim=-1)
                            mtp_kl = F.kl_div(log_p2, p1, reduction="batchmean")
                            mtp_loss = (1.0 - kappa) * mtp_ce + kappa * mtp_kl
                        else:
                            mtp_loss = mtp_ce
                    else:
                        mtp_loss = mtp_ce
                    loss = loss + args.mtp_weight * mtp_loss
                    mtp_val = float(mtp_loss.detach().item())

            (loss / args.grad_accum).backward()
            step_ce += float(ce_loss.detach().item()) / args.grad_accum
            step_mtp += mtp_val / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt, _ in opts:
            opt.step()
        if args.qk_gamma_cap > 0.0:
            clamp_qk_norm_gamma(model, max_gamma=args.qk_gamma_cap)
        if args.ema_cooldown and step >= ema_start_step:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                else:
                    d_ema = args.ema_decay
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)

        done = step - start_step + 1
        if done == 1 or (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            elapsed = max(1e-4, time.perf_counter() - t0)
            tok_s = (done * toks_per_step) / elapsed
            vram_gb = (torch.cuda.memory_allocated() / 1e9) if use_bf16 else 0.0
            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if use_bf16 else 0.0
            eta_min = ((args.steps - step - 1) * toks_per_step) / max(1.0, tok_s) / 60.0
            cur_lr = args.lr * mult
            mtp_str = f" mtp={step_mtp:.4f}" if cfg.use_mtp and args.sft_jsonl is None else ""
            print(
                f"[train_slm_v2] step {step+1}/{args.steps} ce={step_ce:.4f}{mtp_str} "
                f"lr={cur_lr:.2e} | {tok_s:,.0f} tok/s | VRAM={vram_gb:.1f}/{peak_gb:.1f}GB | ETA={eta_min:.1f}m",
                flush=True,
            )

        if val_seqs and args.eval_every > 0 and ((step + 1) % args.eval_every == 0 or (step + 1) == args.steps):
            last_val_loss, last_val_ppl = evaluate_val_loss(model, val_seqs, device, use_bf16, doc_mask)
            print(
                f"[train_slm_v2] >>> EVAL @ step {step+1}: val_loss={last_val_loss:.4f} | val_PPL={last_val_ppl:.2f}",
                flush=True,
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            save_checkpoint(step + 1, save_opt=True)
            print(f"[train_slm_v2] Saved atomic checkpoint @ step {step+1} -> `{args.out_dir}`", flush=True)

    if args.ema_cooldown and ema_state is not None:
        print(f"[train_slm_v2] Applying WSD Cooldown EMA weights (decay={args.ema_decay}) before final eval & save", flush=True)
        with torch.no_grad():
            cur_sd = model.state_dict()
            for k, v in ema_state.items():
                cur_sd[k].copy_(v.to(cur_sd[k].dtype))
        if val_seqs:
            last_val_loss, last_val_ppl = evaluate_val_loss(model, val_seqs, device, use_bf16, doc_mask)
            print(
                f"[train_slm_v2] >>> POST-EMA EVAL: val_loss={last_val_loss:.4f} | val_PPL={last_val_ppl:.2f}",
                flush=True,
            )

    save_checkpoint(args.steps, save_opt=True)
    summary = {
        "preset": args.preset,
        "params": total_params,
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "steps": args.steps,
        "tokens_seen": (args.steps - start_step) * toks_per_step,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "avg_tok_s": round(((args.steps - start_step) * toks_per_step) / max(1e-4, time.perf_counter() - t0), 1),
        "final_val_loss": round(last_val_loss, 4) if not math.isnan(last_val_loss) else None,
        "final_val_ppl": round(last_val_ppl, 2) if not math.isnan(last_val_ppl) else None,
    }
    (args.out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_slm_v2] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
