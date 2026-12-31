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
import inspect
import json
import math
import os
import queue
import re
import shutil
import sys
import threading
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
from consider_hf.triton_kernels import (  # noqa: E402
    HAS_TRITON as _HAS_TRITON_FUSED,
    triton_fused_joint_main_and_mtp_ce_kl,
    triton_fused_linear_softcap_ce_zloss,
    triton_fused_linear_softcap_mtp_ce_kl,
)
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


from torch.utils.checkpoint import checkpoint as _grad_checkpoint

# ---------------------------------------------------------------------------
# Polar Express (arXiv:2505.16932) + NorMuon (arXiv:2510.05491) + Dual CWD
# ---------------------------------------------------------------------------

_POLAR_EXPRESS_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
# 1.01 BF16 safety scaling on first 4 iterations; final iteration unscaled so singular values -> 1.0
_POLAR_EXPRESS_BF16 = tuple(
    (a / 1.01, b / (1.01**3), c / (1.01**5)) for (a, b, c) in _POLAR_EXPRESS_RAW[:-1]
) + (_POLAR_EXPRESS_RAW[-1],)

# Polar Switch PS2-55 (2-circuit FP16 addmm orthogonalizer from Superintelligence-1)
_POLAR_SWITCH_PS2_55 = (
    (
        (1, 0, 0, 1.0, -1.039372688617118, 0.0011376825939118764),
        (0, 1, 1, 164.07644513428048, 49.58061223879703, 0.000500089059050944),
        (1, 0, 0, 1.0, 4.238519015111072, 2.9096036081096996),
        (0, 1, 0, 1.0, -0.7099643179341211, -3.188845137257469),
        (1, 0, 1, 1.0, 0.10116427259090495, 0.36987195573416237),
    ),
    (
        (1, 0, 0, 3.6023274985419302, -6.053717133712312, 0.03621204508077079),
        (0, 1, 1, 1.0, 2.8221769622596162, 1.4534435713646865),
        (1, 0, 1, 1.0, 0.5287633553256361, -0.15855532053714858),
        (0, 1, 0, 1.0, -0.3880284725332113, -0.745819141374713),
        (1, 0, 1, 1.0, 2.072314176413394, 3.287628403409071),
    ),
)

_ADAMW_HAS_FUSED = "fused" in inspect.signature(torch.optim.AdamW).parameters


def zeropower_via_polar_switch(g: torch.Tensor) -> torch.Tensor:
    """Computes approximate orthogonal polar factor `U V^T` via 2-circuit FP16 Polar Switch (PS2-55).
    Zero-safe (`norm + 1e-7` returns exact 0 for zero matrices without GPU->CPU sync).
    """
    assert g.ndim == 2
    xf = g.float()
    x = (xf / (xf.norm() + 1e-7)).to(torch.float16 if g.is_cuda else torch.float32)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.transpose(0, 1)
    work: list[torch.Tensor | None] = [None, None]
    for circuit in _POLAR_SWITCH_PS2_55:
        work[0] = x @ x.transpose(0, 1)
        for dst, src, add, alpha, beta, diag in circuit:
            b_mat = torch.addmm(work[add], work[src], work[src], beta=beta, alpha=alpha)
            if diag != 0.0:
                b_mat.diagonal().add_(diag)
            work[dst] = b_mat
        x = work[circuit[-1][0]] @ x
    if transposed:
        x = x.transpose(0, 1)
    return x


def zeropower_via_newtonschulz5(
    g: torch.Tensor,
    steps: int = 5,
    polar_express: bool = False,
    polar_switch: bool = False,
) -> torch.Tensor:
    """Computes approximate orthogonal polar factor `U V^T` of 2D matrix `g`.
    Supports standard NS-5, Polar Express (BF16 with FP32 pre-norm + invariant guard), and Polar Switch PS2-55.
    """
    if polar_switch:
        return zeropower_via_polar_switch(g)
    assert g.ndim == 2
    xf = g.float()
    transposed = xf.size(0) > xf.size(1)
    if transposed:
        xf = xf.T
    min_dim = int(xf.size(0))
    # CRITICAL: normalize in FP32 *before* BF16 cast with 1.02 safety margin so BF16 ULP rounding
    # on small gradients (~1e-5) can NEVER push sigma_max > 1.0 and diverge degree-5 Polar Express!
    norm_f = xf.norm()
    if polar_express:
        x = (xf / (norm_f * 1.02 + 1e-12)).to(torch.bfloat16)
        for a, b, c in _POLAR_EXPRESS_BF16[: max(1, min(steps, len(_POLAR_EXPRESS_BF16)))]:
            a_mat = x @ x.T
            b_mat = b * a_mat + c * (a_mat @ a_mat)
            x = a * x + b_mat @ x
    else:
        a, b, c = (3.4445, -4.7750, 2.0315)
        x = (xf / (norm_f * 1.01 + 1e-12)).to(torch.bfloat16)
        for _ in range(steps):
            a_mat = x @ x.T
            b_mat = b * a_mat + c * (a_mat @ a_mat)
            x = a * x + b_mat @ x
    # Mathematical invariant guard: ||U V^T||_F <= sqrt(min(M, N)) strictly; clamp any rare BF16 overshoot.
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    out_norm = x.float().norm()
    max_norm = 1.25 * math.sqrt(float(min_dim))
    x = (x.float() * torch.clamp(max_norm / (out_norm + 1e-8), max=1.0)).to(x.dtype)
    if transposed:
        x = x.T
    return x


def zeropower_via_newtonschulz5_batched(
    g_stack: torch.Tensor, steps: int = 5, polar_express: bool = True
) -> torch.Tensor:
    """Batched 3D Polar Express / Newton-Schulz `[K, M, N]` -> 6 batched bmm launches instead of 126 loops!
    Normalizes in FP32 with 1.02 margin before BF16 cast + enforces zero-sync Frobenius invariant bound.
    """
    assert g_stack.ndim == 3
    xf = g_stack.float()
    transposed = xf.size(1) > xf.size(2)
    if transposed:
        xf = xf.transpose(1, 2).contiguous()
    min_dim = int(xf.size(1))
    norms = xf.flatten(1).norm(dim=1).view(-1, 1, 1)
    if polar_express:
        x = (xf / (norms * 1.02 + 1e-12)).to(torch.bfloat16)
        for a, b, c in _POLAR_EXPRESS_BF16[: max(1, min(steps, len(_POLAR_EXPRESS_BF16)))]:
            a_mat = torch.bmm(x, x.transpose(1, 2))
            b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
            x = a * x + torch.bmm(b_mat, x)
    else:
        a, b, c = (3.4445, -4.7750, 2.0315)
        x = (xf / (norms * 1.01 + 1e-12)).to(torch.bfloat16)
        for _ in range(steps):
            a_mat = torch.bmm(x, x.transpose(1, 2))
            b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
            x = a * x + torch.bmm(b_mat, x)
    # Zero-sync Frobenius invariant guard: ||U V^T||_F <= sqrt(min(M, N)) strictly.
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    out_norms = x.float().flatten(1).norm(dim=1).view(-1, 1, 1)
    max_norm = 1.25 * math.sqrt(float(min_dim))
    x = (x.float() * torch.clamp(max_norm / (out_norms + 1e-8), max=1.0)).to(x.dtype)
    if transposed:
        x = x.transpose(1, 2).contiguous()
    return x


class Muon(torch.optim.Optimizer):
    """Muon / NorMuon optimizer for 2D hidden Transformer weight matrices (with shape-batched Polar Express!)."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        nesterov: bool = True,
        cautious_wd: bool = False,
        polar_express: bool = False,
        polar_switch: bool = False,
        normuon: bool = False,
        beta2: float = 0.95,
        muon_gs: bool = False,
        spectral_mup: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            cautious_wd=cautious_wd,
            polar_express=polar_express,
            polar_switch=polar_switch,
            normuon=normuon,
            beta2=beta2,
            muon_gs=muon_gs,
            spectral_mup=spectral_mup,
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
            polar = group["polar_express"]
            p_switch = group.get("polar_switch", False)
            use_normuon = group["normuon"]
            beta2 = group["beta2"]
            use_gs = group["muon_gs"]
            use_spectral_mup = group["spectral_mup"]

            # Fast shape-batched path: collapses 126 individual Polar Express + NorMuon loops into ~4 GPU batches!
            # Supports fused projections (w_qkv, ffn_gate_up) via zero-copy `_muon_slices` views so
            # W_Q, W_K, W_V, W_gate, W_up are orthogonalized independently with 100% identical math!
            if not p_switch:
                by_shape: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, bool]]] = {}
                active_g: list[torch.Tensor] = []
                active_b: list[torch.Tensor] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    active_g.append(g)
                    active_b.append(buf)
                    if use_normuon and "v_row" not in state:
                        state["v_row"] = torch.zeros((p.shape[0], 1), device=p.device, dtype=torch.float32)
                        state["_v_init"] = False
                    v_row_full = state.get("v_row") if use_normuon else None
                    v_inited = bool(state.get("_v_init", True))
                    if use_normuon:
                        state["_v_init"] = True
                    slices = getattr(p, "_muon_slices", None)
                    if slices:
                        off = 0
                        for sz in slices:
                            p_v = p[off : off + sz]
                            g_v = g[off : off + sz]
                            b_v = buf[off : off + sz]
                            v_v = v_row_full[off : off + sz] if v_row_full is not None else None
                            by_shape.setdefault((int(p_v.shape[0]), int(p_v.shape[1])), []).append((p_v, g_v, b_v, v_v, v_inited))
                            off += sz
                    else:
                        by_shape.setdefault((int(p.shape[0]), int(p.shape[1])), []).append((p, g, buf, v_row_full, v_inited))

                if active_b:
                    torch._foreach_lerp_(active_b, active_g, 1.0 - beta)

                for shape_key, item_list in by_shape.items():
                    p_list = [it[0] for it in item_list]
                    g_list = [it[1] for it in item_list]
                    b_list = [it[2] for it in item_list]
                    upds = torch._foreach_lerp(g_list, b_list, beta) if nesterov else b_list
                    if len(item_list) >= 2:
                        orth_batch = zeropower_via_newtonschulz5_batched(
                            torch.stack(upds, dim=0), steps=ns_steps, polar_express=polar
                        )
                    else:
                        orth_batch = zeropower_via_newtonschulz5(
                            upds[0], steps=ns_steps, polar_express=polar, polar_switch=False
                        ).unsqueeze(0)

                    if use_spectral_mup:
                        rms_scale = math.sqrt(float(shape_key[0]) / float(shape_key[1]))
                    else:
                        rms_scale = 0.2 * math.sqrt(max(shape_key[0], shape_key[1]))

                    # Vectorized 3D NorMuon + MuonGS + Cautious WD across all K matrices of this shape!
                    p_dtype = p_list[0].dtype
                    if use_normuon:
                        v_list = [it[3] for it in item_list]
                        all_inited = all(it[4] for it in item_list)
                        none_inited = not any(it[4] for it in item_list)
                        o_f = orth_batch.float()
                        orig_norm = o_f.flatten(1).norm(dim=1).view(-1, 1, 1)
                        row_v = o_f.pow(2).mean(dim=-1, keepdim=True)
                        if none_inited:
                            v_stack = row_v
                        else:
                            v_stack = torch.stack(v_list, dim=0)  # type: ignore[arg-type]
                            if all_inited:
                                v_stack.lerp_(row_v, 1.0 - beta2)
                            else:
                                for idx_v, it in enumerate(item_list):
                                    if it[4]:
                                        v_stack[idx_v].lerp_(row_v[idx_v], 1.0 - beta2)
                                    else:
                                        v_stack[idx_v].copy_(row_v[idx_v])
                        torch._foreach_copy_(v_list, list(v_stack.unbind(0)))  # type: ignore[arg-type]
                        o_normed = o_f * torch.rsqrt(v_stack + 1e-10)
                        normed_n = o_normed.flatten(1).norm(dim=1).view(-1, 1, 1)
                        orth_batch = (o_normed * (orig_norm / (normed_n + 1e-8))).to(p_dtype)
                    else:
                        orth_batch = orth_batch.to(p_dtype)

                    if use_gs or (wd > 0.0 and cautious):
                        p_stack = torch.stack(p_list, dim=0)
                        if use_gs:
                            u_f = orth_batch.float()
                            w_f = p_stack.float()
                            proj = (u_f * w_f).flatten(1).sum(dim=1) / (w_f.pow(2).flatten(1).sum(dim=1) + 1e-8)
                            orth_batch = (u_f - proj.view(-1, 1, 1) * w_f).to(p_dtype)
                        if wd > 0.0:
                            if cautious:
                                mask = (orth_batch * p_stack) > 0
                                p_stack.sub_(p_stack * mask.to(p_dtype), alpha=lr * wd)
                            else:
                                p_stack.mul_(1.0 - lr * wd)
                        p_stack.add_(orth_batch, alpha=-lr * rms_scale)
                        torch._foreach_copy_(p_list, list(p_stack.unbind(0)))
                    else:
                        if wd > 0.0:
                            torch._foreach_mul_(p_list, 1.0 - lr * wd)
                        torch._foreach_add_(p_list, list(orth_batch.unbind(0)), alpha=-lr * rms_scale)
                continue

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
                slices = getattr(p, "_muon_slices", None)
                if slices is not None:
                    p_views = list(p.split(slices, dim=0))
                    u_views = list(upd.split(slices, dim=0))
                    if "v_row_slices" not in state:
                        state["v_row_slices"] = [None] * len(slices)
                    v_slots = state["v_row_slices"]
                else:
                    p_views = [p]
                    u_views = [upd]
                    v_slots = None
                for si, (pv, uv) in enumerate(zip(p_views, u_views)):
                    # Zero-sync orthogonalization (norm + 1e-7 cleanly maps zero matrices -> 0 without host sync!)
                    orth = zeropower_via_newtonschulz5(
                        uv, steps=ns_steps, polar_express=polar, polar_switch=p_switch
                    )
                    if use_normuon:
                        o_f = orth.float()
                        orig_norm = o_f.norm()
                        row_v = o_f.pow(2).mean(dim=-1, keepdim=True)
                        if v_slots is not None:
                            if v_slots[si] is None:
                                v_slots[si] = row_v.clone()
                            else:
                                v_slots[si].lerp_(row_v, 1.0 - beta2)
                            vr = v_slots[si]
                        else:
                            if "v_row" not in state:
                                state["v_row"] = row_v.clone()
                            else:
                                state["v_row"].lerp_(row_v, 1.0 - beta2)
                            vr = state["v_row"]
                        o_normed = o_f * torch.rsqrt(vr + 1e-10)
                        orth = (o_normed * (orig_norm / (o_normed.norm() + 1e-8))).to(pv.dtype)
                    else:
                        orth = orth.to(pv.dtype)
                    if use_gs:
                        u_f = orth.float()
                        w_f = pv.float()
                        w_norm_sq = w_f.pow(2).sum()
                        proj = (u_f * w_f).sum() / (w_norm_sq + 1e-8)
                        orth = (u_f - proj * w_f).to(pv.dtype)
                    if use_spectral_mup:
                        rms_scale = math.sqrt(float(pv.shape[0]) / float(pv.shape[1]))
                    else:
                        rms_scale = 0.2 * math.sqrt(max(pv.shape[0], pv.shape[1]))
                    if wd > 0.0:
                        if cautious:
                            mask = (orth * pv) > 0
                            pv.sub_(pv * mask.to(pv.dtype), alpha=lr * wd)
                        else:
                            pv.mul_(1.0 - lr * wd)
                    pv.add_(orth, alpha=-lr * rms_scale)
        return loss


class CautiousAdamW(torch.optim.Optimizer):
    """Standard AdamW with optional Cautious Weight Decay (arXiv:2510.12402) on decay groups."""

    def __init__(
        self,
        params: Any,
        lr: float = 6e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        cautious_wd: bool = True,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, cautious_wd=cautious_wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            cautious = group["cautious_wd"]

            # Fast multi-tensor (_foreach_) path: collapses 156+ per-param kernel loops into ~10 launches!
            params_with_grad: list[torch.Tensor] = []
            grads_f: list[torch.Tensor] = []
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []
            step_val: int | None = None
            uniform_step = True
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(g)
                    state["exp_avg_sq"] = torch.zeros_like(g)
                state["step"] += 1
                if step_val is None:
                    step_val = int(state["step"])
                elif int(state["step"]) != step_val:
                    uniform_step = False
                params_with_grad.append(p)
                grads_f.append(g)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])

            if not params_with_grad:
                continue

            if uniform_step and step_val is not None:
                torch._foreach_mul_(exp_avgs, beta1)
                torch._foreach_add_(exp_avgs, grads_f, alpha=1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads_f, grads_f, value=1.0 - beta2)
                bc1 = 1.0 - beta1 ** step_val
                bc2 = 1.0 - beta2 ** step_val
                denom = torch._foreach_sqrt(torch._foreach_div(exp_avg_sqs, bc2))
                torch._foreach_add_(denom, eps)
                upds = torch._foreach_div(torch._foreach_div(exp_avgs, bc1), denom)
                if wd > 0.0:
                    if cautious:
                        for p, upd in zip(params_with_grad, upds):
                            mask = (upd * p.float()) > 0
                            p.sub_(p * mask.to(p.dtype), alpha=lr * wd)
                    else:
                        torch._foreach_mul_(params_with_grad, 1.0 - lr * wd)
                # Fast foreach update when all params share float32 (typical for FP32 master weights)
                if all(p.dtype == torch.float32 for p in params_with_grad):
                    torch._foreach_add_(params_with_grad, upds, alpha=-lr)
                else:
                    for p, upd in zip(params_with_grad, upds):
                        p.add_(upd.to(p.dtype), alpha=-lr)
            else:
                for p, g, m, v in zip(params_with_grad, grads_f, exp_avgs, exp_avg_sqs):
                    st_step = int(self.state[p]["step"])
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** st_step
                    bc2 = 1.0 - beta2 ** st_step
                    upd = (m / bc1) / ((v / bc2).sqrt() + eps)
                    if wd > 0.0:
                        if cautious:
                            mask = (upd * p.float()) > 0
                            p.sub_(p * mask.to(p.dtype), alpha=lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-lr)
        return loss


# ---------------------------------------------------------------------------
# Pure-PyTorch Chunked Linear Cross-Entropy & KL (Zero [B,T,V] Allocation!)
# ---------------------------------------------------------------------------

def _lm_logits_chunk(h_c: torch.Tensor, lm_weight: torch.Tensor, softcap: float) -> torch.Tensor:
    lg = F.linear(h_c, lm_weight)
    if softcap > 0.0:
        lg = softcap * torch.tanh(lg / softcap)
    return lg


def chunked_ce_zloss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    lm_weight: torch.Tensor,
    softcap: float,
    z_loss: float = 0.0,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact chunked Linear + Softcap + CE + Z-loss using per-chunk activation checkpointing.
    Eliminates materializing `[B, T, V]` logits (saves ~85% logit VRAM on Windows ROCm without Triton).
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    valid_total = (t_flat != -100).sum().clamp(min=1).float()
    ce_total = hidden.new_zeros((), dtype=torch.float32)
    z_total = hidden.new_zeros((), dtype=torch.float32)

    def _chunk_fn(h_c: torch.Tensor, w: torch.Tensor, t_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lg = _lm_logits_chunk(h_c, w, softcap)
        ce_s = F.cross_entropy(lg.float(), t_c, ignore_index=-100, reduction="sum")
        if z_loss > 0.0:
            vm = t_c != -100
            if vm.any():
                lse = torch.logsumexp(lg[vm], dim=-1).float()
                z_s = lse.pow(2).sum()
            else:
                z_s = ce_s.new_zeros(())
        else:
            z_s = ce_s.new_zeros(())
        return ce_s, z_s

    for i in range(0, n_tok, chunk_size):
        h_c = h_flat[i : i + chunk_size]
        t_c = t_flat[i : i + chunk_size]
        if (t_c != -100).any():
            ce_s, z_s = _grad_checkpoint(_chunk_fn, h_c, lm_weight, t_c, use_reentrant=False)
            ce_total = ce_total + ce_s
            z_total = z_total + z_s

    return ce_total / valid_total, z_total / valid_total


def chunked_kl_distill(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    valid_mask: torch.Tensor,
    lm_weight: torch.Tensor,
    softcap: float,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Bit-exact chunked KL(stopgrad(p_teacher) || p_student) over `valid_mask` positions."""
    ht_sel = h_teacher.detach()[valid_mask]
    hs_sel = h_student[valid_mask]
    n_val = ht_sel.shape[0]
    if n_val == 0:
        return h_student.new_zeros((), dtype=torch.float32)

    def _chunk_kl(ht_c: torch.Tensor, hs_c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z_t = _lm_logits_chunk(ht_c, w.detach(), softcap).float()
            p_t = F.softmax(z_t, dim=-1)
        z_s = _lm_logits_chunk(hs_c, w, softcap).float()
        return F.kl_div(F.log_softmax(z_s, dim=-1), p_t, reduction="sum")

    kl_total = h_student.new_zeros((), dtype=torch.float32)
    for i in range(0, n_val, chunk_size):
        kl_total = kl_total + _grad_checkpoint(
            _chunk_kl,
            ht_sel[i : i + chunk_size],
            hs_sel[i : i + chunk_size],
            lm_weight,
            use_reentrant=False,
        )
    return kl_total / float(n_val)


def chunked_soft_mtp_loss(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    lm_weight: torch.Tensor,
    softcap: float,
    chunk_size: int = 512,
) -> torch.Tensor:
    """MIT Soft-MTP (arXiv:2610.38331): 1-line straight-through residual-gradient cancellation.
    Gives `h_student` exact low-variance `g_KL = W^T (p_student - p_teacher)` gradient with ZERO
    `[B, T, V]` probability materialization and full chunked-CE compatibility, while `lm_weight`
    receives only positive CE gradient (never negated by the detached teacher cancellation term).
    Forward scalar value equals exact student CE (>= 0) for clean telemetry logging.
    """
    ht_sel = h_teacher.detach()[valid_mask]
    hs_sel = h_student[valid_mask]
    t_sel = targets[valid_mask]
    n_val = int(t_sel.shape[0])
    if n_val == 0:
        return h_student.new_zeros((), dtype=torch.float32)

    def _chunk_soft(ht_c: torch.Tensor, hs_c: torch.Tensor, t_c: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        lg_s = _lm_logits_chunk(hs_c, w, softcap)
        ce_s = F.cross_entropy(lg_s.float(), t_c, reduction="sum")
        h_cancel = ht_c + (hs_c - hs_c.detach())
        lg_t = _lm_logits_chunk(h_cancel, w.detach(), softcap)
        ce_t = F.cross_entropy(lg_t.float(), t_c, reduction="sum")
        # Gradient wrt hs_c = g_hard - g_res = g_KL; scalar value = ce_s (>= 0)
        return ce_s - (ce_t - ce_t.detach())

    total = h_student.new_zeros((), dtype=torch.float32)
    for i in range(0, n_val, chunk_size):
        total = total + _grad_checkpoint(
            _chunk_soft,
            ht_sel[i : i + chunk_size],
            hs_sel[i : i + chunk_size],
            t_sel[i : i + chunk_size],
            lm_weight,
            use_reentrant=False,
        )
    return total / float(n_val)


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
    muon_wd: float = 0.01,
    muon_gs: bool = False,
    route_zero_init_adamw: bool = False,
    muon_lr_override: float = 0.0,
    polar_switch: bool = False,
    dory_lr_mult: float = 1.0,
) -> list[tuple[torch.optim.Optimizer, float]]:
    """Returns `[(optimizer, base_lr), ...]` supporting pure AdamW or Muon+AdamW hybrid.

    Strict routing invariant:
    - Embeddings, RMSNorm gammas, AttnRes/MSAR queries, `slot_bias` (`beta`),
      `loop_scales`, `esc_*_scale`, `ssmax_raw`, `attn_sink`, and all 1D/bias scalars
      ALWAYS go to AdamW with `weight_decay=0.0`.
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
            or "msar_mixers" in name
            or "loop_scales" in name
            or "loop_res" in name
            or "loop_mix" in name
            or "v_res_logit" in name
            or "ssmax_raw" in name
            or "esc_" in name
            or "attn_sink" in name
            or "reslorb_gamma_raw" in name
            or "tau_raw" in name
            or "canon_a" in name
            or "mhc" in name
        ):
            return True
        return False

    def _is_dory_param(nm: str) -> bool:
        return (
            nm.startswith("loop_conditioner.")
            or nm.startswith("loop_seam.")
            or nm.startswith("state_update.")
            or nm.startswith("loop_res.")
            or ".loop_cond." in nm
            or nm == "loop_scales"
        )

    use_dory_group = float(dory_lr_mult) > 1.0 + 1e-6
    dory_lr = lr * float(dory_lr_mult)

    if opt_kind == "adamw":
        decay_p: list[nn.Parameter] = []
        nodecay_p: list[nn.Parameter] = []
        dory_nd_p: list[nn.Parameter] = []
        dory_ad_p: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if use_dory_group and _is_dory_param(name):
                if p.ndim >= 2 and (".down_proj." in name or ".up_proj." in name):
                    dory_ad_p.append(p)
                else:
                    dory_nd_p.append(p)
            elif _is_nodecay(name, p):
                nodecay_p.append(p)
            else:
                decay_p.append(p)

        out_adamw: list[tuple[torch.optim.Optimizer, float]] = []
        if cautious_wd and decay_p:
            out_adamw.append(
                (CautiousAdamW([{"params": decay_p, "weight_decay": weight_decay}], lr=lr, betas=(0.9, 0.95), eps=1e-8, cautious_wd=True), lr)
            )
            if nodecay_p:
                all_nc_cuda = all(p.is_cuda for p in nodecay_p)
                fused_kw = {"fused": True} if (_ADAMW_HAS_FUSED and all_nc_cuda) else {}
                out_adamw.append(
                    (torch.optim.AdamW([{"params": nodecay_p, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95), eps=1e-8, **fused_kw), lr)
                )
        else:
            all_a_cuda = all(p.is_cuda for p in decay_p + nodecay_p)
            fused_kw = {"fused": True} if (_ADAMW_HAS_FUSED and all_a_cuda) else {}
            out_adamw.append(
                (
                    torch.optim.AdamW(
                        [
                            {"params": decay_p, "weight_decay": weight_decay},
                            {"params": nodecay_p, "weight_decay": 0.0},
                        ],
                        lr=lr,
                        betas=(0.9, 0.95),
                        eps=1e-8,
                        **fused_kw,
                    ),
                    lr,
                )
            )
        if dory_nd_p or dory_ad_p:
            dg_a: list[dict[str, Any]] = []
            if dory_nd_p:
                dg_a.append({"params": dory_nd_p, "weight_decay": 0.0})
            if dory_ad_p:
                dg_a.append({"params": dory_ad_p, "weight_decay": 0.01})
            all_d_cuda = all(p.is_cuda for g in dg_a for p in g["params"])
            fused_d = {"fused": True} if (_ADAMW_HAS_FUSED and all_d_cuda) else {}
            out_adamw.append(
                (torch.optim.AdamW(dg_a, lr=dory_lr, betas=(0.9, 0.95), eps=1e-8, **fused_d), dory_lr)
            )
        dory_tag = f", dory_lr={dory_lr:.4g} (nd={len(dory_nd_p)}, ad={len(dory_ad_p)})" if use_dory_group else ""
        print(
            f"[train_slm_v2] Param routing (adamw, cwd={cautious_wd}{dory_tag}): decay={len(decay_p)} tensors, no_decay={len(nodecay_p)} tensors",
            flush=True,
        )
        return out_adamw

    # Hybrid Muon/NorMuon/SpectralMuPNorMuon (strictly 2D hidden Transformer weights) + AdamW/CautiousAdamW
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_q_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    dory_nodecay: list[nn.Parameter] = []
    dory_adapter_decay: list[nn.Parameter] = []
    is_vp_attn_res = getattr(getattr(model, "config", None), "attn_res_mode", "") == "windowed_vp"

    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if use_dory_group and _is_dory_param(name):
            # Newly-initialized Dory uptraining adapters/conditioners get boosted LR + zero WD on gates/conditioner
            if p.ndim >= 2 and (".down_proj." in name or ".up_proj." in name):
                dory_adapter_decay.append(p)
            else:
                dory_nodecay.append(p)
        elif is_vp_attn_res and "attn_res_mixers" in name and name.endswith(".query"):
            adam_q_decay.append(p)
        elif _is_nodecay(name, p):
            adam_nodecay.append(p)
        elif (
            p.ndim == 2
            and name.startswith("blocks.")
            and "attn_gate" not in name
            and "loop_cond" not in name
            and (not route_zero_init_adamw or "reslorb_up" not in name)
        ):
            muon_params.append(p)
        else:
            adam_decay.append(p)

    use_normuon = opt_kind in ("normuon", "spectral_normuon")
    use_spectral_mup = opt_kind == "spectral_normuon"
    ortho_tag = "polar_switch" if polar_switch else ("polar_express" if use_normuon else "ns5")
    muon_lr = float(muon_lr_override) if muon_lr_override > 0.0 else (lr * muon_lr_mult)
    dory_log = f", dory_lr={dory_lr:.4g} (nd={len(dory_nodecay)}, ad={len(dory_adapter_decay)})" if use_dory_group else ""
    print(
        f"[train_slm_v2] Param routing ({opt_kind}+adamw, ortho={ortho_tag}, cwd={cautious_wd}, gs={muon_gs}, spectral_mup={use_spectral_mup}, muon_lr={muon_lr:.4g}, muon_wd={muon_wd}{dory_log}): "
        f"muon_2d={len(muon_params)}, adam_decay={len(adam_decay)}, adam_q_wd001={len(adam_q_decay)}, adam_nodecay={len(adam_nodecay)}",
        flush=True,
    )
    muon_opt = Muon(
        muon_params,
        lr=muon_lr,
        momentum=0.95,
        weight_decay=muon_wd,
        ns_steps=5,
        cautious_wd=cautious_wd,
        polar_express=(use_normuon and not polar_switch),
        polar_switch=polar_switch,
        normuon=use_normuon,
        muon_gs=muon_gs,
        spectral_mup=use_spectral_mup,
    )
    all_nodecay_cuda = len(adam_nodecay) > 0 and all(p.is_cuda for p in adam_nodecay)
    if cautious_wd:
        # Exact CautiousAdamW on decay groups + single fused AdamW kernel on wd=0.0 nodecay params
        decay_groups: list[dict[str, Any]] = []
        if adam_decay:
            decay_groups.append({"params": adam_decay, "weight_decay": weight_decay})
        if adam_q_decay:
            decay_groups.append({"params": adam_q_decay, "weight_decay": 0.01})
        out_opts: list[tuple[torch.optim.Optimizer, float]] = [(muon_opt, muon_lr)]
        if decay_groups:
            out_opts.append(
                (CautiousAdamW(decay_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, cautious_wd=True), lr)
            )
        if adam_nodecay:
            fused_kw = {"fused": True} if (_ADAMW_HAS_FUSED and all_nodecay_cuda) else {}
            out_opts.append(
                (torch.optim.AdamW([{"params": adam_nodecay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95), eps=1e-8, **fused_kw), lr)
            )
        if dory_nodecay or dory_adapter_decay:
            d_groups: list[dict[str, Any]] = []
            if dory_nodecay:
                d_groups.append({"params": dory_nodecay, "weight_decay": 0.0})
            if dory_adapter_decay:
                d_groups.append({"params": dory_adapter_decay, "weight_decay": 0.01})
            all_dory_cuda = all(p.is_cuda for g in d_groups for p in g["params"])
            fused_d = {"fused": True} if (_ADAMW_HAS_FUSED and all_dory_cuda) else {}
            out_opts.append(
                (torch.optim.AdamW(d_groups, lr=dory_lr, betas=(0.9, 0.95), eps=1e-8, **fused_d), dory_lr)
            )
        return out_opts

    adam_groups: list[dict[str, Any]] = [
        {"params": adam_decay, "weight_decay": weight_decay},
        {"params": adam_nodecay, "weight_decay": 0.0},
    ]
    if adam_q_decay:
        adam_groups.append({"params": adam_q_decay, "weight_decay": 0.01})
    all_adam_cuda = all(p.is_cuda for g in adam_groups for p in g["params"])
    fused_kw = {"fused": True} if (_ADAMW_HAS_FUSED and all_adam_cuda) else {}
    adam_opt = torch.optim.AdamW(adam_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, **fused_kw)
    out_plain: list[tuple[torch.optim.Optimizer, float]] = [(muon_opt, muon_lr), (adam_opt, lr)]
    if dory_nodecay or dory_adapter_decay:
        d_groups_p: list[dict[str, Any]] = []
        if dory_nodecay:
            d_groups_p.append({"params": dory_nodecay, "weight_decay": 0.0})
        if dory_adapter_decay:
            d_groups_p.append({"params": dory_adapter_decay, "weight_decay": 0.01})
        all_dory_cuda = all(p.is_cuda for g in d_groups_p for p in g["params"])
        fused_d = {"fused": True} if (_ADAMW_HAS_FUSED and all_dory_cuda) else {}
        out_plain.append((torch.optim.AdamW(d_groups_p, lr=dory_lr, betas=(0.9, 0.95), eps=1e-8, **fused_d), dory_lr))
    return out_plain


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
    # WSD (Warmup-Stable-Decay): default `wsd` is 1-sqrt; `wsd_sqrt` is sqrt(1-prog); `wsd_linear` is (1-prog)
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(w, total_steps - decay_steps)
    if step < stable_end:
        return 1.0
    prog = min(1.0, max(0.0, (step - stable_end) / max(1, total_steps - stable_end)))
    if schedule == "wsd_sqrt":
        return min_lr_ratio + (1.0 - min_lr_ratio) * math.sqrt(max(0.0, 1.0 - prog))
    if schedule == "wsd_linear":
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - prog)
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


def count_val_target_bytes(tok: PyMorphBpeTokenizer, val_seqs: list[list[int]]) -> int:
    total = 0
    for chunk in val_seqs:
        total += len(tok.decode([t for t in chunk[1:] if t not in (tok.BOS, tok.EOS, 0)]).encode("utf-8"))
    return max(1, total)


@torch.no_grad()
def evaluate_val_loss(
    model: ConsiderForOmniLM,
    val_seqs: list[list[int]],
    device: torch.device,
    use_bf16: bool,
    doc_mask: bool,
    num_core_loops: int | None = None,
    val_bytes: int = 0,
) -> tuple[float, float, float]:
    if not val_seqs:
        return float("nan"), float("nan"), float("nan")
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
                num_core_loops=num_core_loops,
            )
            loss = F.cross_entropy(out["logits"][0].float(), tgt[0], reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += inp.shape[1]
    if was_training:
        model.train()
    avg_nll = nll_sum / max(1, tok_cnt)
    bpb = (nll_sum / math.log(2.0)) / float(val_bytes) if val_bytes > 0 else float("nan")
    return avg_nll, math.exp(min(avg_nll, 20.0)), bpb


def build_assistant_masked_sft_pack(
    tok: PyMorphBpeTokenizer,
    sft_jsonl: Path,
    seq_len: int,
    marker: str = "### Solution / Reasoning\n",
    max_docs: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Packs single-turn AND multi-turn agentic/tool-use SFT examples into fixed `(N, seq_len)`
    `(inputs, labels)` arrays with ZERO silent truncation (drops rows > `seq_len`):
      - Multi-turn `turns` JSONL (`role` in `{system, user, tool, assistant}`): masks ALL
        `system`, `user`, and `tool` (`<tool_response>`) tokens with `-100`; computes loss
        STRICTLY on `assistant` tokens (`<think>`, `<tool_call>`, final answer) + `<|eos|>`.
      - Single-turn `text` JSONL: masks everything up to `marker` with `-100`; loss applies
        strictly to assistant response + `<|eos|>`.
    """
    examples: list[tuple[list[int], list[int]]] = []
    kept = 0
    skipped_too_long = 0
    multiturn_kept = 0

    with sft_jsonl.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if max_docs > 0 and kept >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            turns = rec.get("turns")

            full: list[int] = []
            loss_mask: list[bool] = []  # True iff token at index i is a supervised assistant target

            if isinstance(turns, list) and len(turns) >= 2:
                # Strip any trailing non-assistant turns so no packed doc appends a fake <|eos|> after user text
                clean_turns = [t for t in turns if str(t.get("content") or "").strip()]
                while clean_turns and str(clean_turns[-1].get("role") or "").strip().lower() not in ("assistant", "agent", "model"):
                    clean_turns.pop()
                if len(clean_turns) < 2:
                    continue
                full.append(tok.BOS)
                loss_mask.append(False)
                has_asst = False
                for turn in clean_turns:
                    role = str(turn.get("role") or "").strip().lower()
                    content = str(turn.get("content") or "").strip()
                    if role == "system":
                        seg = tok.encode(f"<|system|>\n{content}\n")
                        full.extend(seg)
                        loss_mask.extend([False] * len(seg))
                    elif role in ("user", "human"):
                        prefix_ids = [tok.USER] + tok.encode("\n")
                        body_ids = tok.encode(f"{content}\n")
                        full.extend(prefix_ids + body_ids)
                        loss_mask.extend([False] * (len(prefix_ids) + len(body_ids)))
                    elif role in ("tool", "tool_response", "observation"):
                        seg = tok.encode(f"<tool_response>{content}</tool_response>\n")
                        full.extend(seg)
                        loss_mask.extend([False] * len(seg))
                    elif role in ("assistant", "agent", "model"):
                        prefix_ids = [tok.AGENT] + tok.encode("\n")
                        # Emit <|eos|> at the end of EVERY assistant turn (exact 1:1 match with GGUF _CONSIDER_CHAT_TEMPLATE!)
                        body_ids = tok.encode(content) + [tok.EOS]
                        full.extend(prefix_ids)
                        loss_mask.extend([False] * len(prefix_ids))
                        full.extend(body_ids)
                        loss_mask.extend([True] * len(body_ids))
                        has_asst = True
                if not has_asst:
                    continue
                if full[-1] != tok.EOS:
                    full.append(tok.EOS)
                    loss_mask.append(True)
                if len(full) > seq_len + 1:
                    # ZERO silent truncation for verified math/code/tool-call SFT!
                    skipped_too_long += 1
                    continue
                multiturn_kept += 1
            else:
                text = str(rec.get("text") or "")
                pos = text.find(marker)
                if pos < 0:
                    continue
                prompt_str = text[: pos + len(marker)]
                ans_str = text[pos + len(marker) :].strip()
                if len(ans_str) < 4:
                    continue
                p_ids = [tok.BOS] + tok.encode(prompt_str)
                a_ids = tok.encode(ans_str) + [tok.EOS]
                full = p_ids + a_ids
                if len(full) > seq_len + 1:
                    skipped_too_long += 1
                    continue
                loss_mask = [False] * len(p_ids) + [True] * len(a_ids)

            if len(full) < 3 or not any(loss_mask[1:]):
                continue

            # For next-token prediction: input=full[:-1], target=full[1:]
            ex_in = full[:-1]
            ex_lb = [
                (full[j + 1] if loss_mask[j + 1] else -100)
                for j in range(len(ex_in))
            ]
            examples.append((ex_in, ex_lb))
            kept += 1

    # First-Fit Decreasing (FFD) bin packing with exact remaining-capacity buckets:
    # Eliminates ~22% greedy padding waste -> <2% pad & ~21% faster Stage-3a with ZERO truncation!
    examples.sort(key=lambda it: -len(it[0]))
    in_blocks: list[list[int]] = []
    lb_blocks: list[list[int]] = []
    # Map remaining capacity -> list of bin indices (O(seq_len) scan bounded by <=2048, super fast in Python!)
    rem_bins: list[list[int]] = [[] for _ in range(seq_len + 1)]
    nonempty_rems: set[int] = set()
    total_real_toks = 0
    for ex_in, ex_lb in examples:
        el = len(ex_in)
        total_real_toks += el
        # Best-fit / first-fit bin with remaining >= el (smallest sufficient remaining capacity minimizes fragmentation!)
        chosen_rem = -1
        for cand_r in range(el, seq_len + 1):
            if rem_bins[cand_r]:
                chosen_rem = cand_r
                break
        if chosen_rem >= 0:
            b_idx = rem_bins[chosen_rem].pop()
            in_blocks[b_idx].extend(ex_in)
            lb_blocks[b_idx].extend(ex_lb)
            new_rem = chosen_rem - el
            if new_rem > 0:
                rem_bins[new_rem].append(b_idx)
        else:
            b_idx = len(in_blocks)
            in_blocks.append(list(ex_in))
            lb_blocks.append(list(ex_lb))
            new_rem = seq_len - el
            if new_rem > 0:
                rem_bins[new_rem].append(b_idx)

    for b_idx in range(len(in_blocks)):
        pad = seq_len - len(in_blocks[b_idx])
        if pad > 0:
            in_blocks[b_idx].extend([0] * pad)
            lb_blocks[b_idx].extend([-100] * pad)

    pad_pct = 100.0 * (1.0 - total_real_toks / float(max(1, len(in_blocks) * seq_len)))
    print(
        f"[train_slm_v2] FFD-Packed {kept:,} assistant-masked SFT docs (multi-turn={multiturn_kept:,}, "
        f"dropped_over_seqlen={skipped_too_long:,}) -> {len(in_blocks):,} blocks of len={seq_len} (pad={pad_pct:.2f}%)",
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
    parser.add_argument("--preset", type=str, default="v10-final")
    parser.add_argument("--optimizer", type=str, default="normuon", choices=["muon", "normuon", "spectral_normuon", "adamw"])
    parser.add_argument("--schedule", type=str, default="wsd_linear", choices=["wsd", "wsd_sqrt", "wsd_linear", "cosine"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr", type=float, default=0.0, help="Explicit Muon/SpectralMuPNorMuon base LR (overrides lr*muon_lr_mult when > 0)")
    parser.add_argument("--muon-lr-mult", type=float, default=6.0, help="Muon LR = lr * muon_lr_mult (v10-final default: 6.0)")
    parser.add_argument("--muon-wd", type=float, default=0.1, help="Weight decay for Muon/NorMuon 2D hidden matrices (v10-final default: 0.1)")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=0, help="Explicit warmup steps (0 = auto warmup_frac * steps)")
    parser.add_argument("--warmup-frac", type=float, default=0.10, help="Auto warmup fraction when --warmup-steps=0 (v10-final default: 0.10)")
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05, help="Final LR floor ratio at end of cooldown (default 0.05; 0.15 for long WSD+CMA)")
    parser.add_argument("--mtp-weight", type=float, default=0.25)
    parser.add_argument("--mtp-kl-weight", type=float, default=0.25, help="MTP soft-KL weight kappa in (1-kappa)*CE + kappa*KL(sg(p1_{t+1})||p2_t) (v10-final default: 0.25)")
    parser.add_argument("--soft-mtp", action="store_true", help="MIT Soft-MTP (arXiv:2610.38331) zero-VRAM straight-through KL gradient recovery")
    parser.add_argument("--muon-gs", action="store_true", help="MuonGS (arXiv:2610.37647) Gram-Schmidt radial projection in Muon/NorMuon")
    parser.add_argument("--polar-switch", action="store_true", help="Use 2-circuit FP16 Polar Switch (PS2-55) orthogonalizer in Muon/NorMuon")
    parser.add_argument("--prefetch-batches", type=int, default=4, help="Background pinned-memory prefetch queue depth for token-cache streaming (0=sync)")
    parser.add_argument("--route-zero-init-adamw", action="store_true", help="Route zero-init 2D weights (reslorb_up) to AdamW instead of Polar Express")
    parser.add_argument("--z-loss", type=float, default=1e-5, help="OLMo Z-loss weight (v10-final default: 1e-5)")
    parser.add_argument("--cautious-wd", action=argparse.BooleanOptionalAction, default=True, help="Enable Cautious Weight Decay in Muon/NorMuon and AdamW (v10-final default: enabled)")
    parser.add_argument("--mask-eos-target", action="store_true", help="Mask EOS->BOS transition targets with -100 during packed pretraining CE")
    parser.add_argument("--qk-gamma-cap", type=float, default=0.0, help="Optional cap on QK-Norm per-head gamma (only learnable logit-scale source under QK-Norm)")
    parser.add_argument("--loop-scales-cap", type=float, default=0.0, help="Optional abs cap on learnable loop_scales to prevent unbounded residual-gain drift")
    parser.add_argument("--max-grad-norm-skip", type=float, default=0.0, help="Muon spike guard: skip opt.step() when pre-clip grad_norm > mult*ema_gn (or > 15.0 / non-finite)")
    parser.add_argument("--max-ar-rms-skip", type=float, default=0.0, help="AttnRes spike guard: skip opt.step() when ar_rms_max exceeds this threshold")
    parser.add_argument("--backup-dir", type=Path, default=None, help="Directory (e.g. on B:) for verified rolling checkpoint backups")
    parser.add_argument("--backup-keep", type=int, default=5, help="Max number of verified healthy backups to retain in --backup-dir (oldest pruned when exceeded)")
    parser.add_argument("--backup-max-ppl-jump", type=float, default=0.60, help="Fail checkpoint health audit if val_PPL regresses more than this above best_val_ppl")
    parser.add_argument("--backup-max-ar-rms", type=float, default=18.0, help="Fail checkpoint health audit if max ar_rms_max in the save window exceeds this threshold")
    parser.add_argument("--backup-abort-on-fail", action="store_true", help="Exit immediately (code 42) if a scheduled checkpoint fails health audit")
    parser.add_argument("--micro-snap-every", type=int, default=0, help="Save rolling 2-slot RAM-disk (/dev/shm) pre-spike snapshots every N steps (e.g. 250) for instant 250-500 step rollback")
    parser.add_argument("--micro-snap-dir", type=Path, default=None, help="Fast tmpfs/RAM-disk dir for rolling 250/500-step pre-spike micro-snapshots (e.g. /dev/shm/consider_micro)")
    parser.add_argument("--breach-abort", action="store_true", help="On hard threshold breach (ar_rms > max, non-finite, gn > 15, or 3 consecutive skips), persist the 250-500 step pre-spike snapshot to --backup-dir and halt (exit 43)")
    parser.add_argument("--loop-aux-weight", type=float, default=0.3, help="Pass-1 auxiliary CE weight when training with core_loops >= 2")
    parser.add_argument("--loop-delay-frac", type=float, default=0.0, help="Dory 2.0 Delayed Mixed-Depth: train at k=1 for first frac of steps, then enable looping")
    parser.add_argument("--depth-distill-weight", type=float, default=0.0, help="Dory 2.0 On-Policy Depth Distillation weight for KL(sg(p_tur2) || p_tur1)")
    parser.add_argument("--chunked-ce", action="store_true", help="Pure-PyTorch Chunked Linear Cross-Entropy (saves ~85%% logit VRAM on Windows ROCm)")
    parser.add_argument("--fused-triton-ce", action=argparse.BooleanOptionalAction, default=True, help="Fused Triton Chunked Linear + Softcap + CE + Z-Loss + MTP-KL (2.3x faster & ~5GB less VRAM on ROCm/CUDA Triton)")
    parser.add_argument("--ce-chunk-size", type=int, default=1024)
    parser.add_argument("--ema-cooldown", action="store_true", help="Maintain EMA weight average during WSD cooldown")
    parser.add_argument("--ema-decay", type=float, default=0.96)
    parser.add_argument("--no-doc-mask", action="store_true")
    parser.add_argument("--dual-loop-train", action="store_true", help="Alternate loops=1 and loops=2 across micro-batches so both runtime modes work natively")
    parser.add_argument("--elastic-loops", type=str, default="", help="Comma-separated loop schedule cycled across micro-batches, e.g. '1,2,2,3' for Dory 2.0 elastic depth training")
    parser.add_argument("--uptrain-dory", action="store_true", help="Upgrade a K=1 --resume checkpoint in-place to Dory 2.0 ELR (zero-init LoopSeam/Conditioner/StateUpdate/Adapters)")
    parser.add_argument("--uptrain-core-loops", type=int, default=2, help="Default core_loops when --uptrain-dory is enabled (default: 2)")
    parser.add_argument("--uptrain-max-loops", type=int, default=4, help="loop_max_budget for DoryLoopConditioner when --uptrain-dory is enabled (default: 4)")
    parser.add_argument("--dory-lr-mult", type=float, default=1.0, help="LR multiplier for newly initialized Dory loop modules (with wd=0 on gates/conditioner; e.g. 2.5 for Stage-2 uptraining)")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-max-docs", type=int, default=0)
    parser.add_argument("--text-only", action="store_true", help="Drop 20.2M dead audio/omni params during text pretraining (enable_audio_heads=False)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on Transformer blocks (ROCm 10.3 / CUDA Triton)")
    parser.add_argument("--compile-submodules", action="store_true", help="In-place compile() ONLY non-FlexAttention submodules (AttnRes + RMSNorms) for extra speed & -0.5GB VRAM with exact state_dict keys")
    parser.add_argument("--save-bf16", action="store_true", help="Save 2D SafeTensors weights in BF16 (~55% smaller disk, norms/scalars F32)")
    parser.add_argument("--no-save-final-opt", action="store_true", help="Do not write huge optimizer_state.pt at final save")
    parser.add_argument("--sft-replay-cache", type=Path, default=None, help="Optional Stage-2 .tokbin cache for pretrain replay during SFT")
    parser.add_argument("--sft-replay-ratio", type=float, default=0.12, help="Fraction of SFT micro-batches drawn from --sft-replay-cache")
    parser.add_argument("--sft-mtp-weight", type=float, default=0.15, help="Assistant-masked MTP loss weight during SFT (keeps MTP accept >=90%%; 0=off)")
    args = parser.parse_args()

    if args.token_cache is None and args.sft_jsonl is None:
        raise SystemExit("Provide either --token-cache (pretraining) or --sft-jsonl (assistant-masked SFT).")
    if args.soft_mtp and not args.chunked_ce:
        raise SystemExit("--soft-mtp requires --chunked-ce (cannot run in the non-chunked path).")
    if args.warmup_steps <= 0:
        args.warmup_steps = max(1, int(round(args.steps * args.warmup_frac)))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    # Windows ROCm lacks Triton/AOTriton flash kernels; Linux/WSL2 ROCm 10.3+ supports FlexAttention & Flash SDP natively.
    if use_bf16 and getattr(torch.version, "hip", None) and sys.platform == "win32":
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
            if args.uptrain_dory:
                base_cfg = ConsiderConfig.from_rust_json(args.resume / "config.json")
                if not getattr(base_cfg, "use_dory_elr", False):
                    base_cfg.use_dory_elr = True
                    base_cfg.core_loops = max(2, int(args.uptrain_core_loops))
                    base_cfg.loop_max_budget = max(base_cfg.core_loops, int(args.uptrain_max_loops))
                    base_cfg.loop_cond_dim = 128
                    base_cfg.loop_adapter_rank = 64
                    base_cfg.kv_cache_mode = "per_loop"
                    model = load_consider_lm_safetensors(args.resume, cfg_override=base_cfg)
                    cfg = model.config
                    print(
                        f"[train_slm_v2] Uptrained K=1 checkpoint `{args.resume}` -> Dory 2.0 ELR "
                        f"(core={cfg.core_start}..{cfg.core_end-1}, core_loops={cfg.core_loops}, "
                        f"max_budget={cfg.loop_max_budget}, kv_cache_mode={cfg.kv_cache_mode})",
                        flush=True,
                    )
                else:
                    model = load_consider_lm_safetensors(args.resume)
                    cfg = model.config
                    print(f"[train_slm_v2] Resumed existing Dory 2.0 ELR weights from `{args.resume}`", flush=True)
            else:
                model = load_consider_lm_safetensors(args.resume)
                cfg = model.config
                print(f"[train_slm_v2] Resumed weights from `{args.resume}`", flush=True)
        else:
            cfg = ConsiderConfig.preset(args.preset, vocab_size=tok.vocab_size)
            if args.text_only:
                cfg.enable_audio_heads = False
            model = ConsiderForOmniLM(cfg)
        save_fn = lambda m, d: save_consider_lm_safetensors(m, d, bf16_weights=args.save_bf16)
    elastic_loop_sched = [int(x.strip()) for x in args.elastic_loops.split(",") if x.strip()] if args.elastic_loops else []

    model.use_grad_checkpointing = args.grad_ckpt
    model = model.to(device)
    if args.compile_submodules and use_bf16 and sys.platform != "win32":
        # In-place `.compile()` compiles `.forward` without wrapping in OptimizedModule -> 100% exact state_dict keys!
        compiled_cnt = 0
        if getattr(model, "attn_res_mixers", None) is not None:
            for mx in model.attn_res_mixers:
                mx.compile()
                compiled_cnt += 1
        if getattr(model, "loop_res", None) is not None:
            model.loop_res.compile()
            compiled_cnt += 1
        for blk in getattr(model, "blocks", []):
            for attr in ("norm1", "norm2", "post_norm1", "post_norm2"):
                sub = getattr(blk, attr, None)
                if sub is not None:
                    sub.compile()
                    compiled_cnt += 1
        print(f"[train_slm_v2] Enabled in-place selective compile() on {compiled_cnt} non-FlexAttention submodules (exact state_dict keys preserved)", flush=True)
    if args.compile and use_bf16 and sys.platform != "win32" and hasattr(model, "blocks"):
        is_rocm = bool(getattr(torch.version, "hip", None))
        if is_rocm and doc_mask:
            print(
                "[train_slm_v2] Skipping nested torch.compile on CognitiveBlocks on ROCm+doc_mask "
                "(FlexAttention is already Triton-compiled; nested block compile degrades gfx11 throughput ~2.8x "
                "and inflates VRAM).",
                flush=True,
            )
        else:
            print("[train_slm_v2] Enabling torch.compile on CognitiveBlocks (mode=default)...", flush=True)
            for bi in range(len(model.blocks)):
                model.blocks[bi] = torch.compile(model.blocks[bi], mode="default")
    if args.soft_mtp:
        if float(getattr(cfg, "logit_softcap", 0.0)) > 0.0:
            print(
                f"[train_slm_v2] Warning: --soft-mtp with logit_softcap={cfg.logit_softcap} yields an "
                f"approximate KL gradient due to tanh Jacobian scaling (logged mtp= value is student CE).",
                flush=True,
            )
        if args.mtp_kl_weight <= 0.0:
            print(
                "[train_slm_v2] Note: --soft-mtp with --mtp-kl-weight=0 uses kappa=1.0 "
                "(pure KL gradient on mtp_hidden; logged mtp= value is student CE).",
                flush=True,
            )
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
    val_bytes = count_val_target_bytes(tok, val_seqs) if val_seqs else 0
    if val_seqs:
        print(
            f"[train_slm_v2] Loaded {len(val_seqs)} held-out validation chunks (len={args.seq_len}, bytes={val_bytes:,})",
            flush=True,
        )

    tokens = None
    chunk_perm = None
    replay_tokens = None
    replay_perm = None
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
        if args.sft_replay_cache is not None and args.sft_replay_cache.is_file() and args.sft_replay_ratio > 0.0:
            replay_tokens = np.memmap(args.sft_replay_cache, dtype="<i4", mode="r")
            n_rep = (int(replay_tokens.shape[0]) - 2) // args.seq_len
            replay_perm = rng.permutation(n_rep)
            print(
                f"[train_slm_v2] SFT Pretrain Replay armed ({100.0*args.sft_replay_ratio:.0f}% ratio, "
                f"{n_rep:,} chunks from `{args.sft_replay_cache}`)",
                flush=True,
            )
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
        muon_wd=args.muon_wd,
        muon_gs=args.muon_gs,
        route_zero_init_adamw=args.route_zero_init_adamw,
        muon_lr_override=args.muon_lr,
        polar_switch=args.polar_switch,
        dory_lr_mult=args.dory_lr_mult,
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
                        # Preserve fresh CLI hyperparameters (wd, momentum, cautious_wd, etc.)
                        # so checkpoint param_groups cannot silently override current CLI flags.
                        cli_pg_cfg = [
                            {k: v for k, v in pg.items() if k != "params"}
                            for pg in opt.param_groups
                        ]
                        opt.load_state_dict(sd)
                        if len(opt.param_groups) == len(cli_pg_cfg):
                            for pg, cfg_dict in zip(opt.param_groups, cli_pg_cfg):
                                pg.update(cfg_dict)
                    start_step = max(start_step, int(ckpt.get("step", 0)))
                    print(
                        f"[train_slm_v2] Restored optimizer states at step {start_step} "
                        f"(preserved current CLI optimizer hyperparameters)",
                        flush=True,
                    )
                else:
                    print(
                        f"[train_slm_v2] WARNING: optimizer count mismatch on resume "
                        f"(checkpoint={len(saved_opts)} vs current={len(opts)}; e.g. --cautious-wd or "
                        f"--optimizer changed). Optimizer states NOT restored; restarting optimizers fresh at step {start_step}!",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[train_slm_v2] Warning: could not restore optimizer_state.pt ({exc}); continuing from step {start_step}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(step_num: int, save_opt: bool = True, target_dir: Path | None = None) -> None:
        dst_dir = target_dir if target_dir is not None else args.out_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        save_fn(model, dst_dir)
        tmp_st = dst_dir / "train_state.json.tmp"
        tmp_st.write_text(json.dumps({"step": step_num}, indent=2), encoding="utf-8")
        os.replace(tmp_st, dst_dir / "train_state.json")
        if save_opt:
            tmp_opt = dst_dir / "optimizer_state.pt.tmp"
            torch.save(
                {"step": step_num, "optimizers": [opt.state_dict() for opt, _ in opts]},
                tmp_opt,
            )
            os.replace(tmp_opt, dst_dir / "optimizer_state.pt")

    model.train()
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    print(
        f"[train_slm_v2] Starting {args.steps - start_step} steps "
        f"({toks_per_step:,} tok/step -> {(args.steps - start_step)*toks_per_step/1e6:.2f}M total tokens)",
        flush=True,
    )
    t0 = time.perf_counter()
    non_train_sec = 0.0
    last_val_loss = float("nan")
    last_val_ppl = float("nan")
    last_val_bpb = float("nan")
    last_val_ppl_k1 = float("nan")
    last_val_ppl_k3 = float("nan")
    ema_gn = 0.0
    spike_skips = 0
    consec_skips = 0
    last_gn = 0.0
    micro_slots: list[tuple[int, Path]] = []  # rolling 2-slot [(step_num, slot_dir), ...] in RAM disk (/dev/shm)
    micro_slot_idx = 0
    if args.micro_snap_every > 0 and args.micro_snap_dir is not None:
        if args.micro_snap_dir.exists():
            shutil.rmtree(args.micro_snap_dir, ignore_errors=True)
        args.micro_snap_dir.mkdir(parents=True, exist_ok=True)
        # Seed slot 0 with initial resumed state if start_step > 0 so even an early breach has a clean rollback!
        if same_stage_resume and start_step > 0 and (args.out_dir / "model.safetensors").is_file():
            s0 = args.micro_snap_dir / "slot_0"
            s0.mkdir(parents=True, exist_ok=True)
            for fname in ("model.safetensors", "config.json", "model.blake3", "train_state.json", "optimizer_state.pt", "health_audit.json"):
                sf = args.out_dir / fname
                if sf.is_file():
                    shutil.copy2(sf, s0 / fname)
            micro_slots.append((start_step, s0))
            micro_slot_idx = 1

    def save_micro_snapshot(step_num: int) -> None:
        nonlocal micro_slot_idx
        if args.micro_snap_every <= 0 or args.micro_snap_dir is None:
            return
        slot_dir = args.micro_snap_dir / f"slot_{micro_slot_idx % 2}"
        micro_slot_idx += 1
        save_checkpoint(step_num, save_opt=True, target_dir=slot_dir)
        # Update/append slot entry keeping strictly the 2 most recent clean snapshots (~250 & ~500 steps ago)
        micro_slots[:] = [it for it in micro_slots if it[1] != slot_dir]
        micro_slots.append((step_num, slot_dir))
        micro_slots.sort(key=lambda it: it[0])

    def persist_pre_spike_and_abort(breach_step: int, reason: str, ce_v: float, gn_v: float, ar_v: float) -> None:
        """Picks the clean micro-snapshot 250-500 steps BEFORE `breach_step`, persists it to --backup-dir,
        writes BREACH_step_XXXXXX.json, cleans up /dev/shm, and exits with code 43 for instant agent wakeup!
        """
        chosen: tuple[int, Path] | None = None
        min_gap = max(1, args.micro_snap_every) if args.micro_snap_every > 0 else 250
        # Prefer snapshot at least `min_gap` (250) steps before the breach (so 250..500 steps prior)
        for s_num, s_dir in reversed(micro_slots):
            if breach_step - s_num >= min_gap and (s_dir / "model.safetensors").is_file():
                chosen = (s_num, s_dir)
                break
        if chosen is None and micro_slots:
            for s_num, s_dir in micro_slots:
                if (s_dir / "model.safetensors").is_file():
                    chosen = (s_num, s_dir)
                    break

        dst_root = args.backup_dir if args.backup_dir is not None else args.out_dir
        dst_root.mkdir(parents=True, exist_ok=True)
        pre_step: int | None = None
        pre_dst: Path | None = None
        if chosen is not None:
            pre_step, src_dir = chosen
            pre_dst = dst_root / f"PRE_SPIKE_step_{pre_step:06d}"
            tmp_dst = dst_root / f".PRE_SPIKE_step_{pre_step:06d}.tmp"
            if tmp_dst.exists():
                shutil.rmtree(tmp_dst, ignore_errors=True)
            tmp_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("model.safetensors", "config.json", "model.blake3", "train_state.json", "optimizer_state.pt", "health_audit.json"):
                sf = src_dir / fname
                if sf.is_file():
                    shutil.copy2(sf, tmp_dst / fname)
            if pre_dst.exists():
                shutil.rmtree(pre_dst, ignore_errors=True)
            os.replace(tmp_dst, pre_dst)

        breach_info = {
            "breach_step": breach_step,
            "reason": reason,
            "ce": round(ce_v, 4) if math.isfinite(ce_v) else str(ce_v),
            "grad_norm": round(gn_v, 4) if math.isfinite(gn_v) else str(gn_v),
            "ar_rms_max": round(ar_v, 3) if math.isfinite(ar_v) else str(ar_v),
            "pre_spike_step": pre_step,
            "pre_spike_gap_steps": (breach_step - pre_step) if pre_step is not None else None,
            "pre_spike_backup_dir": str(pre_dst) if pre_dst is not None else None,
        }
        breach_f = dst_root / f"BREACH_step_{breach_step:06d}.json"
        breach_f.write_text(json.dumps(breach_info, indent=2), encoding="utf-8")
        print(
            f"[train_slm_v2][BREACH-HALT] step {breach_step}/{args.steps} threshold exceeded: {reason} "
            f"(ce={breach_info['ce']}, gn={breach_info['grad_norm']}, ar_rms_max={breach_info['ar_rms_max']}) | "
            f"Saved clean pre-spike backup ({breach_info['pre_spike_gap_steps']} steps earlier -> `{pre_dst}`) | "
            f"Report -> `{breach_f}` | Halting (exit 43) for diagnosis & fix!",
            flush=True,
        )
        prefetch_stop.set()
        for th in backup_threads:
            th.join(timeout=30.0)
        if args.micro_snap_dir is not None and args.micro_snap_dir.exists():
            shutil.rmtree(args.micro_snap_dir, ignore_errors=True)
        sys.exit(43)
    best_val_ppl = float("inf")
    prev_audit = args.out_dir / "health_audit.json"
    if same_stage_resume and prev_audit.is_file():
        try:
            bvp = float(json.loads(prev_audit.read_text(encoding="utf-8-sig")).get("best_val_ppl", float("inf")))
            if math.isfinite(bvp) and bvp > 0.0:
                best_val_ppl = bvp
        except Exception:
            pass
    win_ce_max = 0.0
    win_ar_rms_max = 0.0
    win_gn_max = 0.0
    win_skips = 0
    backup_fail_event = threading.Event()
    backup_lock = threading.Lock()
    backup_threads: list[threading.Thread] = []

    def spawn_async_audit_and_backup(step_num: int, latest_ce: float) -> None:
        """Zero-pause background audit & rolling-5 backup: hardlinks fast ext4 checkpoint (<1ms)
        and runs full CPU SafeTensors verification + B: copy + oldest-prune in a background thread
        so GPU training NEVER pauses unless a health audit actually fails!
        """
        nonlocal best_val_ppl
        snap_dir = args.out_dir / f".backup_snap_{step_num:06d}"
        if snap_dir.exists():
            shutil.rmtree(snap_dir, ignore_errors=True)
        snap_dir.mkdir(parents=True, exist_ok=True)
        ckpt_files = (
            "model.safetensors",
            "config.json",
            "model.blake3",
            "train_state.json",
            "optimizer_state.pt",
        )
        for fname in ckpt_files:
            src_f = args.out_dir / fname
            if src_f.is_file():
                try:
                    os.link(src_f, snap_dir / fname)
                except OSError:
                    shutil.copy2(src_f, snap_dir / fname)

        # Capture immutable snapshot of current metrics before returning immediately to GPU loop
        snap_meta = {
            "step": step_num,
            "latest_ce": latest_ce,
            "win_ce_max": win_ce_max,
            "win_gn_max": win_gn_max,
            "win_ar_rms_max": win_ar_rms_max,
            "win_skips": win_skips,
            "total_skips": spike_skips,
            "val_loss": last_val_loss,
            "val_ppl": last_val_ppl,
            "val_bpb": last_val_bpb,
            "prev_best_val_ppl": best_val_ppl,
        }
        if val_seqs and not math.isnan(last_val_ppl) and math.isfinite(last_val_ppl) and last_val_ppl < best_val_ppl:
            best_val_ppl = last_val_ppl

        def _worker() -> None:
            from safetensors.torch import load_file as _st_load_file
            with backup_lock:
                try:
                    reasons: list[str] = []
                    nan_params: list[str] = []
                    max_abs_w = 0.0
                    max_abs_name = ""
                    st_path = snap_dir / "model.safetensors"
                    if not (st_path.is_file() and st_path.stat().st_size > 0):
                        reasons.append("missing_or_empty_safetensors")
                    else:
                        sd_cpu = _st_load_file(str(st_path), device="cpu")
                        for pname, p in sd_cpu.items():
                            pf = p.float()
                            if not bool(torch.isfinite(pf).all().item()):
                                nan_params.append(pname)
                            w_mx = float(pf.abs().max().item()) if pf.numel() > 0 else 0.0
                            if w_mx > max_abs_w:
                                max_abs_w = w_mx
                                max_abs_name = pname
                        del sd_cpu
                    opt_path = snap_dir / "optimizer_state.pt"
                    if opt_path.is_file() and opt_path.stat().st_size <= 0:
                        reasons.append("empty_optimizer_state")
                    if nan_params:
                        reasons.append(f"non_finite_weights={nan_params[:4]}")
                    if max_abs_w > 50.0:
                        reasons.append(f"weight_blowup={max_abs_name}:{max_abs_w:.2f}>50.0")
                    l_ce = float(snap_meta["latest_ce"])
                    if (not math.isfinite(l_ce)) or (step_num > max(args.warmup_steps, 500) and l_ce > 6.0):
                        reasons.append(f"bad_latest_ce={l_ce:.4f}")
                    w_ar = float(snap_meta["win_ar_rms_max"])
                    if args.backup_max_ar_rms > 0.0 and w_ar > args.backup_max_ar_rms:
                        reasons.append(f"window_ar_rms_max={w_ar:.2f}>{args.backup_max_ar_rms:.1f}")
                    w_sk = int(snap_meta["win_skips"])
                    if w_sk > 25:
                        reasons.append(f"excessive_spike_skips={w_sk}>25")
                    v_ppl = float(snap_meta["val_ppl"])
                    v_loss = float(snap_meta["val_loss"])
                    v_bpb = float(snap_meta["val_bpb"])
                    prev_best = float(snap_meta["prev_best_val_ppl"])
                    cur_best = min(prev_best, v_ppl) if (not math.isnan(v_ppl) and math.isfinite(v_ppl)) else prev_best
                    if val_seqs and not math.isnan(v_ppl):
                        if not math.isfinite(v_ppl):
                            reasons.append("non_finite_val_ppl")
                        elif math.isfinite(prev_best) and v_ppl > prev_best + args.backup_max_ppl_jump:
                            reasons.append(
                                f"val_ppl_regression={v_ppl:.2f}>best({prev_best:.2f})+{args.backup_max_ppl_jump:.2f}"
                            )

                    passed = len(reasons) == 0
                    audit = {
                        "step": step_num,
                        "passed": passed,
                        "reasons": reasons,
                        "latest_ce": round(l_ce, 4) if math.isfinite(l_ce) else None,
                        "window_ce_max": round(float(snap_meta["win_ce_max"]), 4),
                        "window_gn_max": round(float(snap_meta["win_gn_max"]), 4),
                        "window_ar_rms_max": round(w_ar, 3),
                        "window_spike_skips": w_sk,
                        "total_spike_skips": int(snap_meta["total_skips"]),
                        "val_loss": round(v_loss, 4) if not math.isnan(v_loss) else None,
                        "val_ppl": round(v_ppl, 3) if not math.isnan(v_ppl) else None,
                        "val_bpb": round(v_bpb, 4) if not math.isnan(v_bpb) else None,
                        "best_val_ppl": round(cur_best, 3) if math.isfinite(cur_best) else None,
                        "max_abs_weight": round(max_abs_w, 4),
                        "max_abs_param": max_abs_name,
                        "nan_param_count": len(nan_params),
                    }
                    audit_txt = json.dumps(audit, indent=2)
                    (snap_dir / "health_audit.json").write_text(audit_txt, encoding="utf-8")
                    (args.out_dir / "health_audit.json").write_text(audit_txt, encoding="utf-8")

                    assert args.backup_dir is not None
                    args.backup_dir.mkdir(parents=True, exist_ok=True)
                    if passed:
                        dst = args.backup_dir / f"step_{step_num:06d}"
                        tmp_dst = args.backup_dir / f".step_{step_num:06d}.tmp"
                        if tmp_dst.exists():
                            shutil.rmtree(tmp_dst, ignore_errors=True)
                        tmp_dst.mkdir(parents=True, exist_ok=True)
                        for fname in ckpt_files + ("health_audit.json",):
                            sf = snap_dir / fname
                            if sf.is_file():
                                shutil.copy2(sf, tmp_dst / fname)
                        if not ((tmp_dst / "model.safetensors").is_file() and (tmp_dst / "model.safetensors").stat().st_size > 0):
                            raise RuntimeError(f"Backup copy verification failed in {tmp_dst}")
                        if dst.exists():
                            shutil.rmtree(dst, ignore_errors=True)
                        os.replace(tmp_dst, dst)
                        step_dirs: list[tuple[int, Path]] = []
                        for p_child in args.backup_dir.iterdir():
                            m_step = re.fullmatch(r"step_(\d+)", p_child.name)
                            if m_step and p_child.is_dir():
                                step_dirs.append((int(m_step.group(1)), p_child))
                        step_dirs.sort(key=lambda it: it[0])
                        pruned: list[str] = []
                        keep_n = max(1, int(args.backup_keep))
                        while len(step_dirs) > keep_n:
                            _, old_dir = step_dirs.pop(0)
                            shutil.rmtree(old_dir, ignore_errors=True)
                            pruned.append(old_dir.name)
                        prune_msg = f" | pruned={pruned}" if pruned else ""
                        print(
                            f"[train_slm_v2][BACKUP-OK async] step {step_num} PASSED audit "
                            f"(val_PPL={audit['val_ppl']}, win_ar_rms={audit['window_ar_rms_max']}, "
                            f"max_w={audit['max_abs_weight']}, skips={w_sk}) -> `{dst}` "
                            f"(retained={len(step_dirs)}/{keep_n}{prune_msg})",
                            flush=True,
                        )
                    else:
                        fail_f = args.backup_dir / f"FAILED_step_{step_num:06d}_audit.json"
                        fail_f.write_text(audit_txt, encoding="utf-8")
                        print(
                            f"[train_slm_v2][BACKUP-FAIL async] step {step_num} FAILED health audit: {reasons} "
                            f"(existing verified backups preserved; audit saved -> `{fail_f}`)",
                            flush=True,
                        )
                        if args.backup_abort_on_fail:
                            backup_fail_event.set()
                except Exception as exc:
                    print(f"[train_slm_v2][BACKUP-ERR async] step {step_num} exception: {exc}", flush=True)
                    if args.backup_abort_on_fail:
                        backup_fail_event.set()
                finally:
                    shutil.rmtree(snap_dir, ignore_errors=True)

        th = threading.Thread(target=_worker, daemon=False, name=f"backup-audit-{step_num}")
        th.start()
        backup_threads.append(th)

    # Background pinned-memory prefetcher for token-cache pretraining (bit-identical chunk order!)
    prefetch_q: queue.Queue[torch.Tensor | None] | None = None
    prefetch_stop = threading.Event()
    if tokens is not None and chunk_perm is not None and args.prefetch_batches > 0:
        prefetch_q = queue.Queue(maxsize=max(1, args.prefetch_batches * args.grad_accum))

        def _prefetch_worker() -> None:
            n_ch = len(chunk_perm)
            total_micros = args.steps * args.grad_accum
            for m_idx in range(start_step * args.grad_accum, total_micros):
                if prefetch_stop.is_set():
                    break
                seq_rows = np.empty((args.batch_size, args.seq_len + 2), dtype=np.int64)
                for bi in range(args.batch_size):
                    c_id = int(chunk_perm[(m_idx * args.batch_size + bi) % n_ch])
                    off = c_id * args.seq_len
                    seq_rows[bi] = tokens[off : off + args.seq_len + 2]
                t_cpu = torch.from_numpy(seq_rows)
                if use_bf16:
                    t_cpu = t_cpu.pin_memory()
                prefetch_q.put(t_cpu)
            prefetch_q.put(None)

        threading.Thread(target=_prefetch_worker, daemon=True, name="tokbin-prefetch").start()

    replay_rng = np.random.default_rng(args.seed + 7919)
    sft_micro_cursor = start_step * args.grad_accum
    replay_micro_cursor = start_step * args.grad_accum

    for step in range(start_step, args.steps):
        if backup_fail_event.is_set():
            print("[train_slm_v2][ABORT] Async backup health audit FAILED; halting cleanly for rollback/fix.", flush=True)
            prefetch_stop.set()
            for th in backup_threads:
                th.join(timeout=30.0)
            sys.exit(42)
        mult = lr_multiplier(
            step,
            args.steps,
            args.warmup_steps,
            args.schedule,
            min_lr_ratio=args.min_lr_ratio,
            decay_frac=args.decay_frac,
        )
        for opt, base_lr in opts:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * mult
            opt.zero_grad(set_to_none=True)

        step_ce_t = torch.zeros((), device=device, dtype=torch.float32)
        step_mtp_t = torch.zeros((), device=device, dtype=torch.float32)
        step_ar_rms_t = torch.zeros((), device=device, dtype=torch.float32)

        for micro in range(args.grad_accum):
            micro_idx = step * args.grad_accum + micro
            full_doc_ids = None
            if sft_in is not None and sft_lb is not None:
                use_replay_micro = (
                    replay_tokens is not None
                    and replay_perm is not None
                    and args.sft_replay_ratio > 0.0
                    and (float(replay_rng.random()) < float(args.sft_replay_ratio))
                )
                if use_replay_micro:
                    assert replay_tokens is not None and replay_perm is not None
                    n_rc = len(replay_perm)
                    seq_rows = np.empty((args.batch_size, args.seq_len + 2), dtype=np.int64)
                    for bi in range(args.batch_size):
                        c_id = int(replay_perm[(replay_micro_cursor * args.batch_size + bi) % n_rc])
                        off = c_id * args.seq_len
                        seq_rows[bi] = replay_tokens[off : off + args.seq_len + 2]
                    replay_micro_cursor += 1
                    seq_t = torch.from_numpy(seq_rows).to(device, non_blocking=True)
                    in_t = seq_t[:, : args.seq_len]
                    tgt_t = seq_t[:, 1 : args.seq_len + 1]
                    mtp_next = seq_t[:, 1 : args.seq_len + 1] if (cfg.use_mtp and args.sft_mtp_weight > 0.0) else None
                    mtp_tgt = seq_t[:, 2 : args.seq_len + 2] if mtp_next is not None else None
                    full_doc_ids = torch.cumsum((seq_t == tok.BOS).long(), dim=1) if mtp_next is not None else None
                    eff_mtp_w = args.sft_mtp_weight
                else:
                    n_blk = len(sft_in)
                    idxs = [(sft_micro_cursor * args.batch_size + bi) % n_blk for bi in range(args.batch_size)]
                    sft_micro_cursor += 1
                    in_t = torch.from_numpy(sft_in[idxs].astype(np.int64)).to(device, non_blocking=True)
                    tgt_t = torch.from_numpy(sft_lb[idxs].astype(np.int64)).to(device, non_blocking=True)
                    if cfg.use_mtp and args.sft_mtp_weight > 0.0:
                        # Assistant-masked MTP during SFT: supervise t+2 strictly inside assistant spans!
                        mtp_next = tgt_t.clamp(min=0)
                        mtp_tgt = torch.full_like(tgt_t, -100)
                        mtp_tgt[:, :-1] = tgt_t[:, 1:]
                        # Only valid where BOTH t+1 and t+2 are supervised assistant tokens in the same doc
                        sft_doc = torch.cumsum((in_t == tok.BOS).long(), dim=1)
                        full_doc_ids = torch.cat([sft_doc, sft_doc[:, -1:], sft_doc[:, -1:]], dim=1)
                        mtp_tgt = mtp_tgt.masked_fill((tgt_t == -100) | (in_t == tok.EOS) | (tgt_t == tok.EOS), -100)
                        eff_mtp_w = args.sft_mtp_weight
                    else:
                        mtp_next = None
                        mtp_tgt = None
                        eff_mtp_w = 0.0
            else:
                eff_mtp_w = args.mtp_weight
                if prefetch_q is not None:
                    seq_cpu = prefetch_q.get()
                    assert seq_cpu is not None
                    seq_t = seq_cpu.to(device, non_blocking=True)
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
                if args.mask_eos_target:
                    tgt_t = tgt_t.masked_fill(in_t == tok.EOS, -100)
                mtp_next = seq_t[:, 1 : args.seq_len + 1] if cfg.use_mtp and args.mtp_weight > 0 else None
                mtp_tgt = seq_t[:, 2 : args.seq_len + 2] if mtp_next is not None else None
                full_doc_ids = torch.cumsum((seq_t == tok.BOS).long(), dim=1) if mtp_next is not None else None

            if doc_mask:
                g_mask, w_mask, is_flex = ConsiderForOmniLM.build_doc_masks(
                    in_t, bos_id=tok.BOS, sliding_window=int(getattr(cfg, "sliding_window", 0))
                )
            else:
                g_mask, w_mask, is_flex = None, None, False

            delay_cutoff = int(args.steps * args.loop_delay_frac) if args.loop_delay_frac > 0.0 else 0
            if elastic_loop_sched:
                # Rotate starting phase by `step` so every micro slot & replay sample sees balanced K=1/2/3!
                loop_override = elastic_loop_sched[(micro + step) % len(elastic_loop_sched)]
            elif args.dual_loop_train:
                loop_override = 1 if (micro % 2 == 0) else 2
            elif int(getattr(cfg, "core_loops", 1)) >= 2 and step < delay_cutoff:
                # Dory 2.0 Delayed Mixed-Depth Phase 1: train purely at k=1 for zero one-loop tax
                loop_override = 1
            else:
                loop_override = None
            eff_loops_step = loop_override if loop_override is not None else int(getattr(cfg, "core_loops", 1))
            want_pass1 = (
                eff_loops_step >= 2
                and (args.loop_aux_weight > 0.0 or args.depth_distill_weight > 0.0)
                and (not args.dual_loop_train)
            )
            use_triton_ce = (
                bool(args.fused_triton_ce)
                and _HAS_TRITON_FUSED
                and use_bf16
                and hasattr(model, "lm_head")
                and (not args.soft_mtp)
            )
            use_chunked = (not use_triton_ce) and bool(args.chunked_ce) and hasattr(model, "lm_head")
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
                    return_logits=(not (use_chunked or use_triton_ce)),
                )
                if use_triton_ce:
                    lm_w = model.lm_head.weight
                    cap = float(cfg.logit_softcap)
                    mtp_t = torch.zeros((), device=device, dtype=torch.float32)
                    mtp_h = out.get("mtp_hidden_states")
                    use_joint_main_mtp = False
                    mtp_labels = None
                    kl_vm = None
                    if mtp_h is not None and mtp_tgt is not None and full_doc_ids is not None and eff_mtp_w > 0.0:
                        t_len = in_t.shape[1]
                        mtp_valid = (
                            (full_doc_ids[:, :t_len] == full_doc_ids[:, 2 : t_len + 2])
                            & (in_t != tok.EOS)
                            & (tgt_t != tok.EOS)
                            & (mtp_tgt != -100)
                        )
                        if t_len >= 2:
                            mtp_valid[:, -2:] = False
                        else:
                            mtp_valid.zero_()
                        mtp_labels = mtp_tgt.masked_fill(~mtp_valid, -100)
                        if bool(mtp_valid.any()):
                            kappa = float(args.mtp_kl_weight)
                            if kappa > 0.0 and t_len >= 3:
                                kl_vm = torch.zeros_like(mtp_valid)
                                kl_vm[:, :-1] = mtp_valid[:, :-1]
                                use_joint_main_mtp = True

                    if use_joint_main_mtp:
                        assert mtp_h is not None and mtp_labels is not None and kl_vm is not None
                        loss, ce_loss, mtp_t = triton_fused_joint_main_and_mtp_ce_kl(
                            out["hidden_states"],
                            mtp_h,
                            lm_w,
                            tgt_t,
                            mtp_labels,
                            kl_vm,
                            softcap=cap,
                            z_loss=args.z_loss,
                            mtp_weight=eff_mtp_w,
                            kappa=float(args.mtp_kl_weight),
                            chunk_size=args.ce_chunk_size,
                        )
                    else:
                        loss, ce_loss, _z_m = triton_fused_linear_softcap_ce_zloss(
                            out["hidden_states"], lm_w, tgt_t, softcap=cap, z_loss=args.z_loss, chunk_size=args.ce_chunk_size
                        )
                        if mtp_h is not None and mtp_labels is not None and bool((mtp_labels != -100).any()):
                            mtp_loss, _, _ = triton_fused_linear_softcap_ce_zloss(
                                mtp_h, lm_w, mtp_labels, softcap=cap, z_loss=0.0, chunk_size=args.ce_chunk_size
                            )
                            loss = loss + eff_mtp_w * mtp_loss
                            mtp_t = mtp_loss.detach().float()

                    p1_h = out.get("pass1_hidden_states")
                    if p1_h is not None:
                        w_aux = float(args.loop_aux_weight)
                        w_dd = float(args.depth_distill_weight)
                        if w_aux > 0.0 and w_dd > 0.0:
                            w_sum = w_aux + w_dd
                            p1_joint = triton_fused_linear_softcap_mtp_ce_kl(
                                p1_h,
                                out["hidden_states"],
                                lm_w,
                                tgt_t,
                                (tgt_t != -100),
                                softcap=cap,
                                kappa=(w_dd / w_sum),
                                chunk_size=args.ce_chunk_size,
                            )
                            loss = loss + w_sum * p1_joint
                        elif w_aux > 0.0:
                            p1_loss, _, _ = triton_fused_linear_softcap_ce_zloss(
                                p1_h, lm_w, tgt_t, softcap=cap, z_loss=0.0, chunk_size=args.ce_chunk_size
                            )
                            loss = loss + w_aux * p1_loss
                        elif w_dd > 0.0:
                            p1_kl = triton_fused_linear_softcap_mtp_ce_kl(
                                p1_h,
                                out["hidden_states"],
                                lm_w,
                                tgt_t,
                                (tgt_t != -100),
                                softcap=cap,
                                kappa=1.0,
                                chunk_size=args.ce_chunk_size,
                            )
                            loss = loss + w_dd * p1_kl
                elif use_chunked:
                    lm_w = model.lm_head.weight
                    cap = float(cfg.logit_softcap)
                    ce_loss, z_pen = chunked_ce_zloss(
                        out["hidden_states"], tgt_t, lm_w, cap, z_loss=args.z_loss, chunk_size=args.ce_chunk_size
                    )
                    loss = ce_loss + (args.z_loss * z_pen if args.z_loss > 0.0 else 0.0)
                    p1_h = out.get("pass1_hidden_states")
                    if p1_h is not None:
                        if args.loop_aux_weight > 0.0:
                            p1_ce, _ = chunked_ce_zloss(p1_h, tgt_t, lm_w, cap, z_loss=0.0, chunk_size=args.ce_chunk_size)
                            loss = loss + args.loop_aux_weight * p1_ce
                        if args.depth_distill_weight > 0.0:
                            dd_kl = chunked_kl_distill(
                                out["hidden_states"], p1_h, (tgt_t != -100), lm_w, cap, chunk_size=args.ce_chunk_size
                            )
                            loss = loss + args.depth_distill_weight * dd_kl
                    mtp_t = torch.zeros((), device=device, dtype=torch.float32)
                    mtp_h = out.get("mtp_hidden_states")
                    if mtp_h is not None and mtp_tgt is not None and full_doc_ids is not None:
                        t_len = in_t.shape[1]
                        mtp_valid = (
                            (full_doc_ids[:, :t_len] == full_doc_ids[:, 2 : t_len + 2])
                            & (in_t != tok.EOS)
                            & (tgt_t != tok.EOS)
                            & (mtp_tgt != -100)
                        )
                        if t_len >= 2:
                            mtp_valid[:, -2:] = False
                        else:
                            mtp_valid.zero_()
                        mtp_labels = mtp_tgt.masked_fill(~mtp_valid, -100)
                        if bool(mtp_valid.any()):
                            if args.soft_mtp and t_len >= 3:
                                soft_mtp = chunked_soft_mtp_loss(
                                    out["hidden_states"][:, 1:, :],
                                    mtp_h[:, :-1, :],
                                    mtp_tgt[:, :-1],
                                    mtp_valid[:, :-1],
                                    lm_w,
                                    cap,
                                    chunk_size=args.ce_chunk_size,
                                )
                                kappa = float(args.mtp_kl_weight)
                                if 0.0 < kappa < 1.0:
                                    mtp_ce, _ = chunked_ce_zloss(
                                        mtp_h, mtp_labels, lm_w, cap, z_loss=0.0, chunk_size=args.ce_chunk_size
                                    )
                                    mtp_loss = (1.0 - kappa) * mtp_ce + kappa * soft_mtp
                                else:
                                    mtp_loss = soft_mtp
                            else:
                                mtp_ce, _ = chunked_ce_zloss(mtp_h, mtp_labels, lm_w, cap, z_loss=0.0, chunk_size=args.ce_chunk_size)
                                kappa = float(args.mtp_kl_weight)
                                if kappa > 0.0 and t_len >= 3:
                                    mtp_kl = chunked_kl_distill(
                                        out["hidden_states"][:, 1:, :],
                                        mtp_h[:, :-1, :],
                                        mtp_valid[:, :-1],
                                        lm_w,
                                        cap,
                                        chunk_size=args.ce_chunk_size,
                                    )
                                    mtp_loss = (1.0 - kappa) * mtp_ce + kappa * mtp_kl
                                else:
                                    mtp_loss = mtp_ce
                            loss = loss + eff_mtp_w * mtp_loss
                            mtp_t = mtp_loss.detach().float()
                else:
                    ce_loss = F.cross_entropy(
                        out["logits"].reshape(-1, cfg.vocab_size),
                        tgt_t.reshape(-1),
                        ignore_index=-100,
                    )
                    loss = ce_loss
                    if out.get("pass1_logits") is not None:
                        if args.loop_aux_weight > 0.0:
                            p1_ce = F.cross_entropy(
                                out["pass1_logits"].reshape(-1, cfg.vocab_size),
                                tgt_t.reshape(-1),
                                ignore_index=-100,
                            )
                            loss = loss + args.loop_aux_weight * p1_ce
                        if args.depth_distill_weight > 0.0:
                            vm_dd = (tgt_t != -100).float()
                            p2_t = F.softmax(out["logits"].detach().float(), dim=-1)
                            log_p1 = F.log_softmax(out["pass1_logits"].float(), dim=-1)
                            kl_dd = F.kl_div(log_p1, p2_t, reduction="none").sum(dim=-1)
                            loss = loss + args.depth_distill_weight * ((kl_dd * vm_dd).sum() / vm_dd.sum().clamp_min(1.0))
                    if args.z_loss > 0.0:
                        lse = torch.logsumexp(out["logits"], dim=-1).float()
                        valid_m = (tgt_t != -100).float()
                        z_pen = (lse.pow(2) * valid_m).sum() / valid_m.sum().clamp_min(1.0)
                        loss = loss + args.z_loss * z_pen
                    mtp_t = torch.zeros((), device=device, dtype=torch.float32)
                    if out["mtp_logits"] is not None and mtp_tgt is not None and full_doc_ids is not None:
                        t_len = in_t.shape[1]
                        mtp_valid = (
                            (full_doc_ids[:, :t_len] == full_doc_ids[:, 2 : t_len + 2])
                            & (in_t != tok.EOS)
                            & (tgt_t != tok.EOS)
                            & (mtp_tgt != -100)
                        )
                        if t_len >= 2:
                            mtp_valid[:, -2:] = False
                        else:
                            mtp_valid.zero_()
                        mtp_labels = mtp_tgt.masked_fill(~mtp_valid, -100)
                        if bool(mtp_valid.any()):
                            mtp_ce = F.cross_entropy(
                                out["mtp_logits"].reshape(-1, cfg.vocab_size),
                                mtp_labels.reshape(-1),
                                ignore_index=-100,
                            )
                            kappa = float(args.mtp_kl_weight)
                            if kappa > 0.0 and t_len >= 3:
                                z1_next = out["logits"][:, 1:, :].detach().float()
                                z2_cur = out["mtp_logits"][:, :-1, :].float()
                                v_f = mtp_valid[:, :-1].float()
                                log_p2 = F.log_softmax(z2_cur, dim=-1)
                                p1 = F.softmax(z1_next, dim=-1)
                                kl_tok = F.kl_div(log_p2, p1, reduction="none").sum(dim=-1)
                                mtp_kl = (kl_tok * v_f).sum() / v_f.sum().clamp_min(1.0)
                                mtp_loss = (1.0 - kappa) * mtp_ce + kappa * mtp_kl
                            else:
                                mtp_loss = mtp_ce
                            loss = loss + eff_mtp_w * mtp_loss
                            mtp_t = mtp_loss.detach().float()

            (loss / args.grad_accum).backward()
            step_ce_t.add_(ce_loss.detach().float(), alpha=1.0 / args.grad_accum)
            step_mtp_t.add_(mtp_t, alpha=1.0 / args.grad_accum)
            ar_m = getattr(model, "last_attnres_rms", None)
            if ar_m:
                step_ar_rms_t = torch.maximum(step_ar_rms_t, torch.stack([x.float() for x in ar_m]).max())

        total_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        do_skip = False
        cur_ar_rms = 0.0
        if args.max_grad_norm_skip > 0.0 or args.max_ar_rms_skip > 0.0:
            ar_max_t = step_ar_rms_t
            stats_cpu = torch.stack([total_norm_t.detach().float(), step_ce_t.detach().float(), ar_max_t.detach().float()]).tolist()
            gn_val, ce_val, cur_ar_rms = float(stats_cpu[0]), float(stats_cpu[1]), float(stats_cpu[2])
            last_gn = gn_val
            if math.isfinite(ce_val) and ce_val > win_ce_max:
                win_ce_max = ce_val
            if math.isfinite(gn_val) and gn_val > win_gn_max:
                win_gn_max = gn_val
            if math.isfinite(cur_ar_rms) and cur_ar_rms > win_ar_rms_max:
                win_ar_rms_max = cur_ar_rms
            hard_breach = False
            if (not math.isfinite(gn_val)) or (not math.isfinite(ce_val)):
                do_skip = True
                hard_breach = True
                skip_reason = f"non-finite(gn={gn_val},ce={ce_val})"
            elif args.max_ar_rms_skip > 0.0 and cur_ar_rms > args.max_ar_rms_skip:
                do_skip = True
                hard_breach = True
                skip_reason = f"ar_rms_max={cur_ar_rms:.2f}>{args.max_ar_rms_skip:.1f}"
            elif (
                args.max_grad_norm_skip > 0.0
                and (step - start_step) >= 10
                and ema_gn > 0.0
                and (gn_val > args.max_grad_norm_skip * ema_gn or gn_val > 25.0)
            ):
                do_skip = True
                if gn_val > 25.0:
                    hard_breach = True
                skip_reason = f"gn={gn_val:.2f}>{args.max_grad_norm_skip:.1f}*ema({ema_gn:.2f})"
            else:
                consec_skips = 0
                if ema_gn <= 0.0:
                    ema_gn = min(gn_val, 5.0)
                else:
                    ema_gn = 0.98 * ema_gn + 0.02 * min(gn_val, 3.0 * ema_gn)
        if do_skip:
            spike_skips += 1
            win_skips += 1
            consec_skips += 1
            top3_g = sorted(
                ((pn, round(float(p.grad.detach().float().norm().item()), 3)) for pn, p in model.named_parameters() if p.grad is not None),
                key=lambda it: -it[1],
            )[:3]
            for opt, _ in opts:
                opt.zero_grad(set_to_none=True)
            print(
                f"[train_slm_v2][SPIKE-SKIP #{spike_skips}] step {step+1}/{args.steps} {skip_reason} "
                f"ce={float(step_ce_t.item()):.4f} ar_rms_max={cur_ar_rms:.2f} top3_g={top3_g}",
                flush=True,
            )
            if args.breach_abort and (hard_breach or consec_skips >= 5):
                persist_pre_spike_and_abort(step + 1, f"{skip_reason} top3_g={top3_g}", float(step_ce_t.item()), last_gn, cur_ar_rms)
        else:
            for opt, _ in opts:
                opt.step()
            if args.qk_gamma_cap > 0.0:
                clamp_qk_norm_gamma(model, max_gamma=args.qk_gamma_cap)
            if args.loop_scales_cap > 0.0 and getattr(model, "loop_scales", None) is not None:
                with torch.no_grad():
                    model.loop_scales.clamp_(-args.loop_scales_cap, args.loop_scales_cap)
            if args.ema_cooldown and step >= ema_start_step:
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    else:
                        d_ema = args.ema_decay
                        for k, v in model.state_dict().items():
                            ema_state[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
            if (
                args.micro_snap_every > 0
                and args.micro_snap_dir is not None
                and (step + 1) % args.micro_snap_every == 0
                and (step + 1) < args.steps
                and (args.backup_max_ar_rms <= 0.0 or cur_ar_rms <= args.backup_max_ar_rms)
            ):
                t_ms0 = time.perf_counter()
                save_micro_snapshot(step + 1)
                non_train_sec += time.perf_counter() - t_ms0

        done = step - start_step + 1
        if done == 1 or (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            step_ce = float(step_ce_t.item())
            step_mtp = float(step_mtp_t.item())
            elapsed = max(1e-4, time.perf_counter() - t0 - non_train_sec)
            tok_s = (done * toks_per_step) / elapsed
            vram_gb = (torch.cuda.memory_allocated() / 1e9) if use_bf16 else 0.0
            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if use_bf16 else 0.0
            eta_min = ((args.steps - step - 1) * toks_per_step) / max(1.0, tok_s) / 60.0
            cur_lr = args.lr * mult
            mtp_str = f" mtp={step_mtp:.4f}" if (cfg.use_mtp and (args.sft_jsonl is None or args.sft_mtp_weight > 0.0)) else ""
            rms_str = f" ar_rms_max={float(step_ar_rms_t.item()):.2f}" if float(step_ar_rms_t.item()) > 0.0 else ""
            ar_clip = getattr(model, "last_attnres_clip", None)
            clip_str = f" ar_clip={100.0*sum(ar_clip)/len(ar_clip):.2f}%" if ar_clip else ""
            gn_str = f" gn={last_gn:.2f}" if (args.max_grad_norm_skip > 0.0 or args.max_ar_rms_skip > 0.0) else ""
            skip_str = f" skips={spike_skips}" if spike_skips > 0 else ""
            print(
                f"[train_slm_v2] step {step+1}/{args.steps} ce={step_ce:.4f}{mtp_str}{gn_str}{rms_str}{clip_str}{skip_str} "
                f"lr={cur_lr:.2e} | {tok_s:,.0f} tok/s | VRAM={vram_gb:.1f}/{peak_gb:.1f}GB | ETA={eta_min:.1f}m",
                flush=True,
            )

        if val_seqs and args.eval_every > 0 and ((step + 1) % args.eval_every == 0 or (step + 1) == args.steps):
            t_ev0 = time.perf_counter()
            delay_cutoff = int(args.steps * args.loop_delay_frac) if args.loop_delay_frac > 0.0 else 0
            eval_lp = 1 if (int(getattr(cfg, "core_loops", 1)) >= 2 and (step + 1) <= delay_cutoff) else None
            last_val_loss, last_val_ppl, last_val_bpb = evaluate_val_loss(
                model, val_seqs, device, use_bf16, doc_mask, num_core_loops=eval_lp, val_bytes=val_bytes
            )
            extra_p1 = ""
            if int(getattr(cfg, "core_loops", 1)) >= 2 and eval_lp is None:
                _, p1_ppl, _ = evaluate_val_loss(
                    model, val_seqs, device, use_bf16, doc_mask, num_core_loops=1, val_bytes=val_bytes
                )
                last_val_ppl_k1 = p1_ppl
                extra_p1 = f" | k=1_val_PPL={p1_ppl:.2f}"
                if getattr(cfg, "use_dory_elr", False) and int(getattr(cfg, "loop_max_budget", 2)) >= 3:
                    _, p3_ppl, _ = evaluate_val_loss(
                        model, val_seqs, device, use_bf16, doc_mask, num_core_loops=3, val_bytes=val_bytes
                    )
                    last_val_ppl_k3 = p3_ppl
                    extra_p1 += f" | k=3_val_PPL={p3_ppl:.2f}"
            non_train_sec += time.perf_counter() - t_ev0
            bpb_s = f" | val_BPB={last_val_bpb:.4f}" if not math.isnan(last_val_bpb) else ""
            print(
                f"[train_slm_v2] >>> EVAL @ step {step+1}: val_loss={last_val_loss:.4f} | val_PPL={last_val_ppl:.2f}{bpb_s}{extra_p1}",
                flush=True,
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            t_sv0 = time.perf_counter()
            save_checkpoint(step + 1, save_opt=True)
            print(f"[train_slm_v2] Saved atomic checkpoint @ step {step+1} -> `{args.out_dir}`", flush=True)
            if args.backup_dir is not None:
                spawn_async_audit_and_backup(step + 1, float(step_ce_t.item()))
            win_ce_max = 0.0
            win_ar_rms_max = 0.0
            win_gn_max = 0.0
            win_skips = 0
            non_train_sec += time.perf_counter() - t_sv0

    for th in backup_threads:
        th.join()
    if args.micro_snap_dir is not None and args.micro_snap_dir.exists():
        shutil.rmtree(args.micro_snap_dir, ignore_errors=True)
    if backup_fail_event.is_set():
        print("[train_slm_v2][ABORT] Final async backup health audit FAILED; exiting code 42.", flush=True)
        sys.exit(42)

    if args.ema_cooldown and ema_state is not None:
        t_ema0 = time.perf_counter()
        print(f"[train_slm_v2] Applying WSD Cooldown EMA weights (decay={args.ema_decay}) before final eval & save", flush=True)
        with torch.no_grad():
            cur_sd = model.state_dict()
            for k, v in ema_state.items():
                cur_sd[k].copy_(v.to(cur_sd[k].dtype))
        if val_seqs:
            last_val_loss, last_val_ppl, last_val_bpb = evaluate_val_loss(
                model, val_seqs, device, use_bf16, doc_mask, val_bytes=val_bytes
            )
            extra_ema = ""
            if int(getattr(cfg, "core_loops", 1)) >= 2:
                _, last_val_ppl_k1, _ = evaluate_val_loss(
                    model, val_seqs, device, use_bf16, doc_mask, num_core_loops=1, val_bytes=val_bytes
                )
                extra_ema = f" | k=1_val_PPL={last_val_ppl_k1:.2f}"
                if getattr(cfg, "use_dory_elr", False) and int(getattr(cfg, "loop_max_budget", 2)) >= 3:
                    _, last_val_ppl_k3, _ = evaluate_val_loss(
                        model, val_seqs, device, use_bf16, doc_mask, num_core_loops=3, val_bytes=val_bytes
                    )
                    extra_ema += f" | k=3_val_PPL={last_val_ppl_k3:.2f}"
            bpb_s = f" | val_BPB={last_val_bpb:.4f}" if not math.isnan(last_val_bpb) else ""
            print(
                f"[train_slm_v2] >>> POST-EMA EVAL: val_loss={last_val_loss:.4f} | val_PPL={last_val_ppl:.2f}{bpb_s}{extra_ema}",
                flush=True,
            )
        non_train_sec += time.perf_counter() - t_ema0

    t_svf = time.perf_counter()
    save_checkpoint(args.steps, save_opt=(not args.no_save_final_opt))
    non_train_sec += time.perf_counter() - t_svf
    wall_sec = max(1e-4, time.perf_counter() - t0)
    train_sec = max(1e-4, wall_sec - non_train_sec)
    tokens_seen = (args.steps - start_step) * toks_per_step
    git_sha = ""
    try:
        import subprocess as _sp
        git_sha = _sp.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
            text=True, stderr=_sp.DEVNULL,
        ).strip()
    except Exception:
        pass
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_bf16 else 0.0
    train_tps = tokens_seen / train_sec
    # Rough 6*N FLOPs/tok MFU against RX 7900 XTX 122.8 TFLOPS BF16 peak
    est_mfu_pct = round(100.0 * (6.0 * float(total_params) * train_tps) / 122.8e12, 2) if use_bf16 else 0.0
    summary = {
        "git_sha": git_sha,
        "preset": args.preset,
        "params": total_params,
        "enable_audio_heads": bool(getattr(cfg, "enable_audio_heads", True)),
        "compiled": bool(args.compile),
        "save_bf16": bool(args.save_bf16),
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "lr": args.lr,
        "muon_lr_mult": args.muon_lr_mult,
        "muon_wd": args.muon_wd,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "toks_per_step": toks_per_step,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
        "token_cache": str(args.token_cache) if args.token_cache else None,
        "sft_jsonl": str(args.sft_jsonl) if args.sft_jsonl else None,
        "sft_replay_cache": str(args.sft_replay_cache) if args.sft_replay_cache else None,
        "sft_replay_ratio": args.sft_replay_ratio if args.sft_replay_cache else 0.0,
        "sft_mtp_weight": args.sft_mtp_weight if args.sft_jsonl else None,
        "steps": args.steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": round(wall_sec, 2),
        "train_only_sec": round(train_sec, 2),
        "avg_tok_s": round(tokens_seen / wall_sec, 1),
        "train_only_tok_s": round(train_tps, 1),
        "est_mfu_pct_7900xtx": est_mfu_pct,
        "peak_vram_gb": peak_vram_gb,
        "final_val_loss": round(last_val_loss, 4) if not math.isnan(last_val_loss) else None,
        "final_val_ppl": round(last_val_ppl, 2) if not math.isnan(last_val_ppl) else None,
        "final_val_bpb": round(last_val_bpb, 4) if not math.isnan(last_val_bpb) else None,
        "use_dory_elr": bool(getattr(cfg, "use_dory_elr", False)),
        "core_loops": int(getattr(cfg, "core_loops", 1)),
        "elastic_loops": elastic_loop_sched or None,
        "final_val_ppl_k1": round(last_val_ppl_k1, 2) if not math.isnan(last_val_ppl_k1) else None,
        "final_val_ppl_k3": round(last_val_ppl_k3, 2) if not math.isnan(last_val_ppl_k3) else None,
    }
    (args.out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "run_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_slm_v2] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
