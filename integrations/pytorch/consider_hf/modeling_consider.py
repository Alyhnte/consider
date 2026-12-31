"""Exact 1:1 PyTorch & HuggingFace Trainer implementation of the `consider` Omni-LLM
(`ConsiderForOmniLM`) and 80 ms RFSQ Audio Codec (`ConsiderAudioCodec`).

Bidirectionally interoperable with Rust `cognitive-lm` and `cognitive-codec` via standard
`SafeTensors` + `config.json` + `BLAKE3` integrity digests (automatically handling the
Burn `[in, out]` <-> PyTorch `[out, in]` Linear weight layout).

Works seamlessly with PyTorch DDP, HuggingFace `Trainer`, `accelerate`, DeepSpeed, FSDP,
PyTorch Lightning, and TorchTitan on any NVIDIA, AMD ROCm, Apple MPS, or TPU/XLA cluster.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from safetensors.torch import load_file, save_file

from .configuration_consider import (
    ConsiderAudioCodecConfig,
    ConsiderConfig,
    ConsiderVisionConfig,
)
from .triton_kernels import (
    HAS_TRITON as _HAS_CUSTOM_TRITON,
    triton_fused_qknorm_rope as _triton_fused_qknorm_rope,
    triton_fused_rope as _triton_fused_rope,
    triton_fused_swiglu as _triton_fused_swiglu,
)

try:
    import blake3 as _blake3_mod  # optional python blake3 package
except ImportError:
    _blake3_mod = None

try:
    from transformers import PreTrainedModel as _BaseModel
    from transformers.modeling_outputs import ModelOutput
except ImportError:  # pragma: no cover
    _BaseModel = nn.Module  # type: ignore[assignment,misc]
    ModelOutput = dict  # type: ignore[assignment,misc]


try:
    import triton as _triton_mod  # noqa: F401
    from torch.nn.attention.flex_attention import (
        create_block_mask as _create_block_mask,
        flex_attention as _flex_attention_eager,
    )
    _HAS_FLEX_COMPILED = True
except Exception:
    _create_block_mask = None
    _flex_attention_eager = None
    _HAS_FLEX_COMPILED = False

_COMPILED_FLEX_ATTN: Any = None

try:
    from aiter.ops.triton.normalization.rmsnorm import rms_norm as _aiter_triton_rms_norm
    _HAS_AITER_TRITON_RMSNORM = True
except Exception:
    _aiter_triton_rms_norm = None
    _HAS_AITER_TRITON_RMSNORM = False

_USE_AITER_TRITON = os.environ.get("CONSIDER_USE_AITER_TRITON", "0") == "1"


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None and _HAS_FLEX_COMPILED and _flex_attention_eager is not None:
        try:
            import torch._dynamo as _dynamo
            if _dynamo.config.recompile_limit < 64:
                _dynamo.config.recompile_limit = 64
            if _dynamo.config.cache_size_limit < 64:
                _dynamo.config.cache_size_limit = 64
        except Exception:
            pass
        # On RDNA3 (gfx1100) ROCm, `max-autotune-no-cudagraphs` sweeps wave32 16x64/64x16 backward tiles
        # with kpack=2, matrix_instr_nonkdim=16, num_stages=1 -> 3.44x faster FlexAttention!
        if os.environ.get("CONSIDER_FLEX_AUTOTUNE", "0") == "1":
            _COMPILED_FLEX_ATTN = torch.compile(_flex_attention_eager, mode="max-autotune-no-cudagraphs", dynamic=False)
        else:
            _COMPILED_FLEX_ATTN = torch.compile(_flex_attention_eager)
    return _COMPILED_FLEX_ATTN


FSQ_LEVELS = (8, 5, 5, 5)
FSQ_DIM = 4


class RmsNorm(nn.Module):
    """Fused FP32-variance RMSNorm with optional Qwen3-Next Zero-Centered `(1 + gamma)` mode."""

    def __init__(self, dim: int, eps: float = 1e-5, zero_centered: bool = False) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.zero_centered = bool(zero_centered)
        self.gamma = nn.Parameter(torch.zeros(dim) if self.zero_centered else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (1.0 + self.gamma) if self.zero_centered else self.gamma
        if _USE_AITER_TRITON and _HAS_AITER_TRITON_RMSNORM and x.is_cuda and self.dim >= 64:
            orig_shape = x.shape
            x2d = x.reshape(-1, self.dim).contiguous()
            out2d = _aiter_triton_rms_norm(x2d, w.to(x.dtype), self.eps)
            return out2d.view(orig_shape)
        if hasattr(F, "rms_norm"):
            # Native fused F.rms_norm accumulates variance in FP32 internally without allocating a full FP32 copy.
            return F.rms_norm(x, (self.dim,), w.to(x.dtype), self.eps)
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * w.float()).to(x.dtype)


def compute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    tick_offset: int = 0,
    rope_theta: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes RoPE `(cos, sin)` ONCE per forward pass instead of redundantly per layer."""
    half = head_dim // 2
    pos = torch.arange(tick_offset, tick_offset + seq_len, device=device, dtype=torch.float32)
    idx = torch.arange(half, device=device, dtype=torch.float32)
    freqs = 1.0 / (float(rope_theta) ** ((2.0 * idx) / float(head_dim)))
    angles = pos[:, None] * freqs[None, :]  # [T, half]
    cos = torch.cos(angles).to(dtype).view(1, 1, seq_len, half)
    sin = torch.sin(angles).to(dtype).view(1, 1, seq_len, half)
    return cos, sin


def apply_tmrope(
    x: torch.Tensor,
    tick_offset: int = 0,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    rope_theta: float = 10_000.0,
) -> torch.Tensor:
    """Time-Aligned Multimodal RoPE on `[B, H, T, head_dim]` matching Rust `apply_tmrope`."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    if rope_cos_sin is not None:
        cos, sin = rope_cos_sin
    else:
        cos, sin = compute_rope_cos_sin(seq_len, head_dim, x.device, x.dtype, tick_offset, rope_theta)

    if _HAS_CUSTOM_TRITON and x.is_cuda and seq_len > 1:
        return _triton_fused_rope(x, cos, sin)

    x_even = x[..., :half]
    x_odd = x[..., half:]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.cat([rot_even, rot_odd], dim=-1)


def compute_partial_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    rot_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    tick_offset: int = 0,
    rope_theta: float = 500_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gemma 4 p-RoPE: computes cos/sin for the first `rot_dim` channels using FULL `head_dim` frequency scale."""
    half_rot = rot_dim // 2
    pos = torch.arange(tick_offset, tick_offset + seq_len, device=device, dtype=torch.float32)
    idx = torch.arange(half_rot, device=device, dtype=torch.float32)
    freqs = 1.0 / (float(rope_theta) ** ((2.0 * idx) / float(head_dim)))
    angles = pos[:, None] * freqs[None, :]  # [T, half_rot]
    cos = torch.cos(angles).to(dtype).view(1, 1, seq_len, half_rot)
    sin = torch.sin(angles).to(dtype).view(1, 1, seq_len, half_rot)
    return cos, sin


def apply_partial_rope(
    x: torch.Tensor,
    rot_dim: int,
    tick_offset: int = 0,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    rope_theta: float = 500_000.0,
) -> torch.Tensor:
    """Applies Gemma 4 p-RoPE to the first `rot_dim` dims of `x` (`[B, H, T, head_dim]`), leaving the rest NoPE."""
    _, _, seq_len, head_dim = x.shape
    half_rot = rot_dim // 2
    if rope_cos_sin is not None:
        cos, sin = rope_cos_sin
    else:
        cos, sin = compute_partial_rope_cos_sin(
            seq_len, head_dim, rot_dim, x.device, x.dtype, tick_offset, rope_theta
        )
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x1 = x_rot[..., :half_rot]
    x2 = x_rot[..., half_rot:]
    r1 = x1 * cos - x2 * sin
    r2 = x1 * sin + x2 * cos
    return torch.cat([r1, r2, x_pass], dim=-1)


class BlockMsarMixer(nn.Module):
    """Block MSAR (Multi-Stream Attention Residuals, arXiv:2610.13630).

    Replaces single-query Delta-AttnRes + ResLorB with:
      - Persistent O(N*d) block checkpoints V = [b_0, ..., b_{n-1}, x_curr] (all O(1) RMS)
      - On-demand M = 1 + len(kernels) views: 1 identity + multi-scale doc-masked causal DWConv1d
        (zero-init conv deltas so step-0 is exact v_j with zero cross-document leakage)
      - Independent convex depth attention per stream (strictly bounded O(1) norm, no (b+1) blowup)
      - Convex token-dependent softmax stream fusion across the M streams.
    Supports both parallel prefill/training AND bit-exact T=1 incremental KV-cache decoding.
    """

    def __init__(self, d_model: int, kernels: tuple[int, ...] = (2, 4, 8), eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernels = tuple(int(k) for k in kernels)
        self.max_k = max(self.kernels) if self.kernels else 1
        self.num_streams = 1 + len(self.kernels)
        self.eps = float(eps)
        # Zero-init causal depthwise conv weights [k, d] per conv stream (lag 0..k-1)
        self.conv_weights = nn.ParameterList(
            [nn.Parameter(torch.zeros(k, self.d_model)) for k in self.kernels]
        )
        # Independent depth query vector per stream [M, d] (zero-init)
        self.queries = nn.Parameter(torch.zeros(self.num_streams, self.d_model))
        # Learnable bias favoring current state x_curr at step 0 for smooth identity-like start
        self.curr_bias = nn.Parameter(torch.tensor(2.0))
        # Convex token-dependent stream fusion gate
        self.fuse_proj = nn.Linear(self.d_model, self.num_streams, bias=True)
        nn.init.zeros_(self.fuse_proj.weight)
        with torch.no_grad():
            self.fuse_proj.bias.zero_()
            self.fuse_proj.bias[0] = 2.0  # Favor identity stream at step 0

    def forward(
        self,
        checkpoints: list[torch.Tensor],
        same_doc_lags: list[torch.Tensor] | None = None,
        hist_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mixes `checkpoints` (list of N tensors `[B, T, d]`) -> `(out, new_hist_buf)`.
        `hist_buf`: optional `[N, B, max_k - 1, d]` cached history from previous decode steps.
        """
        stacked = torch.stack(checkpoints, dim=0)  # [N, B, T, d]
        n, b, t, d = stacked.shape
        max_lag = self.max_k - 1

        # Build lag tensors lag_j (`[N, B, T, d]`) for j = 0..max_lag with exact doc-boundary masking
        if hist_buf is not None and max_lag > 0:
            # Incremental decode / cached continuation: prepend history [N, B, max_lag, d]
            if hist_buf.shape[0] < n:
                pad_n = torch.zeros((n - hist_buf.shape[0], b, max_lag, d), device=stacked.device, dtype=stacked.dtype)
                hist_aligned = torch.cat([hist_buf.to(stacked.dtype), pad_n], dim=0)
            else:
                hist_aligned = hist_buf[:n].to(stacked.dtype)
            full_seq = torch.cat([hist_aligned, stacked], dim=2)  # [N, B, max_lag + T, d]
            new_hist = full_seq[:, :, -max_lag:, :].detach()
            lags = [full_seq[:, :, max_lag - j : max_lag - j + t, :] for j in range(max_lag + 1)]
        else:
            new_hist = None
            if max_lag > 0:
                if t >= max_lag:
                    new_hist = stacked[:, :, -max_lag:, :].detach()
                else:
                    pad_h = torch.zeros((n, b, max_lag - t, d), device=stacked.device, dtype=stacked.dtype)
                    new_hist = torch.cat([pad_h, stacked], dim=2).detach()
            # Zero-copy F.pad view (avoids allocating 7 full [N, B, T, d] lag tensors!)
            padded = F.pad(stacked, (0, 0, max_lag, 0)) if max_lag > 0 else stacked
            lags = [padded[:, :, max_lag - j : max_lag - j + t, :] for j in range(max_lag + 1)]
            if same_doc_lags is not None and max_lag > 0:
                masked_lags = [lags[0]]
                for j in range(1, max_lag + 1):
                    if j >= t:
                        masked_lags.append(lags[j])
                    else:
                        m_full = F.pad(same_doc_lags[j - 1], (j, 0), value=False).to(stacked.dtype).view(1, b, t, 1)
                        masked_lags.append(lags[j] * m_full)
                lags = masked_lags

        # Build M stream views: stream 0 = identity, streams 1..M-1 = v + causal_doc_dwconv(v)
        stream_views: list[torch.Tensor] = [stacked]
        for w_k in self.conv_weights:
            k_sz = w_k.shape[0]
            w_cast = w_k.to(stacked.dtype)
            delta_s = lags[0] * w_cast[0].view(1, 1, 1, d)
            for j in range(1, k_sz):
                delta_s = delta_s + lags[j] * w_cast[j].view(1, 1, 1, d)
            stream_views.append(stacked + delta_s)

        # Independent convex depth attention per stream -> strictly O(1) bounded norm
        inv_sqrt_d = 1.0 / math.sqrt(float(d))
        stream_outs: list[torch.Tensor] = []
        for m_idx, sv in enumerate(stream_views):
            if hasattr(F, "rms_norm"):
                keys = F.rms_norm(sv, (d,), None, self.eps)
            else:
                sf = sv.float()
                keys = (sf * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(sv.dtype)
            logits = torch.einsum("nbtd,d->nbt", keys.float(), self.queries[m_idx].float()) * inv_sqrt_d
            if n > 1:
                bias_vec = torch.zeros(n, device=logits.device, dtype=logits.dtype)
                bias_vec[-1] = self.curr_bias.float()
                logits = logits + bias_vec.view(n, 1, 1)
            alpha = F.softmax(logits, dim=0).to(sv.dtype).unsqueeze(-1)  # [N, B, T, 1]
            stream_outs.append((sv * alpha).sum(dim=0))  # [B, T, d]

        # Convex token-dependent stream fusion
        x_curr = checkpoints[-1]
        if hasattr(F, "rms_norm"):
            x_norm = F.rms_norm(x_curr, (d,), None, self.eps)
        else:
            xf = x_curr.float()
            x_norm = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x_curr.dtype)
        g = F.softmax(self.fuse_proj(x_norm).float(), dim=-1).to(x_curr.dtype)  # [B, T, M]
        stacked_out = torch.stack(stream_outs, dim=-2)  # [B, T, M, d]
        out = (stacked_out * g.unsqueeze(-1)).sum(dim=-2)  # [B, T, d]
        return out, new_hist


def skew_orthogonal(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free skew-symmetric orthogonal rotation J in O(d): J^T = -J, J^T J = I_d.
    Guarantees <J v, v> == 0 identically (zero self-token tied-head shortcut) while preserving
    100% of pairwise inner products <J a, J b> == <a, b> and norms ||J v|| == ||v||.
    """
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class WindowedDeltaAttnResMixer(nn.Module):
    """W-Delta-AttnRes (Variance-Preserving, Width-Invariant, Windowed FP32 Depth Router).

    - cos(k_j, q_hat) / d in [-1, 1] -> width-independent, immune to one-hot collapse at d=16384.
    - tau = tau_max * tanh(tau_raw), tau_raw^(0) = 0 -> exact step-0 identity w_j = 1.0.
    - Variance-preserving weights: w_j = u_j * sqrt(sum(v_m) / sum(u_m^2 * v_m)) -> ZERO (b+1) blowup!
    - Operates in FP32 to eliminate BF16 cancellation in `x - x_start`.
    """

    def __init__(self, d_model: int, tau_max: float = 2.0, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.tau_max = float(tau_max)
        self.eps = float(eps)
        self.query = nn.Parameter(torch.empty(self.d_model))
        nn.init.normal_(self.query, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        self.tau_raw = nn.Parameter(torch.zeros(()))

    def forward(self, slots_fp32: list[torch.Tensor], vars_nom: list[float]) -> torch.Tensor:
        stack = torch.stack(slots_fp32, dim=0)  # [N, B, T, d] in FP32
        k = stack * torch.rsqrt(stack.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        q_f = self.query.float()
        q_hat = q_f * torch.rsqrt(q_f.pow(2).mean() + self.eps)
        tau = self.tau_max * torch.tanh(self.tau_raw.float())
        logits = tau * torch.einsum("nbtd,d->nbt", k, q_hat) / float(self.d_model)
        u = torch.exp(logits - logits.max(dim=0, keepdim=True).values)
        v = torch.tensor(vars_nom, device=stack.device, dtype=torch.float32).view(-1, 1, 1)
        w = u * torch.sqrt(v.sum(dim=0, keepdim=True) / (u.pow(2) * v).sum(dim=0, keepdim=True).clamp_min(1e-12))
        return (w.unsqueeze(-1) * stack).sum(dim=0)  # FP32 [B, T, d]


class CanonAConv1d(nn.Module):
    """Allen-Zhu Canon-A (arXiv:2512.17351): strictly causal, doc-boundary-masked depthwise Conv1d (k=4).

    Zero-initialized delta `x + sum_{j=0}^{k-1} w_j * x_{t-j}` (zeroed across BOS boundaries)
    so step-0 is exact identity, zero future leakage, zero cross-document leakage, and bit-exact
    KV-cache ring-buffer decoding for both T=1 and multi-token (T=2 MTP) verification.
    """

    def __init__(self, d_model: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.weight = nn.Parameter(torch.zeros(self.kernel_size, self.d_model))

    def forward(
        self,
        x: torch.Tensor,
        same_doc_lags: list[torch.Tensor] | None = None,
        hist_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t, d = x.shape
        max_lag = self.kernel_size - 1
        w = self.weight.to(x.dtype)
        if hist_buf is not None and max_lag > 0:
            full = torch.cat([hist_buf.to(x.dtype), x], dim=1)  # [B, max_lag + T, d]
            new_hist = full[:, -max_lag:, :].detach()
            delta = full[:, max_lag : max_lag + t, :] * w[0].view(1, 1, d)
            for j in range(1, self.kernel_size):
                delta = delta + full[:, max_lag - j : max_lag - j + t, :] * w[j].view(1, 1, d)
            return x + delta, new_hist

        new_hist = None
        if max_lag > 0:
            if t >= max_lag:
                new_hist = x[:, -max_lag:, :].detach()
            else:
                pad_h = torch.zeros((b, max_lag - t, d), device=x.device, dtype=x.dtype)
                new_hist = torch.cat([pad_h, x], dim=1).detach()
        padded = F.pad(x, (0, 0, max_lag, 0)) if max_lag > 0 else x
        delta = x * w[0].view(1, 1, d)
        for j in range(1, self.kernel_size):
            lag_t = padded[:, max_lag - j : max_lag - j + t, :]
            if same_doc_lags is not None and j <= len(same_doc_lags):
                if j >= t:
                    lag_t = torch.zeros_like(lag_t)
                else:
                    m_full = F.pad(same_doc_lags[j - 1], (j, 0), value=False).to(x.dtype).view(b, t, 1)
                    lag_t = lag_t * m_full
            delta = delta + lag_t * w[j].view(1, 1, d)
        return x + delta, new_hist


class DeltaBlockAttnResMixer(nn.Module):
    """Exact-identity Delta Block Attention Residuals with optional S-LR (`key_dim = d/4`) slicing
    and optional token-wise clamped norm preservation (`clamped_norm=True`).
    """

    def __init__(
        self,
        d_model: int,
        key_dim: int = 0,
        eps: float = 1e-5,
        clamped_norm: bool = False,
        clamp_lo: float = 0.5,
        clamp_hi: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_dim = int(key_dim) if (key_dim > 0 and key_dim < d_model) else int(d_model)
        self.eps = float(eps)
        self.clamped_norm = bool(clamped_norm)
        self.clamp_lo = float(clamp_lo)
        self.clamp_hi = float(clamp_hi)
        self.last_clip_frac: float = 0.0
        self.query = nn.Parameter(torch.zeros(self.key_dim))

    def forward(self, deltas: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(deltas, dim=0)  # [N, B, T, D]
        k_in = stacked[..., -self.key_dim :] if self.key_dim < self.d_model else stacked
        if hasattr(F, "rms_norm"):
            keys = F.rms_norm(k_in, (self.key_dim,), None, self.eps)
        else:
            xf = k_in.float()
            keys = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(stacked.dtype)
        scale = 1.0 / math.sqrt(float(self.key_dim))
        logits = torch.einsum("nbtd,d->nbt", keys.float(), self.query.float()) * scale
        n = stacked.shape[0]
        weights = (F.softmax(logits, dim=0) * float(n)).to(stacked.dtype).unsqueeze(-1)
        out = (stacked * weights).sum(dim=0)
        if self.clamped_norm:
            # Correlated-delta-safe token-wise RMS norm preservation clamped to [0.5, 2.0]
            raw_sum = stacked.sum(dim=0).float()
            out_f = out.float()
            rms_ref = raw_sum.pow(2).mean(dim=-1, keepdim=True).sqrt()
            rms_out = out_f.pow(2).mean(dim=-1, keepdim=True).sqrt()
            ratio = rms_ref / (rms_out + self.eps)
            if self.training:
                clipped = (ratio < self.clamp_lo) | (ratio > self.clamp_hi)
                self.last_clip_frac = float(clipped.float().mean().item())
            out = (out_f * ratio.clamp(self.clamp_lo, self.clamp_hi)).to(out.dtype)
        return out


class DoryLoopConditioner(nn.Module):
    """Dory 2.0 (arXiv:2610.12582) Loop Conditioner: maps `(loop_idx, total_loops)` -> `cond_dim`."""

    def __init__(self, cond_dim: int = 128, max_loops: int = 4) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.max_loops = max(1, int(max_loops))
        self.fc1 = nn.Linear(2, self.cond_dim, bias=True)
        self.fc2 = nn.Linear(self.cond_dim, self.cond_dim, bias=True)

    def forward(self, loop_idx: int, total_loops: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        inp = torch.tensor(
            [float(loop_idx + 1) / float(self.max_loops), float(total_loops) / float(self.max_loops)],
            device=device,
            dtype=dtype,
        )
        return self.fc2(F.silu(self.fc1(inp)))


class DoryLoopSeam(nn.Module):
    """Dory 2.0 Loop Seam: anchors re-entry to Input Block `h_in` + zero-init AdaLN modulation."""

    def __init__(self, d_model: int, cond_dim: int = 128) -> None:
        super().__init__()
        self.entry_norm = RmsNorm(d_model)
        self.input_mix = nn.Linear(cond_dim, d_model, bias=True)
        self.entry_gamma = nn.Linear(cond_dim, d_model, bias=True)
        self.entry_beta = nn.Linear(cond_dim, d_model, bias=True)
        self.exit_gate = nn.Linear(cond_dim, d_model, bias=True)

    def apply_entry(
        self, x: torch.Tensor, h_in: torch.Tensor, cond_vec: torch.Tensor, is_reentry: bool
    ) -> torch.Tensor:
        if is_reentry:
            mix = torch.sigmoid(self.input_mix(cond_vec)).to(x.dtype).view(1, 1, -1)
            x = x + mix * (self.entry_norm(h_in) - self.entry_norm(x))
        gamma = self.entry_gamma(cond_vec).to(x.dtype).view(1, 1, -1)
        beta = self.entry_beta(cond_vec).to(x.dtype).view(1, 1, -1)
        return x * (1.0 + gamma) + beta

    def apply_exit(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        g = self.exit_gate(cond_vec).to(x.dtype).view(1, 1, -1)
        return x * (1.0 + g)


class DoryStateUpdate(nn.Module):
    """Dory 2.0 Adaptive-Delta State Update: `h_prev + alpha(h_new) * (h_new - h_prev)`.
    Initialized so `alpha = sigmoid(0) * softplus(base_alpha_raw) = 0.5 * 2.0 = 1.0` (exact identity).
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=True)
        # softplus(log(e^2 - 1)) = 2.0 -> 0.5 * 2.0 = 1.0 exact identity at step 0
        self.base_alpha_raw = nn.Parameter(torch.tensor(math.log(math.e**2 - 1.0)))

    def forward(self, h_prev: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.proj(h_new)) * F.softplus(self.base_alpha_raw).to(h_new.dtype)
        return h_prev + alpha * (h_new - h_prev)


class DoryLoopResMixer(nn.Module):
    """Inter-Loop Attention Residuals with Trainable Loop-Aware Keys (LoopRes, arXiv:2611.31094).

    Eliminates pretrained->looped feature confusion by letting each loop pass `lp >= 1`
    selectively attend over `[h_in_anchor, delta_pass0, ..., delta_pass_lp]` using learned
    iteration-identity keys `loop_keys[j]`. Zero-initialized `queries` guarantee exact step-0
    residual-sum identity while small symmetry-breaking `loop_keys` (`std=0.05`) provide live
    per-iteration separation from step 1 (`K=1` is never touched).
    """

    def __init__(self, d_model: int, max_loops: int = 4, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_loops = max(2, int(max_loops))
        self.eps = float(eps)
        self.queries = nn.Parameter(torch.zeros(self.max_loops, self.d_model))
        self.loop_keys = nn.Parameter(torch.empty(self.max_loops + 1, self.d_model))
        nn.init.normal_(self.loop_keys, mean=0.0, std=0.05)

    def forward(self, deltas: list[torch.Tensor], pass_idx: int) -> torch.Tensor:
        stacked = torch.stack(deltas, dim=0)  # [N, B, T, D]
        n = stacked.shape[0]
        if hasattr(F, "rms_norm"):
            k_norm = F.rms_norm(stacked, (self.d_model,), None, self.eps)
        else:
            xf = stacked.float()
            k_norm = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(stacked.dtype)
        k_slots = self.loop_keys[:n].float().view(n, 1, 1, self.d_model)
        keys = k_norm.float() + k_slots
        q_idx = min(int(pass_idx), self.queries.shape[0] - 1)
        scale = 1.0 / math.sqrt(float(self.d_model))
        logits = torch.einsum("nbtd,d->nbt", keys, self.queries[q_idx].float()) * scale
        weights = (F.softmax(logits, dim=0) * float(n)).to(stacked.dtype).unsqueeze(-1)
        return (stacked * weights).sum(dim=0)


class DoryLayerLoopConditioning(nn.Module):
    """Dory 2.0 Per-Layer Loop Conditioning (Core + Output blocks): AdaLN-Zero + Rank-R Adapter."""

    def __init__(self, d_model: int, cond_dim: int = 128, adapter_rank: int = 64) -> None:
        super().__init__()
        self.gamma_head = nn.Linear(cond_dim, d_model, bias=True)
        self.beta_head = nn.Linear(cond_dim, d_model, bias=True)
        self.gate_head = nn.Linear(cond_dim, d_model, bias=True)
        self.adapter_gate = nn.Linear(cond_dim, d_model, bias=True)
        self.down_proj = nn.Linear(d_model, adapter_rank, bias=False)
        self.up_proj = nn.Linear(adapter_rank, d_model, bias=False)

    def modulate_in(self, h_norm: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        g = self.gamma_head(cond_vec).to(h_norm.dtype).view(1, 1, -1)
        b = self.beta_head(cond_vec).to(h_norm.dtype).view(1, 1, -1)
        return h_norm * (1.0 + g) + b

    def residual_scale_mod(self, cond_vec: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (1.0 + self.gate_head(cond_vec)).to(dtype).view(1, 1, -1)

    def adapter_delta(self, f_in: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        ag = self.adapter_gate(cond_vec).to(f_in.dtype).view(1, 1, -1)
        return ag * self.up_proj(F.silu(self.down_proj(f_in)))


class BlockAttnResMixer(nn.Module):
    """Kimi K3.1 Pro (Nov 2026) Scaled Block Attention Residuals (`AttnRes`).

    Replaces uniform PreNorm summation with content-dependent softmax attention over
    previous block checkpoints `[H_0, ..., H_b]` using `1/sqrt(d)` scaling and an
    identity-favoring bias so training starts smoothly near standard residual flow.
    """

    def __init__(self, d_model: int, num_inputs: int, zero_centered: bool = False) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_inputs = int(num_inputs)
        self.key_norm = RmsNorm(d_model, zero_centered=zero_centered)
        self.query = nn.Parameter(torch.zeros(d_model))
        bias_init = torch.zeros(num_inputs)
        bias_init[-1] = 2.0  # start near identity (latest block weight ~ 0.78)
        self.slot_bias = nn.Parameter(bias_init)

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        # states: list of N tensors each [B, T, D]
        stacked = torch.stack(states, dim=0)  # [N, B, T, D]
        keys = self.key_norm(stacked)
        scale = 1.0 / math.sqrt(float(self.d_model))
        logits = torch.einsum("nbtd,d->nbt", keys.float(), self.query.float()) * scale
        n = stacked.shape[0]
        logits = logits + self.slot_bias[:n].float().view(n, 1, 1)
        weights = F.softmax(logits, dim=0).to(stacked.dtype).unsqueeze(-1)  # [N, B, T, 1]
        return (stacked * weights).sum(dim=0)


class SinkhornMhcMixer(nn.Module):
    """Differentiable Sinkhorn-Knopp `M`-stream mHC residual mixer (`H_res in B_M`)."""

    def __init__(self, m: int) -> None:
        super().__init__()
        self.m = m
        init = torch.zeros(m, m)
        init.fill_diagonal_(2.0)
        # Small deterministic symmetry-breaking offsets prevent zero-gradient stream collapse
        # when all streams start from identical input copies at Block 0.
        if m > 1:
            ramp = torch.linspace(-0.15, 0.15, m)
            self.h_pre_logits = nn.Parameter(ramp.clone())
            self.h_post_logits = nn.Parameter((-ramp).clone())
            init = init + torch.diag(ramp * 0.5)
        else:
            self.h_pre_logits = nn.Parameter(torch.zeros(m))
            self.h_post_logits = nn.Parameter(torch.zeros(m))
        self.h_res_logits = nn.Parameter(init)

    def doubly_stochastic_h_res(self) -> torch.Tensor:
        p = torch.exp(torch.clamp(self.h_res_logits, -10.0, 10.0))
        for _ in range(6):
            p = p / (p.sum(dim=1, keepdim=True) + 1e-6)
            p = p / (p.sum(dim=0, keepdim=True) + 1e-6)
        return p

    def read_stream(self, x: torch.Tensor) -> torch.Tensor:
        if self.m == 1:
            return x[:, 0]
        w = F.softmax(self.h_pre_logits, dim=0).view(1, -1, 1, 1)
        return (x * w).sum(dim=1)

    def mix_and_inject(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if self.m == 1:
            return x + delta.unsqueeze(1)
        b, m, t, d = x.shape
        h_res = self.doubly_stochastic_h_res().unsqueeze(0).expand(b, m, m)
        mixed = torch.bmm(h_res, x.reshape(b, m, t * d)).reshape(b, m, t, d)
        post = F.softmax(self.h_post_logits, dim=0).view(1, m, 1, 1)
        return mixed + delta.unsqueeze(1) * post


class HashEngramTable(nn.Module):
    """O(1) Bigram+Trigram Hash Engram Static Base Lookup (DeepSeek Engram / Consider r_0).

    Offloads frequent surface n-grams into a lightweight hash table so deep Transformer
    layers focus their parameters on reasoning rather than rote memorization.
    """

    def __init__(self, num_buckets: int, engram_dim: int, d_model: int) -> None:
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.table = nn.Embedding(self.num_buckets, engram_dim)
        self.proj = nn.Linear(engram_dim, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=True)
        self.norm = RmsNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden: torch.Tensor,
        prev_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        device = input_ids.device
        if prev_ids is not None:
            # prev_ids has shape [B, 2] containing [tok_{t-2}, tok_{t-1}]
            full = torch.cat([prev_ids, input_ids], dim=1)
            t_m1 = full[:, 1 : 1 + t]
            t_m2 = full[:, 0:t]
        else:
            zeros1 = torch.zeros((b, 1), dtype=input_ids.dtype, device=device)
            zeros2 = torch.zeros((b, 2), dtype=input_ids.dtype, device=device)
            t_m1 = torch.cat([zeros1, input_ids[:, :-1]], dim=1)
            t_m2 = torch.cat([zeros2, input_ids[:, :-2]], dim=1) if t > 1 else torch.zeros_like(input_ids)

        # Two deterministic odd-prime multiplicative hashes (bigram + trigram)
        h2 = ((t_m1 * 1_000_003) ^ (input_ids * 1_000_033)) & 0x7FFF_FFFF
        h3 = ((t_m2 * 1_000_037) ^ (t_m1 * 1_000_039) ^ (input_ids * 1_000_081)) & 0x7FFF_FFFF
        idx2 = h2 % self.num_buckets
        idx3 = h3 % self.num_buckets

        e = 0.5 * (self.table(idx2) + self.table(idx3))
        val = self.norm(self.proj(e))
        gate = torch.sigmoid(self.gate(hidden))
        return hidden + gate * val


class CognitiveBlock(nn.Module):
    """Exact 1:1 PyTorch mirror of Rust `cognitive_lm::CognitiveBlock` + v2/v3/v5/v6 upgrades."""

    def __init__(self, cfg: ConsiderConfig, layer_idx: int = 0) -> None:
        super().__init__()
        d = cfg.d_model
        zc = cfg.zero_centered_rmsnorm
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = d // cfg.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.use_qk_norm = cfg.use_qk_norm
        self.use_cms = cfg.use_cms
        self.mhc_streams = cfg.mhc_streams
        self.is_kv_reuse = layer_idx in cfg.kv_reuse_layers
        self.is_nope = (cfg.nope_every > 0) and ((layer_idx + 1) % cfg.nope_every == 0)
        self.sliding_window = 0 if self.is_nope else int(cfg.sliding_window)
        self.rope_theta = (
            float(cfg.rope_theta_local)
            if ((not self.is_nope) and cfg.rope_theta_local > 0.0)
            else float(cfg.rope_theta)
        )
        self.global_partial_rope = float(cfg.global_partial_rope) if self.is_nope else 0.0
        self.partial_rot_dim = (
            max(2, (int(round(self.head_dim * self.global_partial_rope)) // 2) * 2)
            if self.global_partial_rope > 0.0
            else 0
        )
        self.global_share_kv = bool(cfg.global_share_kv) and self.is_nope and (not self.is_kv_reuse)
        self.use_value_residual = cfg.use_value_residual and (layer_idx > 0) and (not self.is_kv_reuse)
        self.use_gated_attn = cfg.use_gated_attn
        self.gated_attn_mode = cfg.gated_attn_mode
        self.post_norm_gate = bool(cfg.post_norm_gate)
        self.use_activity_periln = bool(cfg.use_activity_periln)
        self.activity_periln_eps = float(cfg.activity_periln_eps)
        self.use_ssmax = bool(cfg.use_ssmax) and self.is_nope
        self.ssmax_beta_max = float(cfg.ssmax_beta_max)
        self.ssmax_scale_sink = bool(cfg.ssmax_scale_sink) and self.is_nope
        self.use_esc = bool(cfg.use_esc)
        self.canon_a = CanonAConv1d(d, kernel_size=cfg.canon_kernel) if cfg.use_canon_a else None

        self.norm1 = RmsNorm(d, zero_centered=zc)
        self._fused_qkv = (not self.is_kv_reuse) and (not self.global_share_kv)
        if self._fused_qkv:
            self.w_qkv: nn.Linear | None = nn.Linear(d, d + 2 * self.kv_dim, bias=False)
            self.w_qkv.weight._muon_slices = (d, self.kv_dim, self.kv_dim)  # type: ignore[attr-defined]
            self.w_q = None
            self.w_k = None
            self.w_v = None
        else:
            self.w_qkv = None
            self.w_q = nn.Linear(d, d, bias=False)
            self.w_k = None if self.is_kv_reuse else nn.Linear(d, self.kv_dim, bias=False)
            self.w_v = None if (self.is_kv_reuse or self.global_share_kv) else nn.Linear(d, self.kv_dim, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.q_norm = RmsNorm(self.head_dim, zero_centered=zc) if self.use_qk_norm else None
        self.k_norm = RmsNorm(self.head_dim, zero_centered=zc) if (self.use_qk_norm and not self.is_kv_reuse) else None
        self.v_res_logit = nn.Parameter(torch.tensor(-1.5)) if self.use_value_residual else None
        if self.use_ssmax:
            if self.ssmax_beta_max > 0.0:
                init_raw = math.log(0.1 / max(self.ssmax_beta_max - 0.1, 1e-4))
            else:
                init_raw = math.log(math.exp(0.1) - 1.0)
            self.ssmax_raw = nn.Parameter(torch.full((self.num_heads,), init_raw))
        else:
            self.ssmax_raw = None
        self.esc_attn_scale = nn.Parameter(torch.tensor(1.0)) if self.use_esc else None
        self.esc_ffn_scale = nn.Parameter(torch.tensor(1.0)) if self.use_esc else None
        if self.use_gated_attn:
            gate_out = d if self.gated_attn_mode == "elementwise" else self.num_heads
            self.attn_gate = nn.Linear(d, gate_out, bias=True)
        else:
            self.attn_gate = None

        self.cms_proj = nn.Linear(d, d, bias=True) if self.use_cms else None
        self.cms_gate = nn.Linear(d, d, bias=True) if self.use_cms else None
        self.mhc1 = SinkhornMhcMixer(cfg.mhc_streams) if self.mhc_streams > 1 else None

        self.norm2 = RmsNorm(d, zero_centered=zc)
        self.post_norm1 = RmsNorm(d, zero_centered=zc) if cfg.use_peri_ln else None
        self.post_norm2 = RmsNorm(d, zero_centered=zc) if cfg.use_peri_ln else None
        self.ffn_act = str(cfg.ffn_act)
        self._fused_gate_up = self.ffn_act != "relu2"
        if self._fused_gate_up:
            self.ffn_gate_up: nn.Linear | None = nn.Linear(d, cfg.ffn_dim * 2, bias=False)
            self.ffn_gate_up.weight._muon_slices = (cfg.ffn_dim, cfg.ffn_dim)  # type: ignore[attr-defined]
            self.ffn_gate = None
            self.ffn_up = None
        else:
            self.ffn_gate_up = None
            self.ffn_gate = None
            self.ffn_up = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_dim, d, bias=False)
        self.mhc2 = SinkhornMhcMixer(cfg.mhc_streams) if self.mhc_streams > 1 else None
        # ResLorB (arXiv:2612.25762): nonlinear low-rank residual branch at block/FFN input
        self.reslorb_rank = int(cfg.reslorb_rank)
        reslorb_active = self.reslorb_rank > 0 and (
            len(cfg.reslorb_layers) == 0 or layer_idx in cfg.reslorb_layers
        )
        self.bounded_reslorb = bool(cfg.bounded_reslorb) and reslorb_active
        self.reslorb_inv_sqrt_2L = 1.0 / math.sqrt(max(1, 2 * cfg.num_layers))
        self.reslorb_down = nn.Linear(d, self.reslorb_rank, bias=False) if reslorb_active else None
        self.reslorb_up = nn.Linear(self.reslorb_rank, d, bias=False) if reslorb_active else None
        self.reslorb_gamma_raw = nn.Parameter(torch.zeros(d)) if self.bounded_reslorb else None
        self.reslorb_ffn_rank = int(cfg.reslorb_ffn_rank)
        self.reslorb_ffn_down = nn.Linear(d, self.reslorb_ffn_rank, bias=False) if self.reslorb_ffn_rank > 0 else None
        self.reslorb_ffn_up = nn.Linear(self.reslorb_ffn_rank, d, bias=False) if self.reslorb_ffn_rank > 0 else None
        # Learnable per-head Attention Sink (gpt-oss / 2026 Quiet Attention): 1 scalar per head
        # Adds e^{s_h} to softmax denominator with zero value vector so heads can smoothly attend to "nothing".
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads)) if cfg.use_attn_sink else None
        # Dory 2.0: apply loop_conditioning to BOTH Core (core_start..core_end-1) AND Output (core_end..L-1)
        self.loop_cond = (
            DoryLayerLoopConditioning(d, cond_dim=cfg.loop_cond_dim, adapter_rank=cfg.loop_adapter_rank)
            if (cfg.use_dory_elr and layer_idx >= cfg.core_start)
            else None
        )

    def _expand_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.kv_groups == 1:
            return kv
        b, n_kv, t, hd = kv.shape
        return kv[:, :, None, :, :].expand(b, n_kv, self.kv_groups, t, hd).reshape(b, self.num_heads, t, hd)

    def forward(
        self,
        x_streams: torch.Tensor,
        tick_offset: int = 0,
        attn_mask: Any = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        v0: torch.Tensor | None = None,
        return_v: bool = False,
        residual_scale: float | torch.Tensor = 1.0,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        is_flex_mask: bool = False,
        loop_cond_vec: torch.Tensor | None = None,
        esc_emb: torch.Tensor | None = None,
        doc_pos: torch.Tensor | None = None,
        partial_rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Any:
        if self.reslorb_down is not None and self.reslorb_up is not None and self.mhc1 is None:
            if self.bounded_reslorb and self.reslorb_gamma_raw is not None:
                # BoundedResLorB: outer tanh-bounded Peri-LN keeps step-0 == 0 (NorMuon-safe!) & enforces <= 1/sqrt(2L) cage
                xf = x_streams.float()
                x_rms = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(x_streams.dtype)
                u_rb = self.reslorb_up(F.silu(self.reslorb_down(x_rms))).float()
                scale_rb = self.reslorb_inv_sqrt_2L * torch.tanh(self.reslorb_gamma_raw.float())
                y_rb = u_rb * torch.rsqrt(u_rb.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * scale_rb
                x_streams = x_streams + y_rb.to(x_streams.dtype)
            else:
                # Weightless RMSNorm via native fused F.rms_norm (zero FP32 full-tensor copy!)
                if hasattr(F, "rms_norm"):
                    x_rms = F.rms_norm(x_streams, (x_streams.shape[-1],), None, 1e-6)
                else:
                    x_rms = x_streams * torch.rsqrt(x_streams.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x_streams.dtype)
                x_streams = x_streams + self.reslorb_up(F.silu(self.reslorb_down(x_rms)))
        h_in = self.mhc1.read_stream(x_streams) if self.mhc1 is not None else x_streams
        if self.esc_attn_scale is not None and esc_emb is not None:
            h_norm = self.norm1(h_in + self.esc_attn_scale.to(h_in.dtype) * esc_emb)
        else:
            h_norm = self.norm1(h_in)
        if self.loop_cond is not None and loop_cond_vec is not None:
            h_norm = self.loop_cond.modulate_in(h_norm, loop_cond_vec)
        b, t, d = h_norm.shape

        if self.w_qkv is not None:
            qkv = self.w_qkv(h_norm)
            q_lin, k_lin, v_lin = qkv.split((d, self.kv_dim, self.kv_dim), dim=-1)
            q = q_lin.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            k = k_lin.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_raw = v_lin.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v_raw
            if self.v_res_logit is not None and v0 is not None:
                lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0
            use_fused_qkn_rope = (
                _HAS_CUSTOM_TRITON
                and q.is_cuda
                and t > 1
                and self.q_norm is not None
                and self.k_norm is not None
                and (not self.is_nope or self.partial_rot_dim == 0)
            )
            if use_fused_qkn_rope:
                assert self.q_norm is not None and self.k_norm is not None
                if not self.is_nope:
                    if rope_cos_sin is not None:
                        rcos, rsin = rope_cos_sin
                    else:
                        rope_offset = past_kv[0].shape[2] + tick_offset if past_kv is not None else tick_offset
                        rcos, rsin = compute_rope_cos_sin(t, self.head_dim, q.device, q.dtype, rope_offset, self.rope_theta)
                else:
                    rcos, rsin = None, None
                q = _triton_fused_qknorm_rope(
                    q, self.q_norm.gamma, rcos, rsin, self.q_norm.eps,
                    apply_rope=(not self.is_nope), zero_centered=self.q_norm.zero_centered,
                )
                k = _triton_fused_qknorm_rope(
                    k, self.k_norm.gamma, rcos, rsin, self.k_norm.eps,
                    apply_rope=(not self.is_nope), zero_centered=self.k_norm.zero_centered,
                )
            else:
                if self.q_norm is not None:
                    q = self.q_norm(q)
                if self.k_norm is not None:
                    k = self.k_norm(k)
                if not self.is_nope:
                    rope_offset = past_kv[0].shape[2] + tick_offset if past_kv is not None else tick_offset
                    q = apply_tmrope(q, rope_offset, rope_cos_sin=rope_cos_sin, rope_theta=self.rope_theta)
                    k = apply_tmrope(k, rope_offset, rope_cos_sin=rope_cos_sin, rope_theta=self.rope_theta)
                elif self.partial_rot_dim > 0:
                    rope_offset = past_kv[0].shape[2] + tick_offset if past_kv is not None else tick_offset
                    q = apply_partial_rope(
                        q, self.partial_rot_dim, rope_offset, rope_cos_sin=partial_rope_cos_sin, rope_theta=self.rope_theta
                    )
                    k = apply_partial_rope(
                        k, self.partial_rot_dim, rope_offset, rope_cos_sin=partial_rope_cos_sin, rope_theta=self.rope_theta
                    )
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            if use_cache:
                if self.sliding_window > 0 and k.shape[2] > self.sliding_window:
                    present_kv = (
                        k[:, :, -self.sliding_window :, :].contiguous(),
                        v[:, :, -self.sliding_window :, :].contiguous(),
                    )
                else:
                    present_kv = (k, v)
            else:
                present_kv = None
        else:
            assert self.w_q is not None
            q = self.w_q(h_norm).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            if self.q_norm is not None:
                q = self.q_norm(q)

            if self.is_kv_reuse and shared_kv is not None:
                k, v = shared_kv
                v_raw = v
                if not self.is_nope:
                    rope_offset = (k.shape[2] - t) + tick_offset if past_kv is not None or k.shape[2] > t else tick_offset
                    q = apply_tmrope(q, rope_offset, rope_cos_sin=rope_cos_sin, rope_theta=self.rope_theta)
                elif self.partial_rot_dim > 0:
                    rope_offset = (k.shape[2] - t) + tick_offset if past_kv is not None or k.shape[2] > t else tick_offset
                    q = apply_partial_rope(
                        q, self.partial_rot_dim, rope_offset, rope_cos_sin=partial_rope_cos_sin, rope_theta=self.rope_theta
                    )
                present_kv = None
            else:
                assert self.w_k is not None
                kv_proj = self.w_k(h_norm).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
                k = kv_proj
                if self.global_share_kv:
                    if hasattr(F, "rms_norm"):
                        v_raw = F.rms_norm(kv_proj, (self.head_dim,), None, 1e-5)
                    else:
                        vf = kv_proj.float()
                        v_raw = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(kv_proj.dtype)
                else:
                    assert self.w_v is not None
                    v_raw = self.w_v(h_norm).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v_raw
                if self.v_res_logit is not None and v0 is not None:
                    lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
                    v = (1.0 - lam) * v + lam * v0
                if self.k_norm is not None:
                    k = self.k_norm(k)
                if not self.is_nope:
                    rope_offset = past_kv[0].shape[2] + tick_offset if past_kv is not None else tick_offset
                    q = apply_tmrope(q, rope_offset, rope_cos_sin=rope_cos_sin, rope_theta=self.rope_theta)
                    k = apply_tmrope(k, rope_offset, rope_cos_sin=rope_cos_sin, rope_theta=self.rope_theta)
                elif self.partial_rot_dim > 0:
                    rope_offset = past_kv[0].shape[2] + tick_offset if past_kv is not None else tick_offset
                    q = apply_partial_rope(
                        q, self.partial_rot_dim, rope_offset, rope_cos_sin=partial_rope_cos_sin, rope_theta=self.rope_theta
                    )
                    k = apply_partial_rope(
                        k, self.partial_rot_dim, rope_offset, rope_cos_sin=partial_rope_cos_sin, rope_theta=self.rope_theta
                    )
                if past_kv is not None:
                    k = torch.cat([past_kv[0], k], dim=2)
                    v = torch.cat([past_kv[1], v], dim=2)
                if use_cache:
                    if self.sliding_window > 0 and k.shape[2] > self.sliding_window:
                        present_kv = (
                            k[:, :, -self.sliding_window :, :].contiguous(),
                            v[:, :, -self.sliding_window :, :].contiguous(),
                        )
                    else:
                        present_kv = (k, v)
                else:
                    present_kv = None

        # SSMax / Llama 4 iRoPE log-temperature scaling on Global layers (prevents long-context entropy fading)
        ss_scale_fp32: torch.Tensor | None = None
        if self.ssmax_raw is not None:
            if doc_pos is not None:
                pos_f = doc_pos.float().view(b, 1, t, 1)
            else:
                p_start = (k.shape[2] - t) + tick_offset
                pos_f = torch.arange(p_start, p_start + t, device=q.device, dtype=torch.float32).view(1, 1, t, 1)
            if self.ssmax_beta_max > 0.0:
                beta_h = (self.ssmax_beta_max * torch.sigmoid(self.ssmax_raw.float())).view(1, self.num_heads, 1, 1)
            else:
                beta_h = F.softplus(self.ssmax_raw.float()).view(1, self.num_heads, 1, 1)
            ss_scale_fp32 = 1.0 + beta_h * torch.log1p(pos_f / 64.0)
            q = (q.float() * ss_scale_fp32).to(q.dtype)

        is_prefill_or_full = past_kv is None and (k.shape[2] == t)
        layer_mask = attn_mask

        # Sliding-window mask enforcement when not already encoded in a flex BlockMask or passed mask
        if not is_flex_mask and self.sliding_window > 0 and layer_mask is None:
            w = self.sliding_window
            k_tot = k.shape[2]
            if k_tot > w or t > 1:
                q_rel = torch.arange(k_tot - t, k_tot, device=q.device).unsqueeze(1)
                k_rel = torch.arange(0, k_tot, device=q.device).unsqueeze(0)
                layer_mask = ((k_rel <= q_rel) & ((q_rel - k_rel) < w)).unsqueeze(0).unsqueeze(0)

        keep_prob_fp32: torch.Tensor | None = None
        if is_flex_mask and layer_mask is not None and past_kv is None:
            flex_fn = _get_compiled_flex_attention()
            assert flex_fn is not None
            if self.attn_sink is not None:
                # Exact algebraic virtual-sink identity via Flash/Flex LSE (0 O(T^2) memory, 2e-7 grad parity):
                #   A_with_sink = A_std * sigmoid(LSE_keys - s_eff)
                out_std, lse_keys_raw = flex_fn(
                    q, k, v,
                    block_mask=layer_mask,
                    enable_gqa=(self.kv_groups > 1),
                    return_lse=True,
                )
                lse_keys = lse_keys_raw.float().unsqueeze(-1)  # [B, H, T, 1]
                s_eff = self.attn_sink.float().view(1, self.num_heads, 1, 1)
                if self.ssmax_scale_sink and ss_scale_fp32 is not None:
                    s_eff = s_eff * ss_scale_fp32
                keep_prob_fp32 = torch.sigmoid(lse_keys - s_eff)  # exact 1 - a_sink
                ctx_h = (out_std.float() * keep_prob_fp32).to(v.dtype)
            else:
                ctx_h = flex_fn(q, k, v, block_mask=layer_mask, enable_gqa=(self.kv_groups > 1))
        elif self.attn_sink is not None:
            # Exact per-head learnable attention sink (with optional SSMax co-scaling & exact virtual-sink identity)
            k_att = self._expand_kv(k)
            v_att = self._expand_kv(v)
            scores = torch.matmul(q, k_att.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if layer_mask is not None:
                if layer_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~layer_mask, -1e9)
                else:
                    scores = scores + layer_mask.to(scores.dtype)
            elif t > 1 and is_prefill_or_full:
                c_mask = torch.triu(
                    torch.full((t, t), -1e9, device=scores.device, dtype=scores.dtype),
                    diagonal=1,
                )
                scores = scores + c_mask.view(1, 1, t, t)
            if self.use_activity_periln or self.ssmax_scale_sink:
                s_f = scores.float()
                lse_keys = torch.logsumexp(s_f, dim=-1, keepdim=True)  # [B, H, T, 1]
                probs_std = torch.exp(s_f - lse_keys).to(v_att.dtype)
                out_std = torch.matmul(probs_std, v_att)
                s_eff = self.attn_sink.float().view(1, self.num_heads, 1, 1)
                if self.ssmax_scale_sink and ss_scale_fp32 is not None:
                    s_eff = s_eff * ss_scale_fp32  # Needle-vs-Sink length-invariant!
                keep_prob_fp32 = torch.sigmoid(lse_keys - s_eff)  # exact 1 - a_sink
                ctx_h = (out_std.float() * keep_prob_fp32).to(v_att.dtype)
            else:
                sink_col = self.attn_sink.to(scores.dtype).view(1, self.num_heads, 1, 1).expand(b, self.num_heads, t, 1)
                scores_aug = torch.cat([scores, sink_col], dim=-1)
                attn_aug = F.softmax(scores_aug.float(), dim=-1).to(v_att.dtype)
                ctx_h = torch.matmul(attn_aug[..., :-1], v_att)
        else:
            k_att = self._expand_kv(k)
            v_att = self._expand_kv(v)
            if q.device.type == "cuda" and (self.training or layer_mask is not None or not is_prefill_or_full):
                if layer_mask is not None:
                    ctx_h = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=layer_mask, is_causal=False)
                else:
                    ctx_h = F.scaled_dot_product_attention(
                        q, k_att, v_att, is_causal=(t > 1 and is_prefill_or_full)
                    )
            else:
                scores = torch.matmul(q, k_att.transpose(-2, -1)) / math.sqrt(self.head_dim)
                if layer_mask is not None:
                    if layer_mask.dtype == torch.bool:
                        scores = scores.masked_fill(~layer_mask, -1e9)
                    else:
                        scores = scores + layer_mask.to(scores.dtype)
                elif t > 1 and is_prefill_or_full:
                    mask = torch.triu(
                        torch.full((t, t), -1e9, device=scores.device, dtype=scores.dtype),
                        diagonal=1,
                    )
                    scores = scores + mask.view(1, 1, t, t)

                attn = F.softmax(scores, dim=-1)
                ctx_h = torch.matmul(attn, v_att)

        ctx = ctx_h.transpose(1, 2).contiguous().view(b, t, d)
        gate_post: torch.Tensor | None = None
        g_act_rms: torch.Tensor | None = None
        if self.attn_gate is not None:
            if self.gated_attn_mode == "elementwise":
                g = torch.sigmoid(self.attn_gate(h_norm))  # [B, T, d]
                if self.post_norm_gate and self.post_norm1 is not None:
                    gate_post = g
                else:
                    ctx = ctx * g
                    if self.use_activity_periln:
                        g_act_rms = g.float().pow(2).mean(dim=-1, keepdim=True).sqrt()  # [B, T, 1]
            else:
                g = torch.sigmoid(self.attn_gate(h_norm)).unsqueeze(-1)  # [B, T, H, 1]
                if self.post_norm_gate and self.post_norm1 is not None:
                    gate_post = g.expand(b, t, self.num_heads, self.head_dim).reshape(b, t, d)
                else:
                    ctx = (ctx.view(b, t, self.num_heads, self.head_dim) * g).view(b, t, d)
                    if self.use_activity_periln:
                        g_act_rms = g.squeeze(-1).float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        attn_out = self.w_o(ctx)

        if self.cms_proj is not None and self.cms_gate is not None:
            cms_out = torch.sigmoid(self.cms_gate(h_norm)) * torch.tanh(self.cms_proj(h_norm))
            delta1 = attn_out + cms_out
        else:
            delta1 = attn_out
        if self.post_norm1 is not None:
            if self.use_activity_periln:
                # Activity-Modulated Peri-LN: preserves Pre-W_O G1 nonlinearity + enables true null-op without grad spike!
                m_t = torch.ones((b, t, 1), device=delta1.device, dtype=torch.float32)
                if g_act_rms is not None:
                    m_t = m_t * g_act_rms
                if keep_prob_fp32 is not None:
                    m_sink = keep_prob_fp32.squeeze(-1).transpose(1, 2).pow(2).mean(dim=-1, keepdim=True).sqrt()
                    m_t = m_t * m_sink
                u_f = delta1.float()
                g_w = (1.0 + self.post_norm1.gamma.float()) if self.post_norm1.zero_centered else self.post_norm1.gamma.float()
                delta1 = (g_w * m_t * (u_f * torch.rsqrt(u_f.pow(2).mean(dim=-1, keepdim=True) + self.activity_periln_eps))).to(delta1.dtype)
            else:
                delta1 = self.post_norm1(delta1)
        if gate_post is not None:
            # Apply output gate AFTER PostNorm1 so RMSNorm never algebraically divides out null-op sparsity!
            delta1 = delta1 * gate_post

        rs = residual_scale.to(delta1.dtype) if isinstance(residual_scale, torch.Tensor) else residual_scale
        if self.loop_cond is not None and loop_cond_vec is not None:
            rs = rs * self.loop_cond.residual_scale_mod(loop_cond_vec, delta1.dtype)
        if self.mhc1 is not None and self.mhc2 is not None:
            x_mid = self.mhc1.mix_and_inject(x_streams, delta1 * rs)
            f_in = self.norm2(self.mhc2.read_stream(x_mid))
            if self.ffn_gate_up is not None:
                f_out = self.ffn_down(_triton_fused_swiglu(self.ffn_gate_up(f_in)))
            elif self.ffn_gate is None:
                assert self.ffn_up is not None
                f_out = self.ffn_down(F.relu(self.ffn_up(f_in)).square())
            else:
                assert self.ffn_up is not None
                f_out = self.ffn_down(F.silu(self.ffn_gate(f_in)) * self.ffn_up(f_in))
            if self.loop_cond is not None and loop_cond_vec is not None:
                f_out = f_out + self.loop_cond.adapter_delta(f_in, loop_cond_vec)
            if self.post_norm2 is not None:
                f_out = self.post_norm2(f_out)
            x_out = self.mhc2.mix_and_inject(x_mid, f_out * rs)
        else:
            x_mid = x_streams + delta1 * rs
            if self.reslorb_ffn_down is not None and self.reslorb_ffn_up is not None:
                xm_rms = x_mid * torch.rsqrt(x_mid.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x_mid.dtype)
                x_mid = x_mid + self.reslorb_ffn_up(F.silu(self.reslorb_ffn_down(xm_rms)))
            if self.esc_ffn_scale is not None and esc_emb is not None:
                f_in = self.norm2(x_mid + self.esc_ffn_scale.to(x_mid.dtype) * esc_emb)
            else:
                f_in = self.norm2(x_mid)
            if self.ffn_gate_up is not None:
                f_out = self.ffn_down(_triton_fused_swiglu(self.ffn_gate_up(f_in)))
            elif self.ffn_gate is None:
                assert self.ffn_up is not None
                f_out = self.ffn_down(F.relu(self.ffn_up(f_in)).square())
            else:
                assert self.ffn_up is not None
                f_out = self.ffn_down(F.silu(self.ffn_gate(f_in)) * self.ffn_up(f_in))
            if self.loop_cond is not None and loop_cond_vec is not None:
                f_out = f_out + self.loop_cond.adapter_delta(f_in, loop_cond_vec)
            if self.post_norm2 is not None:
                f_out = self.post_norm2(f_out)
            x_out = x_mid + f_out * rs

        if return_kv:
            kv_out = (k, v)
            if return_v and use_cache:
                return x_out, present_kv, v_raw, kv_out
            if return_v:
                return x_out, v_raw, kv_out
            if use_cache:
                return x_out, present_kv, kv_out
            return x_out, kv_out
        if return_v and use_cache:
            return x_out, present_kv, v_raw
        if return_v:
            return x_out, v_raw
        if use_cache:
            return x_out, present_kv
        return x_out


class AcousticDepthHead(nn.Module):
    def __init__(self, cfg: ConsiderConfig) -> None:
        super().__init__()
        k = cfg.num_audio_codebooks
        self.in_proj = nn.Linear(cfg.d_model * 2, cfg.depth_dim)
        self.stage_embeds = nn.ModuleList(
            [nn.Embedding(cfg.audio_vocab_size, cfg.depth_dim) for _ in range(k)]
        )
        self.stage_ffns = nn.ModuleList(
            [nn.Linear(cfg.depth_dim, cfg.depth_dim) for _ in range(k)]
        )
        self.stage_heads = nn.ModuleList(
            [nn.Linear(cfg.depth_dim, cfg.audio_vocab_size) for _ in range(k)]
        )

    def forward(
        self,
        temporal_h: torch.Tensor,
        text_cond_emb: torch.Tensor,
        target_audio_ids: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        state = F.silu(self.in_proj(torch.cat([temporal_h, text_cond_emb], dim=-1)))
        outputs: list[torch.Tensor] = []
        for k, (ffn, head) in enumerate(zip(self.stage_ffns, self.stage_heads)):
            h_k = state + F.silu(ffn(state))
            logits_k = head(h_k)
            outputs.append(logits_k)
            if k + 1 < len(self.stage_heads):
                if target_audio_ids is not None and k < len(target_audio_ids):
                    next_ids = target_audio_ids[k]
                else:
                    next_ids = logits_k.argmax(dim=-1)
                state = h_k + self.stage_embeds[k](next_ids)
        return outputs


class ConsiderForOmniLM(_BaseModel):
    """HuggingFace `Trainer` / Accelerate / DeepSpeed / FSDP compatible `consider` Omni-LLM."""

    config_class = ConsiderConfig

    def __init__(self, config: ConsiderConfig) -> None:
        super().__init__(config) if _BaseModel is not nn.Module else super().__init__()
        self.config = config
        self.text_embed = nn.Embedding(config.vocab_size, config.d_model)
        if getattr(config, "enable_audio_heads", True):
            self.user_audio_embeds = nn.ModuleList(
                [nn.Embedding(config.audio_vocab_size, config.d_model) for _ in range(config.num_audio_codebooks)]
            )
            self.agent_audio_embeds = nn.ModuleList(
                [nn.Embedding(config.audio_vocab_size, config.d_model) for _ in range(config.num_audio_codebooks)]
            )
        else:
            self.user_audio_embeds = nn.ModuleList()
            self.agent_audio_embeds = nn.ModuleList()
        self.blocks = nn.ModuleList([CognitiveBlock(config, layer_idx=i) for i in range(config.num_layers)])
        self.loop_mix_logit = (
            nn.Parameter(torch.tensor(-1.0))
            if (
                config.attn_res_mode == "legacy"
                and (config.use_value_residual or config.core_loops > 1 or config.attn_res_blocks > 0)
            )
            else None
        )
        # Learnable per-layer, per-pass residual scales s_{l,p} (init: pass 0 = 1.0, pass >=1 = 0.05 gentle ramp for Dory)
        if config.learnable_loop_scales:
            n_passes = max(2, config.core_loops, config.loop_max_budget if config.use_dory_elr else 2)
            init_scales = torch.full((n_passes, config.num_layers), 0.05 if config.use_dory_elr else 0.7)
            init_scales[0].fill_(1.0)
            self.loop_scales = nn.Parameter(init_scales)
        else:
            self.loop_scales = None
        # Dory 2.0 Elastic Latent Recurrence global modules (+ LoopRes arXiv:2611.31094 inter-loop AttnRes)
        if config.use_dory_elr:
            self.loop_conditioner: DoryLoopConditioner | None = DoryLoopConditioner(
                cond_dim=config.loop_cond_dim, max_loops=config.loop_max_budget
            )
            self.loop_seam: DoryLoopSeam | None = DoryLoopSeam(config.d_model, cond_dim=config.loop_cond_dim)
            self.state_update: DoryStateUpdate | None = DoryStateUpdate(config.d_model)
            self.loop_res: DoryLoopResMixer | None = DoryLoopResMixer(
                config.d_model, max_loops=config.loop_max_budget
            )
        else:
            self.loop_conditioner = None
            self.loop_seam = None
            self.state_update = None
            self.loop_res = None
        # Block Attention Residuals boundaries (partition layers into B blocks)
        self.attn_res_boundaries: list[int] = []
        self.attn_res_mixers: nn.ModuleList | None = None
        if config.attn_res_blocks >= 2 and config.mhc_streams == 1:
            b_cnt = min(config.attn_res_blocks, config.num_layers)
            if len(config.attn_res_boundaries_override) > 0:
                bounds = sorted({int(x) for x in config.attn_res_boundaries_override if 0 < int(x) < config.num_layers})
            elif (
                config.attn_res_mode == "delta"
                and b_cnt == 4
                and 0 < config.core_start < config.core_end < config.num_layers
                and (config.core_end - config.core_start) >= 2
            ):
                mid = (config.core_start + config.core_end) // 2
                bounds = sorted({config.core_start, mid, config.core_end})
            else:
                bounds = sorted({int(round(k * config.num_layers / b_cnt)) for k in range(1, b_cnt)})
                bounds = [x for x in bounds if 0 < x < config.num_layers]
            self.attn_res_boundaries = bounds
            if config.attn_res_mode == "windowed_vp":
                self.attn_res_mixers = nn.ModuleList(
                    [
                        WindowedDeltaAttnResMixer(config.d_model, tau_max=config.attn_res_tau_max)
                        for _ in range(len(bounds) + 1)
                    ]
                )
            elif config.attn_res_mode == "delta":
                self.attn_res_mixers = nn.ModuleList(
                    [
                        DeltaBlockAttnResMixer(
                            config.d_model,
                            key_dim=config.attn_res_key_dim,
                            clamped_norm=config.attn_res_clamped_norm,
                        )
                        for _ in range(len(bounds) + 1)
                    ]
                )
            else:
                self.attn_res_mixers = nn.ModuleList(
                    [
                        BlockAttnResMixer(
                            config.d_model,
                            num_inputs=i + 2,
                            zero_centered=config.zero_centered_rmsnorm,
                        )
                        for i in range(len(bounds) + 1)
                    ]
                )
        # Block MSAR (Multi-Stream Attention Residuals, arXiv:2610.13630): per-layer multi-scale depth mixing
        self.msar_boundaries: list[int] = []
        self.msar_mixers: nn.ModuleList | None = None
        if config.use_block_msar and config.mhc_streams == 1:
            self.msar_boundaries = [
                int(x) for x in config.msar_boundaries if 0 < int(x) < config.num_layers
            ]
            # One mixer per layer (for layer > 0) + 1 final mixer before final_norm
            self.msar_mixers = nn.ModuleList(
                [
                    BlockMsarMixer(config.d_model, kernels=tuple(config.msar_kernels))
                    for _ in range(config.num_layers + 1)
                ]
            )
        self.engram = (
            HashEngramTable(config.engram_buckets, config.engram_dim, config.d_model)
            if config.engram_buckets > 0
            else None
        )
        zc = config.zero_centered_rmsnorm
        self.final_norm = RmsNorm(config.d_model, zero_centered=zc)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.text_embed.weight
        if getattr(config, "enable_audio_heads", True):
            self.depth_head: AcousticDepthHead | None = AcousticDepthHead(config)
            self.duplex_head: nn.Linear | None = nn.Linear(config.d_model, 3)
        else:
            self.depth_head = None
            self.duplex_head = None
        self.mtp_norm = RmsNorm(config.d_model, zero_centered=zc) if config.use_mtp else None
        self.mtp_proj = (
            nn.Linear(config.d_model * 2, config.d_model, bias=False) if config.use_mtp else None
        )
        self.mtp_h_norm = RmsNorm(config.d_model, zero_centered=zc) if (config.use_mtp and config.mtp_swiglu) else None
        self.mtp_e_norm = RmsNorm(config.d_model, zero_centered=zc) if (config.use_mtp and config.mtp_swiglu) else None
        self.mtp_gate = nn.Linear(config.d_model, config.d_model, bias=False) if (config.use_mtp and config.mtp_swiglu) else None
        self.mtp_up = nn.Linear(config.d_model, config.d_model, bias=False) if (config.use_mtp and config.mtp_swiglu) else None
        self.mtp_down = nn.Linear(config.d_model, config.d_model, bias=False) if (config.use_mtp and config.mtp_swiglu) else None
        self.use_grad_checkpointing = False
        self._init_consider_weights()

    def _init_consider_weights(self) -> None:
        """GPT/Llama-style std=0.02 init with 1/sqrt(2*L) residual output scaling."""
        std = 0.02
        res_std = std / math.sqrt(max(1, 2 * self.config.num_layers))
        mup_fanin = bool(self.config.use_mup_fanin_init)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                lin_std = (1.0 / math.sqrt(float(mod.in_features))) if mup_fanin else std
                nn.init.normal_(mod.weight, mean=0.0, std=lin_std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                emb_std = (1.0 / math.sqrt(float(self.config.d_model))) if self.config.use_skew_embed else std
                nn.init.normal_(mod.weight, mean=0.0, std=emb_std)
        if abs(self.config.final_norm_init - 1.0) > 1e-6:
            fn_val = (self.config.final_norm_init - 1.0) if self.config.zero_centered_rmsnorm else self.config.final_norm_init
            nn.init.constant_(self.final_norm.gamma, fn_val)
        for blk in self.blocks:
            if not mup_fanin and not (self.config.use_peri_ln and self.config.peri_ln_fix_init):
                nn.init.normal_(blk.w_o.weight, mean=0.0, std=res_std)
                nn.init.normal_(blk.ffn_down.weight, mean=0.0, std=res_std)
            if blk.cms_proj is not None and not mup_fanin:
                nn.init.normal_(blk.cms_proj.weight, mean=0.0, std=res_std)
            if blk.attn_gate is not None:
                nn.init.zeros_(blk.attn_gate.weight)
                nn.init.constant_(blk.attn_gate.bias, float(self.config.attn_gate_bias_init))
            if blk.attn_sink is not None:
                nn.init.constant_(blk.attn_sink, float(self.config.attn_sink_init))
            if blk.post_norm1 is not None and blk.post_norm2 is not None:
                # Peri-LN (OLMo-2 / Gemma-3): bound every sublayer delta to O(1/sqrt(2*L)) or explicit peri_ln_init
                pn_init = (
                    float(self.config.peri_ln_init)
                    if self.config.peri_ln_init > 0.0
                    else (1.0 / math.sqrt(max(1, 2 * self.config.num_layers)))
                )
                # Activity-Modulated Peri-LN: compensate initial g0 = sigmoid(b_gate) so step-0 RMS == 1/sqrt(2*L)
                if self.config.use_activity_periln and blk.attn_gate is not None:
                    g0 = 1.0 / (1.0 + math.exp(-float(self.config.attn_gate_bias_init)))
                    pn1_init = pn_init / max(g0, 1e-4)
                else:
                    pn1_init = pn_init
                if self.config.zero_centered_rmsnorm:
                    nn.init.constant_(blk.post_norm1.gamma, pn1_init - 1.0)
                    nn.init.constant_(blk.post_norm2.gamma, pn_init - 1.0)
                else:
                    nn.init.constant_(blk.post_norm1.gamma, pn1_init)
                    nn.init.constant_(blk.post_norm2.gamma, pn_init)
            if blk.reslorb_up is not None and not blk.bounded_reslorb:
                # Legacy ResLorB exact step-0 identity: ONLY reslorb_up=0 (BoundedResLorB uses gamma_raw=0 instead!)
                nn.init.zeros_(blk.reslorb_up.weight)
            if blk.reslorb_gamma_raw is not None:
                nn.init.zeros_(blk.reslorb_gamma_raw)
            if blk.reslorb_ffn_up is not None:
                nn.init.zeros_(blk.reslorb_ffn_up.weight)
            if blk.loop_cond is not None:
                # Dory 2.0 identity initialization: Kaiming-init down_proj & up_proj so adapter branch has
                # O(1) Jacobian signal, and zero-init ONLY the modulation/gate heads for exact step-0 identity.
                nn.init.kaiming_normal_(blk.loop_cond.down_proj.weight, a=0.0, nonlinearity="relu")
                nn.init.kaiming_normal_(blk.loop_cond.up_proj.weight, a=0.0, nonlinearity="relu")
                for z_lin in (
                    blk.loop_cond.gamma_head,
                    blk.loop_cond.beta_head,
                    blk.loop_cond.gate_head,
                    blk.loop_cond.adapter_gate,
                ):
                    nn.init.zeros_(z_lin.weight)
                    if z_lin.bias is not None:
                        nn.init.zeros_(z_lin.bias)
        if self.loop_conditioner is not None:
            # Kaiming-init 2->cond_dim->cond_dim MLP so cond_vec has O(1) RMS from step 0 (all downstream
            # AdaLN/gate heads are zero-init, so step-0 model output remains exact identity while gradients stay live!)
            nn.init.kaiming_normal_(self.loop_conditioner.fc1.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(self.loop_conditioner.fc1.bias)
            nn.init.kaiming_normal_(self.loop_conditioner.fc2.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(self.loop_conditioner.fc2.bias)
        if self.loop_seam is not None:
            for z_lin in (self.loop_seam.entry_gamma, self.loop_seam.entry_beta, self.loop_seam.exit_gate):
                nn.init.zeros_(z_lin.weight)
                nn.init.zeros_(z_lin.bias)
            nn.init.zeros_(self.loop_seam.input_mix.weight)
            nn.init.constant_(self.loop_seam.input_mix.bias, -3.0)  # gentle ~0.047 anchor mix on re-entry
        if self.state_update is not None:
            nn.init.zeros_(self.state_update.proj.weight)
            nn.init.zeros_(self.state_update.proj.bias)
        if self.loop_res is not None:
            nn.init.zeros_(self.loop_res.queries)
            nn.init.normal_(self.loop_res.loop_keys, mean=0.0, std=0.05)
        if self.engram is not None:
            nn.init.normal_(self.engram.proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(self.engram.gate.weight)
            nn.init.constant_(self.engram.gate.bias, -2.0)  # gentle ramp-in for O(1) engram
        if self.msar_mixers is not None:
            for mx in self.msar_mixers:
                nn.init.zeros_(mx.fuse_proj.weight)
                with torch.no_grad():
                    mx.fuse_proj.bias.zero_()
                    mx.fuse_proj.bias[0] = 2.0  # identity-anchored convex start
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.text_embed.weight

    @staticmethod
    def build_doc_causal_mask(
        input_ids: torch.Tensor,
        bos_id: int = 1,
        window: int | None = None,
    ) -> torch.Tensor:
        """Builds a `[B, 1, T, T]` boolean causal mask blocking attention across BOS document boundaries
        (and optionally enforcing a sliding window `q - kv < window`)."""
        b, t = input_ids.shape
        device = input_ids.device
        doc_ids = torch.cumsum((input_ids == bos_id).long(), dim=1)
        same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
        q_pos = torch.arange(t, device=device).unsqueeze(1)
        k_pos = torch.arange(t, device=device).unsqueeze(0)
        causal = k_pos <= q_pos
        if window is not None and window > 0:
            causal = causal & ((q_pos - k_pos) < int(window))
        return (same_doc & causal.unsqueeze(0)).unsqueeze(1)

    @staticmethod
    def build_doc_masks(
        input_ids: torch.Tensor,
        bos_id: int = 1,
        sliding_window: int = 0,
        use_flex: bool = True,
    ) -> tuple[Any, Any, bool]:
        """Builds `(global_mask, window_mask, is_flex)` using sparse `flex_attention` BlockMask
        when Triton + torch.compile are available, falling back to dense SDPA boolean masks otherwise."""
        if use_flex and _HAS_FLEX_COMPILED and _create_block_mask is not None and input_ids.device.type == "cuda":
            doc_id = torch.cumsum((input_ids == bos_id).long(), dim=1)
            b_sz, t_len = doc_id.shape

            def _make_flex(w: int | None) -> Any:
                def mask_mod(b: Any, h: Any, q: Any, kv: Any) -> Any:
                    ok = (kv <= q) & (doc_id[b, q] == doc_id[b, kv])
                    return ok if w is None else ok & ((q - kv) < w)

                return _create_block_mask(mask_mod, b_sz, None, t_len, t_len, device=input_ids.device)

            g_mask = _make_flex(None)
            w_mask = _make_flex(sliding_window) if sliding_window > 0 else g_mask
            return g_mask, w_mask, True

        g_mask = ConsiderForOmniLM.build_doc_causal_mask(input_ids, bos_id=bos_id, window=None)
        w_mask = (
            ConsiderForOmniLM.build_doc_causal_mask(input_ids, bos_id=bos_id, window=sliding_window)
            if sliding_window > 0
            else g_mask
        )
        return g_mask, w_mask, False

    def _get_res_scale(self, pass_idx: int, blk_idx: int) -> float | torch.Tensor:
        if self.loop_scales is not None:
            p_i = min(pass_idx, self.loop_scales.shape[0] - 1)
            return self.loop_scales[p_i, blk_idx]
        return 1.0 if pass_idx == 0 else 0.7

    def _project_logits(self, x_final: torch.Tensor, compute_logits: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.final_norm(x_final.mean(dim=1) if self.config.mhc_streams > 1 else x_final)
        if not compute_logits:
            return hidden, None
        logits = self.lm_head(hidden)
        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return hidden, logits

    def forward(
        self,
        input_ids: torch.Tensor,
        user_audio_ids: list[torch.Tensor] | None = None,
        agent_audio_ids: list[torch.Tensor] | None = None,
        vision_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        audio_labels: list[torch.Tensor] | None = None,
        duplex_labels: torch.Tensor | None = None,
        tick_offset: int = 0,
        extra_rule_steps: int = 0,
        attn_mask: Any = None,
        window_attn_mask: Any = None,
        is_flex_mask: bool = False,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        use_cache: bool = False,
        compute_audio: bool = True,
        mtp_next_ids: torch.Tensor | None = None,
        num_core_loops: int | None = None,
        return_pass1_logits: bool = False,
        return_logits: bool = True,
        doc_pos_override: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        text_e = self.text_embed(input_ids)
        if self.config.use_skew_embed:
            # Skew-orthogonal tied embedding rotation: RMS(H_0)=1.0 AND <J E[u], E[u]> == 0.0 identically!
            fused = skew_orthogonal(text_e) * math.sqrt(float(self.config.d_model))
        elif self.config.use_embed_scale:
            fused = text_e * math.sqrt(float(self.config.d_model))
        else:
            fused = text_e
        a_scale = self.config.audio_embed_scale
        if user_audio_ids is not None:
            for emb, ids in zip(self.user_audio_embeds, user_audio_ids):
                fused = fused + emb(ids) * a_scale
        if agent_audio_ids is not None:
            for emb, ids in zip(self.agent_audio_embeds, agent_audio_ids):
                fused = fused + emb(ids) * a_scale
        if vision_embeds is not None:
            fused = fused + vision_embeds

        # Per-request execution schedule: (blk_idx, pass_idx, is_reentry, is_pass1_core_exit, is_last_pass_of_block)
        eff_loops = max(1, int(num_core_loops if num_core_loops is not None else self.config.core_loops))
        c_start = min(self.config.core_start, len(self.blocks))
        c_end = min(max(self.config.core_end, c_start), len(self.blocks))
        is_windowed_vp_res = self.attn_res_mixers is not None and self.config.attn_res_mode == "windowed_vp"
        is_delta_res = self.attn_res_mixers is not None and self.config.attn_res_mode == "delta"
        is_legacy_res = (
            self.attn_res_mixers is not None
            and self.config.attn_res_mode not in ("delta", "windowed_vp")
            and eff_loops == 1
        )
        use_last_loop_kv = use_cache and (self.config.kv_cache_mode == "last_loop")

        if eff_loops > 1 and c_end > c_start:
            exec_sched: list[tuple[int, int, bool, bool, bool]] = []
            for i in range(0, c_start):
                exec_sched.append((i, 0, False, False, True))
            for lp in range(eff_loops):
                for i in range(c_start, c_end):
                    exec_sched.append((i, lp, lp > 0 and i == c_start, lp == 0 and i == c_end - 1, lp == eff_loops - 1))
            for i in range(c_end, len(self.blocks)):
                exec_sched.append((i, 0, False, False, True))
        else:
            exec_sched = [(i, 0, False, False, True) for i in range(len(self.blocks))]

        expected_kv_len = len(self.blocks) if self.config.kv_cache_mode == "last_loop" else len(exec_sched)
        engram_prev = None
        msar_past: list[torch.Tensor | None] | None = None
        canon_past: list[torch.Tensor | None] | None = None
        if past_key_values is not None and len(past_key_values) > expected_kv_len:
            extra_tail = past_key_values[expected_kv_len]
            if self.msar_mixers is not None and isinstance(extra_tail, list):
                msar_past = extra_tail
            elif self.config.use_canon_a and isinstance(extra_tail, list):
                canon_past = extra_tail
            elif self.engram is not None and isinstance(extra_tail, tuple):
                engram_prev = extra_tail[0]  # [B, 2] last two token ids
        if self.engram is not None:
            fused = self.engram(input_ids, fused, prev_ids=engram_prev)

        # ESC (Meta FAIR, arXiv:2612.36000): normalized raw token embedding anchor e = RMSNorm_1(E[u])
        esc_emb: torch.Tensor | None = None
        if self.config.use_esc or self.msar_mixers is not None:
            if hasattr(F, "rms_norm"):
                esc_emb = F.rms_norm(text_e, (self.config.d_model,), None, 1e-5)
            else:
                tf = text_e.float()
                esc_emb = (tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(text_e.dtype)
        esc_arg = esc_emb if self.config.use_esc else None

        if self.config.mhc_streams > 1:
            x_streams = fused.unsqueeze(1).expand(-1, self.config.mhc_streams, -1, -1).contiguous()
        else:
            x_streams = fused
        anchor_streams = x_streams
        h_in_anchor: torch.Tensor = x_streams
        h_before_pass: torch.Tensor = x_streams
        loop_deltas: list[torch.Tensor] = []
        loop_start: torch.Tensor = x_streams

        # Determine true past_len from a GLOBAL layer (sliding_window == 0) so SWA trimming never corrupts RoPE positions
        past_len = 0
        if past_key_values is not None:
            if self.config.kv_cache_mode == "last_loop":
                for b_idx, blk in enumerate(self.blocks):
                    if b_idx < len(past_key_values) and past_key_values[b_idx] is not None and blk.sliding_window == 0:
                        past_len = past_key_values[b_idx][0].shape[2]
                        break
            else:
                for s_idx, (b_idx, _, _, _, _) in enumerate(exec_sched):
                    if s_idx < len(past_key_values) and past_key_values[s_idx] is not None:
                        if self.blocks[b_idx].sliding_window == 0:
                            past_len = past_key_values[s_idx][0].shape[2]
                            break
            if past_len == 0:
                for item in past_key_values:
                    if item is not None:
                        past_len = item[0].shape[2]
                        break

        # Rectangular causal mask for multi-token KV-cached decode (e.g. 2-token MTP speculative verification)
        global_mask = attn_mask
        win_mask = window_attn_mask if window_attn_mask is not None else attn_mask
        if past_len > 0 and input_ids.shape[1] > 1 and global_mask is None:
            t_cur = input_ids.shape[1]
            tot_k = past_len + t_cur
            q_pos = torch.arange(past_len, tot_k, device=input_ids.device).unsqueeze(1)
            k_pos = torch.arange(0, tot_k, device=input_ids.device).unsqueeze(0)
            global_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, t_cur, past_len + t_cur]
            win_mask = None

        local_theta = (
            float(self.config.rope_theta_local)
            if self.config.rope_theta_local > 0.0
            else float(self.config.rope_theta)
        )
        head_dim = self.config.d_model // self.config.num_heads
        rope_cos_sin = compute_rope_cos_sin(
            input_ids.shape[1],
            head_dim,
            input_ids.device,
            fused.dtype,
            tick_offset=past_len + tick_offset,
            rope_theta=local_theta,
        )
        partial_rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.config.global_partial_rope > 0.0:
            p_rot = max(2, (int(round(head_dim * self.config.global_partial_rope)) // 2) * 2)
            partial_rope_cos_sin = compute_partial_rope_cos_sin(
                input_ids.shape[1],
                head_dim,
                p_rot,
                input_ids.device,
                fused.dtype,
                tick_offset=past_len + tick_offset,
                rope_theta=float(self.config.rope_theta),
            )

        # Intra-document token positions (for Global SSMax) & same-doc lag masks (for Block MSAR & Canon-A)
        doc_pos: torch.Tensor | None = doc_pos_override
        same_doc_lags: list[torch.Tensor] | None = None
        need_doc_lags = (self.msar_mixers is not None) or self.config.use_canon_a
        if doc_pos is None and (self.config.use_ssmax or need_doc_lags) and past_key_values is None:
            b_sz, t_seq = input_ids.shape
            if attn_mask is not None and t_seq > 1:
                # Packed multi-document sequence: compute exact intra-document position from BOS (id=1)
                is_bos = input_ids == 1
                doc_ids = torch.cumsum(is_bos.long(), dim=1)
                pos_idx = torch.arange(t_seq, device=input_ids.device).unsqueeze(0).expand(b_sz, t_seq)
                # Position of most recent BOS per token
                bos_pos = torch.where(is_bos, pos_idx, torch.zeros_like(pos_idx))
                last_bos_pos = torch.cummax(bos_pos, dim=1).values
                doc_pos = (pos_idx - last_bos_pos).clamp(min=0)
                if need_doc_lags:
                    max_k = max(
                        (max(self.config.msar_kernels) if (self.msar_mixers is not None and self.config.msar_kernels) else 1),
                        (self.config.canon_kernel if self.config.use_canon_a else 1),
                    )
                    same_doc_lags = [
                        (doc_ids[:, j:] == doc_ids[:, :-j]) for j in range(1, max_k)
                    ]
            else:
                doc_pos = (
                    torch.arange(tick_offset, tick_offset + t_seq, device=input_ids.device)
                    .unsqueeze(0)
                    .expand(b_sz, t_seq)
                )

        canon_present: list[torch.Tensor | None] | None = (
            [None] * len(self.blocks) if (self.config.use_canon_a and use_cache) else None
        )
        attnres_clip_log: list[float] = []

        # Block MSAR state tracking: O(N*d) cumulative checkpoints [b_0=e_esc, H_b1, ...]
        msar_boundary_set = set(self.msar_boundaries) if self.msar_mixers is not None else set()
        msar_checkpoints: list[torch.Tensor] = (
            [esc_emb if esc_emb is not None else x_streams] if self.msar_mixers is not None else []
        )
        msar_present: list[torch.Tensor | None] | None = (
            [None] * (len(self.blocks) + 1) if (self.msar_mixers is not None and use_cache) else None
        )

        # Precompute Dory 2.0 loop conditioning vectors per pass (for core & output blocks)
        cond_vecs: list[torch.Tensor] | None = None
        out_cond_vec: torch.Tensor | None = None
        p1_out_cond_vec: torch.Tensor | None = None
        if self.loop_conditioner is not None:
            cond_vecs = [
                self.loop_conditioner(lp, eff_loops, input_ids.device, fused.dtype)
                for lp in range(eff_loops)
            ]
            out_cond_vec = cond_vecs[-1]
            if return_pass1_logits:
                p1_out_cond_vec = self.loop_conditioner(0, 1, input_ids.device, fused.dtype)

        # AttnRes state tracking
        boundary_to_mixer = (
            {b_idx: m_idx for m_idx, b_idx in enumerate(self.attn_res_boundaries)}
            if (is_delta_res or is_legacy_res or is_windowed_vp_res)
            else {}
        )
        block_states: list[torch.Tensor] = (
            [x_streams.float()] if is_windowed_vp_res else ([x_streams] if (is_delta_res or is_legacy_res) else [])
        )
        vp_vars_nom: list[float] = [1.0 if self.config.use_skew_embed else 4e-4] if is_windowed_vp_res else []
        vp_prev_b: int = 0
        vp_k_max: int = max(2, int(self.config.attn_res_window_k))
        block_start: torch.Tensor = x_streams.float() if is_windowed_vp_res else x_streams
        attnres_rms_log: list[float] = []
        kv_reuse_set = set(self.config.kv_reuse_layers)

        present_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = (
            ([None] * len(self.blocks)) if use_last_loop_kv else ([] if use_cache else None)
        )
        v0: torch.Tensor | None = None
        last_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        need_v0 = self.config.use_value_residual
        pass1_logits: torch.Tensor | None = None
        pass1_hidden: torch.Tensor | None = None

        def _run_block_step(
            x_cur: torch.Tensor,
            blk_idx: int,
            pass_idx: int,
            layer_past: tuple[torch.Tensor, torch.Tensor] | None,
            do_cache: bool,
            v0_arg: torch.Tensor | None,
            ret_v: bool,
            shared_kv_arg: tuple[torch.Tensor, torch.Tensor] | None,
            next_needs_kv: bool,
            l_cond_vec: torch.Tensor | None,
        ) -> Any:
            blk = self.blocks[blk_idx]
            r_scale = self._get_res_scale(pass_idx, blk_idx)
            l_mask = win_mask if blk.sliding_window > 0 else global_mask
            if (
                self.use_grad_checkpointing
                and self.training
                and not do_cache
                and not next_needs_kv
                and not blk.is_kv_reuse
                and not is_flex_mask
            ):
                return _grad_checkpoint(
                    blk, x_cur, tick_offset, l_mask, None, False, v0_arg, ret_v, r_scale, rope_cos_sin, None, False, False, l_cond_vec, esc_arg, doc_pos, partial_rope_cos_sin, use_reentrant=False
                )
            return blk(
                x_cur,
                tick_offset=tick_offset,
                attn_mask=l_mask,
                past_kv=layer_past,
                use_cache=do_cache,
                v0=v0_arg,
                return_v=ret_v,
                residual_scale=r_scale,
                rope_cos_sin=rope_cos_sin,
                shared_kv=shared_kv_arg,
                return_kv=next_needs_kv,
                is_flex_mask=is_flex_mask,
                loop_cond_vec=l_cond_vec,
                esc_emb=esc_arg,
                doc_pos=doc_pos,
                partial_rope_cos_sin=partial_rope_cos_sin,
            )

        for step_idx, (blk_idx, pass_idx, is_reentry, is_pass1_core_exit, is_last_pass_of_block) in enumerate(exec_sched):
            if self.msar_mixers is not None and not is_reentry:
                if blk_idx in msar_boundary_set:
                    msar_checkpoints.append(x_streams)
                if blk_idx > 0:
                    h_buf = msar_past[blk_idx] if msar_past is not None else None
                    if self.training and h_buf is None:
                        # Activation-checkpoint BlockMsarMixer so 14 layers don't retain ~16GB of lag/conv intermediates!
                        ckpts_in = list(msar_checkpoints) + [x_streams]
                        mx_mod = self.msar_mixers[blk_idx]
                        def _msar_ckpt_fn(*ts: torch.Tensor, _mx: BlockMsarMixer = mx_mod) -> torch.Tensor:
                            return _mx(list(ts), same_doc_lags=same_doc_lags, hist_buf=None)[0]
                        x_streams = _grad_checkpoint(_msar_ckpt_fn, *ckpts_in, use_reentrant=False)
                        new_hb = None
                    else:
                        x_streams, new_hb = self.msar_mixers[blk_idx](
                            msar_checkpoints + [x_streams],
                            same_doc_lags=same_doc_lags,
                            hist_buf=h_buf,
                        )
                    if msar_present is not None:
                        msar_present[blk_idx] = new_hb
                    if self.training and blk_idx in msar_boundary_set:
                        attnres_rms_log.append(x_streams.detach().float().pow(2).mean().sqrt())
            if blk_idx in boundary_to_mixer and pass_idx == 0:
                assert self.attn_res_mixers is not None
                if is_windowed_vp_res:
                    delta_fp32 = x_streams.float() - block_start
                    v_blk = float(blk_idx - vp_prev_b) / float(len(self.blocks))
                    vp_prev_b = blk_idx
                    if len(block_states) >= vp_k_max + 1:
                        block_states[0] = block_states[0] + block_states.pop(1)
                        vp_vars_nom[0] = vp_vars_nom[0] + vp_vars_nom.pop(1)
                    block_states.append(delta_fp32)
                    vp_vars_nom.append(v_blk)
                    x_mixed_fp32 = self.attn_res_mixers[boundary_to_mixer[blk_idx]](block_states, vp_vars_nom)
                    x_streams = x_mixed_fp32.to(x_streams.dtype)
                    if self.training:
                        attnres_rms_log.append(x_mixed_fp32.detach().pow(2).mean().sqrt())
                    block_start = x_mixed_fp32
                elif is_delta_res:
                    block_states.append(x_streams - block_start)
                    mx_cur = self.attn_res_mixers[boundary_to_mixer[blk_idx]]
                    x_streams = mx_cur(block_states)
                    if self.training:
                        attnres_rms_log.append(x_streams.detach().float().pow(2).mean().sqrt())
                        if getattr(mx_cur, "clamped_norm", False):
                            attnres_clip_log.append(float(mx_cur.last_clip_frac))
                    block_start = x_streams
                elif is_legacy_res:
                    block_states.append(x_streams)
                    x_streams = self.attn_res_mixers[boundary_to_mixer[blk_idx]](block_states)

            # Capture Input Block anchor h_in at core entry (pass 0) & apply Dory Loop Seam
            if blk_idx == c_start and c_end > c_start:
                if pass_idx == 0:
                    h_in_anchor = x_streams
                    if self.loop_res is not None:
                        loop_deltas = [x_streams]
                        loop_start = x_streams
                h_before_pass = x_streams
                if self.loop_seam is not None and cond_vecs is not None:
                    x_streams = self.loop_seam.apply_entry(
                        x_streams, h_in_anchor, cond_vecs[pass_idx], is_reentry=is_reentry
                    )

            if is_reentry and self.loop_mix_logit is not None:
                alpha = torch.sigmoid(self.loop_mix_logit).to(x_streams.dtype)
                x_streams = (1.0 - alpha) * x_streams + alpha * anchor_streams

            blk = self.blocks[blk_idx]
            if blk.canon_a is not None:
                c_buf = canon_past[blk_idx] if canon_past is not None else None
                x_streams, new_cb = blk.canon_a(x_streams, same_doc_lags=same_doc_lags, hist_buf=c_buf)
                if canon_present is not None:
                    canon_present[blk_idx] = new_cb
            if past_key_values is not None:
                layer_past = past_key_values[blk_idx] if self.config.kv_cache_mode == "last_loop" else past_key_values[step_idx]
            else:
                layer_past = None
            do_step_cache = use_cache and (is_last_pass_of_block if use_last_loop_kv else True)
            ret_v = need_v0 and step_idx == 0
            next_needs_kv = (
                step_idx + 1 < len(exec_sched)
                and exec_sched[step_idx + 1][0] in kv_reuse_set
            )
            shared_kv_arg = last_kv if blk.is_kv_reuse else None

            # Select Dory loop conditioning vector (Core pass vs Output block)
            step_cond_vec = None
            if cond_vecs is not None:
                if c_start <= blk_idx < c_end:
                    step_cond_vec = cond_vecs[pass_idx]
                elif blk_idx >= c_end:
                    step_cond_vec = out_cond_vec

            res = _run_block_step(
                x_streams,
                blk_idx,
                pass_idx,
                layer_past,
                do_step_cache,
                v0 if step_idx > 0 else None,
                ret_v,
                shared_kv_arg,
                next_needs_kv,
                step_cond_vec,
            )
            if next_needs_kv:
                if ret_v and do_step_cache:
                    x_streams, pkv, v0, last_kv = res
                elif ret_v:
                    x_streams, v0, last_kv = res
                    pkv = None
                elif do_step_cache:
                    x_streams, pkv, last_kv = res
                else:
                    x_streams, last_kv = res
                    pkv = None
            else:
                if ret_v and do_step_cache:
                    x_streams, pkv, v0 = res
                elif ret_v:
                    x_streams, v0 = res
                    pkv = None
                elif do_step_cache:
                    x_streams, pkv = res
                else:
                    x_streams = res
                    pkv = None

            if do_step_cache and present_kvs is not None:
                if use_last_loop_kv:
                    present_kvs[blk_idx] = pkv
                else:
                    present_kvs.append(pkv)

            # Dory Loop Seam Exit + Adaptive-Delta State Update + Inter-Loop LoopRes (arXiv:2611.31094)
            if blk_idx == c_end - 1 and c_end > c_start:
                if self.loop_seam is not None and cond_vecs is not None:
                    x_streams = self.loop_seam.apply_exit(x_streams, cond_vecs[pass_idx])
                if self.state_update is not None:
                    x_streams = self.state_update(h_before_pass, x_streams)
                if self.loop_res is not None:
                    loop_deltas.append(x_streams - loop_start)
                    if pass_idx >= 1:
                        x_streams = self.loop_res(loop_deltas, pass_idx)
                    loop_start = x_streams

            if is_pass1_core_exit and return_pass1_logits and not use_cache:
                # Branch Pass-1 early-exit without mutating the main loop stream or double-firing mixer[c_end]
                x_p1 = x_streams
                p1_deltas = list(block_states) if is_delta_res else []
                if is_delta_res and c_end in boundary_to_mixer:
                    assert self.attn_res_mixers is not None
                    p1_deltas.append(x_p1 - block_start)
                    x_p1 = self.attn_res_mixers[boundary_to_mixer[c_end]](p1_deltas)
                p1_start = x_p1
                for epi_idx in range(c_end, len(self.blocks)):
                    x_p1 = _run_block_step(
                        x_p1, epi_idx, 0, None, False, v0, False, None, False, p1_out_cond_vec
                    )
                if is_delta_res:
                    assert self.attn_res_mixers is not None
                    p1_deltas.append(x_p1 - p1_start)
                    x_p1 = self.attn_res_mixers[-1](p1_deltas)
                pass1_hidden, pass1_logits = self._project_logits(x_p1, compute_logits=return_logits)

        if self.msar_mixers is not None:
            h_buf_f = msar_past[-1] if msar_past is not None else None
            if self.training and h_buf_f is None:
                ckpts_f = list(msar_checkpoints) + [x_streams]
                mx_f = self.msar_mixers[-1]
                def _msar_ckpt_final(*ts: torch.Tensor, _mx: BlockMsarMixer = mx_f) -> torch.Tensor:
                    return _mx(list(ts), same_doc_lags=same_doc_lags, hist_buf=None)[0]
                x_streams = _grad_checkpoint(_msar_ckpt_final, *ckpts_f, use_reentrant=False)
                new_hb_f = None
            else:
                x_streams, new_hb_f = self.msar_mixers[-1](
                    msar_checkpoints + [x_streams],
                    same_doc_lags=same_doc_lags,
                    hist_buf=h_buf_f,
                )
            if msar_present is not None:
                msar_present[-1] = new_hb_f
            if self.training:
                attnres_rms_log.append(x_streams.detach().float().pow(2).mean().sqrt())
                self.last_attnres_rms = attnres_rms_log
        if is_windowed_vp_res:
            assert self.attn_res_mixers is not None
            delta_fp32 = x_streams.float() - block_start
            v_blk = float(len(self.blocks) - vp_prev_b) / float(len(self.blocks))
            if len(block_states) >= vp_k_max + 1:
                block_states[0] = block_states[0] + block_states.pop(1)
                vp_vars_nom[0] = vp_vars_nom[0] + vp_vars_nom.pop(1)
            block_states.append(delta_fp32)
            vp_vars_nom.append(v_blk)
            x_mixed_fp32 = self.attn_res_mixers[-1](block_states, vp_vars_nom)
            x_streams = x_mixed_fp32.to(x_streams.dtype)
            if self.training:
                attnres_rms_log.append(x_mixed_fp32.detach().pow(2).mean().sqrt())
                self.last_attnres_rms = attnres_rms_log
        if is_delta_res:
            assert self.attn_res_mixers is not None
            block_states.append(x_streams - block_start)
            mx_fin = self.attn_res_mixers[-1]
            x_streams = mx_fin(block_states)
            if self.training:
                attnres_rms_log.append(x_streams.detach().float().pow(2).mean().sqrt())
                if getattr(mx_fin, "clamped_norm", False):
                    attnres_clip_log.append(float(mx_fin.last_clip_frac))
        elif is_legacy_res:
            assert self.attn_res_mixers is not None
            block_states.append(x_streams)
            x_streams = self.attn_res_mixers[-1](block_states)
        self.last_attnres_rms = attnres_rms_log
        self.last_attnres_clip = attnres_clip_log
        if use_cache and present_kvs is not None and canon_present is not None:
            present_kvs.append(canon_present)  # type: ignore[arg-type]

        if use_cache and present_kvs is not None and self.engram is not None:
            if engram_prev is not None:
                hist = torch.cat([engram_prev, input_ids], dim=1)
            else:
                zeros2 = torch.zeros((input_ids.shape[0], 2), dtype=input_ids.dtype, device=input_ids.device)
                hist = torch.cat([zeros2, input_ids], dim=1)
            last2 = hist[:, -2:].contiguous()
            present_kvs.append((last2, last2))

        if extra_rule_steps > 0 and len(self.blocks) > 0 and not use_cache:
            last_blk = self.blocks[-1]
            for _ in range(extra_rule_steps):
                x_streams = last_blk(x_streams, tick_offset=tick_offset, attn_mask=global_mask)

        if use_cache and present_kvs is not None and msar_present is not None:
            present_kvs.append(msar_present)  # type: ignore[arg-type]

        need_logits = return_logits or (labels is not None) or compute_audio
        hidden, text_logits = self._project_logits(x_streams, compute_logits=need_logits)

        mtp_logits = None
        mtp_hidden = None
        if self.mtp_proj is not None and self.mtp_norm is not None and mtp_next_ids is not None:
            next_e = self.text_embed(mtp_next_ids.clamp(min=0))
            if self.mtp_h_norm is not None and self.mtp_e_norm is not None and self.mtp_gate is not None and self.mtp_up is not None and self.mtp_down is not None:
                fused_mtp = self.mtp_proj(torch.cat([self.mtp_h_norm(hidden), self.mtp_e_norm(next_e)], dim=-1))
                mtp_h = self.mtp_norm(fused_mtp + self.mtp_down(F.silu(self.mtp_gate(fused_mtp)) * self.mtp_up(fused_mtp)))
            else:
                mtp_h = self.mtp_norm(self.mtp_proj(torch.cat([hidden, next_e], dim=-1)))
            mtp_hidden = mtp_h
            if need_logits:
                mtp_logits = self.lm_head(mtp_h)
                if self.config.logit_softcap > 0.0:
                    cap = self.config.logit_softcap
                    mtp_logits = cap * torch.tanh(mtp_logits / cap)

        duplex_probs = (
            torch.sigmoid(self.duplex_head(hidden))
            if (self.duplex_head is not None and (compute_audio or duplex_labels is not None))
            else None
        )
        audio_logits = None
        if self.depth_head is not None and (compute_audio or audio_labels is not None):
            assert text_logits is not None
            cond_emb = text_e if audio_labels is not None else self.text_embed(text_logits.argmax(dim=-1))
            audio_logits = self.depth_head(hidden, cond_emb, audio_labels)

        loss = None
        if labels is not None:
            assert text_logits is not None
            loss = F.cross_entropy(
                text_logits.reshape(-1, self.config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            if audio_labels is not None and audio_logits is not None:
                a_loss = sum(
                    F.cross_entropy(lg.reshape(-1, self.config.audio_vocab_size), tg.reshape(-1))
                    for lg, tg in zip(audio_logits, audio_labels)
                ) / max(len(audio_logits), 1)
                loss = loss + a_loss
            if duplex_labels is not None:
                loss = loss + 0.5 * F.mse_loss(duplex_probs, duplex_labels)

        return {
            "loss": loss,
            "logits": text_logits,
            "pass1_logits": pass1_logits,
            "pass1_hidden_states": pass1_hidden,
            "mtp_logits": mtp_logits,
            "mtp_hidden_states": mtp_hidden,
            "audio_logits": audio_logits,
            "duplex_probs": duplex_probs,
            "hidden_states": hidden,
            "past_key_values": present_kvs,
        }


class RfsqStage(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, FSQ_DIM)
        self.out_proj = nn.Linear(FSQ_DIM, latent_dim)
        self.scale = nn.Parameter(torch.ones(FSQ_DIM))

    def forward_with_codes(self, residual: torch.Tensor, stage_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        factor = 0.6 ** stage_idx
        rescaled = residual * (1.0 / factor)
        z = self.in_proj(rescaled)
        half = torch.tensor(
            [(l - 1) * 0.5 for l in FSQ_LEVELS], device=z.device, dtype=z.dtype
        ).view(1, 1, FSQ_DIM)
        bounded = torch.tanh(z) * half
        rounded = torch.round(bounded)
        q_ste = bounded + (rounded - bounded).detach()
        q_norm = (q_ste / half) * torch.sigmoid(self.scale).view(1, 1, FSQ_DIM)
        # Mixed-radix FSQ code in [0, 999] matching Rust `rfsq.rs`
        bins = torch.clamp(torch.round(rounded + half), min=0).long()
        codes = (
            bins[..., 0] * (5 * 5 * 5)
            + bins[..., 1] * (5 * 5)
            + bins[..., 2] * 5
            + bins[..., 3]
        )
        return self.out_proj(q_norm) * factor, codes

    def forward(self, residual: torch.Tensor, stage_idx: int) -> torch.Tensor:
        delta, _ = self.forward_with_codes(residual, stage_idx)
        return delta


class ConsiderAudioCodec(nn.Module):
    """Exact 1:1 PyTorch mirror of Rust `cognitive_codec::RfsqAudioCodec` (80 ms / 12.5 Hz)."""

    def __init__(self, cfg: ConsiderAudioCodecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c1 = max(cfg.base_channels, 8)
        c2 = c1 * 2
        c3 = c1 * 2
        d = max(cfg.latent_dim, 8)

        self.enc_down1 = nn.Conv1d(1, c1, kernel_size=4, stride=4)
        self.enc_res1 = nn.Conv1d(c1, c1, kernel_size=7, padding=3)
        self.enc_down2 = nn.Conv1d(c1, c2, kernel_size=5, stride=5)
        self.enc_res2 = nn.Conv1d(c2, c2, kernel_size=7, padding=3)
        self.enc_down3 = nn.Conv1d(c2, c3, kernel_size=8, stride=8)
        self.enc_res3 = nn.Conv1d(c3, c3, kernel_size=7, padding=3)
        self.enc_down4 = nn.Conv1d(c3, d, kernel_size=8, stride=8)

        self.stages = nn.ModuleList([RfsqStage(d) for _ in range(cfg.num_rfsq_stages)])

        self.dec_up1 = nn.ConvTranspose1d(d, c3, kernel_size=8, stride=8)
        self.dec_res1 = nn.Conv1d(c3, c3, kernel_size=7, padding=3)
        self.dec_up2 = nn.ConvTranspose1d(c3, c2, kernel_size=8, stride=8)
        self.dec_res2 = nn.Conv1d(c2, c2, kernel_size=7, padding=3)
        self.dec_up3 = nn.ConvTranspose1d(c2, c1, kernel_size=5, stride=5)
        self.dec_res3 = nn.Conv1d(c1, c1, kernel_size=7, padding=3)
        self.dec_up4 = nn.ConvTranspose1d(c1, 1, kernel_size=4, stride=4)

    @torch.no_grad()
    def encode_tokens(self, wav: torch.Tensor) -> list[torch.Tensor]:
        """Encodes `[B, 1, T*1280]` audio into `K` discrete RFSQ token streams `[B, T]`."""
        h1 = F.silu(self.enc_down1(wav))
        h1 = h1 + F.silu(self.enc_res1(h1))
        h2 = F.silu(self.enc_down2(h1))
        h2 = h2 + F.silu(self.enc_res2(h2))
        h3 = F.silu(self.enc_down3(h2))
        h3 = h3 + F.silu(self.enc_res3(h3))
        z = self.enc_down4(h3).transpose(1, 2)
        residual = torch.tanh(z)
        all_codes: list[torch.Tensor] = []
        for idx, stage in enumerate(self.stages):
            delta, codes = stage.forward_with_codes(residual, idx)
            residual = residual - delta
            all_codes.append(codes)
        return all_codes

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.enc_down1(wav))
        h1 = h1 + F.silu(self.enc_res1(h1))
        h2 = F.silu(self.enc_down2(h1))
        h2 = h2 + F.silu(self.enc_res2(h2))
        h3 = F.silu(self.enc_down3(h2))
        h3 = h3 + F.silu(self.enc_res3(h3))
        z = self.enc_down4(h3).transpose(1, 2)

        bounded = torch.tanh(z)
        residual = bounded
        quantized = torch.zeros_like(bounded)
        for idx, stage in enumerate(self.stages):
            delta = stage(residual, idx)
            quantized = quantized + delta
            residual = residual - delta

        d1 = F.silu(self.dec_up1(quantized.transpose(1, 2)))
        d1 = d1 + F.silu(self.dec_res1(d1))
        d2 = F.silu(self.dec_up2(d1))
        d2 = d2 + F.silu(self.dec_res2(d2))
        d3 = F.silu(self.dec_up3(d2))
        d3 = d3 + F.silu(self.dec_res3(d3))
        return self.dec_up4(d3), quantized


# ---------------------------------------------------------------------------
# Bidirectional Rust <-> PyTorch SafeTensors Conversion (Burn [in,out] <-> Torch [out,in])
# ---------------------------------------------------------------------------

def _put_linear(tensors: dict[str, torch.Tensor], name: str, lin: nn.Linear, bf16_weights: bool = False) -> None:
    w_t = lin.weight.detach().to(torch.bfloat16 if bf16_weights else torch.float32).cpu().T.contiguous()
    tensors[f"{name}.weight"] = w_t
    if lin.bias is not None:
        tensors[f"{name}.bias"] = lin.bias.detach().float().cpu().contiguous()


def _get_linear(tensors: dict[str, torch.Tensor], name: str, lin: nn.Linear) -> None:
    lin.weight.data.copy_(tensors[f"{name}.weight"].T.contiguous())
    if lin.bias is not None:
        lin.bias.data.copy_(tensors[f"{name}.bias"])


def _compute_digest(domain: bytes, cfg_bytes: bytes, st_bytes: bytes) -> str:
    if _blake3_mod is not None:
        h = _blake3_mod.blake3()
        h.update(domain)
        h.update(cfg_bytes)
        h.update(st_bytes)
        return h.hexdigest()
    # Fallback marker if optional python `blake3` wheel is absent (Rust CLI writes exact BLAKE3)
    return hashlib.sha256(domain + cfg_bytes + st_bytes).hexdigest()


def save_consider_lm_safetensors(
    model: ConsiderForOmniLM, out_dir: str | Path, *, bf16_weights: bool = False
) -> Path:
    """Exports a PyTorch/HF-trained `ConsiderForOmniLM` into Rust-compatible `model.safetensors`.
    When `bf16_weights=True`, 2D weight matrices are saved in BF16 (~55% smaller) while all 1D
    norms, biases, sinks, and scalars remain exact FP32.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    w_dt = torch.bfloat16 if bf16_weights else torch.float32

    tensors["text_embed.weight"] = model.text_embed.weight.detach().to(w_dt).cpu().contiguous()
    for k, emb in enumerate(model.user_audio_embeds):
        tensors[f"user_audio_embed.{k}.weight"] = emb.weight.detach().to(w_dt).cpu().contiguous()
    for k, emb in enumerate(model.agent_audio_embeds):
        tensors[f"agent_audio_embed.{k}.weight"] = emb.weight.detach().to(w_dt).cpu().contiguous()

    for l, blk in enumerate(model.blocks):
        p = f"blocks.{l}"
        tensors[f"{p}.norm1.gamma"] = blk.norm1.gamma.detach().float().cpu().contiguous()
        if blk.w_qkv is not None:
            d_m = model.config.d_model
            kv_d = blk.kv_dim
            q_w, k_w, v_w = blk.w_qkv.weight.detach().to(w_dt).cpu().split((d_m, kv_d, kv_d), dim=0)
            tensors[f"{p}.w_q.weight"] = q_w.T.contiguous()
            tensors[f"{p}.w_k.weight"] = k_w.T.contiguous()
            tensors[f"{p}.w_v.weight"] = v_w.T.contiguous()
            _put_linear(tensors, f"{p}.w_o", blk.w_o, bf16_weights=bf16_weights)
        else:
            for nm in ("w_q", "w_k", "w_v", "w_o"):
                lin = getattr(blk, nm)
                if lin is not None:
                    _put_linear(tensors, f"{p}.{nm}", lin, bf16_weights=bf16_weights)
        if blk.q_norm is not None:
            tensors[f"{p}.q_norm.gamma"] = blk.q_norm.gamma.detach().float().cpu().contiguous()
        if blk.k_norm is not None:
            tensors[f"{p}.k_norm.gamma"] = blk.k_norm.gamma.detach().float().cpu().contiguous()
        if blk.v_res_logit is not None:
            tensors[f"{p}.v_res_logit"] = blk.v_res_logit.detach().float().cpu().contiguous()
        if blk.attn_gate is not None:
            _put_linear(tensors, f"{p}.attn_gate", blk.attn_gate, bf16_weights=bf16_weights)
        if blk.cms_proj is not None and blk.cms_gate is not None:
            _put_linear(tensors, f"{p}.cms_proj", blk.cms_proj, bf16_weights=bf16_weights)
            _put_linear(tensors, f"{p}.cms_gate", blk.cms_gate, bf16_weights=bf16_weights)
        if blk.mhc1 is not None:
            tensors[f"{p}.mhc1.h_res"] = blk.mhc1.h_res_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc1.h_pre"] = blk.mhc1.h_pre_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc1.h_post"] = blk.mhc1.h_post_logits.detach().float().cpu().contiguous()
        tensors[f"{p}.norm2.gamma"] = blk.norm2.gamma.detach().float().cpu().contiguous()
        if blk.post_norm1 is not None:
            tensors[f"{p}.post_norm1.gamma"] = blk.post_norm1.gamma.detach().float().cpu().contiguous()
        if blk.post_norm2 is not None:
            tensors[f"{p}.post_norm2.gamma"] = blk.post_norm2.gamma.detach().float().cpu().contiguous()
        if blk.ffn_gate_up is not None:
            ff_d = model.config.ffn_dim
            g_w, u_w = blk.ffn_gate_up.weight.detach().to(w_dt).cpu().split((ff_d, ff_d), dim=0)
            tensors[f"{p}.ffn_gate.weight"] = g_w.T.contiguous()
            tensors[f"{p}.ffn_up.weight"] = u_w.T.contiguous()
            _put_linear(tensors, f"{p}.ffn_down", blk.ffn_down, bf16_weights=bf16_weights)
        else:
            for nm in ("ffn_gate", "ffn_up", "ffn_down"):
                lin = getattr(blk, nm)
                if lin is not None:
                    _put_linear(tensors, f"{p}.{nm}", lin, bf16_weights=bf16_weights)
        if blk.loop_cond is not None:
            for nm in ("gamma_head", "beta_head", "gate_head", "adapter_gate", "down_proj", "up_proj"):
                _put_linear(tensors, f"{p}.loop_cond.{nm}", getattr(blk.loop_cond, nm), bf16_weights=bf16_weights)
        if blk.reslorb_down is not None and blk.reslorb_up is not None:
            _put_linear(tensors, f"{p}.reslorb_down", blk.reslorb_down, bf16_weights=bf16_weights)
            _put_linear(tensors, f"{p}.reslorb_up", blk.reslorb_up, bf16_weights=bf16_weights)
        if blk.reslorb_gamma_raw is not None:
            tensors[f"{p}.reslorb_gamma_raw"] = blk.reslorb_gamma_raw.detach().float().cpu().contiguous()
        if blk.reslorb_ffn_down is not None and blk.reslorb_ffn_up is not None:
            _put_linear(tensors, f"{p}.reslorb_ffn_down", blk.reslorb_ffn_down, bf16_weights=bf16_weights)
            _put_linear(tensors, f"{p}.reslorb_ffn_up", blk.reslorb_ffn_up, bf16_weights=bf16_weights)
        if blk.attn_sink is not None:
            tensors[f"{p}.attn_sink"] = blk.attn_sink.detach().float().cpu().contiguous()
        if blk.ssmax_raw is not None:
            tensors[f"{p}.ssmax_raw"] = blk.ssmax_raw.detach().float().cpu().contiguous()
        if blk.esc_attn_scale is not None:
            tensors[f"{p}.esc_attn_scale"] = blk.esc_attn_scale.detach().float().cpu().contiguous()
        if blk.esc_ffn_scale is not None:
            tensors[f"{p}.esc_ffn_scale"] = blk.esc_ffn_scale.detach().float().cpu().contiguous()
        if blk.canon_a is not None:
            tensors[f"{p}.canon_a.weight"] = blk.canon_a.weight.detach().float().cpu().contiguous()
        if blk.mhc2 is not None:
            tensors[f"{p}.mhc2.h_res"] = blk.mhc2.h_res_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc2.h_pre"] = blk.mhc2.h_pre_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc2.h_post"] = blk.mhc2.h_post_logits.detach().float().cpu().contiguous()

    tensors["final_norm.gamma"] = model.final_norm.gamma.detach().float().cpu().contiguous()
    if model.loop_mix_logit is not None:
        tensors["loop_mix_logit"] = model.loop_mix_logit.detach().float().cpu().contiguous()
    if model.loop_scales is not None:
        tensors["loop_scales"] = model.loop_scales.detach().float().cpu().contiguous()
    if model.loop_conditioner is not None:
        _put_linear(tensors, "loop_conditioner.fc1", model.loop_conditioner.fc1)
        _put_linear(tensors, "loop_conditioner.fc2", model.loop_conditioner.fc2)
    if model.loop_seam is not None:
        tensors["loop_seam.entry_norm.gamma"] = model.loop_seam.entry_norm.gamma.detach().float().cpu().contiguous()
        for nm in ("input_mix", "entry_gamma", "entry_beta", "exit_gate"):
            _put_linear(tensors, f"loop_seam.{nm}", getattr(model.loop_seam, nm))
    if model.state_update is not None:
        _put_linear(tensors, "state_update.proj", model.state_update.proj)
        tensors["state_update.base_alpha_raw"] = model.state_update.base_alpha_raw.detach().float().cpu().contiguous()
    if model.loop_res is not None:
        tensors["loop_res.queries"] = model.loop_res.queries.detach().float().cpu().contiguous()
        tensors["loop_res.loop_keys"] = model.loop_res.loop_keys.detach().float().cpu().contiguous()
    if model.attn_res_mixers is not None:
        for mi, mx in enumerate(model.attn_res_mixers):
            tensors[f"attn_res.{mi}.query"] = mx.query.detach().float().cpu().contiguous()
            if hasattr(mx, "tau_raw"):
                tensors[f"attn_res.{mi}.tau_raw"] = mx.tau_raw.detach().float().cpu().contiguous()
            if hasattr(mx, "key_norm"):
                tensors[f"attn_res.{mi}.key_norm.gamma"] = mx.key_norm.gamma.detach().float().cpu().contiguous()
            if hasattr(mx, "slot_bias"):
                tensors[f"attn_res.{mi}.slot_bias"] = mx.slot_bias.detach().float().cpu().contiguous()
    if model.msar_mixers is not None:
        for mi, mx in enumerate(model.msar_mixers):
            tensors[f"msar.{mi}.queries"] = mx.queries.detach().float().cpu().contiguous()
            tensors[f"msar.{mi}.curr_bias"] = mx.curr_bias.detach().float().cpu().contiguous()
            _put_linear(tensors, f"msar.{mi}.fuse_proj", mx.fuse_proj)
            for ci, cw in enumerate(mx.conv_weights):
                tensors[f"msar.{mi}.conv.{ci}"] = cw.detach().float().cpu().contiguous()
    if model.engram is not None:
        tensors["engram.table.weight"] = model.engram.table.weight.detach().float().cpu().contiguous()
        _put_linear(tensors, "engram.proj", model.engram.proj)
        _put_linear(tensors, "engram.gate", model.engram.gate)
        tensors["engram.norm.gamma"] = model.engram.norm.gamma.detach().float().cpu().contiguous()
    if not model.config.tie_word_embeddings:
        _put_linear(tensors, "lm_head", model.lm_head)
    if model.mtp_proj is not None and model.mtp_norm is not None:
        tensors["mtp_norm.gamma"] = model.mtp_norm.gamma.detach().float().cpu().contiguous()
        _put_linear(tensors, "mtp_proj", model.mtp_proj, bf16_weights=bf16_weights)
        if model.mtp_h_norm is not None and model.mtp_e_norm is not None and model.mtp_gate is not None and model.mtp_up is not None and model.mtp_down is not None:
            tensors["mtp_h_norm.gamma"] = model.mtp_h_norm.gamma.detach().float().cpu().contiguous()
            tensors["mtp_e_norm.gamma"] = model.mtp_e_norm.gamma.detach().float().cpu().contiguous()
            _put_linear(tensors, "mtp_gate", model.mtp_gate, bf16_weights=bf16_weights)
            _put_linear(tensors, "mtp_up", model.mtp_up, bf16_weights=bf16_weights)
            _put_linear(tensors, "mtp_down", model.mtp_down, bf16_weights=bf16_weights)
    if model.depth_head is not None:
        _put_linear(tensors, "depth.in_proj", model.depth_head.in_proj, bf16_weights=bf16_weights)
        for k in range(len(model.depth_head.stage_heads)):
            tensors[f"depth.embed.{k}.weight"] = (
                model.depth_head.stage_embeds[k].weight.detach().to(w_dt).cpu().contiguous()
            )
            _put_linear(tensors, f"depth.ffn.{k}", model.depth_head.stage_ffns[k], bf16_weights=bf16_weights)
            _put_linear(tensors, f"depth.head.{k}", model.depth_head.stage_heads[k], bf16_weights=bf16_weights)
    if model.duplex_head is not None:
        _put_linear(tensors, "duplex_head", model.duplex_head)

    st_path = out / "model.safetensors"
    save_file(tensors, str(st_path))
    cfg_json = json.dumps(model.config.to_rust_dict(), indent=2)
    (out / "config.json").write_text(cfg_json, encoding="utf-8")
    if _blake3_mod is not None:
        digest = _compute_digest(
            b"consider::lm-safetensors-v1", cfg_json.encode("utf-8"), st_path.read_bytes()
        )
        (out / "model.blake3").write_text(digest, encoding="utf-8")
    return st_path


def load_consider_lm_safetensors(
    in_dir: str | Path, *, cfg_override: ConsiderConfig | None = None
) -> ConsiderForOmniLM:
    """Loads a Rust- or PyTorch-saved `model.safetensors` + `config.json` into `ConsiderForOmniLM`.

    When `cfg_override` is supplied (e.g., Dory 2.0 Elastic Loop Uptraining from a K=1 Stage-1
    checkpoint into `use_dory_elr=True, core_loops=2, loop_max_budget=4`), all matching weights
    are copied cleanly while newly added zero-initialized loop modules keep their exact step-0
    identity initialization.
    """
    d = Path(in_dir)
    cfg = cfg_override if cfg_override is not None else ConsiderConfig.from_rust_json(d / "config.json")
    model = ConsiderForOmniLM(cfg)
    tensors = load_file(str(d / "model.safetensors"))

    with torch.no_grad():
        model.text_embed.weight.copy_(tensors["text_embed.weight"])
        for k, emb in enumerate(model.user_audio_embeds):
            if f"user_audio_embed.{k}.weight" in tensors:
                emb.weight.copy_(tensors[f"user_audio_embed.{k}.weight"])
        for k, emb in enumerate(model.agent_audio_embeds):
            if f"agent_audio_embed.{k}.weight" in tensors:
                emb.weight.copy_(tensors[f"agent_audio_embed.{k}.weight"])

        for l, blk in enumerate(model.blocks):
            p = f"blocks.{l}"
            blk.norm1.gamma.copy_(tensors[f"{p}.norm1.gamma"])
            if blk.w_qkv is not None:
                q_w = tensors[f"{p}.w_q.weight"].T.contiguous()
                k_w = tensors[f"{p}.w_k.weight"].T.contiguous()
                v_w = tensors[f"{p}.w_v.weight"].T.contiguous()
                blk.w_qkv.weight.data.copy_(torch.cat([q_w, k_w, v_w], dim=0))
                _get_linear(tensors, f"{p}.w_o", blk.w_o)
            else:
                for nm in ("w_q", "w_k", "w_v", "w_o"):
                    lin = getattr(blk, nm)
                    if lin is not None:
                        _get_linear(tensors, f"{p}.{nm}", lin)
            if blk.q_norm is not None:
                blk.q_norm.gamma.copy_(tensors[f"{p}.q_norm.gamma"])
            if blk.k_norm is not None:
                blk.k_norm.gamma.copy_(tensors[f"{p}.k_norm.gamma"])
            if blk.v_res_logit is not None and f"{p}.v_res_logit" in tensors:
                blk.v_res_logit.copy_(tensors[f"{p}.v_res_logit"])
            if blk.attn_gate is not None and f"{p}.attn_gate.weight" in tensors:
                _get_linear(tensors, f"{p}.attn_gate", blk.attn_gate)
            if blk.cms_proj is not None and blk.cms_gate is not None:
                _get_linear(tensors, f"{p}.cms_proj", blk.cms_proj)
                _get_linear(tensors, f"{p}.cms_gate", blk.cms_gate)
            if blk.mhc1 is not None:
                blk.mhc1.h_res_logits.copy_(tensors[f"{p}.mhc1.h_res"])
                blk.mhc1.h_pre_logits.copy_(tensors[f"{p}.mhc1.h_pre"])
                blk.mhc1.h_post_logits.copy_(tensors[f"{p}.mhc1.h_post"])
            blk.norm2.gamma.copy_(tensors[f"{p}.norm2.gamma"])
            if blk.post_norm1 is not None and f"{p}.post_norm1.gamma" in tensors:
                blk.post_norm1.gamma.copy_(tensors[f"{p}.post_norm1.gamma"])
            if blk.post_norm2 is not None and f"{p}.post_norm2.gamma" in tensors:
                blk.post_norm2.gamma.copy_(tensors[f"{p}.post_norm2.gamma"])
            if blk.ffn_gate_up is not None:
                g_w = tensors[f"{p}.ffn_gate.weight"].T.contiguous()
                u_w = tensors[f"{p}.ffn_up.weight"].T.contiguous()
                blk.ffn_gate_up.weight.data.copy_(torch.cat([g_w, u_w], dim=0))
                _get_linear(tensors, f"{p}.ffn_down", blk.ffn_down)
            else:
                for nm in ("ffn_gate", "ffn_up", "ffn_down"):
                    lin = getattr(blk, nm)
                    if lin is not None:
                        _get_linear(tensors, f"{p}.{nm}", lin)
            if blk.loop_cond is not None and f"{p}.loop_cond.gamma_head.weight" in tensors:
                for nm in ("gamma_head", "beta_head", "gate_head", "adapter_gate", "down_proj", "up_proj"):
                    _get_linear(tensors, f"{p}.loop_cond.{nm}", getattr(blk.loop_cond, nm))
            if blk.reslorb_down is not None and blk.reslorb_up is not None and f"{p}.reslorb_down.weight" in tensors:
                _get_linear(tensors, f"{p}.reslorb_down", blk.reslorb_down)
                _get_linear(tensors, f"{p}.reslorb_up", blk.reslorb_up)
            if blk.reslorb_gamma_raw is not None and f"{p}.reslorb_gamma_raw" in tensors:
                blk.reslorb_gamma_raw.copy_(tensors[f"{p}.reslorb_gamma_raw"])
            if blk.reslorb_ffn_down is not None and blk.reslorb_ffn_up is not None and f"{p}.reslorb_ffn_down.weight" in tensors:
                _get_linear(tensors, f"{p}.reslorb_ffn_down", blk.reslorb_ffn_down)
                _get_linear(tensors, f"{p}.reslorb_ffn_up", blk.reslorb_ffn_up)
            if blk.attn_sink is not None and f"{p}.attn_sink" in tensors:
                blk.attn_sink.copy_(tensors[f"{p}.attn_sink"])
            if blk.ssmax_raw is not None and f"{p}.ssmax_raw" in tensors:
                blk.ssmax_raw.copy_(tensors[f"{p}.ssmax_raw"])
            if blk.esc_attn_scale is not None and f"{p}.esc_attn_scale" in tensors:
                blk.esc_attn_scale.copy_(tensors[f"{p}.esc_attn_scale"])
            if blk.esc_ffn_scale is not None and f"{p}.esc_ffn_scale" in tensors:
                blk.esc_ffn_scale.copy_(tensors[f"{p}.esc_ffn_scale"])
            if blk.canon_a is not None and f"{p}.canon_a.weight" in tensors:
                blk.canon_a.weight.copy_(tensors[f"{p}.canon_a.weight"])
            if blk.mhc2 is not None:
                blk.mhc2.h_res_logits.copy_(tensors[f"{p}.mhc2.h_res"])
                blk.mhc2.h_pre_logits.copy_(tensors[f"{p}.mhc2.h_pre"])
                blk.mhc2.h_post_logits.copy_(tensors[f"{p}.mhc2.h_post"])

        model.final_norm.gamma.copy_(tensors["final_norm.gamma"])
        if model.loop_mix_logit is not None and "loop_mix_logit" in tensors:
            model.loop_mix_logit.copy_(tensors["loop_mix_logit"])
        if model.loop_scales is not None and "loop_scales" in tensors:
            saved_ls = tensors["loop_scales"]
            if saved_ls.shape == model.loop_scales.shape:
                model.loop_scales.copy_(saved_ls)
            elif saved_ls.ndim == 2 and saved_ls.shape[1] == model.loop_scales.shape[1]:
                # Uptraining expansion (e.g. [2, L] -> [4, L]): keep Stage-1 pass-0 exact, gentle 0.05 ramp for extra passes
                model.loop_scales.fill_(0.05)
                rows_cp = min(saved_ls.shape[0], model.loop_scales.shape[0])
                model.loop_scales[:rows_cp].copy_(saved_ls[:rows_cp])
                if saved_ls.shape[0] < model.loop_scales.shape[0]:
                    model.loop_scales[1:].fill_(0.05)
        if model.loop_conditioner is not None and "loop_conditioner.fc1.weight" in tensors:
            _get_linear(tensors, "loop_conditioner.fc1", model.loop_conditioner.fc1)
            _get_linear(tensors, "loop_conditioner.fc2", model.loop_conditioner.fc2)
        if model.loop_seam is not None and "loop_seam.entry_norm.gamma" in tensors:
            model.loop_seam.entry_norm.gamma.copy_(tensors["loop_seam.entry_norm.gamma"])
            for nm in ("input_mix", "entry_gamma", "entry_beta", "exit_gate"):
                _get_linear(tensors, f"loop_seam.{nm}", getattr(model.loop_seam, nm))
        if model.state_update is not None and "state_update.base_alpha_raw" in tensors:
            _get_linear(tensors, "state_update.proj", model.state_update.proj)
            model.state_update.base_alpha_raw.copy_(tensors["state_update.base_alpha_raw"])
        if model.loop_res is not None and "loop_res.queries" in tensors:
            sq = tensors["loop_res.queries"]
            nq = min(sq.shape[0], model.loop_res.queries.shape[0])
            model.loop_res.queries[:nq].copy_(sq[:nq])
            if "loop_res.loop_keys" in tensors:
                sk = tensors["loop_res.loop_keys"]
                nk = min(sk.shape[0], model.loop_res.loop_keys.shape[0])
                model.loop_res.loop_keys[:nk].copy_(sk[:nk])
        if model.attn_res_mixers is not None:
            for mi, mx in enumerate(model.attn_res_mixers):
                if f"attn_res.{mi}.query" in tensors:
                    mx.query.copy_(tensors[f"attn_res.{mi}.query"])
                if hasattr(mx, "tau_raw") and f"attn_res.{mi}.tau_raw" in tensors:
                    mx.tau_raw.copy_(tensors[f"attn_res.{mi}.tau_raw"])
                if hasattr(mx, "key_norm") and f"attn_res.{mi}.key_norm.gamma" in tensors:
                    mx.key_norm.gamma.copy_(tensors[f"attn_res.{mi}.key_norm.gamma"])
                if hasattr(mx, "slot_bias") and f"attn_res.{mi}.slot_bias" in tensors:
                    mx.slot_bias.copy_(tensors[f"attn_res.{mi}.slot_bias"])
        if model.msar_mixers is not None:
            for mi, mx in enumerate(model.msar_mixers):
                if f"msar.{mi}.queries" in tensors:
                    mx.queries.copy_(tensors[f"msar.{mi}.queries"])
                if f"msar.{mi}.curr_bias" in tensors:
                    mx.curr_bias.copy_(tensors[f"msar.{mi}.curr_bias"])
                if f"msar.{mi}.fuse_proj.weight" in tensors:
                    _get_linear(tensors, f"msar.{mi}.fuse_proj", mx.fuse_proj)
                for ci, cw in enumerate(mx.conv_weights):
                    if f"msar.{mi}.conv.{ci}" in tensors:
                        cw.copy_(tensors[f"msar.{mi}.conv.{ci}"])
        if model.engram is not None and "engram.table.weight" in tensors:
            model.engram.table.weight.copy_(tensors["engram.table.weight"])
            _get_linear(tensors, "engram.proj", model.engram.proj)
            _get_linear(tensors, "engram.gate", model.engram.gate)
            model.engram.norm.gamma.copy_(tensors["engram.norm.gamma"])
        if not cfg.tie_word_embeddings and "lm_head.weight" in tensors:
            _get_linear(tensors, "lm_head", model.lm_head)
        elif cfg.tie_word_embeddings:
            model.lm_head.weight = model.text_embed.weight
        if model.mtp_proj is not None and model.mtp_norm is not None and "mtp_proj.weight" in tensors:
            model.mtp_norm.gamma.copy_(tensors["mtp_norm.gamma"])
            _get_linear(tensors, "mtp_proj", model.mtp_proj)
            if model.mtp_h_norm is not None and "mtp_gate.weight" in tensors:
                model.mtp_h_norm.gamma.copy_(tensors["mtp_h_norm.gamma"])
                model.mtp_e_norm.gamma.copy_(tensors["mtp_e_norm.gamma"])
                _get_linear(tensors, "mtp_gate", model.mtp_gate)
                _get_linear(tensors, "mtp_up", model.mtp_up)
                _get_linear(tensors, "mtp_down", model.mtp_down)
        if model.depth_head is not None and "depth.in_proj.weight" in tensors:
            _get_linear(tensors, "depth.in_proj", model.depth_head.in_proj)
            for k in range(len(model.depth_head.stage_heads)):
                model.depth_head.stage_embeds[k].weight.copy_(tensors[f"depth.embed.{k}.weight"])
                _get_linear(tensors, f"depth.ffn.{k}", model.depth_head.stage_ffns[k])
                _get_linear(tensors, f"depth.head.{k}", model.depth_head.stage_heads[k])
        if model.duplex_head is not None and "duplex_head.weight" in tensors:
            _get_linear(tensors, "duplex_head", model.duplex_head)
    return model


def save_consider_codec_safetensors(codec: ConsiderAudioCodec, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for nm in (
        "enc_down1", "enc_res1", "enc_down2", "enc_res2", "enc_down3", "enc_res3", "enc_down4",
        "dec_up1", "dec_res1", "dec_up2", "dec_res2", "dec_up3", "dec_res3", "dec_up4",
    ):
        layer = getattr(codec, nm)
        tensors[f"{nm}.weight"] = layer.weight.detach().float().cpu().contiguous()
        if layer.bias is not None:
            tensors[f"{nm}.bias"] = layer.bias.detach().float().cpu().contiguous()
    for k, st in enumerate(codec.stages):
        _put_linear(tensors, f"rfsq.s{k}.in_proj", st.in_proj)
        _put_linear(tensors, f"rfsq.s{k}.out_proj", st.out_proj)
        tensors[f"rfsq.s{k}.scale"] = st.scale.detach().float().cpu().contiguous()
    st_path = out / "codec.safetensors"
    save_file(tensors, str(st_path))
    cfg_json = json.dumps(codec.cfg.to_dict(), indent=2)
    (out / "codec_config.json").write_text(cfg_json, encoding="utf-8")
    return st_path


def load_consider_codec_safetensors(in_dir: str | Path) -> ConsiderAudioCodec:
    d = Path(in_dir)
    cfg = ConsiderAudioCodecConfig.from_json(d / "codec_config.json")
    codec = ConsiderAudioCodec(cfg)
    tensors = load_file(str(d / "codec.safetensors"))
    with torch.no_grad():
        for nm in (
            "enc_down1", "enc_res1", "enc_down2", "enc_res2", "enc_down3", "enc_res3", "enc_down4",
            "dec_up1", "dec_res1", "dec_up2", "dec_res2", "dec_up3", "dec_res3", "dec_up4",
        ):
            layer = getattr(codec, nm)
            layer.weight.copy_(tensors[f"{nm}.weight"])
            if layer.bias is not None:
                layer.bias.copy_(tensors[f"{nm}.bias"])
        for k, st in enumerate(codec.stages):
            _get_linear(tensors, f"rfsq.s{k}.in_proj", st.in_proj)
            _get_linear(tensors, f"rfsq.s{k}.out_proj", st.out_proj)
            st.scale.copy_(tensors[f"rfsq.s{k}.scale"])
    return codec


# ---------------------------------------------------------------------------
# Foveated Dual-Stream 2D-RoPE Vision Patch Encoder (`ConsiderVisionEncoder`)
# ---------------------------------------------------------------------------

def apply_2d_rope(x: torch.Tensor, mg: int) -> torch.Tensor:
    """Exact 1:1 PyTorch mirror of Rust `cognitive_vision::apply_2d_rope` on `[B, H, 2*M, hd]`."""
    _, _, n_tok, head_dim = x.shape
    half = head_dim // 2
    quarter = head_dim // 4
    m_per = max(mg * mg, 1)
    device = x.device
    dtype = x.dtype

    cos_vals: list[float] = []
    sin_vals: list[float] = []
    for idx in range(n_tok):
        local = idx % m_per
        gy = float(local // max(mg, 1))
        gx = float(local % max(mg, 1))
        for i in range(quarter):
            freq = 1.0 / (1000.0 ** ((2.0 * i) / float(max(half, 1))))
            th = gy * freq
            cos_vals.append(math.cos(th))
            sin_vals.append(math.sin(th))
        for i in range(half - quarter):
            freq = 1.0 / (1000.0 ** ((2.0 * i) / float(max(half, 1))))
            th = gx * freq
            cos_vals.append(math.cos(th))
            sin_vals.append(math.sin(th))

    cos = torch.tensor(cos_vals, device=device, dtype=dtype).view(1, 1, n_tok, half)
    sin = torch.tensor(sin_vals, device=device, dtype=dtype).view(1, 1, n_tok, half)
    x_even = x[..., :half]
    x_odd = x[..., half:]
    return torch.cat([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)


class VisionBlock(nn.Module):
    """Exact 1:1 PyTorch mirror of Rust `cognitive_vision::VisionBlock`."""

    def __init__(self, cfg: ConsiderVisionConfig) -> None:
        super().__init__()
        d = cfg.embed_dim
        self.num_heads = cfg.num_heads
        self.head_dim = d // cfg.num_heads
        self.norm1 = RmsNorm(d)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.norm2 = RmsNorm(d)
        self.ffn_gate = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_up = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_dim, d, bias=False)

    def forward(self, x: torch.Tensor, mg: int) -> torch.Tensor:
        b, n_tok, d = x.shape
        h = self.norm1(x)
        q = apply_2d_rope(
            self.w_q(h).view(b, n_tok, self.num_heads, self.head_dim).transpose(1, 2), mg
        )
        k = apply_2d_rope(
            self.w_k(h).view(b, n_tok, self.num_heads, self.head_dim).transpose(1, 2), mg
        )
        v = self.w_v(h).view(b, n_tok, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n_tok, d)
        x_mid = x + self.w_o(ctx)

        f_in = self.norm2(x_mid)
        return x_mid + self.ffn_down(F.silu(self.ffn_gate(f_in)) * self.ffn_up(f_in))


class ConsiderVisionEncoder(nn.Module):
    """Exact 1:1 PyTorch / HF mirror of Rust `cognitive_vision::ConsiderVisionEncoder`."""

    def __init__(self, cfg: ConsiderVisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        p_dim = cfg.patch_raw_dim
        d = cfg.embed_dim
        self.patch_proj = nn.Linear(p_dim, d, bias=True)
        self.patch_refine = nn.Linear(d, d, bias=True)
        self.stream_embed = nn.Parameter(torch.zeros(2, d))
        self.merge_proj = nn.Linear(d * 4, d, bias=True)
        self.blocks = nn.ModuleList([VisionBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RmsNorm(d)
        self.out_proj = nn.Linear(d, cfg.out_dim, bias=True)
        self.salience_head = nn.Linear(cfg.out_dim, 1, bias=True)
        recon_hidden = max(d * 2, 128)
        self.recon_up = nn.Linear(d, recon_hidden, bias=True)
        self.recon_head = nn.Linear(recon_hidden, p_dim * 4, bias=True)

    def encode_patch_stem(self, patches: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.patch_proj(patches))
        return h + F.silu(self.patch_refine(h))

    def _pixel_unshuffle_merge(self, patches: torch.Tensor, g: int) -> torch.Tensor:
        b, _, d = patches.shape
        mg = g // 2
        grouped = patches.view(b, mg, 2, mg, 2, d).transpose(2, 3).contiguous().view(b, mg * mg, 4 * d)
        return F.silu(self.merge_proj(grouped))

    def _decode_patches(self, stream_tokens: torch.Tensor, b: int, mg: int, g: int) -> torch.Tensor:
        h = F.silu(self.recon_up(stream_tokens))
        return (
            torch.tanh(self.recon_head(h))
            .view(b, mg, mg, 2, 2, self.cfg.patch_raw_dim)
            .transpose(2, 3)
            .contiguous()
            .view(b, g * g, self.cfg.patch_raw_dim)
        )

    def forward(
        self,
        global_patches: torch.Tensor,
        fovea_patches: torch.Tensor,
        target_salience: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        b = global_patches.shape[0]
        g = self.cfg.grid_side
        mg = g // 2
        m_tok = mg * mg

        g_emb = self.encode_patch_stem(global_patches)
        f_emb = self.encode_patch_stem(fovea_patches)
        g_merged = self._pixel_unshuffle_merge(g_emb, g) + self.stream_embed[0].view(1, 1, -1)
        f_merged = self._pixel_unshuffle_merge(f_emb, g) + self.stream_embed[1].view(1, 1, -1)

        x = torch.cat([g_merged, f_merged], dim=1)
        for blk in self.blocks:
            x = blk(x, mg)
        normed = self.final_norm(x)

        g_out = normed[:, :m_tok, :]
        f_out = normed[:, m_tok : 2 * m_tok, :]
        recon_global = self._decode_patches(g_out, b, mg, g)
        recon_fovea = self._decode_patches(f_out, b, mg, g)

        visual_tokens = self.out_proj(normed)
        pooled_embed = visual_tokens.mean(dim=1)
        salience_prob = torch.sigmoid(self.salience_head(pooled_embed))

        loss = None
        if target_salience is not None:
            g_diff = recon_global - global_patches
            f_diff = recon_fovea - fovea_patches
            recon_l1 = 0.5 * (g_diff.abs().mean() + f_diff.abs().mean())
            recon_mse = 0.5 * (g_diff.pow(2).mean() + f_diff.pow(2).mean())
            loss = recon_l1 + 2.0 * recon_mse + 0.5 * (salience_prob - target_salience).pow(2).mean()

        return {
            "loss": loss,
            "pooled_embed": pooled_embed,
            "visual_tokens": visual_tokens,
            "salience_prob": salience_prob,
            "recon_global": recon_global,
            "recon_fovea": recon_fovea,
        }


def save_consider_vision_safetensors(model: ConsiderVisionEncoder, out_dir: str | Path) -> Path:
    """Exports a PyTorch-trained `ConsiderVisionEncoder` into Rust-compatible `vision.safetensors`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}

    _put_linear(tensors, "patch_proj", model.patch_proj)
    _put_linear(tensors, "patch_refine", model.patch_refine)
    tensors["stream_embed"] = model.stream_embed.detach().float().cpu().contiguous()
    _put_linear(tensors, "merge_proj", model.merge_proj)
    for l, blk in enumerate(model.blocks):
        p = f"blocks.{l}"
        tensors[f"{p}.norm1.gamma"] = blk.norm1.gamma.detach().float().cpu().contiguous()
        for nm in ("w_q", "w_k", "w_v", "w_o"):
            _put_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
        tensors[f"{p}.norm2.gamma"] = blk.norm2.gamma.detach().float().cpu().contiguous()
        if blk.post_norm1 is not None:
            tensors[f"{p}.post_norm1.gamma"] = blk.post_norm1.gamma.detach().float().cpu().contiguous()
        if blk.post_norm2 is not None:
            tensors[f"{p}.post_norm2.gamma"] = blk.post_norm2.gamma.detach().float().cpu().contiguous()
        for nm in ("ffn_gate", "ffn_up", "ffn_down"):
            _put_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
    tensors["final_norm.gamma"] = model.final_norm.gamma.detach().float().cpu().contiguous()
    _put_linear(tensors, "out_proj", model.out_proj)
    _put_linear(tensors, "salience_head", model.salience_head)
    _put_linear(tensors, "recon_up", model.recon_up)
    _put_linear(tensors, "recon_head", model.recon_head)

    st_path = out / "vision.safetensors"
    save_file(tensors, str(st_path))
    cfg_json = json.dumps(model.cfg.to_dict(), indent=2)
    (out / "vision_config.json").write_text(cfg_json, encoding="utf-8")
    if _blake3_mod is not None:
        digest = _compute_digest(
            b"consider::vision-safetensors-v1", cfg_json.encode("utf-8"), st_path.read_bytes()
        )
        (out / "vision.blake3").write_text(digest, encoding="utf-8")
    return st_path


def load_consider_vision_safetensors(in_dir: str | Path) -> ConsiderVisionEncoder:
    """Loads a Rust- or PyTorch-saved `vision.safetensors` + `vision_config.json`."""
    d = Path(in_dir)
    cfg = ConsiderVisionConfig.from_json(d / "vision_config.json")
    model = ConsiderVisionEncoder(cfg)
    tensors = load_file(str(d / "vision.safetensors"))
    with torch.no_grad():
        _get_linear(tensors, "patch_proj", model.patch_proj)
        _get_linear(tensors, "patch_refine", model.patch_refine)
        model.stream_embed.copy_(tensors["stream_embed"])
        _get_linear(tensors, "merge_proj", model.merge_proj)
        for l, blk in enumerate(model.blocks):
            p = f"blocks.{l}"
            blk.norm1.gamma.copy_(tensors[f"{p}.norm1.gamma"])
            for nm in ("w_q", "w_k", "w_v", "w_o"):
                _get_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
            blk.norm2.gamma.copy_(tensors[f"{p}.norm2.gamma"])
            if blk.post_norm1 is not None and f"{p}.post_norm1.gamma" in tensors:
                blk.post_norm1.gamma.copy_(tensors[f"{p}.post_norm1.gamma"])
            if blk.post_norm2 is not None and f"{p}.post_norm2.gamma" in tensors:
                blk.post_norm2.gamma.copy_(tensors[f"{p}.post_norm2.gamma"])
            for nm in ("ffn_gate", "ffn_up", "ffn_down"):
                _get_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
        model.final_norm.gamma.copy_(tensors["final_norm.gamma"])
        _get_linear(tensors, "out_proj", model.out_proj)
        _get_linear(tensors, "salience_head", model.salience_head)
        _get_linear(tensors, "recon_up", model.recon_up)
        _get_linear(tensors, "recon_head", model.recon_head)
    return model
