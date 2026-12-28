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


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None and _HAS_FLEX_COMPILED and _flex_attention_eager is not None:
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

    x_even = x[..., :half]
    x_odd = x[..., half:]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    return torch.cat([rot_even, rot_odd], dim=-1)


class DeltaBlockAttnResMixer(nn.Module):
    """Exact-identity Delta Block Attention Residuals.

    Given block deltas `[Delta_0, Delta_1, ..., Delta_b]` (`N = b + 1` tensors):
      alpha_b = softmax_j( <RMSNorm(Delta_j), q_b> / sqrt(d) ),  q_b init = 0, no beta
      x_in^(b) = (b + 1) * sum_j alpha_{b,j} * Delta_j
    At step 0: alpha_j = 1/(b+1) => x_in^(b) = sum_j Delta_j = H_b (exact identity),
    and q_b receives non-zero gradient immediately at step 0.
    Works dynamically for any N (including multi-pass core loops).
    """

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(self, deltas: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(deltas, dim=0)  # [N, B, T, D]
        if hasattr(F, "rms_norm"):
            keys = F.rms_norm(stacked, (self.d_model,), None, self.eps)
        else:
            xf = stacked.float()
            keys = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(stacked.dtype)
        scale = 1.0 / math.sqrt(float(self.d_model))
        logits = torch.einsum("nbtd,d->nbt", keys.float(), self.query.float()) * scale
        n = stacked.shape[0]
        weights = (F.softmax(logits, dim=0) * float(n)).to(stacked.dtype).unsqueeze(-1)
        return (stacked * weights).sum(dim=0)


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
        self.rope_theta = cfg.rope_theta
        self.use_value_residual = cfg.use_value_residual and (layer_idx > 0) and (not self.is_kv_reuse)
        self.use_gated_attn = cfg.use_gated_attn
        self.gated_attn_mode = cfg.gated_attn_mode

        self.norm1 = RmsNorm(d, zero_centered=zc)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = None if self.is_kv_reuse else nn.Linear(d, self.kv_dim, bias=False)
        self.w_v = None if self.is_kv_reuse else nn.Linear(d, self.kv_dim, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.q_norm = RmsNorm(self.head_dim, zero_centered=zc) if self.use_qk_norm else None
        self.k_norm = RmsNorm(self.head_dim, zero_centered=zc) if (self.use_qk_norm and not self.is_kv_reuse) else None
        self.v_res_logit = nn.Parameter(torch.tensor(-1.5)) if self.use_value_residual else None
        if self.use_gated_attn:
            gate_out = d if self.gated_attn_mode == "elementwise" else self.num_heads
            self.attn_gate = nn.Linear(d, gate_out, bias=True)
        else:
            self.attn_gate = None

        self.cms_proj = nn.Linear(d, d, bias=True) if self.use_cms else None
        self.cms_gate = nn.Linear(d, d, bias=True) if self.use_cms else None
        self.mhc1 = SinkhornMhcMixer(cfg.mhc_streams) if self.mhc_streams > 1 else None

        self.norm2 = RmsNorm(d, zero_centered=zc)
        self.ffn_gate = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_up = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_dim, d, bias=False)
        self.mhc2 = SinkhornMhcMixer(cfg.mhc_streams) if self.mhc_streams > 1 else None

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
    ) -> Any:
        h_in = self.mhc1.read_stream(x_streams) if self.mhc1 is not None else x_streams
        h_norm = self.norm1(h_in)
        b, t, d = h_norm.shape

        q = self.w_q(h_norm).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)

        if self.is_kv_reuse and shared_kv is not None:
            k, v = shared_kv
            v_raw = v
            if not self.is_nope:
                rope_offset = (k.shape[2] - t) + tick_offset if past_kv is not None or k.shape[2] > t else tick_offset
                q = apply_tmrope(q, rope_offset, rope_cos_sin=rope_cos_sin, rope_theta=self.rope_theta)
            present_kv = None
        else:
            assert self.w_k is not None and self.w_v is not None
            k = self.w_k(h_norm).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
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

        if is_flex_mask and layer_mask is not None and past_kv is None:
            flex_fn = _get_compiled_flex_attention()
            assert flex_fn is not None
            ctx_h = flex_fn(q, k, v, block_mask=layer_mask, enable_gqa=(self.kv_groups > 1))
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
        if self.attn_gate is not None:
            if self.gated_attn_mode == "elementwise":
                g = torch.sigmoid(self.attn_gate(h_norm))  # [B, T, d]
                ctx = ctx * g
            else:
                g = torch.sigmoid(self.attn_gate(h_norm)).unsqueeze(-1)  # [B, T, H, 1]
                ctx = (ctx.view(b, t, self.num_heads, self.head_dim) * g).view(b, t, d)
        attn_out = self.w_o(ctx)

        if self.cms_proj is not None and self.cms_gate is not None:
            cms_out = torch.sigmoid(self.cms_gate(h_norm)) * torch.tanh(self.cms_proj(h_norm))
            delta1 = attn_out + cms_out
        else:
            delta1 = attn_out

        rs = residual_scale.to(delta1.dtype) if isinstance(residual_scale, torch.Tensor) else residual_scale
        if self.mhc1 is not None and self.mhc2 is not None:
            x_mid = self.mhc1.mix_and_inject(x_streams, delta1 * rs)
            f_in = self.norm2(self.mhc2.read_stream(x_mid))
            f_out = self.ffn_down(F.silu(self.ffn_gate(f_in)) * self.ffn_up(f_in))
            x_out = self.mhc2.mix_and_inject(x_mid, f_out * rs)
        else:
            x_mid = x_streams + delta1 * rs
            f_in = self.norm2(x_mid)
            f_out = self.ffn_down(F.silu(self.ffn_gate(f_in)) * self.ffn_up(f_in))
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
        self.user_audio_embeds = nn.ModuleList(
            [nn.Embedding(config.audio_vocab_size, config.d_model) for _ in range(config.num_audio_codebooks)]
        )
        self.agent_audio_embeds = nn.ModuleList(
            [nn.Embedding(config.audio_vocab_size, config.d_model) for _ in range(config.num_audio_codebooks)]
        )
        self.blocks = nn.ModuleList([CognitiveBlock(config, layer_idx=i) for i in range(config.num_layers)])
        self.loop_mix_logit = (
            nn.Parameter(torch.tensor(-1.0))
            if (
                config.attn_res_mode == "legacy"
                and (config.use_value_residual or config.core_loops > 1 or config.attn_res_blocks > 0)
            )
            else None
        )
        # Learnable per-layer, per-pass residual scales s_{l,p} (init: pass 0 = 1.0, pass >=1 = 0.7)
        if config.learnable_loop_scales:
            n_passes = max(2, config.core_loops)
            init_scales = torch.full((n_passes, config.num_layers), 0.7)
            init_scales[0].fill_(1.0)
            self.loop_scales = nn.Parameter(init_scales)
        else:
            self.loop_scales = None
        # Block Attention Residuals boundaries (partition layers into B blocks)
        self.attn_res_boundaries: list[int] = []
        self.attn_res_mixers: nn.ModuleList | None = None
        if config.attn_res_blocks >= 2 and config.mhc_streams == 1:
            b_cnt = min(config.attn_res_blocks, config.num_layers)
            if (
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
            if config.attn_res_mode == "delta":
                self.attn_res_mixers = nn.ModuleList(
                    [DeltaBlockAttnResMixer(config.d_model) for _ in range(len(bounds) + 1)]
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
        self.depth_head = AcousticDepthHead(config)
        self.duplex_head = nn.Linear(config.d_model, 3)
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
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.w_o.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn_down.weight, mean=0.0, std=res_std)
            if blk.cms_proj is not None:
                nn.init.normal_(blk.cms_proj.weight, mean=0.0, std=res_std)
            if blk.attn_gate is not None:
                nn.init.zeros_(blk.attn_gate.weight)
                nn.init.constant_(blk.attn_gate.bias, 2.0)  # sigmoid(2) ~ 0.88 near identity at init
        if self.engram is not None:
            nn.init.normal_(self.engram.proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(self.engram.gate.weight)
            nn.init.constant_(self.engram.gate.bias, -2.0)  # gentle ramp-in for O(1) engram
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

    def _project_logits(self, x_final: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.final_norm(x_final.mean(dim=1) if self.config.mhc_streams > 1 else x_final)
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
        **_kwargs: Any,
    ) -> dict[str, Any]:
        text_e = self.text_embed(input_ids)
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

        # Per-request execution schedule: (blk_idx, pass_idx, is_reentry, is_pass1_core_exit)
        eff_loops = max(1, int(num_core_loops if num_core_loops is not None else self.config.core_loops))
        c_start = min(self.config.core_start, len(self.blocks))
        c_end = min(max(self.config.core_end, c_start), len(self.blocks))
        is_delta_res = self.attn_res_mixers is not None and self.config.attn_res_mode == "delta"
        is_legacy_res = self.attn_res_mixers is not None and self.config.attn_res_mode != "delta" and eff_loops == 1

        if eff_loops > 1 and c_end > c_start:
            exec_sched: list[tuple[int, int, bool, bool]] = []
            for i in range(0, c_start):
                exec_sched.append((i, 0, False, False))
            for lp in range(eff_loops):
                for i in range(c_start, c_end):
                    exec_sched.append((i, lp, lp > 0 and i == c_start, lp == 0 and i == c_end - 1))
            for i in range(c_end, len(self.blocks)):
                exec_sched.append((i, 0, False, False))
        else:
            exec_sched = [(i, 0, False, False) for i in range(len(self.blocks))]

        engram_prev = None
        if past_key_values is not None and len(past_key_values) > len(exec_sched):
            engram_prev = past_key_values[-1][0]  # [B, 2] last two token ids
        if self.engram is not None:
            fused = self.engram(input_ids, fused, prev_ids=engram_prev)

        if self.config.mhc_streams > 1:
            x_streams = fused.unsqueeze(1).expand(-1, self.config.mhc_streams, -1, -1).contiguous()
        else:
            x_streams = fused
        anchor_streams = x_streams

        # Determine true past_len from a GLOBAL layer (sliding_window == 0) so SWA trimming never corrupts RoPE positions
        past_len = 0
        if past_key_values is not None:
            for s_idx, (b_idx, _, _, _) in enumerate(exec_sched):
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
            # SWA layers compute their own exact mask against their trimmed k_tot inside CognitiveBlock
            win_mask = None

        rope_cos_sin = compute_rope_cos_sin(
            input_ids.shape[1],
            self.config.d_model // self.config.num_heads,
            input_ids.device,
            fused.dtype,
            tick_offset=past_len + tick_offset,
            rope_theta=self.config.rope_theta,
        )

        # AttnRes state tracking
        boundary_to_mixer = (
            {b_idx: m_idx for m_idx, b_idx in enumerate(self.attn_res_boundaries)}
            if (is_delta_res or is_legacy_res)
            else {}
        )
        block_states: list[torch.Tensor] = [x_streams] if (is_delta_res or is_legacy_res) else []
        block_start: torch.Tensor = x_streams
        kv_reuse_set = set(self.config.kv_reuse_layers)

        present_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = [] if use_cache else None
        v0: torch.Tensor | None = None
        last_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        need_v0 = self.config.use_value_residual
        pass1_logits: torch.Tensor | None = None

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
                    blk, x_cur, tick_offset, l_mask, None, False, v0_arg, ret_v, r_scale, rope_cos_sin, None, False, False, use_reentrant=False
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
            )

        for step_idx, (blk_idx, pass_idx, is_reentry, is_pass1_core_exit) in enumerate(exec_sched):
            if blk_idx in boundary_to_mixer and not is_reentry:
                assert self.attn_res_mixers is not None
                if is_delta_res:
                    block_states.append(x_streams - block_start)
                    x_streams = self.attn_res_mixers[boundary_to_mixer[blk_idx]](block_states)
                    block_start = x_streams
                elif is_legacy_res:
                    block_states.append(x_streams)
                    x_streams = self.attn_res_mixers[boundary_to_mixer[blk_idx]](block_states)

            if is_reentry and self.loop_mix_logit is not None:
                alpha = torch.sigmoid(self.loop_mix_logit).to(x_streams.dtype)
                x_streams = (1.0 - alpha) * x_streams + alpha * anchor_streams

            blk = self.blocks[blk_idx]
            layer_past = past_key_values[step_idx] if past_key_values is not None else None
            ret_v = need_v0 and step_idx == 0
            next_needs_kv = (
                step_idx + 1 < len(exec_sched)
                and exec_sched[step_idx + 1][0] in kv_reuse_set
            )
            shared_kv_arg = last_kv if blk.is_kv_reuse else None

            res = _run_block_step(
                x_streams,
                blk_idx,
                pass_idx,
                layer_past,
                use_cache,
                v0 if step_idx > 0 else None,
                ret_v,
                shared_kv_arg,
                next_needs_kv,
            )
            if next_needs_kv:
                if ret_v and use_cache:
                    x_streams, pkv, v0, last_kv = res
                    assert present_kvs is not None
                    present_kvs.append(pkv)
                elif ret_v:
                    x_streams, v0, last_kv = res
                elif use_cache:
                    x_streams, pkv, last_kv = res
                    assert present_kvs is not None
                    present_kvs.append(pkv)
                else:
                    x_streams, last_kv = res
            else:
                if ret_v and use_cache:
                    x_streams, pkv, v0 = res
                    assert present_kvs is not None
                    present_kvs.append(pkv)
                elif ret_v:
                    x_streams, v0 = res
                elif use_cache:
                    x_streams, pkv = res
                    assert present_kvs is not None
                    present_kvs.append(pkv)
                else:
                    x_streams = res

            if is_pass1_core_exit:
                if is_delta_res and c_end in boundary_to_mixer:
                    assert self.attn_res_mixers is not None
                    block_states.append(x_streams - block_start)
                    x_streams = self.attn_res_mixers[boundary_to_mixer[c_end]](block_states)
                    block_start = x_streams
                if return_pass1_logits and not use_cache:
                    x_p1 = x_streams
                    p1_deltas = list(block_states) if is_delta_res else []
                    p1_start = x_p1
                    for epi_idx in range(c_end, len(self.blocks)):
                        x_p1 = _run_block_step(x_p1, epi_idx, 0, None, False, v0, False, None, False)
                    if is_delta_res:
                        assert self.attn_res_mixers is not None
                        p1_deltas.append(x_p1 - p1_start)
                        x_p1 = self.attn_res_mixers[-1](p1_deltas)
                    _, pass1_logits = self._project_logits(x_p1)

        if is_delta_res:
            assert self.attn_res_mixers is not None
            block_states.append(x_streams - block_start)
            x_streams = self.attn_res_mixers[-1](block_states)
        elif is_legacy_res:
            assert self.attn_res_mixers is not None
            block_states.append(x_streams)
            x_streams = self.attn_res_mixers[-1](block_states)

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

        hidden, text_logits = self._project_logits(x_streams)

        mtp_logits = None
        if self.mtp_proj is not None and self.mtp_norm is not None and mtp_next_ids is not None:
            next_e = self.text_embed(mtp_next_ids.clamp(min=0))
            if self.mtp_h_norm is not None and self.mtp_e_norm is not None and self.mtp_gate is not None and self.mtp_up is not None and self.mtp_down is not None:
                fused_mtp = self.mtp_proj(torch.cat([self.mtp_h_norm(hidden), self.mtp_e_norm(next_e)], dim=-1))
                mtp_h = self.mtp_norm(fused_mtp + self.mtp_down(F.silu(self.mtp_gate(fused_mtp)) * self.mtp_up(fused_mtp)))
            else:
                mtp_h = self.mtp_norm(self.mtp_proj(torch.cat([hidden, next_e], dim=-1)))
            mtp_logits = self.lm_head(mtp_h)
            if self.config.logit_softcap > 0.0:
                cap = self.config.logit_softcap
                mtp_logits = cap * torch.tanh(mtp_logits / cap)

        duplex_probs = torch.sigmoid(self.duplex_head(hidden))
        audio_logits = None
        if compute_audio or audio_labels is not None:
            cond_emb = text_e if audio_labels is not None else self.text_embed(text_logits.argmax(dim=-1))
            audio_logits = self.depth_head(hidden, cond_emb, audio_labels)

        loss = None
        if labels is not None:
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
            "mtp_logits": mtp_logits,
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

def _put_linear(tensors: dict[str, torch.Tensor], name: str, lin: nn.Linear) -> None:
    tensors[f"{name}.weight"] = lin.weight.detach().float().cpu().T.contiguous()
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


def save_consider_lm_safetensors(model: ConsiderForOmniLM, out_dir: str | Path) -> Path:
    """Exports a PyTorch/HF-trained `ConsiderForOmniLM` into Rust-compatible `model.safetensors`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}

    tensors["text_embed.weight"] = model.text_embed.weight.detach().float().cpu().contiguous()
    for k, emb in enumerate(model.user_audio_embeds):
        tensors[f"user_audio_embed.{k}.weight"] = emb.weight.detach().float().cpu().contiguous()
    for k, emb in enumerate(model.agent_audio_embeds):
        tensors[f"agent_audio_embed.{k}.weight"] = emb.weight.detach().float().cpu().contiguous()

    for l, blk in enumerate(model.blocks):
        p = f"blocks.{l}"
        tensors[f"{p}.norm1.gamma"] = blk.norm1.gamma.detach().float().cpu().contiguous()
        for nm in ("w_q", "w_k", "w_v", "w_o"):
            lin = getattr(blk, nm)
            if lin is not None:
                _put_linear(tensors, f"{p}.{nm}", lin)
        if blk.q_norm is not None:
            tensors[f"{p}.q_norm.gamma"] = blk.q_norm.gamma.detach().float().cpu().contiguous()
        if blk.k_norm is not None:
            tensors[f"{p}.k_norm.gamma"] = blk.k_norm.gamma.detach().float().cpu().contiguous()
        if blk.v_res_logit is not None:
            tensors[f"{p}.v_res_logit"] = blk.v_res_logit.detach().float().cpu().contiguous()
        if blk.attn_gate is not None:
            _put_linear(tensors, f"{p}.attn_gate", blk.attn_gate)
        if blk.cms_proj is not None and blk.cms_gate is not None:
            _put_linear(tensors, f"{p}.cms_proj", blk.cms_proj)
            _put_linear(tensors, f"{p}.cms_gate", blk.cms_gate)
        if blk.mhc1 is not None:
            tensors[f"{p}.mhc1.h_res"] = blk.mhc1.h_res_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc1.h_pre"] = blk.mhc1.h_pre_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc1.h_post"] = blk.mhc1.h_post_logits.detach().float().cpu().contiguous()
        tensors[f"{p}.norm2.gamma"] = blk.norm2.gamma.detach().float().cpu().contiguous()
        for nm in ("ffn_gate", "ffn_up", "ffn_down"):
            _put_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
        if blk.mhc2 is not None:
            tensors[f"{p}.mhc2.h_res"] = blk.mhc2.h_res_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc2.h_pre"] = blk.mhc2.h_pre_logits.detach().float().cpu().contiguous()
            tensors[f"{p}.mhc2.h_post"] = blk.mhc2.h_post_logits.detach().float().cpu().contiguous()

    tensors["final_norm.gamma"] = model.final_norm.gamma.detach().float().cpu().contiguous()
    if model.loop_mix_logit is not None:
        tensors["loop_mix_logit"] = model.loop_mix_logit.detach().float().cpu().contiguous()
    if model.loop_scales is not None:
        tensors["loop_scales"] = model.loop_scales.detach().float().cpu().contiguous()
    if model.attn_res_mixers is not None:
        for mi, mx in enumerate(model.attn_res_mixers):
            tensors[f"attn_res.{mi}.query"] = mx.query.detach().float().cpu().contiguous()
            if hasattr(mx, "key_norm"):
                tensors[f"attn_res.{mi}.key_norm.gamma"] = mx.key_norm.gamma.detach().float().cpu().contiguous()
            if hasattr(mx, "slot_bias"):
                tensors[f"attn_res.{mi}.slot_bias"] = mx.slot_bias.detach().float().cpu().contiguous()
    if model.engram is not None:
        tensors["engram.table.weight"] = model.engram.table.weight.detach().float().cpu().contiguous()
        _put_linear(tensors, "engram.proj", model.engram.proj)
        _put_linear(tensors, "engram.gate", model.engram.gate)
        tensors["engram.norm.gamma"] = model.engram.norm.gamma.detach().float().cpu().contiguous()
    if not model.config.tie_word_embeddings:
        _put_linear(tensors, "lm_head", model.lm_head)
    if model.mtp_proj is not None and model.mtp_norm is not None:
        tensors["mtp_norm.gamma"] = model.mtp_norm.gamma.detach().float().cpu().contiguous()
        _put_linear(tensors, "mtp_proj", model.mtp_proj)
        if model.mtp_h_norm is not None and model.mtp_e_norm is not None and model.mtp_gate is not None and model.mtp_up is not None and model.mtp_down is not None:
            tensors["mtp_h_norm.gamma"] = model.mtp_h_norm.gamma.detach().float().cpu().contiguous()
            tensors["mtp_e_norm.gamma"] = model.mtp_e_norm.gamma.detach().float().cpu().contiguous()
            _put_linear(tensors, "mtp_gate", model.mtp_gate)
            _put_linear(tensors, "mtp_up", model.mtp_up)
            _put_linear(tensors, "mtp_down", model.mtp_down)
    _put_linear(tensors, "depth.in_proj", model.depth_head.in_proj)
    for k in range(len(model.depth_head.stage_heads)):
        tensors[f"depth.embed.{k}.weight"] = (
            model.depth_head.stage_embeds[k].weight.detach().float().cpu().contiguous()
        )
        _put_linear(tensors, f"depth.ffn.{k}", model.depth_head.stage_ffns[k])
        _put_linear(tensors, f"depth.head.{k}", model.depth_head.stage_heads[k])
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


def load_consider_lm_safetensors(in_dir: str | Path) -> ConsiderForOmniLM:
    """Loads a Rust- or PyTorch-saved `model.safetensors` + `config.json` into `ConsiderForOmniLM`."""
    d = Path(in_dir)
    cfg = ConsiderConfig.from_rust_json(d / "config.json")
    model = ConsiderForOmniLM(cfg)
    tensors = load_file(str(d / "model.safetensors"))

    with torch.no_grad():
        model.text_embed.weight.copy_(tensors["text_embed.weight"])
        for k, emb in enumerate(model.user_audio_embeds):
            emb.weight.copy_(tensors[f"user_audio_embed.{k}.weight"])
        for k, emb in enumerate(model.agent_audio_embeds):
            emb.weight.copy_(tensors[f"agent_audio_embed.{k}.weight"])

        for l, blk in enumerate(model.blocks):
            p = f"blocks.{l}"
            blk.norm1.gamma.copy_(tensors[f"{p}.norm1.gamma"])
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
            for nm in ("ffn_gate", "ffn_up", "ffn_down"):
                _get_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
            if blk.mhc2 is not None:
                blk.mhc2.h_res_logits.copy_(tensors[f"{p}.mhc2.h_res"])
                blk.mhc2.h_pre_logits.copy_(tensors[f"{p}.mhc2.h_pre"])
                blk.mhc2.h_post_logits.copy_(tensors[f"{p}.mhc2.h_post"])

        model.final_norm.gamma.copy_(tensors["final_norm.gamma"])
        if model.loop_mix_logit is not None and "loop_mix_logit" in tensors:
            model.loop_mix_logit.copy_(tensors["loop_mix_logit"])
        if model.loop_scales is not None and "loop_scales" in tensors:
            model.loop_scales.copy_(tensors["loop_scales"])
        if model.attn_res_mixers is not None:
            for mi, mx in enumerate(model.attn_res_mixers):
                if f"attn_res.{mi}.query" in tensors:
                    mx.query.copy_(tensors[f"attn_res.{mi}.query"])
                if hasattr(mx, "key_norm") and f"attn_res.{mi}.key_norm.gamma" in tensors:
                    mx.key_norm.gamma.copy_(tensors[f"attn_res.{mi}.key_norm.gamma"])
                if hasattr(mx, "slot_bias") and f"attn_res.{mi}.slot_bias" in tensors:
                    mx.slot_bias.copy_(tensors[f"attn_res.{mi}.slot_bias"])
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
        _get_linear(tensors, "depth.in_proj", model.depth_head.in_proj)
        for k in range(len(model.depth_head.stage_heads)):
            model.depth_head.stage_embeds[k].weight.copy_(tensors[f"depth.embed.{k}.weight"])
            _get_linear(tensors, f"depth.ffn.{k}", model.depth_head.stage_ffns[k])
            _get_linear(tensors, f"depth.head.{k}", model.depth_head.stage_heads[k])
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
            for nm in ("ffn_gate", "ffn_up", "ffn_down"):
                _get_linear(tensors, f"{p}.{nm}", getattr(blk, nm))
        model.final_norm.gamma.copy_(tensors["final_norm.gamma"])
        _get_linear(tensors, "out_proj", model.out_proj)
        _get_linear(tensors, "salience_head", model.salience_head)
        _get_linear(tensors, "recon_up", model.recon_up)
        _get_linear(tensors, "recon_head", model.recon_head)
    return model
