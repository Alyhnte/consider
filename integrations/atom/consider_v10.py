# SPDX-License-Identifier: MIT
# Copyright (C) 2026, consider Project Contributors.
"""ROCm/ATOM & AITER model implementation for `ConsiderV10ForCausalLM`.

Implements the blind-holdout-proven `+7.1σ` `consider v10-final` & `v10-si1` architecture
natively on ATOM's AITER/Triton operators:
- Hybrid 3:1 Sliding-Window (`sw=256`, `rope_theta_local=10,000`) + Global NoPE + Global SSMax
- Per-head learnable virtual `AttnSink` (via ATOM `Attention(..., sinks=...)`)
- Grouped-Query Attention (GQA) with per-head `QK-Norm` (`RMSNorm`, `eps=1e-5`)
- **Value Residual (`V0`, `+L-1` scalars)**: `v_l = (1 - σ(λ_l)) v_l + σ(λ_l) v_0`
- Pre-`W_O` `G1` Elementwise Sigmoid Gated Attention (`b_gate = 2.0`)
- `Peri-LN` pre + post sublayer `RMSNorm` + learnable `loop_scales`
- Exact-identity `Delta-AttnRes` block mixers (`q = 0` -> exact sum at step 0)
- `ResLorB` weightless-RMS low-rank parallel residual bypass (`rank = d/8`)
- Tied input/output embeddings + Final logit soft-capping (`30.0 * tanh(logits / 30.0)`)
- SwiGLU `MTP` (`t+2`) drafter head for lossless self-speculative decoding
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from aiter.dist.parallel_state import get_tp_group
from aiter.rotary_embedding import get_rope

from atom.config import Config
from atom.model_config.consider_v10 import ConsiderV10Config
from atom.model_loader.loader import load_model_in_plugin_mode
from atom.model_ops.activation import SiluAndMul
from atom.model_ops.base_attention import Attention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.model_ops.utils import atom_parameter
from atom.models.utils import maybe_prefix


def _weightless_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Weightless RMSNorm over the last dimension in FP32 for numerical stability."""
    x_f32 = x.float()
    rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rms).to(x.dtype)


def _per_head_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Per-head RMSNorm matching `consider v10-final` bit-exactly on flattened `[N, H*hd]`."""
    orig_shape = x.shape
    x_h = x.view(-1, num_heads, head_dim)
    x_f32 = x_h.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (x_f32 * inv_rms) * weight.float().view(1, 1, head_dim)
    return out.to(x.dtype).view(orig_shape)


class ConsiderV10DeltaAttnRes(nn.Module):
    """Exact-identity Delta Block Attention Residuals mixer (`q = 0` => exact `Σ Δ_j`)."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.scale = hidden_size**-0.5
        self.query = atom_parameter(torch.zeros(hidden_size))

    def forward(self, deltas: list[torch.Tensor]) -> torch.Tensor:
        n = len(deltas)
        if n == 1:
            return deltas[0]
        # stacked: [N, num_tokens, D]
        stacked = torch.stack(deltas, dim=0)
        stacked_f32 = stacked.float()
        keys = stacked_f32 * torch.rsqrt(
            stacked_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        logits = torch.einsum("ntd,d->nt", keys, self.query.float()) * self.scale
        weights = torch.softmax(logits, dim=0) * float(n)
        out = (stacked_f32 * weights.unsqueeze(-1)).sum(dim=0)
        return out.to(stacked.dtype)


class ConsiderV10ResLorB(nn.Module):
    """Weightless-RMS low-rank parallel residual bypass: `x + W_up(SiLU(W_down(RMS(x))))`."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        quant_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.down_proj = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.up_proj = ReplicatedLinear(
            rank,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _weightless_rms(x, eps=1e-6)
        h = F.silu(self.down_proj(h))
        return x + self.up_proj(h)


class ConsiderV10Attention(nn.Module):
    """Hybrid 3:1 SWA(10K RoPE) + Global NoPE/SSMax + Value Residual(V0) + AttnSink + G1 Gate."""

    def __init__(
        self,
        config: ConsiderV10Config,
        atom_config: Config,
        layer_num: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tp_group().world_size
        self.layer_num = layer_num
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps

        self.is_global = config.is_global_layer(layer_num)
        self.sliding_window = config.layer_sliding_window(layer_num)
        self.rope_theta = config.layer_rope_theta(layer_num)

        quant_config = atom_config.quant_config
        kv_cache_dtype = atom_config.kv_cache_dtype

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Per-head QK-Norm
        self.q_norm = RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=self.rms_norm_eps)

        # Local layers: RoPE (theta_local=10K, split-half neox style); Global layers: NoPE
        self.rotary_emb = (
            None
            if self.is_global
            else get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=config.max_position_embeddings,
                base=self.rope_theta,
                is_neox_style=True,
            )
        )

        # Per-head learnable virtual Attention Sink
        self.attn_sink = (
            atom_parameter(torch.zeros(self.num_heads))
            if config.use_attn_sink
            else None
        )

        # Global SSMax log-temperature scaling (only on Global NoPE layers)
        if config.use_ssmax and self.is_global:
            init_val = math.log(math.exp(0.1) - 1.0)
            self.ssmax_raw = atom_parameter(torch.full((self.num_heads,), init_val))
        else:
            self.ssmax_raw = None

        # Value Residual (V0) scalar logit for layers 1..L-1
        if config.use_value_residual and layer_num > 0:
            self.v_res_logit = atom_parameter(torch.tensor([-1.5]))
        else:
            self.v_res_logit = None

        # Pre-W_O G1 Elementwise Sigmoid Gate (`g = sigmoid(h_norm @ W_gate + b_gate)`)
        if config.use_gated_attn:
            self.attn_gate = ColumnParallelLinear(
                self.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=True,
                quant_config=quant_config,
                prefix=f"{prefix}.attn_gate",
            )
        else:
            self.attn_gate = None

        # ATOM PagedAttention / AITER Unified Triton Attention (with native SWA + Sinks!)
        self.attn = Attention(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_kv_heads,
            kv_cache_dtype=kv_cache_dtype,
            layer_num=layer_num,
            use_mla=False,
            sinks=self.attn_sink,
            per_layer_sliding_window=self.sliding_window,
            rotary_emb=None,
            config=atom_config,
            prefix=f"{prefix}.attn",
        )

    def _apply_ssmax(self, q: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.ssmax_raw is None:
            return q
        # q: [num_tokens, num_heads * head_dim], positions: [num_tokens]
        orig_dtype = q.dtype
        q_h = q.view(-1, self.num_heads, self.head_dim).float()
        beta = F.softplus(self.ssmax_raw.float()).view(1, self.num_heads, 1)
        log_pos = torch.log1p(positions.float() / 64.0).view(-1, 1, 1)
        scale = 1.0 + beta * log_pos
        return (q_h * scale).to(orig_dtype).view_as(q)

    def forward(
        self,
        positions: torch.Tensor,
        h_norm: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        return_v0: bool = False,
        **model_kwargs: Any,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        qkv = self.qkv_proj(h_norm)
        q, k, v_raw = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)

        v0_out = v_raw if return_v0 else None

        # Value Residual (V0): v_l = (1 - sigma(lambda_l)) * v_raw + sigma(lambda_l) * v0
        if self.v_res_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit.float()).to(v_raw.dtype)
            v = v_raw * (1.0 - lam) + v0 * lam
        else:
            v = v_raw

        # Per-head QK-Norm
        q = _per_head_rms_norm(q, self.q_norm.weight, self.num_heads, self.head_dim, self.rms_norm_eps)
        k = _per_head_rms_norm(k, self.k_norm.weight, self.num_kv_heads, self.head_dim, self.rms_norm_eps)

        # Local layers: RoPE(theta_local=10K); Global layers: NoPE + SSMax
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        elif self.ssmax_raw is not None:
            q = self._apply_ssmax(q, positions)

        # Attention via ATOM / AITER backend (supports PagedAttention + SWA + Sinks + RDNA Triton)
        attn_out = self.attn(q, k, v, positions, **model_kwargs)

        # Pre-W_O G1 Elementwise Sigmoid Gate
        if self.attn_gate is not None:
            gate = torch.sigmoid(self.attn_gate(h_norm).float()).to(attn_out.dtype)
            attn_out = attn_out * gate

        out = self.o_proj(attn_out)
        return out, v0_out


class ConsiderV10MLP(nn.Module):
    """SwiGLU MLP using ATOM's fused `MergedColumnParallelLinear` + `SiluAndMul`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class ConsiderV10DecoderLayer(nn.Module):
    """Single `consider v10-final` block with ResLorB + Peri-LN + Value Residual + G1 Gate."""

    def __init__(
        self,
        config: ConsiderV10Config,
        atom_config: Config,
        layer_num: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_num = layer_num
        d = config.hidden_size
        eps = config.rms_norm_eps

        self.reslorb = (
            ConsiderV10ResLorB(
                d, config.reslorb_rank, quant_config=atom_config.quant_config, prefix=f"{prefix}.reslorb"
            )
            if config.reslorb_rank > 0
            else None
        )
        self.input_layernorm = RMSNorm(d, eps=eps)
        self.self_attn = ConsiderV10Attention(
            config=config,
            atom_config=atom_config,
            layer_num=layer_num,
            prefix=f"{prefix}.self_attn",
        )
        self.post_attention_layernorm_peri = (
            RMSNorm(d, eps=eps) if config.use_peri_ln else None
        )
        self.post_attention_layernorm = RMSNorm(d, eps=eps)
        self.mlp = ConsiderV10MLP(
            hidden_size=d,
            intermediate_size=config.intermediate_size,
            quant_config=atom_config.quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.post_feedforward_layernorm = (
            RMSNorm(d, eps=eps) if config.use_peri_ln else None
        )

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        v0: Optional[torch.Tensor],
        return_v0: bool,
        res_scale: torch.Tensor,
        **model_kwargs: Any,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # 1. ResLorB parallel residual bypass
        if self.reslorb is not None:
            x = self.reslorb(x)

        # 2. Pre-LN -> Attention -> Peri-LN -> residual add
        h_norm = self.input_layernorm(x)
        delta1, v0_out = self.self_attn(
            positions=positions,
            h_norm=h_norm,
            v0=v0,
            return_v0=return_v0,
            **model_kwargs,
        )
        if self.post_attention_layernorm_peri is not None:
            delta1 = self.post_attention_layernorm_peri(delta1)
        rs = res_scale.to(x.dtype)
        x = x + delta1 * rs

        # 3. Pre-LN -> SwiGLU MLP -> Peri-LN -> residual add
        f_in = self.post_attention_layernorm(x)
        delta2 = self.mlp(f_in)
        if self.post_feedforward_layernorm is not None:
            delta2 = self.post_feedforward_layernorm(delta2)
        x = x + delta2 * rs
        return x, v0_out


class ConsiderV10MtpHead(nn.Module):
    """SwiGLU Multi-Token Prediction (`t+2`) head for lossless self-speculative decoding."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        quant_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.h_norm = RMSNorm(hidden_size, eps=eps)
        self.e_norm = RMSNorm(hidden_size, eps=eps)
        self.proj = ReplicatedLinear(
            hidden_size * 2,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [hidden_size, hidden_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            hidden_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()
        self.out_norm = RMSNorm(hidden_size, eps=eps)

    def forward(self, h: torch.Tensor, next_embed: torch.Tensor) -> torch.Tensor:
        joined = torch.cat([self.h_norm(h), self.e_norm(next_embed)], dim=-1)
        f = self.proj(joined)
        h_m = f + self.down_proj(self.act_fn(self.gate_up_proj(f)))
        return self.out_norm(h_m)


class ConsiderV10Model(nn.Module):
    """Backbone of `ConsiderV10ForCausalLM` with Delta-AttnRes block mixing and V0 routing."""

    def __init__(self, *, atom_config: Config, prefix: str = "") -> None:
        super().__init__()
        hf_config: ConsiderV10Config = atom_config.hf_config
        self.config = hf_config
        self.embed_tokens = VocabParallelEmbedding(
            hf_config.vocab_size, hf_config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                ConsiderV10DecoderLayer(
                    config=hf_config,
                    atom_config=atom_config,
                    layer_num=layer_num,
                    prefix=f"{prefix}.layers.{layer_num}",
                )
                for layer_num in range(hf_config.num_hidden_layers)
            ]
        )

        self.attn_res_boundaries = hf_config.attn_res_boundaries()
        self.attn_res_boundary_to_idx = {
            b: idx for idx, b in enumerate(self.attn_res_boundaries)
        }
        self.attn_res = nn.ModuleList(
            [
                ConsiderV10DeltaAttnRes(hf_config.hidden_size, eps=hf_config.rms_norm_eps)
                for _ in range(len(self.attn_res_boundaries) + 1)
            ]
        )

        init_scales = torch.ones((2, hf_config.num_hidden_layers))
        init_scales[1].fill_(0.7)
        self.loop_scales = atom_parameter(init_scales)
        self.norm = RMSNorm(hf_config.hidden_size, eps=hf_config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor] = None,
        **model_kwargs: Any,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, dict[int, torch.Tensor]]]:
        capture_layer_ids = model_kwargs.pop("capture_hidden_state_layers", None)

        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        deltas: list[torch.Tensor] = [x]
        block_start = x
        v0: Optional[torch.Tensor] = None
        captured: dict[int, torch.Tensor] = {}

        for i, layer in enumerate(self.layers):
            if i in self.attn_res_boundary_to_idx:
                deltas.append(x - block_start)
                mixer_idx = self.attn_res_boundary_to_idx[i]
                x = self.attn_res[mixer_idx](deltas)
                block_start = x

            rs = self.loop_scales[0, i]
            x, v0_maybe = layer(
                positions=positions,
                x=x,
                v0=v0,
                return_v0=(i == 0 and self.config.use_value_residual),
                res_scale=rs,
                **model_kwargs,
            )
            if i == 0 and v0_maybe is not None:
                v0 = v0_maybe

            if capture_layer_ids is not None and i in capture_layer_ids:
                captured[i] = x.detach()

        # Final Delta-AttnRes fold + final RMSNorm
        deltas.append(x - block_start)
        x = self.attn_res[-1](deltas)
        hidden_states = self.norm(x)

        if captured:
            return hidden_states, captured
        return hidden_states


class ConsiderV10ForCausalLM(nn.Module):
    """ATOM-native `ConsiderV10ForCausalLM` with logit softcap (30.0) and optional MTP head."""

    packed_modules_mapping = {
        "self_attn.q_proj": ("self_attn.qkv_proj", "q"),
        "self_attn.k_proj": ("self_attn.qkv_proj", "k"),
        "self_attn.v_proj": ("self_attn.qkv_proj", "v"),
        "mlp.gate_proj": ("mlp.gate_up_proj", 0),
        "mlp.up_proj": ("mlp.gate_up_proj", 1),
        "mtp.gate_proj": ("mtp.gate_up_proj", 0),
        "mtp.up_proj": ("mtp.gate_up_proj", 1),
    }

    def __init__(self, config: Config, prefix: str = "") -> None:
        super().__init__()
        self.atom_config = config
        self.hf_config: ConsiderV10Config = self.atom_config.hf_config
        self.logit_softcap = float(getattr(self.hf_config, "logit_softcap", 30.0))

        self.model = ConsiderV10Model(
            atom_config=self.atom_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            num_embeddings=self.hf_config.vocab_size,
            embedding_dim=self.hf_config.hidden_size,
            bias=False,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if getattr(self.hf_config, "tie_word_embeddings", True):
            self.lm_head.weight = self.model.embed_tokens.weight

        self.mtp = (
            ConsiderV10MtpHead(
                hidden_size=self.hf_config.hidden_size,
                eps=self.hf_config.rms_norm_eps,
                quant_config=self.atom_config.quant_config,
                prefix=maybe_prefix(prefix, "mtp"),
            )
            if getattr(self.hf_config, "use_mtp", False)
            else None
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **model_kwargs: Any,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **model_kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        if self.logit_softcap > 0.0:
            cap = self.logit_softcap
            logits = torch.tanh(logits.float() / cap) * cap
        return logits

    def compute_mtp_logits(
        self,
        hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Computes `t+2` draft logits for lossless self-speculative decoding."""
        if self.mtp is None:
            return None
        next_embed = self.model.embed_tokens(next_token_ids)
        h_mtp = self.mtp(hidden_states, next_embed)
        return self.compute_logits(h_mtp)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_model_in_plugin_mode(
            model=self, config=self.atom_config, prefix="model."
        )
