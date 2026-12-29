# SPDX-License-Identifier: MIT
# Copyright (C) 2026, consider Project Contributors.
"""HuggingFace / ATOM configuration for `ConsiderV10ForCausalLM`.

Supports both standard HuggingFace-keyed `config.json` and native `consider`
checkpoints emitted by Pure-Rust `cognitive-train` or PyTorch `train_slm_v2.py`.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


def _round_ties_even(val: float) -> int:
    return int(round(val))


class ConsiderV10Config(PretrainedConfig):
    """Configuration for the blind-holdout-proven `consider v10-final` / `v10-si1` architecture."""

    model_type = "consider_v10"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 768,
        num_hidden_layers: int = 14,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        intermediate_size: int = 2560,
        head_dim: int | None = None,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-5,
        hidden_act: str = "silu",
        tie_word_embeddings: bool = True,
        logit_softcap: float = 30.0,
        use_qk_norm: bool = True,
        use_value_residual: bool = True,
        use_gated_attn: bool = True,
        attn_gate_bias_init: float = 2.0,
        use_peri_ln: bool = True,
        use_attn_sink: bool = True,
        use_ssmax: bool = True,
        rope_theta: float = 500_000.0,
        rope_theta_local: float = 10_000.0,
        nope_every: int = 4,
        sliding_window: int = 256,
        attn_res_blocks: int = 4,
        reslorb_rank: int = 96,
        use_mtp: bool = True,
        mtp_swiglu: bool = True,
        learnable_loop_scales: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.intermediate_size = int(intermediate_size)
        self.head_dim = int(head_dim) if head_dim is not None else self.hidden_size // self.num_attention_heads
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.hidden_act = str(hidden_act)
        self.logit_softcap = float(logit_softcap)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_value_residual = bool(use_value_residual)
        self.use_gated_attn = bool(use_gated_attn)
        self.attn_gate_bias_init = float(attn_gate_bias_init)
        self.use_peri_ln = bool(use_peri_ln)
        self.use_attn_sink = bool(use_attn_sink)
        self.use_ssmax = bool(use_ssmax)
        self.rope_theta = float(rope_theta)
        self.rope_theta_local = float(rope_theta_local)
        self.nope_every = int(nope_every)
        self.sliding_window = int(sliding_window)
        self.attn_res_blocks = int(attn_res_blocks)
        self.reslorb_rank = int(reslorb_rank)
        self.use_mtp = bool(use_mtp)
        self.mtp_swiglu = bool(mtp_swiglu)
        self.learnable_loop_scales = bool(learnable_loop_scales)

        # Standard transformers / ATOM rope_parameters metadata for local SWA RoPE layers
        if "rope_parameters" not in kwargs or kwargs["rope_parameters"] is None:
            kwargs["rope_parameters"] = {
                "rope_type": "default",
                "rope_theta": self.rope_theta_local if self.rope_theta_local > 0 else self.rope_theta,
            }

        architectures = kwargs.pop("architectures", None) or ["ConsiderV10ForCausalLM"]
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            architectures=architectures,
            **kwargs,
        )

    def is_global_layer(self, layer_idx: int) -> bool:
        """True for Global NoPE (+ SSMax) layers: every `nope_every`-th layer (3, 7, 11, ...)."""
        return self.nope_every > 0 and ((layer_idx + 1) % self.nope_every == 0)

    def layer_sliding_window(self, layer_idx: int) -> int | None:
        """Returns local SWA window (e.g. 256) or None for Global NoPE layers."""
        if self.is_global_layer(layer_idx) or self.sliding_window <= 0:
            return None
        return self.sliding_window

    def layer_rope_theta(self, layer_idx: int) -> float:
        """Returns local RoPE theta (10,000) for SWA layers."""
        if not self.is_global_layer(layer_idx) and self.rope_theta_local > 0:
            return self.rope_theta_local
        return self.rope_theta

    def attn_res_boundaries(self) -> list[int]:
        """Exact banker-rounded Delta-AttnRes boundaries (e.g. [4, 7, 10] for 14L/4 blocks)."""
        if self.attn_res_blocks <= 1:
            return []
        out: list[int] = []
        for k in range(1, self.attn_res_blocks):
            b = _round_ties_even((k * self.num_hidden_layers) / float(self.attn_res_blocks))
            if 0 < b < self.num_hidden_layers and b not in out:
                out.append(b)
        out.sort()
        return out


def normalize_consider_v10_config(config_dict: dict[str, Any]) -> ConsiderV10Config:
    """Normalizes either a native `consider` JSON or HF JSON into `ConsiderV10Config`."""
    d = dict(config_dict)
    # Map native Rust/PyTorch consider field names -> HuggingFace/ATOM canonical names
    aliases = {
        "d_model": "hidden_size",
        "num_layers": "num_hidden_layers",
        "num_heads": "num_attention_heads",
        "num_kv_heads": "num_key_value_heads",
        "ffn_dim": "intermediate_size",
        "max_seq_len": "max_position_embeddings",
    }
    for src, dst in aliases.items():
        if src in d and dst not in d:
            d[dst] = d.pop(src)
        elif src in d:
            d.pop(src)

    d.setdefault("model_type", "consider_v10")
    d.setdefault("architectures", ["ConsiderV10ForCausalLM"])
    d.setdefault("rms_norm_eps", 1e-5)
    d.setdefault("hidden_act", "silu")
    return ConsiderV10Config(**d)
