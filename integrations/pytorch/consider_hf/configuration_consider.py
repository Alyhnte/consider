"""HuggingFace-compatible configuration classes matching Rust `config.json` 1:1."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from transformers import PretrainedConfig as _BaseConfig
except ImportError:  # pragma: no cover - standalone PyTorch mode
    class _BaseConfig:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)


class ConsiderConfig(_BaseConfig):
    """Exact 1:1 mirror of Rust `cognitive_lm::CognitiveLmConfig`."""

    model_type = "consider"

    def __init__(
        self,
        vocab_size: int = 32_768,
        audio_vocab_size: int = 1000,
        num_audio_codebooks: int = 4,
        d_model: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        ffn_dim: int = 1024,
        mhc_streams: int = 4,
        depth_dim: int = 256,
        max_seq_len: int = 1024,
        num_kv_heads: int | None = None,
        use_qk_norm: bool = False,
        tie_word_embeddings: bool = False,
        use_cms: bool = True,
        logit_softcap: float = 0.0,
        use_mtp: bool = False,
        audio_embed_scale: float = 1.0,
        use_value_residual: bool = False,
        use_gated_attn: bool = False,
        engram_buckets: int = 0,
        engram_dim: int = 128,
        core_start: int = 3,
        core_end: int = 11,
        core_loops: int = 1,
        rope_theta: float = 10_000.0,
        zero_centered_rmsnorm: bool = False,
        attn_res_blocks: int = 0,
        attn_res_mode: str = "legacy",
        attn_res_key_dim: int = 0,
        nope_every: int = 0,
        sliding_window: int = 0,
        kv_reuse_layers: list[int] | tuple[int, ...] = (),
        mtp_swiglu: bool = False,
        gated_attn_mode: str = "headwise",
        learnable_loop_scales: bool = False,
        ffn_act: str = "swiglu",
        use_dory_elr: bool = False,
        loop_cond_dim: int = 128,
        loop_adapter_rank: int = 64,
        loop_max_budget: int = 4,
        kv_cache_mode: str = "per_loop",
        reslorb_rank: int = 0,
        reslorb_ffn_rank: int = 0,
        use_peri_ln: bool = False,
        peri_ln_init: float = 0.0,
        use_embed_scale: bool = False,
        use_attn_sink: bool = False,
        post_norm_gate: bool = False,
        attn_gate_bias_init: float = 2.0,
        attn_sink_init: float = 0.0,
        peri_ln_fix_init: bool = False,
        rope_theta_local: float = 0.0,
        use_ssmax: bool = False,
        use_esc: bool = False,
        global_partial_rope: float = 0.0,
        global_share_kv: bool = False,
        use_block_msar: bool = False,
        msar_kernels: list[int] | tuple[int, ...] = (2, 4, 8),
        msar_boundaries: list[int] | tuple[int, ...] = (4, 8, 12),
        use_skew_embed: bool = False,
        final_norm_init: float = 1.0,
        use_mup_fanin_init: bool = False,
        use_activity_periln: bool = False,
        ssmax_beta_max: float = 0.0,
        ssmax_scale_sink: bool = False,
        bounded_reslorb: bool = False,
        reslorb_layers: list[int] | tuple[int, ...] = (),
        attn_res_boundaries_override: list[int] | tuple[int, ...] = (),
        attn_res_window_k: int = 4,
        attn_res_tau_max: float = 2.0,
        attn_res_clamped_norm: bool = False,
        use_canon_a: bool = False,
        canon_kernel: int = 4,
        activity_periln_eps: float = 1e-6,
        enable_audio_heads: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.vocab_size = int(vocab_size)
        self.audio_vocab_size = int(audio_vocab_size)
        self.num_audio_codebooks = int(num_audio_codebooks)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else int(num_heads)
        self.ffn_dim = int(ffn_dim)
        self.mhc_streams = int(mhc_streams)
        self.depth_dim = int(depth_dim)
        self.max_seq_len = int(max_seq_len)
        self.use_qk_norm = bool(use_qk_norm)
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.use_cms = bool(use_cms)
        self.logit_softcap = float(logit_softcap)
        self.use_mtp = bool(use_mtp)
        self.audio_embed_scale = float(audio_embed_scale)
        self.use_value_residual = bool(use_value_residual)
        self.use_gated_attn = bool(use_gated_attn)
        self.engram_buckets = int(engram_buckets)
        self.engram_dim = int(engram_dim)
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.core_loops = int(core_loops)
        self.rope_theta = float(rope_theta)
        self.zero_centered_rmsnorm = bool(zero_centered_rmsnorm)
        self.attn_res_blocks = int(attn_res_blocks)
        self.attn_res_mode = str(attn_res_mode)
        self.attn_res_key_dim = int(attn_res_key_dim)
        self.nope_every = int(nope_every)
        self.sliding_window = int(sliding_window)
        self.kv_reuse_layers = [int(x) for x in kv_reuse_layers]
        self.mtp_swiglu = bool(mtp_swiglu)
        self.gated_attn_mode = str(gated_attn_mode)
        self.learnable_loop_scales = bool(learnable_loop_scales)
        self.ffn_act = str(ffn_act)
        self.use_dory_elr = bool(use_dory_elr)
        self.loop_cond_dim = int(loop_cond_dim)
        self.loop_adapter_rank = int(loop_adapter_rank)
        self.loop_max_budget = int(loop_max_budget)
        self.kv_cache_mode = str(kv_cache_mode)
        self.reslorb_rank = int(reslorb_rank)
        self.reslorb_ffn_rank = int(reslorb_ffn_rank)
        self.use_peri_ln = bool(use_peri_ln)
        self.peri_ln_init = float(peri_ln_init)
        self.use_embed_scale = bool(use_embed_scale)
        self.use_attn_sink = bool(use_attn_sink)
        self.post_norm_gate = bool(post_norm_gate)
        self.attn_gate_bias_init = float(attn_gate_bias_init)
        self.attn_sink_init = float(attn_sink_init)
        self.peri_ln_fix_init = bool(peri_ln_fix_init)
        self.rope_theta_local = float(rope_theta_local)
        self.use_ssmax = bool(use_ssmax)
        self.use_esc = bool(use_esc)
        self.global_partial_rope = float(global_partial_rope)
        self.global_share_kv = bool(global_share_kv)
        self.use_block_msar = bool(use_block_msar)
        self.msar_kernels = [int(x) for x in msar_kernels]
        self.msar_boundaries = [int(x) for x in msar_boundaries]
        self.use_skew_embed = bool(use_skew_embed)
        self.final_norm_init = float(final_norm_init)
        self.use_mup_fanin_init = bool(use_mup_fanin_init)
        self.use_activity_periln = bool(use_activity_periln)
        self.ssmax_beta_max = float(ssmax_beta_max)
        self.ssmax_scale_sink = bool(ssmax_scale_sink)
        self.bounded_reslorb = bool(bounded_reslorb)
        self.reslorb_layers = [int(x) for x in reslorb_layers]
        self.attn_res_boundaries_override = [int(x) for x in attn_res_boundaries_override]
        self.attn_res_window_k = int(attn_res_window_k)
        self.attn_res_tau_max = float(attn_res_tau_max)
        self.attn_res_clamped_norm = bool(attn_res_clamped_norm)
        self.use_canon_a = bool(use_canon_a)
        self.canon_kernel = int(canon_kernel)
        self.activity_periln_eps = float(activity_periln_eps)
        self.enable_audio_heads = bool(enable_audio_heads)

    def to_rust_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "vocab_size": self.vocab_size,
            "audio_vocab_size": self.audio_vocab_size,
            "num_audio_codebooks": self.num_audio_codebooks,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "mhc_streams": self.mhc_streams,
            "depth_dim": self.depth_dim,
            "max_seq_len": self.max_seq_len,
        }
        # Preserve v1 config.json byte-exact schema when all v2 options are at v1 defaults.
        if (
            self.num_kv_heads != self.num_heads
            or self.use_qk_norm
            or self.tie_word_embeddings
            or not self.use_cms
            or self.logit_softcap > 0.0
            or self.use_mtp
            or abs(self.audio_embed_scale - 1.0) > 1e-6
            or self.use_value_residual
            or self.use_gated_attn
            or self.engram_buckets > 0
            or abs(self.rope_theta - 10_000.0) > 1.0
            or self.zero_centered_rmsnorm
            or self.attn_res_blocks > 0
            or self.attn_res_mode != "legacy"
            or self.attn_res_key_dim > 0
            or self.nope_every > 0
            or self.sliding_window > 0
            or len(self.kv_reuse_layers) > 0
            or self.mtp_swiglu
            or self.gated_attn_mode != "headwise"
            or self.learnable_loop_scales
            or self.ffn_act != "swiglu"
            or self.use_dory_elr
            or self.kv_cache_mode != "per_loop"
            or self.reslorb_rank > 0
            or self.reslorb_ffn_rank > 0
            or self.use_peri_ln
            or self.peri_ln_init > 0.0
            or self.use_embed_scale
            or self.use_attn_sink
            or self.post_norm_gate
            or self.peri_ln_fix_init
            or self.rope_theta_local > 0.0
            or self.use_ssmax
            or self.use_esc
            or self.global_partial_rope > 0.0
            or self.global_share_kv
            or self.use_block_msar
            or self.use_skew_embed
            or self.use_mup_fanin_init
            or self.use_activity_periln
            or self.ssmax_beta_max > 0.0
            or self.ssmax_scale_sink
            or self.bounded_reslorb
            or self.attn_res_clamped_norm
            or self.use_canon_a
        ):
            out.update(
                {
                    "num_kv_heads": self.num_kv_heads,
                    "use_qk_norm": self.use_qk_norm,
                    "tie_word_embeddings": self.tie_word_embeddings,
                    "use_cms": self.use_cms,
                    "logit_softcap": self.logit_softcap,
                    "use_mtp": self.use_mtp,
                    "audio_embed_scale": self.audio_embed_scale,
                }
            )
            if (
                self.use_value_residual
                or self.use_gated_attn
                or self.engram_buckets > 0
                or self.core_loops > 1
                or abs(self.rope_theta - 10_000.0) > 1.0
                or self.zero_centered_rmsnorm
                or self.attn_res_blocks > 0
                or self.attn_res_mode != "legacy"
                or self.attn_res_key_dim > 0
                or self.nope_every > 0
                or self.sliding_window > 0
                or len(self.kv_reuse_layers) > 0
                or self.mtp_swiglu
                or self.gated_attn_mode != "headwise"
                or self.learnable_loop_scales
                or self.ffn_act != "swiglu"
                or self.use_dory_elr
                or self.kv_cache_mode != "per_loop"
            ):
                out.update(
                    {
                        "use_value_residual": self.use_value_residual,
                        "use_gated_attn": self.use_gated_attn,
                        "engram_buckets": self.engram_buckets,
                        "engram_dim": self.engram_dim,
                        "core_start": self.core_start,
                        "core_end": self.core_end,
                        "core_loops": self.core_loops,
                        "rope_theta": self.rope_theta,
                        "zero_centered_rmsnorm": self.zero_centered_rmsnorm,
                        "attn_res_blocks": self.attn_res_blocks,
                        "attn_res_mode": self.attn_res_mode,
                        "attn_res_key_dim": self.attn_res_key_dim,
                        "nope_every": self.nope_every,
                        "sliding_window": self.sliding_window,
                        "kv_reuse_layers": self.kv_reuse_layers,
                        "mtp_swiglu": self.mtp_swiglu,
                        "gated_attn_mode": self.gated_attn_mode,
                        "learnable_loop_scales": self.learnable_loop_scales,
                        "ffn_act": self.ffn_act,
                        "use_dory_elr": self.use_dory_elr,
                        "loop_cond_dim": self.loop_cond_dim,
                        "loop_adapter_rank": self.loop_adapter_rank,
                        "loop_max_budget": self.loop_max_budget,
                        "kv_cache_mode": self.kv_cache_mode,
                        "reslorb_rank": self.reslorb_rank,
                        "reslorb_ffn_rank": self.reslorb_ffn_rank,
                        "use_peri_ln": self.use_peri_ln,
                        "peri_ln_init": self.peri_ln_init,
                        "use_embed_scale": self.use_embed_scale,
                        "use_attn_sink": self.use_attn_sink,
                    }
                )
                if (
                    self.post_norm_gate
                    or abs(self.attn_gate_bias_init - 2.0) > 1e-6
                    or abs(self.attn_sink_init) > 1e-6
                    or self.peri_ln_fix_init
                    or self.rope_theta_local > 0.0
                    or self.use_ssmax
                    or self.use_esc
                    or self.global_partial_rope > 0.0
                    or self.global_share_kv
                    or self.use_block_msar
                ):
                    out.update(
                        {
                            "post_norm_gate": self.post_norm_gate,
                            "attn_gate_bias_init": self.attn_gate_bias_init,
                            "attn_sink_init": self.attn_sink_init,
                            "peri_ln_fix_init": self.peri_ln_fix_init,
                            "rope_theta_local": self.rope_theta_local,
                            "use_ssmax": self.use_ssmax,
                            "use_esc": self.use_esc,
                            "global_partial_rope": self.global_partial_rope,
                            "global_share_kv": self.global_share_kv,
                            "use_block_msar": self.use_block_msar,
                            "msar_kernels": self.msar_kernels,
                            "msar_boundaries": self.msar_boundaries,
                        }
                    )
                if (
                    self.use_skew_embed
                    or abs(self.final_norm_init - 1.0) > 1e-6
                    or self.use_mup_fanin_init
                    or self.use_activity_periln
                    or self.ssmax_beta_max > 0.0
                    or self.ssmax_scale_sink
                    or self.bounded_reslorb
                    or len(self.reslorb_layers) > 0
                    or len(self.attn_res_boundaries_override) > 0
                    or self.attn_res_clamped_norm
                    or self.use_canon_a
                    or abs(self.activity_periln_eps - 1e-6) > 1e-9
                ):
                    out.update(
                        {
                            "use_skew_embed": self.use_skew_embed,
                            "final_norm_init": self.final_norm_init,
                            "use_mup_fanin_init": self.use_mup_fanin_init,
                            "use_activity_periln": self.use_activity_periln,
                            "activity_periln_eps": self.activity_periln_eps,
                            "ssmax_beta_max": self.ssmax_beta_max,
                            "ssmax_scale_sink": self.ssmax_scale_sink,
                            "bounded_reslorb": self.bounded_reslorb,
                            "reslorb_layers": self.reslorb_layers,
                            "attn_res_boundaries_override": self.attn_res_boundaries_override,
                            "attn_res_window_k": self.attn_res_window_k,
                            "attn_res_tau_max": self.attn_res_tau_max,
                            "attn_res_clamped_norm": self.attn_res_clamped_norm,
                            "use_canon_a": self.use_canon_a,
                            "canon_kernel": self.canon_kernel,
                        }
                    )
        if not self.enable_audio_heads:
            out["enable_audio_heads"] = False
        return out

    @classmethod
    def from_rust_json(cls, path: str | Path) -> "ConsiderConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(**data)

    @classmethod
    def preset(cls, name: str, vocab_size: int = 32_768) -> "ConsiderConfig":
        presets: dict[str, dict[str, Any]] = {
            "tiny": dict(d_model=64, num_layers=2, num_heads=4, ffn_dim=128, num_audio_codebooks=4, depth_dim=48, max_seq_len=128),
            "nano": dict(d_model=384, num_layers=6, num_heads=6, ffn_dim=1024, num_audio_codebooks=4, depth_dim=256, max_seq_len=1024),
            "mini-v1": dict(
                d_model=768, num_layers=10, num_heads=12, num_kv_heads=12, ffn_dim=2048,
                mhc_streams=4, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=False, tie_word_embeddings=False, use_cms=True,
                logit_softcap=0.0, use_mtp=False, audio_embed_scale=0.25,
            ),
            "mini-v2": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2048,
                mhc_streams=4, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=True,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
            ),
            "mini-lean": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
            ),
            "mini-lean-vr": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, core_start=3, core_end=11, core_loops=1,
            ),
            "mini-v5-speed": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, core_start=3, core_end=11, core_loops=1,
                rope_theta=500_000.0, zero_centered_rmsnorm=False, attn_res_blocks=4,
            ),
            "mini-v5-pro": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, core_start=3, core_end=11, core_loops=1,
                rope_theta=500_000.0, zero_centered_rmsnorm=False, attn_res_blocks=4,
                nope_every=4, mtp_swiglu=True,
            ),
            "mini-v5-clean": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta",
                nope_every=4, sliding_window=0, mtp_swiglu=True,
            ),
            "mini-v5-clean-swa": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta",
                nope_every=4, sliding_window=256, mtp_swiglu=True,
            ),
            "mini-v5-clean-loop2": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=2, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta",
                nope_every=4, sliding_window=0, mtp_swiglu=True,
            ),
            "mini-v5-clean-28l": dict(
                d_model=768, num_layers=28, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=8, core_end=20, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta",
                nope_every=4, sliding_window=0, mtp_swiglu=True,
            ),
            # --- V7 Stage-1 Orthogonal Formation Engines (A, B, C, E) ---
            "v7-turbo": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
            ),
            "v8-apex-r48": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=48,
            ),
            "v8-apex-r96": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96,
            ),
            "v8-apex-periln": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True,
            ),
            "v9-a-embscale": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, use_embed_scale=True,
            ),
            "v9-b-pn05": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.5, use_embed_scale=True,
            ),
            "v9-c-split-reslorb": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=48, reslorb_ffn_rank=48, use_peri_ln=True, use_embed_scale=True,
            ),
            "v9-d-attnsink": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, use_embed_scale=True, use_attn_sink=True,
            ),
            "v9-apex-final": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.5,
                use_embed_scale=False, use_attn_sink=True,
            ),
            "v9-gold-lock": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
            ),
            "v10-fix": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
                post_norm_gate=True, attn_gate_bias_init=0.0, attn_sink_init=-4.0,
                peri_ln_fix_init=True, use_ssmax=True,
            ),
            "v10-q4": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
                post_norm_gate=True, attn_gate_bias_init=0.0, attn_sink_init=-4.0,
                peri_ln_fix_init=True, use_ssmax=True,
                use_esc=True, global_partial_rope=0.25, global_share_kv=True,
            ),
            "v10-msar": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=0, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=0, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
                post_norm_gate=True, attn_gate_bias_init=0.0, attn_sink_init=-4.0,
                peri_ln_fix_init=True, use_ssmax=True,
                use_esc=True, global_partial_rope=0.25, global_share_kv=True,
                use_block_msar=True, msar_kernels=(2, 4, 8), msar_boundaries=(4, 8, 12),
            ),
            "v10-esc-clean": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
                use_esc=True,
            ),
            "v10-msar-clean": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=0, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=0, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
                use_esc=True,
                use_block_msar=True, msar_kernels=(2, 4, 8), msar_boundaries=(4, 8, 12),
            ),
            "v10-rope10k-ssmax": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True,
                use_ssmax=True,
            ),
            # --- 8 Strictly Single-Variable Arms on top of exact v10-rope10k-ssmax ---
            "v10-arm2-wo002": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0, peri_ln_fix_init=True,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            "v10-arm3-canon-a": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
                use_canon_a=True, canon_kernel=4,
            ),
            "v10-arm4-clamped-norm": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                attn_res_clamped_norm=True,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            "v10-arm5-phase-4812": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                attn_res_boundaries_override=(4, 8, 12),
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            "v10-arm6-activity-periln": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_activity_periln=True, activity_periln_eps=1e-5,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            "v10-arm7-sink-coscale": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
                ssmax_scale_sink=True,
            ),
            "v10-arm8-valres": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            # Locked Stage-3 Blind-Holdout Champion (+7.1 sigma): 163.31M omni / 143.09M active text
            "v10-final": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            # Text-only v10-final (143.09M: drops 20.22M dead audio/omni params during text pretraining!)
            "v10-final-text": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
                enable_audio_heads=False,
            ),
            # Text-only Deep-and-Thin v10-si1 (60.84M active text, ideal for 4B-6B tok local super-dense run!)
            "v10-si1-text": dict(
                d_model=512, num_layers=20, num_heads=8, num_kv_heads=2, ffn_dim=1408,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=256, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=5, core_end=15, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=64, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
                enable_audio_heads=False,
            ),
            # Superintelligence-1 Deep-and-Thin Reasoning Geometry (20L x d=512, 81.06M) + ALL v10-final upgrades
            "v10-si1": dict(
                d_model=512, num_layers=20, num_heads=8, num_kv_heads=2, ffn_dim=1408,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=256, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=5, core_end=15, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=5, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=64, use_peri_ln=True, peri_ln_init=0.0,
                use_embed_scale=False, use_attn_sink=True, use_ssmax=True,
            ),
            "v11-rhythm-max": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, rope_theta_local=10_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="windowed_vp", attn_res_key_dim=0,
                attn_res_boundaries_override=(4, 8, 12), attn_res_window_k=4, attn_res_tau_max=2.0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, bounded_reslorb=True, reslorb_layers=(0, 4, 8, 12),
                use_peri_ln=True, peri_ln_init=0.0, use_activity_periln=True,
                use_embed_scale=False, use_skew_embed=True, final_norm_init=0.5,
                use_mup_fanin_init=True,
                use_attn_sink=True, use_ssmax=True, ssmax_beta_max=0.6, ssmax_scale_sink=True,
            ),
            "v9-apex-final-split": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=48, reslorb_ffn_rank=48, use_peri_ln=True, peri_ln_init=0.5,
                use_embed_scale=False, use_attn_sink=True,
            ),
            "v8-super-e": dict(
                d_model=768, num_layers=28, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=8, core_end=20, core_loops=2, learnable_loop_scales=True,
                use_dory_elr=True, loop_cond_dim=128, loop_adapter_rank=64, loop_max_budget=4,
                kv_cache_mode="per_loop",
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
                reslorb_rank=96, use_peri_ln=True,
            ),
            "v7-relu2": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=3840,
                ffn_act="relu2", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=192,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
            ),
            "v7-dory": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=4, core_end=10, core_loops=2, learnable_loop_scales=True,
                use_dory_elr=True, loop_cond_dim=128, loop_adapter_rank=64, loop_max_budget=4,
                kv_cache_mode="per_loop",
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
            ),
            "v7-dory-28l": dict(
                d_model=768, num_layers=28, num_heads=12, num_kv_heads=4, ffn_dim=2560,
                ffn_act="swiglu", mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=False, use_gated_attn=True, gated_attn_mode="elementwise",
                core_start=8, core_end=20, core_loops=2, learnable_loop_scales=True,
                use_dory_elr=True, loop_cond_dim=128, loop_adapter_rank=64, loop_max_budget=4,
                kv_cache_mode="per_loop",
                rope_theta=500_000.0, zero_centered_rmsnorm=False,
                attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=0,
                nope_every=4, sliding_window=256, mtp_swiglu=True,
            ),
            "mini-v6-math": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2528,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True, core_start=3, core_end=11, core_loops=1,
                rope_theta=500_000.0, zero_centered_rmsnorm=True, attn_res_blocks=4,
                nope_every=4, kv_reuse_layers=(10, 13), mtp_swiglu=True,
            ),
            "mini-v3": dict(
                d_model=768, num_layers=14, num_heads=12, num_kv_heads=4, ffn_dim=2432,
                mhc_streams=1, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048,
                use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
                logit_softcap=30.0, use_mtp=True, audio_embed_scale=0.25,
                use_value_residual=True, use_gated_attn=True,
                engram_buckets=32_768, engram_dim=128,
            ),
            "small": dict(d_model=768, num_layers=12, num_heads=12, ffn_dim=2048, num_audio_codebooks=8, depth_dim=384, max_seq_len=2048),
            "medium": dict(d_model=1024, num_layers=20, num_heads=16, ffn_dim=3072, num_audio_codebooks=8, depth_dim=512, max_seq_len=4096),
            "1b": dict(d_model=1536, num_layers=26, num_heads=24, ffn_dim=4096, num_audio_codebooks=8, depth_dim=512, max_seq_len=4096),
            "small-1b": dict(d_model=1536, num_layers=26, num_heads=24, ffn_dim=4096, num_audio_codebooks=8, depth_dim=512, max_seq_len=4096),
            "base": dict(d_model=1536, num_layers=28, num_heads=24, ffn_dim=4608, num_audio_codebooks=8, depth_dim=512, max_seq_len=4096),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset `{name}`. Choose from {list(presets.keys())}")
        return cls(vocab_size=vocab_size, **presets[name])


@dataclass
class ConsiderAudioCodecConfig:
    """Exact 1:1 mirror of Rust `cognitive_codec::AudioCodecConfig`."""

    sample_rate_hz: int = 16_000
    frame_samples: int = 1280
    base_channels: int = 32
    latent_dim: int = 64
    num_rfsq_stages: int = 8

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ConsiderAudioCodecConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class ConsiderVisionConfig:
    """Exact 1:1 mirror of Rust `cognitive_vision::VisionEncoderConfig`."""

    stream_size: int = 256
    patch_size: int = 16
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    ffn_dim: int = 640
    out_dim: int = 384

    @property
    def grid_side(self) -> int:
        return self.stream_size // self.patch_size

    @property
    def num_patches_per_stream(self) -> int:
        g = self.grid_side
        return g * g

    @property
    def merged_grid_side(self) -> int:
        return self.grid_side // 2

    @property
    def patch_raw_dim(self) -> int:
        return 3 * self.patch_size * self.patch_size

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ConsiderVisionConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    @classmethod
    def preset(cls, name: str, out_dim: int = 384) -> "ConsiderVisionConfig":
        presets: dict[str, dict[str, int]] = {
            "tiny": dict(stream_size=32, patch_size=8, embed_dim=48, num_layers=2, num_heads=4, ffn_dim=96),
            "nano": dict(stream_size=64, patch_size=8, embed_dim=192, num_layers=4, num_heads=6, ffn_dim=512),
            "small": dict(stream_size=128, patch_size=8, embed_dim=384, num_layers=6, num_heads=8, ffn_dim=1024),
            "hd": dict(stream_size=256, patch_size=16, embed_dim=256, num_layers=4, num_heads=8, ffn_dim=640),
            "uhd": dict(stream_size=384, patch_size=16, embed_dim=384, num_layers=6, num_heads=8, ffn_dim=1024),
        }
        if name not in presets:
            raise ValueError(f"Unknown vision preset `{name}`. Choose from {list(presets.keys())}")
        return cls(out_dim=out_dim, **presets[name])
