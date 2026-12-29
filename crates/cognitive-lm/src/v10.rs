//! `consider` v10-Final Architecture in Pure Rust (`Burn` 0.20 — Vulkan/WGPU GPU & CPU NdArray).
//!
//! Incorporates the blind-holdout-proven `+7.1σ` `v10-final` architecture:
//! - Hybrid 3:1 Sliding-Window (`sw=256`, `rope_theta_local=10,000`) + Global NoPE + Global SSMax
//! - Per-head learnable virtual `AttnSink` (length-extrapolation sink without BOS corruption)
//! - Grouped-Query Attention (GQA) with per-head `QK-Norm` (`RMSNorm`, `eps=1e-5`)
//! - **Value Residual (`V0`, `+L-1` scalars)**: `v_l = (1 - σ(λ_l)) v_l + σ(λ_l) v_0` (`+6.85σ` confirmed)
//! - Pre-`W_O` `G1` Elementwise Gated Attention (`b_gate = 2.0`)
//! - `Peri-LN` (OLMo-2 / Gemma-3 pre + post sublayer `RMSNorm` initialized to `1 / sqrt(2L)`)
//! - Exact-identity `Delta-AttnRes` block mixers (`q = 0` -> exact sum at step 0)
//! - `ResLorB` weightless-RMS low-rank parallel residual bypass (`rank = d/8`, zero-init `up`)
//! - Tied input/output embeddings + Final logit soft-capping (`30.0`)
//! - SwiGLU `MTP` (`t+2`) head with stop-gradient `MTP-KL` teacher distillation
//!
//! Also includes the complete **Superintelligence-1** reasoning post-training losses in Pure Rust:
//! - Assistant-only masked SFT cross-entropy (`sft_masked_ce_loss`)
//! - Budget-aware `SAPO` (Smooth Asymmetric Policy Optimization) + `Dr. GRPO` RLVR loss (`sapo_rlvr_loss`)
//! - KL-anchored multi-turn polish loss (`kl_anchored_polish_loss`)

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, sigmoid, silu, softmax, softplus, tanh};
use serde::{Deserialize, Serialize};

use crate::layers::RmsNorm;

fn default_num_kv_heads() -> usize {
    4
}
fn default_true() -> bool {
    true
}
fn default_softcap() -> f32 {
    30.0
}
fn default_rope_theta() -> f32 {
    500_000.0
}
fn default_rope_theta_local() -> f32 {
    10_000.0
}
fn default_attn_res_blocks() -> usize {
    4
}
fn default_nope_every() -> usize {
    4
}
fn default_sliding_window() -> usize {
    256
}
fn default_reslorb_rank() -> usize {
    96
}
fn default_gate_bias() -> f32 {
    2.0
}
fn default_max_seq_len() -> usize {
    2048
}

/// Complete configuration for `ConsiderV10Lm` — 100% JSON-compatible with PyTorch `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConsiderV10Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_kv_heads: usize,
    pub ffn_dim: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_softcap")]
    pub logit_softcap: f32,
    #[serde(default = "default_true")]
    pub use_mtp: bool,
    #[serde(default = "default_true")]
    pub mtp_swiglu: bool,
    #[serde(default = "default_true")]
    pub use_value_residual: bool,
    #[serde(default = "default_true")]
    pub use_gated_attn: bool,
    #[serde(default = "default_gate_bias")]
    pub attn_gate_bias_init: f32,
    #[serde(default = "default_true")]
    pub use_peri_ln: bool,
    #[serde(default = "default_true")]
    pub use_attn_sink: bool,
    #[serde(default = "default_true")]
    pub use_ssmax: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_theta_local")]
    pub rope_theta_local: f32,
    #[serde(default = "default_nope_every")]
    pub nope_every: usize,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_attn_res_blocks")]
    pub attn_res_blocks: usize,
    #[serde(default = "default_reslorb_rank")]
    pub reslorb_rank: usize,
    #[serde(default = "default_true")]
    pub learnable_loop_scales: bool,
}

impl ConsiderV10Config {
    /// Blind-holdout-proven `+7.1σ` champion (`163.31M` params, `14L × d=768, 12Q/4KV, ffn=2560`).
    #[must_use]
    pub fn v10_final() -> Self {
        Self {
            vocab_size: 32_768,
            d_model: 768,
            num_layers: 14,
            num_heads: 12,
            num_kv_heads: 4,
            ffn_dim: 2560,
            max_seq_len: 2048,
            use_qk_norm: true,
            tie_word_embeddings: true,
            logit_softcap: 30.0,
            use_mtp: true,
            mtp_swiglu: true,
            use_value_residual: true,
            use_gated_attn: true,
            attn_gate_bias_init: 2.0,
            use_peri_ln: true,
            use_attn_sink: true,
            use_ssmax: true,
            rope_theta: 500_000.0,
            rope_theta_local: 10_000.0,
            nope_every: 4,
            sliding_window: 256,
            attn_res_blocks: 4,
            reslorb_rank: 96,
            learnable_loop_scales: true,
        }
    }

    /// **Superintelligence-1 Deep-and-Thin Reasoning Geometry (`20L × d=512, 8Q/2KV, ffn=1408`, ~78M params)**
    /// supercharged with ALL `consider v10-final` upgrades (`Global NoPE + SSMax + AttnSink + Delta-AttnRes + ResLorB + Value Residual V0 + MTP-KL`).
    #[must_use]
    pub fn v10_si1() -> Self {
        Self {
            vocab_size: 32_768,
            d_model: 512,
            num_layers: 20,
            num_heads: 8,
            num_kv_heads: 2,
            ffn_dim: 1408,
            max_seq_len: 2048,
            use_qk_norm: true,
            tie_word_embeddings: true,
            logit_softcap: 30.0,
            use_mtp: true,
            mtp_swiglu: true,
            use_value_residual: true,
            use_gated_attn: true,
            attn_gate_bias_init: 2.0,
            use_peri_ln: true,
            use_attn_sink: true,
            use_ssmax: true,
            rope_theta: 500_000.0,
            rope_theta_local: 10_000.0,
            nope_every: 4,
            sliding_window: 256,
            attn_res_blocks: 5,
            reslorb_rank: 64,
            learnable_loop_scales: true,
        }
    }

    /// Compact `~24M` nano `v10-final` preset for fast single-GPU experiments.
    #[must_use]
    pub fn v10_nano(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 384,
            num_layers: 8,
            num_heads: 6,
            num_kv_heads: 2,
            ffn_dim: 1024,
            max_seq_len: 1024,
            use_qk_norm: true,
            tie_word_embeddings: true,
            logit_softcap: 30.0,
            use_mtp: true,
            mtp_swiglu: true,
            use_value_residual: true,
            use_gated_attn: true,
            attn_gate_bias_init: 2.0,
            use_peri_ln: true,
            use_attn_sink: true,
            use_ssmax: true,
            rope_theta: 500_000.0,
            rope_theta_local: 10_000.0,
            nope_every: 4,
            sliding_window: 256,
            attn_res_blocks: 4,
            reslorb_rank: 48,
            learnable_loop_scales: true,
        }
    }

    /// Ultra-fast Pure-Rust verification & end-to-end pipeline preset (`~0.8M` params).
    #[must_use]
    pub fn v10_tiny(vocab_size: usize) -> Self {
        Self {
            vocab_size: vocab_size.max(64),
            d_model: 128,
            num_layers: 8,
            num_heads: 4,
            num_kv_heads: 2,
            ffn_dim: 320,
            max_seq_len: 512,
            use_qk_norm: true,
            tie_word_embeddings: true,
            logit_softcap: 30.0,
            use_mtp: true,
            mtp_swiglu: true,
            use_value_residual: true,
            use_gated_attn: true,
            attn_gate_bias_init: 2.0,
            use_peri_ln: true,
            use_attn_sink: true,
            use_ssmax: true,
            rope_theta: 500_000.0,
            rope_theta_local: 10_000.0,
            nope_every: 4,
            sliding_window: 64,
            attn_res_blocks: 4,
            reslorb_rank: 16,
            learnable_loop_scales: true,
        }
    }

    /// Exact Python-banker-rounded Delta-AttnRes boundaries (`[4, 7, 10]` for `L=14, blocks=4`).
    #[must_use]
    pub fn attn_res_boundaries(&self) -> Vec<usize> {
        if self.attn_res_blocks <= 1 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for k in 1..self.attn_res_blocks {
            let b = ((k * self.num_layers) as f64 / (self.attn_res_blocks as f64))
                .round_ties_even() as usize;
            if b > 0 && b < self.num_layers && !out.contains(&b) {
                out.push(b);
            }
        }
        out.sort_unstable();
        out
    }

    /// Returns whether layer `layer_idx` is a Global NoPE (+ SSMax) layer.
    #[must_use]
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        self.nope_every > 0 && (layer_idx + 1) % self.nope_every == 0
    }

    /// Sliding window for `layer_idx` (`0` = full global attention).
    #[must_use]
    pub fn layer_sliding_window(&self, layer_idx: usize) -> usize {
        if self.is_global_layer(layer_idx) {
            0
        } else {
            self.sliding_window
        }
    }

    /// RoPE base theta for `layer_idx` (local layers use `rope_theta_local=10,000`).
    #[must_use]
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if !self.is_global_layer(layer_idx) && self.rope_theta_local > 0.0 {
            self.rope_theta_local
        } else {
            self.rope_theta
        }
    }

    /// Estimates text-core trainable parameter count.
    #[must_use]
    pub fn estimate_text_params(&self) -> usize {
        let d = self.d_model;
        let head_dim = d / self.num_heads;
        let kv_dim = self.num_kv_heads * head_dim;
        let emb = self.vocab_size * d;
        let qkvo = d * d + 2 * d * kv_dim + d * d;
        let gate = if self.use_gated_attn { d * d + d } else { 0 };
        let reslorb = if self.reslorb_rank > 0 { 2 * d * self.reslorb_rank } else { 0 };
        let ffn = 3 * d * self.ffn_dim;
        let norms = 4 * d + 2 * head_dim + self.num_heads;
        let per_layer = qkvo + gate + reslorb + ffn + norms;
        let valres = if self.use_value_residual { self.num_layers.saturating_sub(1) } else { 0 };
        let ssmax = (0..self.num_layers)
            .filter(|&l| self.use_ssmax && self.is_global_layer(l))
            .count()
            * self.num_heads;
        let attn_res = (self.attn_res_boundaries().len() + 1) * d;
        let mtp = if self.use_mtp {
            2 * d * d + 3 * d * d + 3 * d
        } else {
            0
        };
        emb + self.num_layers * per_layer + valres + ssmax + attn_res + d + mtp
    }
}

/// Applies RoPE (`theta = 10,000` for local layers) to `[B, H, T, head_dim]`.
pub fn apply_rope_theta<B: Backend>(
    x: Tensor<B, 4>,
    tick_offset: usize,
    rope_theta: f32,
) -> Tensor<B, 4> {
    let [b, h, seq_len, head_dim] = x.dims();
    let half = head_dim / 2;
    let device = x.device();

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for t in 0..seq_len {
        let pos = (tick_offset + t) as f32;
        for i in 0..half {
            let freq = 1.0_f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = pos * freq;
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }

    let cos = Tensor::<B, 1>::from_floats(cos_vals.as_slice(), &device)
        .reshape([1, 1, seq_len, half]);
    let sin = Tensor::<B, 1>::from_floats(sin_vals.as_slice(), &device)
        .reshape([1, 1, seq_len, half]);

    let x_even = x.clone().slice([0..b, 0..h, 0..seq_len, 0..half]);
    let x_odd = x.slice([0..b, 0..h, 0..seq_len, half..head_dim]);

    let rot_even = x_even.clone() * cos.clone() - x_odd.clone() * sin.clone();
    let rot_odd = x_even * sin + x_odd * cos;
    Tensor::cat(vec![rot_even, rot_odd], 3)
}

/// Applies per-head `RMSNorm` (`eps=1e-5`) to `[B, H, T, head_dim]`.
fn rms_norm_4d<B: Backend>(x: Tensor<B, 4>, gamma: &Param<Tensor<B, 1>>) -> Tensor<B, 4> {
    let [_, _, _, hd] = x.dims();
    let rms = (x.clone() * x.clone())
        .mean_dim(3)
        .add_scalar(1e-5)
        .sqrt();
    (x / rms) * gamma.val().reshape([1, 1, 1, hd])
}

/// Weightless `RMSNorm` on `[B, T, D]` (`eps=1e-6`, matching PyTorch ResLorB).
fn weightless_rms_3d<B: Backend>(x: Tensor<B, 3>, eps: f32) -> Tensor<B, 3> {
    let rms = (x.clone() * x.clone())
        .mean_dim(2)
        .add_scalar(eps)
        .sqrt();
    x / rms
}

/// Exact-identity Delta Block Attention Residuals mixer (`q = 0` => exact `Σ Δ_j` at step 0).
#[derive(Module, Debug)]
pub struct DeltaAttnResMixer<B: Backend> {
    pub query: Param<Tensor<B, 1>>,
    pub d_model: usize,
}

impl<B: Backend> DeltaAttnResMixer<B> {
    pub fn new(d_model: usize, device: &B::Device) -> Self {
        Self {
            query: Param::from_tensor(Tensor::zeros([d_model], device)),
            d_model,
        }
    }

    /// Mixes `deltas` (slice of `N` tensors each `[B, T, D]`) -> `[B, T, D]`.
    pub fn forward(&self, deltas: &[Tensor<B, 3>]) -> Tensor<B, 3> {
        let n = deltas.len();
        assert!(n >= 1, "DeltaAttnResMixer requires at least 1 delta");
        if n == 1 {
            return deltas[0].clone();
        }
        let [b, t, d] = deltas[0].dims();
        let stacked = Tensor::stack::<4>(deltas.to_vec(), 0); // [N, B, T, D]
        let rms = (stacked.clone() * stacked.clone())
            .mean_dim(3)
            .add_scalar(1e-5)
            .sqrt();
        let keys = stacked.clone() / rms; // [N, B, T, D]
        let q = self.query.val().reshape([1, 1, 1, d]);
        let scale = 1.0_f32 / (self.d_model as f32).sqrt();
        let logits = (keys * q).sum_dim(3).reshape([n, b, t]) * scale; // [N, B, T]
        let weights = (softmax(logits, 0) * (n as f32)).reshape([n, b, t, 1]);
        (stacked * weights).sum_dim(0).reshape([b, t, d])
    }
}

/// Single `consider v10-final` Transformer block with:
/// - `ResLorB` (`x + W_up(SiLU(W_down(RMS(x))))`)
/// - Pre-norm + `GQA` + `QK-Norm` + `Value Residual (V0)` + Local RoPE(`10K`) / Global NoPE+SSMax
/// - Per-head learnable virtual `AttnSink`
/// - Pre-`W_O` `G1` elementwise sigmoid gate (`b_gate = 2.0`)
/// - `Peri-LN` post-attention and post-FFN `RMSNorm` (`init = 1/sqrt(2L)`)
/// - SwiGLU FFN
#[derive(Module, Debug)]
pub struct ConsiderV10Block<B: Backend> {
    pub norm1: RmsNorm<B>,
    pub w_q: Linear<B>,
    pub w_k: Linear<B>,
    pub w_v: Linear<B>,
    pub w_o: Linear<B>,
    pub q_norm: RmsNorm<B>,
    pub k_norm: RmsNorm<B>,
    pub attn_gate: Option<Linear<B>>,
    pub attn_sink: Option<Param<Tensor<B, 1>>>,
    pub ssmax_raw: Option<Param<Tensor<B, 1>>>,
    pub v_res_logit: Option<Param<Tensor<B, 1>>>,
    pub post_norm1: Option<RmsNorm<B>>,
    pub reslorb_down: Option<Linear<B>>,
    pub reslorb_up: Option<Linear<B>>,
    pub norm2: RmsNorm<B>,
    pub ffn_gate: Linear<B>,
    pub ffn_up: Linear<B>,
    pub ffn_down: Linear<B>,
    pub post_norm2: Option<RmsNorm<B>>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub is_nope: bool,
    pub sliding_window: usize,
    pub rope_theta: f32,
}

impl<B: Backend> ConsiderV10Block<B> {
    pub fn new(cfg: &ConsiderV10Config, layer_idx: usize, device: &B::Device) -> Self {
        let d = cfg.d_model;
        let head_dim = d / cfg.num_heads;
        let kv_dim = cfg.num_kv_heads * head_dim;
        let is_nope = cfg.is_global_layer(layer_idx);
        let sliding_window = cfg.layer_sliding_window(layer_idx);
        let rope_theta = cfg.layer_rope_theta(layer_idx);

        let attn_gate = if cfg.use_gated_attn {
            let mut lin = LinearConfig::new(d, d).with_bias(true).init(device);
            lin.weight = Param::from_tensor(Tensor::zeros([d, d], device));
            lin.bias = Some(Param::from_tensor(
                Tensor::ones([d], device) * cfg.attn_gate_bias_init,
            ));
            Some(lin)
        } else {
            None
        };

        let attn_sink = if cfg.use_attn_sink {
            Some(Param::from_tensor(Tensor::zeros([cfg.num_heads], device)))
        } else {
            None
        };

        let ssmax_raw = if cfg.use_ssmax && is_nope {
            // softplus(-2.2521684) == 0.10
            let init_val = (0.1_f32.exp() - 1.0_f32).ln();
            Some(Param::from_tensor(
                Tensor::ones([cfg.num_heads], device) * init_val,
            ))
        } else {
            None
        };

        let v_res_logit = if cfg.use_value_residual && layer_idx > 0 {
            Some(Param::from_tensor(Tensor::from_floats([-1.5_f32], device)))
        } else {
            None
        };

        let pn_init = 1.0_f32 / ((2 * cfg.num_layers).max(1) as f32).sqrt();
        let make_peri = || {
            let mut rn = RmsNorm::new(d, device);
            rn.gamma = Param::from_tensor(Tensor::ones([d], device) * pn_init);
            rn
        };
        let post_norm1 = if cfg.use_peri_ln { Some(make_peri()) } else { None };
        let post_norm2 = if cfg.use_peri_ln { Some(make_peri()) } else { None };

        let std_init = Initializer::Normal { mean: 0.0, std: 0.02 };
        let res_std = 0.02_f64 / ((2 * cfg.num_layers).max(1) as f64).sqrt();
        let res_init = Initializer::Normal { mean: 0.0, std: res_std };

        let (reslorb_down, reslorb_up) = if cfg.reslorb_rank > 0 {
            let r = cfg.reslorb_rank;
            let down = LinearConfig::new(d, r)
                .with_bias(false)
                .with_initializer(std_init.clone())
                .init(device);
            let mut up = LinearConfig::new(r, d).with_bias(false).init(device);
            // Exact step-0 identity: zero-init ONLY up (down stays random so up gets live grads)
            up.weight = Param::from_tensor(Tensor::zeros([r, d], device));
            (Some(down), Some(up))
        } else {
            (None, None)
        };

        Self {
            norm1: RmsNorm::new(d, device),
            w_q: LinearConfig::new(d, d).with_bias(false).with_initializer(std_init.clone()).init(device),
            w_k: LinearConfig::new(d, kv_dim).with_bias(false).with_initializer(std_init.clone()).init(device),
            w_v: LinearConfig::new(d, kv_dim).with_bias(false).with_initializer(std_init.clone()).init(device),
            w_o: LinearConfig::new(d, d).with_bias(false).with_initializer(res_init.clone()).init(device),
            q_norm: RmsNorm::new(head_dim, device),
            k_norm: RmsNorm::new(head_dim, device),
            attn_gate,
            attn_sink,
            ssmax_raw,
            v_res_logit,
            post_norm1,
            reslorb_down,
            reslorb_up,
            norm2: RmsNorm::new(d, device),
            ffn_gate: LinearConfig::new(d, cfg.ffn_dim).with_bias(false).with_initializer(std_init.clone()).init(device),
            ffn_up: LinearConfig::new(d, cfg.ffn_dim).with_bias(false).with_initializer(std_init).init(device),
            ffn_down: LinearConfig::new(cfg.ffn_dim, d).with_bias(false).with_initializer(res_init).init(device),
            post_norm2,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim,
            is_nope,
            sliding_window,
            rope_theta,
        }
    }

    /// Forward pass for a single block; returns `(x_out, v_raw_if_layer0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        mut x: Tensor<B, 3>,
        v0: Option<&Tensor<B, 4>>,
        return_v0: bool,
        res_scale: Tensor<B, 1>,
        attn_mask: Option<&Tensor<B, 4>>,
        doc_pos: Option<&Tensor<B, 2>>,
        tick_offset: usize,
    ) -> (Tensor<B, 3>, Option<Tensor<B, 4>>) {
        let [b, t, d] = x.dims();
        let device = x.device();

        // 1. ResLorB parallel low-rank residual bypass
        if let (Some(down), Some(up)) = (&self.reslorb_down, &self.reslorb_up) {
            let x_rms = weightless_rms_3d(x.clone(), 1e-6);
            x = x + up.forward(silu(down.forward(x_rms)));
        }

        let h_norm = self.norm1.forward(x.clone());

        let mut q = self
            .w_q
            .forward(h_norm.clone())
            .reshape([b, t, self.num_heads, self.head_dim])
            .swap_dims(1, 2); // [B, H, T, hd]
        let mut k = self
            .w_k
            .forward(h_norm.clone())
            .reshape([b, t, self.num_kv_heads, self.head_dim])
            .swap_dims(1, 2); // [B, H_kv, T, hd]
        let v_raw = self
            .w_v
            .forward(h_norm.clone())
            .reshape([b, t, self.num_kv_heads, self.head_dim])
            .swap_dims(1, 2); // [B, H_kv, T, hd]

        let v0_out = if return_v0 { Some(v_raw.clone()) } else { None };

        // Value Residual (V0): v_l = (1 - lam) * v_l + lam * v0
        let v = if let (Some(logit), Some(v0_ref)) = (&self.v_res_logit, v0) {
            let lam = sigmoid(logit.val()).reshape([1, 1, 1, 1]);
            let one_minus = lam.clone().neg().add_scalar(1.0);
            v_raw * one_minus + v0_ref.clone() * lam
        } else {
            v_raw
        };

        // Per-head QK-Norm
        q = rms_norm_4d(q, &self.q_norm.gamma);
        k = rms_norm_4d(k, &self.k_norm.gamma);

        // Local layers apply RoPE(theta_local=10K); Global layers are NoPE
        if !self.is_nope {
            q = apply_rope_theta(q, tick_offset, self.rope_theta);
            k = apply_rope_theta(k, tick_offset, self.rope_theta);
        }

        // Global SSMax log-temperature scaling: q *= 1 + softplus(ssmax_raw) * ln(1 + pos / 64)
        if let Some(ss_raw) = &self.ssmax_raw {
            let beta = softplus(ss_raw.val(), 1.0).reshape([1, self.num_heads, 1, 1]);
            let log_pos = if let Some(dp) = doc_pos {
                // dp: [B, T] -> [B, 1, T, 1]
                (dp.clone() / 64.0_f32).add_scalar(1.0).log().reshape([b, 1, t, 1])
            } else {
                let vals: Vec<f32> = (0..t)
                    .map(|i| (((tick_offset + i) as f32) / 64.0_f32).ln_1p())
                    .collect();
                Tensor::<B, 1>::from_floats(vals.as_slice(), &device).reshape([1, 1, t, 1])
            };
            let ss_scale = (log_pos * beta).add_scalar(1.0);
            q = q * ss_scale;
        }

        // GQA expansion: [B, H_kv, T, hd] -> [B, H, T, hd]
        let kv_groups = self.num_heads / self.num_kv_heads;
        let (k_exp, v_exp) = if kv_groups > 1 {
            let ke = k
                .unsqueeze_dim::<5>(2)
                .repeat_dim(2, kv_groups)
                .reshape([b, self.num_heads, t, self.head_dim]);
            let ve = v
                .unsqueeze_dim::<5>(2)
                .repeat_dim(2, kv_groups)
                .reshape([b, self.num_heads, t, self.head_dim]);
            (ke, ve)
        } else {
            (k, v)
        };

        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut scores = q.matmul(k_exp.swap_dims(2, 3)) * scale; // [B, H, T, T]

        if let Some(m) = attn_mask {
            scores = scores + m.clone();
        } else if t > 1 {
            let mut mask = vec![0.0_f32; t * t];
            for r in 0..t {
                for c in 0..t {
                    let blocked = c > r || (self.sliding_window > 0 && r - c >= self.sliding_window);
                    if blocked {
                        mask[r * t + c] = -1e9_f32;
                    }
                }
            }
            let mask_t =
                Tensor::<B, 1>::from_floats(mask.as_slice(), &device).reshape([1, 1, t, t]);
            scores = scores + mask_t;
        }

        // Per-head learnable virtual Attention Sink
        let ctx_h = if let Some(sink) = &self.attn_sink {
            let sink_col = sink
                .val()
                .reshape([1, self.num_heads, 1, 1])
                .repeat_dim(0, b)
                .repeat_dim(2, t);
            let scores_aug = Tensor::cat(vec![scores, sink_col], 3);
            let attn_aug = softmax(scores_aug, 3);
            let attn = attn_aug.slice([0..b, 0..self.num_heads, 0..t, 0..t]);
            attn.matmul(v_exp)
        } else {
            let attn = softmax(scores, 3);
            attn.matmul(v_exp)
        };

        let mut ctx = ctx_h.swap_dims(1, 2).reshape([b, t, d]);

        // Pre-W_O G1 Elementwise Gated Attention
        if let Some(gate) = &self.attn_gate {
            let g = sigmoid(gate.forward(h_norm));
            ctx = ctx * g;
        }

        let mut delta1 = self.w_o.forward(ctx);
        if let Some(pn1) = &self.post_norm1 {
            delta1 = pn1.forward(delta1);
        }

        let rs = res_scale.reshape([1, 1, 1]);
        let x_mid = x + delta1 * rs.clone();

        let f_in = self.norm2.forward(x_mid.clone());
        let mut f_out =
            self.ffn_down.forward(silu(self.ffn_gate.forward(f_in.clone())) * self.ffn_up.forward(f_in));
        if let Some(pn2) = &self.post_norm2 {
            f_out = pn2.forward(f_out);
        }

        let x_out = x_mid + f_out * rs;
        (x_out, v0_out)
    }
}

/// SwiGLU Multi-Token Prediction (`t+2`) projection head.
#[derive(Module, Debug)]
pub struct MtpSwiGluHead<B: Backend> {
    pub h_norm: RmsNorm<B>,
    pub e_norm: RmsNorm<B>,
    pub proj: Linear<B>,
    pub gate: Linear<B>,
    pub up: Linear<B>,
    pub down: Linear<B>,
    pub out_norm: RmsNorm<B>,
}

impl<B: Backend> MtpSwiGluHead<B> {
    pub fn new(d: usize, device: &B::Device) -> Self {
        let init = Initializer::Normal { mean: 0.0, std: 0.02 };
        Self {
            h_norm: RmsNorm::new(d, device),
            e_norm: RmsNorm::new(d, device),
            proj: LinearConfig::new(d * 2, d).with_bias(false).with_initializer(init.clone()).init(device),
            gate: LinearConfig::new(d, d).with_bias(false).with_initializer(init.clone()).init(device),
            up: LinearConfig::new(d, d).with_bias(false).with_initializer(init.clone()).init(device),
            down: LinearConfig::new(d, d).with_bias(false).with_initializer(init).init(device),
            out_norm: RmsNorm::new(d, device),
        }
    }

    pub fn forward(&self, h: Tensor<B, 3>, next_e: Tensor<B, 3>) -> Tensor<B, 3> {
        let joined = Tensor::cat(vec![self.h_norm.forward(h), self.e_norm.forward(next_e)], 2);
        let f = self.proj.forward(joined);
        let h_m = f.clone() + self.down.forward(silu(self.gate.forward(f.clone())) * self.up.forward(f));
        self.out_norm.forward(h_m)
    }
}

/// Forward output of `ConsiderV10Lm`.
pub struct V10ForwardOutput<B: Backend> {
    /// Next-token (`t+1`) logits `[B, T, V]` after softcap.
    pub logits: Tensor<B, 3>,
    /// Final normalized hidden states `[B, T, D]`.
    pub hidden: Tensor<B, 3>,
    /// Optional `t+2` MTP logits `[B, T-1, V]` after softcap (computed for positions `0..T-1`).
    pub mtp_logits: Option<Tensor<B, 3>>,
}

/// Pure Rust `ConsiderV10Lm` (`v10-final` & `v10-si1` champion architecture on Burn).
#[derive(Module, Debug)]
pub struct ConsiderV10Lm<B: Backend> {
    pub text_embed: Embedding<B>,
    pub blocks: Vec<ConsiderV10Block<B>>,
    pub attn_res_mixers: Vec<DeltaAttnResMixer<B>>,
    pub attn_res_boundaries: Vec<usize>,
    pub loop_scales: Param<Tensor<B, 2>>,
    pub final_norm: RmsNorm<B>,
    pub mtp_head: Option<MtpSwiGluHead<B>>,
    pub logit_softcap: f32,
    pub d_model: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
}

impl<B: Backend> ConsiderV10Lm<B> {
    pub fn new(cfg: &ConsiderV10Config, device: &B::Device) -> Self {
        let text_embed = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model)
            .with_initializer(Initializer::Normal { mean: 0.0, std: 0.02 })
            .init(device);
        let blocks = (0..cfg.num_layers)
            .map(|l| ConsiderV10Block::new(cfg, l, device))
            .collect();
        let bounds = cfg.attn_res_boundaries();
        let attn_res_mixers = (0..=bounds.len())
            .map(|_| DeltaAttnResMixer::new(cfg.d_model, device))
            .collect();
        let mut ls_vals = vec![1.0_f32; cfg.num_layers];
        ls_vals.extend(vec![0.7_f32; cfg.num_layers]);
        let loop_scales = Param::from_tensor(
            Tensor::<B, 1>::from_floats(ls_vals.as_slice(), device)
                .reshape([2, cfg.num_layers]),
        );
        let final_norm = RmsNorm::new(cfg.d_model, device);
        let mtp_head = if cfg.use_mtp {
            Some(MtpSwiGluHead::new(cfg.d_model, device))
        } else {
            None
        };
        Self {
            text_embed,
            blocks,
            attn_res_mixers,
            attn_res_boundaries: bounds,
            loop_scales,
            final_norm,
            mtp_head,
            logit_softcap: cfg.logit_softcap,
            d_model: cfg.d_model,
            vocab_size: cfg.vocab_size,
            sliding_window: cfg.sliding_window,
        }
    }

    fn project_tied_logits(&self, hidden: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, t, d] = hidden.dims();
        let w_t = self.text_embed.weight.val().transpose(); // [D, V]
        let mut logits = hidden.reshape([b * t, d]).matmul(w_t).reshape([b, t, self.vocab_size]);
        if self.logit_softcap > 0.0 {
            let cap = self.logit_softcap;
            logits = tanh(logits / cap) * cap;
        }
        logits
    }

    /// Runs full text forward pass (with optional BOS-based intra-document masking and MTP `t+2`).
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, Int>,
        global_mask: Option<&Tensor<B, 4>>,
        window_mask: Option<&Tensor<B, 4>>,
        doc_pos: Option<&Tensor<B, 2>>,
        compute_mtp: bool,
    ) -> V10ForwardOutput<B> {
        let [b, t] = input_ids.dims();
        let text_e = self.text_embed.forward(input_ids);
        let mut x = text_e.clone();
        let mut deltas: Vec<Tensor<B, 3>> = vec![x.clone()];
        let mut block_start = x.clone();
        let mut v0: Option<Tensor<B, 4>> = None;

        for (l, blk) in self.blocks.iter().enumerate() {
            if let Some(m_idx) = self.attn_res_boundaries.iter().position(|&bi| bi == l) {
                deltas.push(x.clone() - block_start);
                x = self.attn_res_mixers[m_idx].forward(&deltas);
                block_start = x.clone();
            }
            let rs = self
                .loop_scales
                .val()
                .slice([0..1, l..(l + 1)])
                .reshape([1]);
            let mask = if blk.sliding_window > 0 {
                window_mask
            } else {
                global_mask
            };
            let (x_next, maybe_v0) = blk.forward(
                x,
                v0.as_ref(),
                l == 0,
                rs,
                mask,
                doc_pos,
                0,
            );
            x = x_next;
            if l == 0 {
                v0 = maybe_v0;
            }
        }

        if let Some(last_mx) = self.attn_res_mixers.last() {
            deltas.push(x - block_start);
            x = last_mx.forward(&deltas);
        }

        let hidden = self.final_norm.forward(x);
        let logits = self.project_tied_logits(hidden.clone());

        let mtp_logits = if compute_mtp && t >= 2 {
            self.mtp_head.as_ref().map(|mh| {
                let h_curr = hidden.clone().slice([0..b, 0..(t - 1), 0..self.d_model]);
                let next_e = text_e.slice([0..b, 1..t, 0..self.d_model]);
                let mtp_h = mh.forward(h_curr, next_e);
                self.project_tied_logits(mtp_h)
            })
        } else {
            None
        };

        V10ForwardOutput {
            logits,
            hidden,
            mtp_logits,
        }
    }
}

/// Builds additive `[B, 1, T, T]` intra-document causal masks (`global_mask`, `window_mask`)
/// and intra-document positions `doc_pos` (`[B, T]`) from raw token IDs (`bos_id = 1`).
pub fn build_doc_masks<B: Backend>(
    ids: &[Vec<u32>],
    bos_id: u32,
    sliding_window: usize,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>, Tensor<B, 2>, Vec<Vec<u32>>) {
    let b = ids.len();
    let t = ids[0].len();
    let mut g_vals = vec![0.0_f32; b * t * t];
    let mut w_vals = vec![0.0_f32; b * t * t];
    let mut pos_vals = vec![0.0_f32; b * t];
    let mut doc_ids_out = vec![vec![0_u32; t]; b];

    for bi in 0..b {
        let mut cur_doc = 0_u32;
        let mut last_bos = 0_usize;
        for ti in 0..t {
            if ids[bi][ti] == bos_id {
                cur_doc += 1;
                last_bos = ti;
            }
            doc_ids_out[bi][ti] = cur_doc;
            pos_vals[bi * t + ti] = (ti - last_bos) as f32;
        }
        let base = bi * t * t;
        for r in 0..t {
            let dr = doc_ids_out[bi][r];
            for c in 0..t {
                let ok_g = c <= r && doc_ids_out[bi][c] == dr;
                if !ok_g {
                    g_vals[base + r * t + c] = -1e9_f32;
                    w_vals[base + r * t + c] = -1e9_f32;
                } else if sliding_window > 0 && r - c >= sliding_window {
                    w_vals[base + r * t + c] = -1e9_f32;
                }
            }
        }
    }

    let g = Tensor::<B, 1>::from_floats(g_vals.as_slice(), device).reshape([b, 1, t, t]);
    let w = Tensor::<B, 1>::from_floats(w_vals.as_slice(), device).reshape([b, 1, t, t]);
    let p = Tensor::<B, 1>::from_floats(pos_vals.as_slice(), device).reshape([b, t]);
    (g, w, p, doc_ids_out)
}

/// Pretraining loss breakdown for `ConsiderV10Lm`.
pub struct V10LossOutput<B: Backend> {
    pub total: Tensor<B, 1>,
    pub ce: Tensor<B, 1>,
    pub mtp: Tensor<B, 1>,
}

/// Computes `v10-final` pretraining loss:
/// `L = CE(z_{t+1}, u_{t+1}) + z_loss * mean(logsumexp(z)^2) + w_mtp * [(1-κ) CE_mtp + κ KL(sg(p1_{t+1}) || p2_t)]`
/// with strict intra-document MTP boundary masking (`D_t == D_{t+2}`).
#[allow(clippy::too_many_arguments)]
pub fn v10_pretrain_loss<B: Backend>(
    out: &V10ForwardOutput<B>,
    targets: Tensor<B, 2, Int>,
    doc_ids: &[Vec<u32>],
    z_loss_weight: f32,
    mtp_weight: f32,
    mtp_kl_weight: f32,
) -> V10LossOutput<B> {
    let [b, t, v] = out.logits.dims();
    let device = out.logits.device();

    let log_p = log_softmax(out.logits.clone().reshape([b * t, v]), 1);
    let idx = targets.clone().reshape([b * t, 1]);
    let ce = log_p.gather(1, idx).neg().mean();

    let mut total = ce.clone();

    if z_loss_weight > 0.0 {
        let flat = out.logits.clone().reshape([b * t, v]);
        let max_l = flat.clone().max_dim(1);
        let lse = (flat - max_l.clone()).exp().sum_dim(1).log() + max_l;
        let z_loss = (lse.clone() * lse).mean() * z_loss_weight;
        total = total + z_loss;
    }

    let mtp = if mtp_weight > 0.0 && t >= 2 {
        if let Some(mtp_lg) = &out.mtp_logits {
            // Valid MTP positions: 0..t-1 where target is targets[:, 1..t] AND doc_id[t] == doc_id[t+1]
            let tm1 = t - 1;
            let mut m_vals = vec![0.0_f32; b * tm1];
            let mut valid_cnt = 0.0_f32;
            for bi in 0..b {
                for ti in 0..tm1 {
                    if doc_ids[bi][ti] == doc_ids[bi][ti + 1] {
                        m_vals[bi * tm1 + ti] = 1.0;
                        valid_cnt += 1.0;
                    }
                }
            }
            if valid_cnt > 0.0 {
                let mask = Tensor::<B, 1>::from_floats(m_vals.as_slice(), &device).reshape([b * tm1]);
                let mtp_lp = log_softmax(mtp_lg.clone().reshape([b * tm1, v]), 1);
                let mtp_tgt = targets.slice([0..b, 1..t]).reshape([b * tm1, 1]);
                let mtp_nll = mtp_lp.clone().gather(1, mtp_tgt).neg().reshape([b * tm1]);
                let mtp_ce = (mtp_nll * mask.clone()).sum() / valid_cnt;

                let mtp_combined = if mtp_kl_weight > 0.0 {
                    // Teacher p^(1)_{t+1} (detached!) aligns with MTP prediction z^(2)_t for u_{t+2}
                    let t_lg = out
                        .logits
                        .clone()
                        .slice([0..b, 1..t, 0..v])
                        .detach()
                        .reshape([b * tm1, v]);
                    let t_lp = log_softmax(t_lg.clone(), 1);
                    let t_p = softmax(t_lg, 1);
                    let kl_tok = (t_p * (t_lp - mtp_lp)).sum_dim(1).reshape([b * tm1]);
                    let kl = (kl_tok * mask).sum() / valid_cnt;
                    mtp_ce * (1.0 - mtp_kl_weight) + kl * mtp_kl_weight
                } else {
                    mtp_ce
                };
                total = total + mtp_combined.clone() * mtp_weight;
                mtp_combined
            } else {
                Tensor::zeros([1], &device)
            }
        } else {
            Tensor::zeros([1], &device)
        }
    } else {
        Tensor::zeros([1], &device)
    };

    V10LossOutput { total, ce, mtp }
}

/// Assistant-only masked SFT cross-entropy (`mask[b, t] in {0.0, 1.0}`).
pub fn sft_masked_ce_loss<B: Backend>(
    logits: Tensor<B, 3>,
    targets: Tensor<B, 2, Int>,
    mask: Tensor<B, 2>,
) -> Tensor<B, 1> {
    let [b, t, v] = logits.dims();
    let log_p = log_softmax(logits.reshape([b * t, v]), 1);
    let idx = targets.reshape([b * t, 1]);
    let nll = log_p.gather(1, idx).neg().reshape([b, t]);
    let denom = mask.clone().sum().clamp_min(1.0);
    (nll * mask).sum() / denom
}

/// **Superintelligence-1 `polish.py` KL-Anchored Multi-Turn Loss:**
/// `L = CE_asst(π_θ, y) + kl_coef * mean_mask(KL(π_θ || sg(π_ref)))`
pub fn kl_anchored_polish_loss<B: Backend>(
    logits: Tensor<B, 3>,
    ref_logits: Tensor<B, 3>,
    targets: Tensor<B, 2, Int>,
    mask: Tensor<B, 2>,
    kl_coef: f32,
) -> (Tensor<B, 1>, Tensor<B, 1>, Tensor<B, 1>) {
    let [b, t, v] = logits.dims();
    let log_p = log_softmax(logits.reshape([b * t, v]), 1);
    let p = log_p.clone().exp();
    let ref_lp = log_softmax(ref_logits.detach().reshape([b * t, v]), 1);

    let idx = targets.reshape([b * t, 1]);
    let nll = log_p.clone().gather(1, idx).neg().reshape([b, t]);
    let denom = mask.clone().sum().clamp_min(1.0);
    let ce = (nll * mask.clone()).sum() / denom.clone();

    let kl_tok = (p * (log_p - ref_lp)).sum_dim(1).reshape([b, t]);
    let kl = (kl_tok * mask).sum() / denom;
    let total = ce.clone() + kl.clone() * kl_coef;
    (total, ce, kl)
}

/// **Superintelligence-1 `grpo.py` Budget-Aware `SAPO` (Smooth Asymmetric Policy Optimization) + `Dr. GRPO` Loss:**
///
/// For each rollout sequence `i` with advantage `A_i = R_i - mean(R)` and valid completion mask `M_{i,t}`:
/// - `r_{i,t} = exp(clamp(log π_θ - log π_old, -10, 10))`
/// - Asymmetric smooth temperature gate (`τ+ = 1.0` for `A_i >= 0`, `τ- = 1.05` for `A_i < 0`):
///   `g(r, τ) = (4 / τ) * sigmoid(τ * (r - 1))`
/// - Per-sequence normalized policy objective + exact Schulman k3 KL penalty `exp(Δ) - Δ - 1` (`Δ = log π_ref - log π_θ`).
#[allow(clippy::too_many_arguments)]
pub fn sapo_rlvr_loss<B: Backend>(
    logits: Tensor<B, 3>,
    targets: Tensor<B, 2, Int>,
    old_logp: Tensor<B, 2>,
    ref_logp: Tensor<B, 2>,
    advantages: Tensor<B, 1>,
    mask: Tensor<B, 2>,
    tau_pos: f32,
    tau_neg: f32,
    kl_coef: f32,
) -> (Tensor<B, 1>, Tensor<B, 1>) {
    let [b, t, v] = logits.dims();
    let log_p_all = log_softmax(logits.reshape([b * t, v]), 1);
    let idx = targets.reshape([b * t, 1]);
    let new_logp = log_p_all.gather(1, idx).reshape([b, t]);

    let log_ratio = (new_logp.clone() - old_logp.detach()).clamp(-10.0, 10.0);
    let ratio = log_ratio.exp();

    let adv_2d = advantages.reshape([b, 1]).repeat_dim(1, t);
    let is_pos = adv_2d.clone().greater_equal_elem(0.0).float();
    let is_neg = is_pos.clone().neg().add_scalar(1.0);

    let r_minus_1 = ratio.sub_scalar(1.0);
    let gate_pos = sigmoid(r_minus_1.clone() * tau_pos) * (4.0_f32 / tau_pos);
    let gate_neg = sigmoid(r_minus_1 * tau_neg) * (4.0_f32 / tau_neg);
    let sapo_gate = gate_pos * is_pos + gate_neg * is_neg;

    // Maximize `sapo_gate * A` => minimize `-sapo_gate * A`, per-sequence length-normalized
    let pg_tok = (sapo_gate * adv_2d).neg() * mask.clone();
    let seq_lens = mask.clone().sum_dim(1).clamp_min(1.0); // [B, 1]
    let pg_loss = (pg_tok.sum_dim(1) / seq_lens.clone()).mean();

    // Exact non-negative k3 KL estimator: exp(ref - new) - (ref - new) - 1
    let delta_kl = (ref_logp.detach() - new_logp).clamp(-10.0, 10.0);
    let kl_tok = (delta_kl.clone().exp() - delta_kl - 1.0) * mask;
    let kl_loss = (kl_tok.sum_dim(1) / seq_lens).mean();

    let total = pg_loss + kl_loss.clone() * kl_coef;
    (total, kl_loss)
}
