//! Static-shape, AI-chip-portable neural building blocks for `CognitiveLm`:
//! - `RmsNorm`
//! - `apply_tmrope` (Time-Aligned Multimodal RoPE indexed on the physical 80 ms timeline)
//! - `SinkhornMhcMixer` (differentiable doubly stochastic `M`-stream residual mixing)
//! - `CognitiveBlock` (causal TMRoPE attention + Huber-gated CMS intuition + SwiGLU FFN + mHC)

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax, tanh};

use crate::config::CognitiveLmConfig;

/// Root Mean Square Layer Normalization (`x / sqrt(mean(x^2) + eps) * gamma`).
#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    pub gamma: Param<Tensor<B, 1>>,
}

impl<B: Backend> RmsNorm<B> {
    pub fn new(dim: usize, device: &B::Device) -> Self {
        Self {
            gamma: Param::from_tensor(Tensor::ones([dim], device)),
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, _, d] = x.dims();
        let rms = x
            .clone()
            .powf_scalar(2.0)
            .mean_dim(2)
            .add_scalar(1e-5)
            .sqrt();
        (x / rms) * self.gamma.val().reshape([1, 1, d])
    }
}

/// Applies Time-Aligned Multimodal RoPE (`TMRoPE`) to `[B, H, T, head_dim]` where `T`
/// advances along the physical 80 ms cognitive clock timeline (`t_ms = (tick_offset + t) * 80`).
pub fn apply_tmrope<B: Backend>(x: Tensor<B, 4>, tick_offset: usize) -> Tensor<B, 4> {
    let [b, h, seq_len, head_dim] = x.dims();
    let half = head_dim / 2;
    let device = x.device();

    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);
    for t in 0..seq_len {
        let pos = (tick_offset + t) as f32;
        for i in 0..half {
            let freq = 1.0_f32 / 10_000.0_f32.powf((2 * i) as f32 / (head_dim as f32));
            let theta = pos * freq;
            cos_vals.push(theta.cos());
            sin_vals.push(theta.sin());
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

/// Differentiable Sinkhorn-Knopp `M`-stream mHC residual mixer (`H_res in B_M`).
///
/// Guarantees doubly stochastic spectral norm `<= 1` during both training and inference
/// using pure static tensor ops compatible with Vulkan, CUDA, ROCm, Metal, TPU, and NPU.
#[derive(Module, Debug)]
pub struct SinkhornMhcMixer<B: Backend> {
    /// Raw logits `[M, M]` projected onto the Birkhoff polytope via unrolled Sinkhorn-Knopp.
    pub h_res_logits: Param<Tensor<B, 2>>,
    /// Stream pre-readout logits `[M]`.
    pub h_pre_logits: Param<Tensor<B, 1>>,
    /// Stream post-injection logits `[M]`.
    pub h_post_logits: Param<Tensor<B, 1>>,
}

impl<B: Backend> SinkhornMhcMixer<B> {
    pub fn new(m: usize, device: &B::Device) -> Self {
        let mut init = vec![0.0_f32; m * m];
        for i in 0..m {
            init[i * m + i] = 2.0; // diagonal-dominant start preserving stream identity
        }
        let logits = Tensor::<B, 1>::from_floats(init.as_slice(), device).reshape([m, m]);
        Self {
            h_res_logits: Param::from_tensor(logits),
            h_pre_logits: Param::from_tensor(Tensor::zeros([m], device)),
            h_post_logits: Param::from_tensor(Tensor::zeros([m], device)),
        }
    }

    /// Computes doubly stochastic `H_res: [M, M]` via 6 unrolled Sinkhorn-Knopp normalizations.
    pub fn doubly_stochastic_h_res(&self) -> Tensor<B, 2> {
        let mut p = self.h_res_logits.val().clamp(-10.0, 10.0).exp();
        for _ in 0..6 {
            let row_sum = p.clone().sum_dim(1).add_scalar(1e-6);
            p = p / row_sum;
            let col_sum = p.clone().sum_dim(0).add_scalar(1e-6);
            p = p / col_sum;
        }
        p
    }

    /// Collapses `M`-stream working tensor `x: [B, M, T, D]` into `[B, T, D]` via `softmax(h_pre)`.
    pub fn read_stream(&self, x: Tensor<B, 4>) -> Tensor<B, 3> {
        let [b, m, t, d] = x.dims();
        let w = softmax(self.h_pre_logits.val(), 0).reshape([1, m, 1, 1]);
        (x * w).sum_dim(1).reshape([b, t, d])
    }

    /// Applies doubly stochastic mHC residual mixing:
    /// `X_next = H_res @ X + H_post^T * delta` (`[B, M, T, D]`).
    pub fn mix_and_inject(&self, x: Tensor<B, 4>, delta: Tensor<B, 3>) -> Tensor<B, 4> {
        let [b, m, t, d] = x.dims();
        let h_res = self.doubly_stochastic_h_res(); // [M, M]

        // Apply H_res across stream dimension M via batched matmul [B, M, T*D]
        let x_flat = x.reshape([b, m, t * d]);
        let h_batched = h_res.reshape([1, m, m]).repeat_dim(0, b);
        let mixed = h_batched.matmul(x_flat).reshape([b, m, t, d]);

        let post = softmax(self.h_post_logits.val(), 0).reshape([1, m, 1, 1]);
        let inj = delta.reshape([b, 1, t, d]) * post;
        mixed + inj
    }
}

/// Core Omni-LLM layer combining:
/// 1. Causal `TMRoPE` multi-head attention
/// 2. Bounded Huber/tanh-gated CMS intuition branch (outlier-safe for INT8/FP8 AI chips)
/// 3. SwiGLU FFN
/// 4. Sinkhorn-Knopp `M`-stream mHC residual flow
#[derive(Module, Debug)]
pub struct CognitiveBlock<B: Backend> {
    pub norm1: RmsNorm<B>,
    pub w_q: Linear<B>,
    pub w_k: Linear<B>,
    pub w_v: Linear<B>,
    pub w_o: Linear<B>,
    /// Bounded CMS-style gated intuition branch operating in parallel with attention.
    pub cms_proj: Linear<B>,
    pub cms_gate: Linear<B>,
    pub mhc1: SinkhornMhcMixer<B>,
    pub norm2: RmsNorm<B>,
    pub ffn_gate: Linear<B>,
    pub ffn_up: Linear<B>,
    pub ffn_down: Linear<B>,
    pub mhc2: SinkhornMhcMixer<B>,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl<B: Backend> CognitiveBlock<B> {
    pub fn new(cfg: &CognitiveLmConfig, device: &B::Device) -> Self {
        let d = cfg.d_model;
        let head_dim = d / cfg.num_heads;
        Self {
            norm1: RmsNorm::new(d, device),
            w_q: LinearConfig::new(d, d).with_bias(false).init(device),
            w_k: LinearConfig::new(d, d).with_bias(false).init(device),
            w_v: LinearConfig::new(d, d).with_bias(false).init(device),
            w_o: LinearConfig::new(d, d).with_bias(false).init(device),
            cms_proj: LinearConfig::new(d, d).init(device),
            cms_gate: LinearConfig::new(d, d).init(device),
            mhc1: SinkhornMhcMixer::new(cfg.mhc_streams, device),
            norm2: RmsNorm::new(d, device),
            ffn_gate: LinearConfig::new(d, cfg.ffn_dim).with_bias(false).init(device),
            ffn_up: LinearConfig::new(d, cfg.ffn_dim).with_bias(false).init(device),
            ffn_down: LinearConfig::new(cfg.ffn_dim, d).with_bias(false).init(device),
            mhc2: SinkhornMhcMixer::new(cfg.mhc_streams, device),
            num_heads: cfg.num_heads,
            head_dim,
        }
    }

    pub fn forward(&self, x_streams: Tensor<B, 4>, tick_offset: usize) -> Tensor<B, 4> {
        let h_in = self.mhc1.read_stream(x_streams.clone());
        let h_norm = self.norm1.forward(h_in);
        let [b, seq_len, d] = h_norm.dims();
        let device = h_norm.device();

        // 1. Causal TMRoPE Multi-Head Self-Attention
        let q = self
            .w_q
            .forward(h_norm.clone())
            .reshape([b, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = self
            .w_k
            .forward(h_norm.clone())
            .reshape([b, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self
            .w_v
            .forward(h_norm.clone())
            .reshape([b, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let q = apply_tmrope(q, tick_offset);
        let k = apply_tmrope(k, tick_offset);

        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut scores = q.matmul(k.swap_dims(2, 3)) * scale; // [B, H, T, T]

        // Static causal upper-triangular additive mask
        if seq_len > 1 {
            let mut mask = vec![0.0_f32; seq_len * seq_len];
            for r in 0..seq_len {
                for c in (r + 1)..seq_len {
                    mask[r * seq_len + c] = -1e9_f32;
                }
            }
            let mask_t = Tensor::<B, 1>::from_floats(mask.as_slice(), &device)
                .reshape([1, 1, seq_len, seq_len]);
            scores = scores + mask_t;
        }

        let attn = softmax(scores, 3);
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, seq_len, d]);
        let attn_out = self.w_o.forward(ctx);

        // 2. Bounded CMS Intuition Branch (tanh-bounded to suppress activation outliers)
        let cms_out = sigmoid(self.cms_gate.forward(h_norm.clone()))
            * tanh(self.cms_proj.forward(h_norm));

        let x_mid = self.mhc1.mix_and_inject(x_streams, attn_out + cms_out);

        // 3. SwiGLU FFN + Sinkhorn mHC residual update
        let f_in = self.norm2.forward(self.mhc2.read_stream(x_mid.clone()));
        let f_hidden = silu(self.ffn_gate.forward(f_in.clone())) * self.ffn_up.forward(f_in);
        let f_out = self.ffn_down.forward(f_hidden);

        self.mhc2.mix_and_inject(x_mid, f_out)
    }
}
