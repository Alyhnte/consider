//! Static-shape, NPU/INT8/Vulkan-friendly **Foveated Dual-Stream Vision Patch Encoder**
//! (`ConsiderVisionEncoder`).
//!
//! Architecture synthesized from 2025–2026 streaming vision SOTA:
//! - Patch embedding stem (`Linear(3*P*P, embed_dim)` + residual SiLU MLP — directly accelerates
//!   under `TemporalDeltaPatchCache` / STC-Cacher on unchanged background patches!)
//! - **2×2 Spatial PixelUnshuffle Merging** (`[G, G, D] -> [G/2, G/2, 4*D] -> [G/2*G/2, D]`)
//!   compressing visual token count 4× while preserving crisp local UI text & edge details
//! - **2D-RoPE** (decoupled `Y` + `X` rotary coordinates) multi-head self-attention across
//!   joint `[Global_merged; Fovea_merged]` streams so global scene context and 1:1 Fovea detail
//!   attend to one another natively
//! - Outputs:
//!   1. `pooled_embed: [B, out_dim]` -> feeds `CognitiveLm` (`d_model`) & `CognitiveCell`
//!   2. `visual_tokens: [B, 2*(G/2)^2, out_dim]` -> spatial tokens for grounding/attention
//!   3. `salience_prob: [B, 1]` -> proactive visual urgency / anomaly score in `(0, 1)`
//!   4. `recon_global: [B, N, 3*P*P]` -> self-supervised patch reconstruction head for pretraining

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax, tanh};
use cognitive_core::CoreError;
use serde::{Deserialize, Serialize};

/// Hyperparameter configuration for `ConsiderVisionEncoder`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VisionEncoderConfig {
    /// Static square size `S` of each stream (Global & Fovea), must be divisible by `2 * patch_size`.
    pub stream_size: usize,
    /// Non-overlapping patch size `P` (default `8` for `64x64`, or `16` for `128x128`).
    pub patch_size: usize,
    /// Internal vision transformer width `D_v`.
    pub embed_dim: usize,
    /// Number of 2D-RoPE spatial attention blocks.
    pub num_layers: usize,
    /// Number of attention heads (must divide `embed_dim` with `head_dim % 4 == 0` for 2D-RoPE).
    pub num_heads: usize,
    /// SwiGLU feed-forward hidden width.
    pub ffn_dim: usize,
    /// Output projection dimension matching `CognitiveLmConfig::d_model`.
    pub out_dim: usize,
}

impl VisionEncoderConfig {
    /// Compact real-time configuration (`64x64` dual stream, `8x8` patches -> `8x8=64` raw ->
    /// `4x4=16` merged tokens per stream = `32` joint tokens) running sub-millisecond in INT8.
    #[must_use]
    pub fn tiny_test(out_dim: usize) -> Self {
        Self {
            stream_size: 32,
            patch_size: 8,
            embed_dim: 48,
            num_layers: 2,
            num_heads: 4,
            ffn_dim: 96,
            out_dim: out_dim.max(16),
        }
    }

    /// Standard real-time workstation/edge preset (`64x64` Global + `64x64` Fovea -> 32 merged tokens).
    #[must_use]
    pub fn consider_vision_nano(out_dim: usize) -> Self {
        Self {
            stream_size: 64,
            patch_size: 8,
            embed_dim: 192,
            num_layers: 4,
            num_heads: 6,
            ffn_dim: 512,
            out_dim,
        }
    }

    /// High-resolution desktop/GUI preset (`128x128` Global + `128x128` Fovea -> 128 merged tokens).
    #[must_use]
    pub fn consider_vision_small(out_dim: usize) -> Self {
        Self {
            stream_size: 128,
            patch_size: 8,
            embed_dim: 384,
            num_layers: 6,
            num_heads: 8,
            ffn_dim: 1024,
            out_dim,
        }
    }

    /// 1080p/1440p HD GUI & Code-Reading preset (`256x256` Area-Box Global + true `1:1` `256x256`
    /// Fovea, `patch=16` -> `16x16=256` patches -> 2×2 PixelUnshuffle -> `64` merged tokens/stream
    /// = `128` joint tokens). Gives **4× higher pixel area** than `128x128` at the same token count!
    #[must_use]
    pub fn consider_vision_hd(out_dim: usize) -> Self {
        Self {
            stream_size: 256,
            patch_size: 16,
            embed_dim: 256,
            num_layers: 4,
            num_heads: 8,
            ffn_dim: 640,
            out_dim,
        }
    }

    /// 1440p/4K Ultra-Sharp UHD GUI preset (`384x384` Area-Box Global + true `1:1` `384x384`
    /// Fovea, `patch=16` -> `24x24=576` patches -> 2×2 PixelUnshuffle -> `144` merged tokens/stream
    /// = `288` joint tokens). Captures ~35% of 1080p height at exact `1:1` zero-blur fidelity.
    #[must_use]
    pub fn consider_vision_uhd(out_dim: usize) -> Self {
        Self {
            stream_size: 384,
            patch_size: 16,
            embed_dim: 384,
            num_layers: 6,
            num_heads: 8,
            ffn_dim: 1024,
            out_dim,
        }
    }

    /// Validates spatial divisibility & 2D-RoPE head alignment constraints.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.patch_size == 0 || self.stream_size < self.patch_size * 2 {
            return Err(CoreError::InvalidConfig(
                "VisionEncoderConfig::stream_size must be >= 2 * patch_size".into(),
            ));
        }
        if !self.stream_size.is_multiple_of(self.patch_size * 2) {
            return Err(CoreError::InvalidConfig(format!(
                "VisionEncoderConfig::stream_size ({}) must be divisible by 2 * patch_size ({})",
                self.stream_size,
                self.patch_size * 2
            )));
        }
        if self.num_heads == 0 || !self.embed_dim.is_multiple_of(self.num_heads) {
            return Err(CoreError::InvalidConfig(
                "VisionEncoderConfig::embed_dim must be divisible by num_heads".into(),
            ));
        }
        let head_dim = self.embed_dim / self.num_heads;
        if !head_dim.is_multiple_of(4) {
            return Err(CoreError::InvalidConfig(format!(
                "VisionEncoderConfig head_dim ({head_dim}) must be divisible by 4 for 2D-RoPE"
            )));
        }
        if self.out_dim == 0 || self.ffn_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "VisionEncoderConfig out_dim and ffn_dim must be > 0".into(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn grid_side(&self) -> usize {
        self.stream_size / self.patch_size
    }

    #[must_use]
    pub fn num_patches_per_stream(&self) -> usize {
        let g = self.grid_side();
        g * g
    }

    #[must_use]
    pub fn merged_grid_side(&self) -> usize {
        self.grid_side() / 2
    }

    #[must_use]
    pub fn merged_tokens_per_stream(&self) -> usize {
        let mg = self.merged_grid_side();
        mg * mg
    }

    #[must_use]
    pub fn patch_raw_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }
}

/// Root Mean Square Normalization over the trailing feature dimension.
#[derive(Module, Debug)]
pub struct VisionRmsNorm<B: Backend> {
    pub gamma: Param<Tensor<B, 1>>,
}

impl<B: Backend> VisionRmsNorm<B> {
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

/// Applies static 2D Rotary Position Embeddings (`2D-RoPE`) to `[B, H, 2*M, head_dim]`,
/// splitting each head into `Y`-axis and `X`-axis rotary pairs over the `mg x mg` grid
/// (for both Global and Fovea streams).
pub fn apply_2d_rope<B: Backend>(x: Tensor<B, 4>, mg: usize) -> Tensor<B, 4> {
    let [b, h, n_tok, head_dim] = x.dims();
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let device = x.device();

    let mut cos_vals = Vec::with_capacity(n_tok * half);
    let mut sin_vals = Vec::with_capacity(n_tok * half);
    let m_per_stream = mg * mg;

    for idx in 0..n_tok {
        let local = idx % m_per_stream.max(1);
        let gy = (local / mg.max(1)) as f32;
        let gx = (local % mg.max(1)) as f32;
        // First quarter encodes Y coordinate, second quarter encodes X coordinate
        for i in 0..quarter {
            let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half.max(1) as f32));
            let theta = gy * freq;
            cos_vals.push(theta.cos());
            sin_vals.push(theta.sin());
        }
        for i in 0..(half - quarter) {
            let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half.max(1) as f32));
            let theta = gx * freq;
            cos_vals.push(theta.cos());
            sin_vals.push(theta.sin());
        }
    }

    let cos = Tensor::<B, 1>::from_floats(cos_vals.as_slice(), &device)
        .reshape([1, 1, n_tok, half]);
    let sin = Tensor::<B, 1>::from_floats(sin_vals.as_slice(), &device)
        .reshape([1, 1, n_tok, half]);

    let x_even = x.clone().slice([0..b, 0..h, 0..n_tok, 0..half]);
    let x_odd = x.slice([0..b, 0..h, 0..n_tok, half..head_dim]);
    let rot_even = x_even.clone() * cos.clone() - x_odd.clone() * sin.clone();
    let rot_odd = x_even * sin + x_odd * cos;
    Tensor::cat(vec![rot_even, rot_odd], 3)
}

/// 2D-RoPE Vision Transformer block with `RmsNorm` + bidirectional spatial attention + SwiGLU FFN.
#[derive(Module, Debug)]
pub struct VisionBlock<B: Backend> {
    pub norm1: VisionRmsNorm<B>,
    pub w_q: Linear<B>,
    pub w_k: Linear<B>,
    pub w_v: Linear<B>,
    pub w_o: Linear<B>,
    pub norm2: VisionRmsNorm<B>,
    pub ffn_gate: Linear<B>,
    pub ffn_up: Linear<B>,
    pub ffn_down: Linear<B>,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl<B: Backend> VisionBlock<B> {
    pub fn new(cfg: &VisionEncoderConfig, device: &B::Device) -> Self {
        let d = cfg.embed_dim;
        let head_dim = d / cfg.num_heads;
        Self {
            norm1: VisionRmsNorm::new(d, device),
            w_q: LinearConfig::new(d, d).with_bias(false).init(device),
            w_k: LinearConfig::new(d, d).with_bias(false).init(device),
            w_v: LinearConfig::new(d, d).with_bias(false).init(device),
            w_o: LinearConfig::new(d, d).with_bias(false).init(device),
            norm2: VisionRmsNorm::new(d, device),
            ffn_gate: LinearConfig::new(d, cfg.ffn_dim).with_bias(false).init(device),
            ffn_up: LinearConfig::new(d, cfg.ffn_dim).with_bias(false).init(device),
            ffn_down: LinearConfig::new(cfg.ffn_dim, d).with_bias(false).init(device),
            num_heads: cfg.num_heads,
            head_dim,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>, mg: usize) -> Tensor<B, 3> {
        let [b, n_tok, d] = x.dims();
        let h = self.norm1.forward(x.clone());
        let q = apply_2d_rope(
            self.w_q
                .forward(h.clone())
                .reshape([b, n_tok, self.num_heads, self.head_dim])
                .swap_dims(1, 2),
            mg,
        );
        let k = apply_2d_rope(
            self.w_k
                .forward(h.clone())
                .reshape([b, n_tok, self.num_heads, self.head_dim])
                .swap_dims(1, 2),
            mg,
        );
        let v = self
            .w_v
            .forward(h)
            .reshape([b, n_tok, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)) * scale;
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, n_tok, d]);
        let x_mid = x + self.w_o.forward(ctx);

        let f_in = self.norm2.forward(x_mid.clone());
        let f_hidden = silu(self.ffn_gate.forward(f_in.clone())) * self.ffn_up.forward(f_in);
        x_mid + self.ffn_down.forward(f_hidden)
    }
}

/// Complete forward output of `ConsiderVisionEncoder`.
pub struct VisionForwardOutput<B: Backend> {
    /// Mean-pooled global+fovea embedding `[B, out_dim]` projected into `CognitiveLm` space.
    pub pooled_embed: Tensor<B, 2>,
    /// Joint `[Global_merged; Fovea_merged]` spatial tokens `[B, 2*(G/2)^2, out_dim]`.
    pub visual_tokens: Tensor<B, 3>,
    /// Proactive visual salience / hazard probability `[B, 1]` in `(0, 1)`.
    pub salience_prob: Tensor<B, 2>,
    /// Self-supervised global patch reconstruction `[B, N, 3*P*P]` in `(-1, 1)`.
    pub recon_global: Tensor<B, 3>,
    /// Self-supervised 1:1 Fovea patch reconstruction `[B, N, 3*P*P]` in `(-1, 1)` ensuring
    /// fine text/code details in the Fovea stream receive direct reconstruction gradients.
    pub recon_fovea: Tensor<B, 3>,
}

/// Static-shape Foveated Dual-Stream Vision Patch Encoder (`ConsiderVisionEncoder`).
#[derive(Module, Debug)]
pub struct ConsiderVisionEncoder<B: Backend> {
    /// Shared patch stem (`3*P*P -> embed_dim`) compatible with `TemporalDeltaPatchCache`.
    pub patch_proj: Linear<B>,
    /// Local patch refinement MLP (`embed_dim -> embed_dim`).
    pub patch_refine: Linear<B>,
    /// Stream type embedding `[2, embed_dim]` distinguishing Global (0) vs Fovea (1).
    pub stream_embed: Param<Tensor<B, 2>>,
    /// 2×2 PixelUnshuffle spatial merger (`4 * embed_dim -> embed_dim`).
    pub merge_proj: Linear<B>,
    /// Stacked 2D-RoPE spatial attention blocks.
    pub blocks: Vec<VisionBlock<B>>,
    pub final_norm: VisionRmsNorm<B>,
    /// Projection into `CognitiveLmConfig::d_model` (`embed_dim -> out_dim`).
    pub out_proj: Linear<B>,
    /// Proactive visual salience / urgency head (`out_dim -> 1`).
    pub salience_head: Linear<B>,
    /// Training-only 2-layer non-linear patch reconstruction decoder (stripped at ONNX/inference!).
    pub recon_up: Linear<B>,
    pub recon_head: Linear<B>,
    pub grid_side: usize,
    pub patch_raw_dim: usize,
}

impl<B: Backend> ConsiderVisionEncoder<B> {
    pub fn new(cfg: &VisionEncoderConfig, device: &B::Device) -> Self {
        let p_dim = cfg.patch_raw_dim();
        let d = cfg.embed_dim;
        let patch_proj = LinearConfig::new(p_dim, d).init(device);
        let patch_refine = LinearConfig::new(d, d).init(device);
        let stream_embed = Param::from_tensor(Tensor::zeros([2, d], device));
        let merge_proj = LinearConfig::new(d * 4, d).init(device);
        let blocks = (0..cfg.num_layers)
            .map(|_| VisionBlock::new(cfg, device))
            .collect();
        let final_norm = VisionRmsNorm::new(d, device);
        let out_proj = LinearConfig::new(d, cfg.out_dim).init(device);
        let salience_head = LinearConfig::new(cfg.out_dim, 1).init(device);
        let recon_hidden = (d * 2).max(128);
        let recon_up = LinearConfig::new(d, recon_hidden).init(device);
        let recon_head = LinearConfig::new(recon_hidden, p_dim * 4).init(device);

        Self {
            patch_proj,
            patch_refine,
            stream_embed,
            merge_proj,
            blocks,
            final_norm,
            out_proj,
            salience_head,
            recon_up,
            recon_head,
            grid_side: cfg.grid_side(),
            patch_raw_dim: p_dim,
        }
    }

    /// Encodes raw patch streams `global_patches: [B, N, P_dim]` and `fovea_patches: [B, N, P_dim]`.
    pub fn forward(
        &self,
        global_patches: Tensor<B, 3>,
        fovea_patches: Tensor<B, 3>,
    ) -> VisionForwardOutput<B> {
        let g_emb = self.encode_patch_stem(global_patches);
        let f_emb = self.encode_patch_stem(fovea_patches);
        self.forward_from_patch_embeds(g_emb, f_emb)
    }

    /// Shared per-patch stem (`silu(patch_proj(p)) + silu(patch_refine(...))`).
    pub fn encode_patch_stem(&self, patches: Tensor<B, 3>) -> Tensor<B, 3> {
        let h = silu(self.patch_proj.forward(patches));
        h.clone() + silu(self.patch_refine.forward(h))
    }

    /// Runs 2×2 PixelUnshuffle merging + 2D-RoPE dual-stream blocks from pre-encoded
    /// (potentially `TemporalDeltaPatchCache`-reused!) patch embeddings `[B, G*G, D]`.
    pub fn forward_from_patch_embeds(
        &self,
        global_patch_emb: Tensor<B, 3>,
        fovea_patch_emb: Tensor<B, 3>,
    ) -> VisionForwardOutput<B> {
        let [b, _, d] = global_patch_emb.dims();
        let g = self.grid_side;
        let mg = g / 2;
        let m_tok = mg * mg;

        // 2×2 PixelUnshuffle spatial merging: [B, G, G, D] -> [B, mg, 2, mg, 2, D] -> [B, mg*mg, 4*D]
        let g_merged = self.pixel_unshuffle_merge(global_patch_emb, g);
        let f_merged = self.pixel_unshuffle_merge(fovea_patch_emb, g);

        let se = self.stream_embed.val(); // [2, D]
        let g_tag = se.clone().slice([0..1, 0..d]).reshape([1, 1, d]);
        let f_tag = se.slice([1..2, 0..d]).reshape([1, 1, d]);

        let g_stream = g_merged + g_tag;
        let f_stream = f_merged + f_tag;

        let mut x = Tensor::cat(vec![g_stream, f_stream], 1); // [B, 2 * m_tok, D]
        for blk in &self.blocks {
            x = blk.forward(x, mg);
        }
        let normed = self.final_norm.forward(x); // [B, 2 * m_tok, D]

        // Self-supervised 2-layer non-linear patch reconstruction for BOTH Global and 1:1 Fovea:
        // [B, m_tok, D] -> silu(recon_up) -> tanh(recon_head) -> [B, G*G, P_dim] in (-1, 1).
        let g_out = normed.clone().slice([0..b, 0..m_tok, 0..d]);
        let f_out = normed.clone().slice([0..b, m_tok..(2 * m_tok), 0..d]);
        let recon_global = self.decode_patches(g_out, b, mg, g);
        let recon_fovea = self.decode_patches(f_out, b, mg, g);

        let visual_tokens = self.out_proj.forward(normed); // [B, 2*m_tok, out_dim]
        let out_dim = visual_tokens.dims()[2];
        let pooled_embed = visual_tokens.clone().mean_dim(1).reshape([b, out_dim]);
        let salience_prob = sigmoid(self.salience_head.forward(pooled_embed.clone()));

        VisionForwardOutput {
            pooled_embed,
            visual_tokens,
            salience_prob,
            recon_global,
            recon_fovea,
        }
    }

    fn decode_patches(
        &self,
        stream_tokens: Tensor<B, 3>,
        b: usize,
        mg: usize,
        g: usize,
    ) -> Tensor<B, 3> {
        let h = silu(self.recon_up.forward(stream_tokens));
        tanh(self.recon_head.forward(h))
            .reshape([b, mg, mg, 2, 2, self.patch_raw_dim])
            .swap_dims(2, 3)
            .reshape([b, g * g, self.patch_raw_dim])
    }

    fn pixel_unshuffle_merge(&self, patches: Tensor<B, 3>, g: usize) -> Tensor<B, 3> {
        let [b, _, d] = patches.dims();
        let mg = g / 2;
        let grouped = patches
            .reshape([b, mg, 2, mg, 2, d])
            .swap_dims(2, 3)
            .reshape([b, mg * mg, 4 * d]);
        silu(self.merge_proj.forward(grouped))
    }
}

/// Joint self-supervised dual-stream visual pretraining loss:
/// Global + 1:1 Fovea patch reconstruction (L1 + MSE) + salience supervision (MSE).
pub fn vision_training_loss<B: Backend>(
    out: &VisionForwardOutput<B>,
    target_global_patches: Tensor<B, 3>,
    target_fovea_patches: Tensor<B, 3>,
    target_salience: Tensor<B, 2>,
) -> Tensor<B, 1> {
    let g_diff = out.recon_global.clone() - target_global_patches;
    let f_diff = out.recon_fovea.clone() - target_fovea_patches;
    let recon_l1 = (g_diff.clone().abs().mean() + f_diff.clone().abs().mean()) * 0.5;
    let recon_mse = (g_diff.powf_scalar(2.0).mean() + f_diff.powf_scalar(2.0).mean()) * 0.5;
    let sal_mse = (out.salience_prob.clone() - target_salience)
        .powf_scalar(2.0)
        .mean();
    recon_l1 + recon_mse * 2.0 + sal_mse * 0.5
}
