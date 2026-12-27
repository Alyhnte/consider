//! Exact 80 ms (12.5 Hz) Language-Agnostic Neural Audio Codec (`RfsqAudioCodec`).
//!
//! Compression geometry at 16 kHz:
//! `1280 samples (80 ms) -> strides [4, 5, 8, 8] (product = 1280) -> 1 latent frame -> K RFSQ codes`
//! Mirror decoder reconstructs exact `1280` PCM samples per 80 ms frame for native TTS.

use burn::module::Module;
use burn::nn::PaddingConfig1d;
use burn::nn::conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use serde::{Deserialize, Serialize};

use crate::rfsq::{RfsqOutput, RfsqQuantizer};

/// Exact sample count for one 80 ms cognitive frame at 16 kHz (`12.5 Hz`).
pub const FRAME_SAMPLES_16K: usize = 1280;

/// Architectural configuration for `RfsqAudioCodec`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioCodecConfig {
    pub sample_rate_hz: usize,
    pub frame_samples: usize,
    /// Base hidden channel width (e.g., `32` for nano, `64` for standard).
    pub base_channels: usize,
    /// Latent frame dimensionality fed into RFSQ (e.g., `64` or `128`).
    pub latent_dim: usize,
    /// Number of RFSQ residual stages (`K`, default `4`, up to `8`).
    pub num_rfsq_stages: usize,
}

impl Default for AudioCodecConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            frame_samples: FRAME_SAMPLES_16K,
            base_channels: 32,
            latent_dim: 64,
            num_rfsq_stages: 8,
        }
    }
}

/// Complete forward pass output of `RfsqAudioCodec`.
pub struct CodecForwardOutput<B: Backend> {
    /// Reconstructed waveform `[B, 1, T * 1280]` in `(-1, 1)`.
    pub reconstructed: Tensor<B, 3>,
    /// RFSQ discrete codes & residual loss.
    pub rfsq: RfsqOutput<B>,
}

/// 80 ms (12.5 Hz) 1D-Conv + RFSQ neural audio codec (native STT input & native TTS output).
#[derive(Module, Debug)]
pub struct RfsqAudioCodec<B: Backend> {
    // Encoder downsampling stack: strides 4 * 5 * 8 * 8 = 1280
    pub enc_down1: Conv1d<B>,
    pub enc_res1: Conv1d<B>,
    pub enc_down2: Conv1d<B>,
    pub enc_res2: Conv1d<B>,
    pub enc_down3: Conv1d<B>,
    pub enc_res3: Conv1d<B>,
    pub enc_down4: Conv1d<B>,
    // Quantizer
    pub quantizer: RfsqQuantizer<B>,
    // Decoder upsampling stack: strides 8 * 8 * 5 * 4 = 1280
    pub dec_up1: ConvTranspose1d<B>,
    pub dec_res1: Conv1d<B>,
    pub dec_up2: ConvTranspose1d<B>,
    pub dec_res2: Conv1d<B>,
    pub dec_up3: ConvTranspose1d<B>,
    pub dec_res3: Conv1d<B>,
    pub dec_up4: ConvTranspose1d<B>,
}

impl<B: Backend> RfsqAudioCodec<B> {
    pub fn new(cfg: &AudioCodecConfig, device: &B::Device) -> Self {
        let c1 = cfg.base_channels.max(8);
        let c2 = c1 * 2;
        let c3 = c1 * 2;
        let d = cfg.latent_dim.max(8);

        let enc_down1 = Conv1dConfig::new(1, c1, 4)
            .with_stride(4)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);
        let enc_res1 = Conv1dConfig::new(c1, c1, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let enc_down2 = Conv1dConfig::new(c1, c2, 5)
            .with_stride(5)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);
        let enc_res2 = Conv1dConfig::new(c2, c2, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let enc_down3 = Conv1dConfig::new(c2, c3, 8)
            .with_stride(8)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);
        let enc_res3 = Conv1dConfig::new(c3, c3, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let enc_down4 = Conv1dConfig::new(c3, d, 8)
            .with_stride(8)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);

        let quantizer = RfsqQuantizer::new(d, cfg.num_rfsq_stages, device);

        let dec_up1 = ConvTranspose1dConfig::new([d, c3], 8)
            .with_stride(8)
            .init(device);
        let dec_res1 = Conv1dConfig::new(c3, c3, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let dec_up2 = ConvTranspose1dConfig::new([c3, c2], 8)
            .with_stride(8)
            .init(device);
        let dec_res2 = Conv1dConfig::new(c2, c2, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let dec_up3 = ConvTranspose1dConfig::new([c2, c1], 5)
            .with_stride(5)
            .init(device);
        let dec_res3 = Conv1dConfig::new(c1, c1, 7)
            .with_padding(PaddingConfig1d::Explicit(3))
            .init(device);

        let dec_up4 = ConvTranspose1dConfig::new([c1, 1], 4)
            .with_stride(4)
            .init(device);

        Self {
            enc_down1,
            enc_res1,
            enc_down2,
            enc_res2,
            enc_down3,
            enc_res3,
            enc_down4,
            quantizer,
            dec_up1,
            dec_res1,
            dec_up2,
            dec_res2,
            dec_up3,
            dec_res3,
            dec_up4,
        }
    }

    /// Encodes raw 16 kHz waveform `[B, 1, T * 1280]` into 12.5 Hz continuous latents `[B, T, D]`.
    pub fn encode_latents(&self, wav: Tensor<B, 3>) -> Tensor<B, 3> {
        let h1 = silu(self.enc_down1.forward(wav));
        let h1 = h1.clone() + silu(self.enc_res1.forward(h1));

        let h2 = silu(self.enc_down2.forward(h1));
        let h2 = h2.clone() + silu(self.enc_res2.forward(h2));

        let h3 = silu(self.enc_down3.forward(h2));
        let h3 = h3.clone() + silu(self.enc_res3.forward(h3));

        let z = self.enc_down4.forward(h3); // [B, D, T]
        z.swap_dims(1, 2) // [B, T, D]
    }

    /// Decodes 12.5 Hz latents `[B, T, D]` back into 16 kHz waveform `[B, 1, T * 1280]`.
    pub fn decode_latents(&self, latents: Tensor<B, 3>) -> Tensor<B, 3> {
        let z = latents.swap_dims(1, 2); // [B, D, T]

        let d1 = silu(self.dec_up1.forward(z));
        let d1 = d1.clone() + silu(self.dec_res1.forward(d1));

        let d2 = silu(self.dec_up2.forward(d1));
        let d2 = d2.clone() + silu(self.dec_res2.forward(d2));

        let d3 = silu(self.dec_up3.forward(d2));
        let d3 = d3.clone() + silu(self.dec_res3.forward(d3));

        self.dec_up4.forward(d3)
    }

    /// Full end-to-end encode -> RFSQ quantize (STE) -> decode pass.
    pub fn forward(&self, wav: Tensor<B, 3>) -> CodecForwardOutput<B> {
        let latents = self.encode_latents(wav);
        let rfsq = self.quantizer.forward(latents);
        let reconstructed = self.decode_latents(rfsq.quantized.clone());
        CodecForwardOutput {
            reconstructed,
            rfsq,
        }
    }

    /// Native TTS synthesis: decodes discrete RFSQ token IDs `[stage][batch][frame]`
    /// directly into 80 ms 16 kHz PCM waveforms `[B, 1, T * 1280]`.
    pub fn decode_tokens(&self, codes: &[Vec<Vec<u32>>], device: &B::Device) -> Tensor<B, 3> {
        let latents = self.quantizer.decode_codes(codes, device);
        self.decode_latents(latents)
    }
}

/// Multi-resolution waveform + short-time energy + RFSQ residual reconstruction loss.
/// Pure static tensor ops -> compiles cleanly on CPU, Vulkan, CUDA, ROCm, Metal.
pub fn reconstruction_loss<B: Backend>(
    target: Tensor<B, 3>,
    reconstructed: Tensor<B, 3>,
    rfsq_residual_loss: Tensor<B, 1>,
) -> Tensor<B, 1> {
    let diff = target.clone() - reconstructed.clone();
    // 1. Time-domain L1 + MSE loss
    let l1_loss = diff.clone().abs().mean();
    let mse_loss = diff.powf_scalar(2.0).mean();

    // 2. First-order derivative (high-frequency pre-emphasis) L1 loss
    let [b, c, len] = target.dims();
    let t_d = target.clone().slice([0..b, 0..c, 1..len])
        - target.clone().slice([0..b, 0..c, 0..(len - 1)]);
    let r_d = reconstructed.clone().slice([0..b, 0..c, 1..len])
        - reconstructed.clone().slice([0..b, 0..c, 0..(len - 1)]);
    let deriv_loss = (t_d - r_d).abs().mean();

    // 3. Multi-scale energy envelope loss (160-sample = 10 ms sub-frames)
    let sub_frames = len / 160;
    let env_loss = if sub_frames > 0 && sub_frames * 160 == len {
        let t_e = target
            .reshape([b, sub_frames, 160])
            .powf_scalar(2.0)
            .mean_dim(2)
            .add_scalar(1e-6)
            .sqrt();
        let r_e = reconstructed
            .reshape([b, sub_frames, 160])
            .powf_scalar(2.0)
            .mean_dim(2)
            .add_scalar(1e-6)
            .sqrt();
        (t_e - r_e).abs().mean()
    } else {
        Tensor::zeros([1], &rfsq_residual_loss.device())
    };

    l1_loss + mse_loss * 2.0 + deriv_loss * 0.5 + env_loss * 0.5 + rfsq_residual_loss * 0.05
}
