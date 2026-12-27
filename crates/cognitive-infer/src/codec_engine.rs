//! Real-time 80 ms (`12.5 Hz`) pure-Rust streaming `RfsqAudioCodec` inference engine.
//!
//! Loads `codec.safetensors` + `codec_config.json` + `codec.blake3` and performs exact
//! single-frame (`1280` samples @ 16 kHz) encode -> `K` RFSQ discrete codes (native STT input)
//! and `K` RFSQ discrete codes -> `1280` PCM samples (native TTS output), matching Burn's
//! `RfsqAudioCodec` numerically to `< 1e-5` with sub-millisecond CPU latency.

use std::fs;
use std::path::Path;

use safetensors::tensor::{Dtype, SafeTensors};

use cognitive_codec::codec::FRAME_SAMPLES_16K;
use cognitive_codec::rfsq::{FSQ_DIM, FSQ_LEVELS, pack_fsq_coords, unpack_fsq_coords};
use cognitive_codec::AudioCodecConfig;
use cognitive_core::CoreError;

use crate::quant::{LinearLayer, QuantMode, WeightMatrix};

#[derive(Debug, Clone)]
struct Conv1dLayer {
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    /// `[out_ch, in_ch, kernel]`
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Conv1dLayer {
    /// Forward over `[in_ch, in_len]` -> `[out_ch, out_len]`.
    fn forward(&self, input: &[f32], in_len: usize) -> (Vec<f32>, usize) {
        let out_len = (in_len + 2 * self.padding - self.kernel) / self.stride + 1;
        let mut out = vec![0.0_f32; self.out_ch * out_len];
        for oc in 0..self.out_ch {
            let b = self.bias.as_ref().map_or(0.0, |bv| bv[oc]);
            let out_row = &mut out[oc * out_len..(oc + 1) * out_len];
            for (ot, dst) in out_row.iter_mut().enumerate() {
                let mut acc = b;
                let base_t = (ot * self.stride) as isize - self.padding as isize;
                for ic in 0..self.in_ch {
                    let w_off = (oc * self.in_ch + ic) * self.kernel;
                    let in_row = &input[ic * in_len..(ic + 1) * in_len];
                    for k in 0..self.kernel {
                        let it = base_t + k as isize;
                        if it >= 0 && (it as usize) < in_len {
                            acc += self.weight[w_off + k] * in_row[it as usize];
                        }
                    }
                }
                *dst = acc;
            }
        }
        (out, out_len)
    }
}

#[derive(Debug, Clone)]
struct ConvTranspose1dLayer {
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    /// `[in_ch, out_ch, kernel]`
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl ConvTranspose1dLayer {
    /// Forward over `[in_ch, in_len]` -> `[out_ch, (in_len - 1) * stride + kernel]`.
    fn forward(&self, input: &[f32], in_len: usize) -> (Vec<f32>, usize) {
        let out_len = (in_len - 1) * self.stride + self.kernel;
        let mut out = vec![0.0_f32; self.out_ch * out_len];
        if let Some(ref b) = self.bias {
            for oc in 0..self.out_ch {
                out[oc * out_len..(oc + 1) * out_len].fill(b[oc]);
            }
        }
        for ic in 0..self.in_ch {
            let in_row = &input[ic * in_len..(ic + 1) * in_len];
            for (it, &x) in in_row.iter().enumerate() {
                let base_o = it * self.stride;
                for oc in 0..self.out_ch {
                    let w_off = (ic * self.out_ch + oc) * self.kernel;
                    let out_row = &mut out[oc * out_len..(oc + 1) * out_len];
                    for k in 0..self.kernel {
                        out_row[base_o + k] += x * self.weight[w_off + k];
                    }
                }
            }
        }
        (out, out_len)
    }
}

#[derive(Debug, Clone)]
struct InferRfsqStage {
    in_proj: LinearLayer,
    out_proj: LinearLayer,
    /// Precomputed `sigmoid(scale)` of length `FSQ_DIM` (`4`).
    gain: [f32; FSQ_DIM],
}

/// Real-time pure-Rust streaming 80 ms (`12.5 Hz`) `RfsqAudioCodec` engine.
pub struct StreamingCodecEngine {
    cfg: AudioCodecConfig,
    enc_down1: Conv1dLayer,
    enc_res1: Conv1dLayer,
    enc_down2: Conv1dLayer,
    enc_res2: Conv1dLayer,
    enc_down3: Conv1dLayer,
    enc_res3: Conv1dLayer,
    enc_down4: Conv1dLayer,
    stages: Vec<InferRfsqStage>,
    dec_up1: ConvTranspose1dLayer,
    dec_res1: Conv1dLayer,
    dec_up2: ConvTranspose1dLayer,
    dec_res2: Conv1dLayer,
    dec_up3: ConvTranspose1dLayer,
    dec_res3: Conv1dLayer,
    dec_up4: ConvTranspose1dLayer,
}

impl StreamingCodecEngine {
    /// Loads and BLAKE3-verifies `RfsqAudioCodec` from `dir` (`codec.safetensors`, `codec_config.json`, `codec.blake3`).
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, CoreError> {
        let dir = dir.as_ref();
        let st_bytes = fs::read(dir.join("codec.safetensors"))
            .map_err(|e| CoreError::Io(format!("read codec.safetensors failed: {e}")))?;
        let cfg_json = fs::read_to_string(dir.join("codec_config.json"))
            .map_err(|e| CoreError::Io(format!("read codec_config.json failed: {e}")))?;
        let stored_hex = fs::read_to_string(dir.join("codec.blake3"))
            .map_err(|e| CoreError::Io(format!("read codec.blake3 failed: {e}")))?;

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"consider::codec-safetensors-v1");
        hasher.update(cfg_json.as_bytes());
        hasher.update(&st_bytes);
        let computed_hex = hasher.finalize().to_hex().to_string();
        if computed_hex != stored_hex.trim() {
            return Err(CoreError::ChecksumMismatch(
                "codec.safetensors BLAKE3 integrity verification failed".into(),
            ));
        }

        let cfg: AudioCodecConfig = serde_json::from_str(&cfg_json)
            .map_err(|e| CoreError::InvalidData(format!("invalid codec_config.json: {e}")))?;
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| CoreError::InvalidData(format!("invalid safetensors: {e}")))?;

        let enc_down1 = read_conv1d(&st, "enc_down1", 4, 0)?;
        let enc_res1 = read_conv1d(&st, "enc_res1", 1, 3)?;
        let enc_down2 = read_conv1d(&st, "enc_down2", 5, 0)?;
        let enc_res2 = read_conv1d(&st, "enc_res2", 1, 3)?;
        let enc_down3 = read_conv1d(&st, "enc_down3", 8, 0)?;
        let enc_res3 = read_conv1d(&st, "enc_res3", 1, 3)?;
        let enc_down4 = read_conv1d(&st, "enc_down4", 8, 0)?;

        let mut stages = Vec::with_capacity(cfg.num_rfsq_stages);
        for idx in 0..cfg.num_rfsq_stages {
            let in_proj = read_linear_fp32(&st, &format!("rfsq.s{idx}.in_proj"))?;
            let out_proj = read_linear_fp32(&st, &format!("rfsq.s{idx}.out_proj"))?;
            let (_, scale_raw) = read_f32(&st, &format!("rfsq.s{idx}.scale"))?;
            if scale_raw.len() != FSQ_DIM {
                return Err(CoreError::DimensionMismatch {
                    expected: FSQ_DIM,
                    actual: scale_raw.len(),
                    context: "StreamingCodecEngine::load rfsq scale",
                });
            }
            let mut gain = [0.0_f32; FSQ_DIM];
            for i in 0..FSQ_DIM {
                gain[i] = sigmoid_scalar(scale_raw[i]);
            }
            stages.push(InferRfsqStage {
                in_proj,
                out_proj,
                gain,
            });
        }

        let dec_up1 = read_conv_t1d(&st, "dec_up1", 8)?;
        let dec_res1 = read_conv1d(&st, "dec_res1", 1, 3)?;
        let dec_up2 = read_conv_t1d(&st, "dec_up2", 8)?;
        let dec_res2 = read_conv1d(&st, "dec_res2", 1, 3)?;
        let dec_up3 = read_conv_t1d(&st, "dec_up3", 5)?;
        let dec_res3 = read_conv1d(&st, "dec_res3", 1, 3)?;
        let dec_up4 = read_conv_t1d(&st, "dec_up4", 4)?;

        Ok(Self {
            cfg,
            enc_down1,
            enc_res1,
            enc_down2,
            enc_res2,
            enc_down3,
            enc_res3,
            enc_down4,
            stages,
            dec_up1,
            dec_res1,
            dec_up2,
            dec_res2,
            dec_up3,
            dec_res3,
            dec_up4,
        })
    }

    #[must_use]
    pub fn config(&self) -> &AudioCodecConfig {
        &self.cfg
    }

    /// Encodes one 80 ms (`1280`-sample @ 16 kHz) mono PCM frame into `K` discrete RFSQ codes
    /// plus the quantized continuous latent `[latent_dim]`.
    pub fn encode_frame_16k(&self, pcm_1280: &[f32]) -> Result<(Vec<u32>, Vec<f32>), CoreError> {
        if pcm_1280.len() != FRAME_SAMPLES_16K {
            return Err(CoreError::DimensionMismatch {
                expected: FRAME_SAMPLES_16K,
                actual: pcm_1280.len(),
                context: "StreamingCodecEngine::encode_frame_16k",
            });
        }
        // Encoder stack: [1, 1280] -> [c1, 320] -> [c2, 64] -> [c3, 8] -> [D, 1]
        let (mut h1, l1) = self.enc_down1.forward(pcm_1280, FRAME_SAMPLES_16K);
        apply_silu(&mut h1);
        let (mut r1, _) = self.enc_res1.forward(&h1, l1);
        apply_silu(&mut r1);
        add_in_place(&mut h1, &r1);

        let (mut h2, l2) = self.enc_down2.forward(&h1, l1);
        apply_silu(&mut h2);
        let (mut r2, _) = self.enc_res2.forward(&h2, l2);
        apply_silu(&mut r2);
        add_in_place(&mut h2, &r2);

        let (mut h3, l3) = self.enc_down3.forward(&h2, l2);
        apply_silu(&mut h3);
        let (mut r3, _) = self.enc_res3.forward(&h3, l3);
        apply_silu(&mut r3);
        add_in_place(&mut h3, &r3);

        let (z_raw, _) = self.enc_down4.forward(&h3, l3); // [D, 1]

        // Multi-stage RFSQ quantization (matches `RfsqQuantizer::forward` bit-for-bit)
        let mut residual: Vec<f32> = z_raw.iter().map(|&v| v.tanh()).collect();
        let mut quantized = vec![0.0_f32; residual.len()];
        let mut codes = Vec::with_capacity(self.stages.len());

        let half = [
            (FSQ_LEVELS[0] as f32 - 1.0) * 0.5,
            (FSQ_LEVELS[1] as f32 - 1.0) * 0.5,
            (FSQ_LEVELS[2] as f32 - 1.0) * 0.5,
            (FSQ_LEVELS[3] as f32 - 1.0) * 0.5,
        ];

        for (stage_idx, stage) in self.stages.iter().enumerate() {
            let stage_factor = 0.6_f32.powi(stage_idx as i32);
            let inv_factor = 1.0_f32 / stage_factor;
            let rescaled: Vec<f32> = residual.iter().map(|&v| v * inv_factor).collect();
            let z = stage.in_proj.forward(&rescaled);

            let mut coords = [0_u32; FSQ_DIM];
            let mut q_norm = [0.0_f32; FSQ_DIM];
            for d in 0..FSQ_DIM {
                let bounded = z[d].tanh() * half[d];
                let rounded = bounded.round();
                let shifted = rounded + half[d];
                let max_idx = (FSQ_LEVELS[d] - 1) as f32;
                coords[d] = shifted.round().clamp(0.0, max_idx) as u32;
                q_norm[d] = (rounded / half[d]) * stage.gain[d];
            }
            codes.push(pack_fsq_coords(coords[0], coords[1], coords[2], coords[3]));

            let mut delta = stage.out_proj.forward(&q_norm);
            for v in &mut delta {
                *v *= stage_factor;
            }
            for i in 0..quantized.len() {
                quantized[i] += delta[i];
                residual[i] -= delta[i];
            }
        }

        Ok((codes, quantized))
    }

    /// Native 80 ms TTS synthesis: decodes `K` discrete RFSQ codes directly into `1280` mono
    /// 16 kHz PCM samples. If fewer than `num_rfsq_stages` codes are supplied (e.g. `K=4` LM
    /// decoding into an `8`-stage codec), only the supplied leading stages are summed cleanly.
    pub fn decode_codes_16k(&self, codes: &[u32]) -> Result<Vec<f32>, CoreError> {
        if codes.is_empty() {
            return Err(CoreError::InvalidConfig(
                "decode_codes_16k requires at least one RFSQ code".into(),
            ));
        }
        let mut latent = vec![0.0_f32; self.cfg.latent_dim];
        for (stage_idx, (stage, &code)) in self.stages.iter().zip(codes.iter()).enumerate() {
            let stage_factor = 0.6_f32.powi(stage_idx as i32);
            let coords = unpack_fsq_coords(code);
            let mut q_norm = [0.0_f32; FSQ_DIM];
            for d in 0..FSQ_DIM {
                let half = (FSQ_LEVELS[d] as f32 - 1.0) * 0.5;
                q_norm[d] = ((coords[d] as f32 - half) / half) * stage.gain[d];
            }
            let delta = stage.out_proj.forward(&q_norm);
            for (dst, &v) in latent.iter_mut().zip(delta.iter()) {
                *dst += v * stage_factor;
            }
        }
        Ok(self.decode_latent_16k(&latent))
    }

    /// Decodes a single 12.5 Hz continuous latent `[latent_dim]` into `1280` mono 16 kHz PCM samples.
    #[must_use]
    pub fn decode_latent_16k(&self, latent: &[f32]) -> Vec<f32> {
        let (mut d1, l1) = self.dec_up1.forward(latent, 1);
        apply_silu(&mut d1);
        let (mut r1, _) = self.dec_res1.forward(&d1, l1);
        apply_silu(&mut r1);
        add_in_place(&mut d1, &r1);

        let (mut d2, l2) = self.dec_up2.forward(&d1, l1);
        apply_silu(&mut d2);
        let (mut r2, _) = self.dec_res2.forward(&d2, l2);
        apply_silu(&mut r2);
        add_in_place(&mut d2, &r2);

        let (mut d3, l3) = self.dec_up3.forward(&d2, l2);
        apply_silu(&mut d3);
        let (mut r3, _) = self.dec_res3.forward(&d3, l3);
        apply_silu(&mut r3);
        add_in_place(&mut d3, &r3);

        let (wav, _) = self.dec_up4.forward(&d3, l3);
        wav
    }
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

fn apply_silu(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = *x * sigmoid_scalar(*x);
    }
}

fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn read_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let view = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing tensor `{name}`: {e}")))?;
    if view.dtype() != Dtype::F32 {
        return Err(CoreError::InvalidData(format!(
            "tensor `{name}` expected F32"
        )));
    }
    let floats: Vec<f32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    Ok((view.shape().to_vec(), floats))
}

fn read_conv1d(
    st: &SafeTensors<'_>,
    prefix: &str,
    stride: usize,
    padding: usize,
) -> Result<Conv1dLayer, CoreError> {
    let (shape, weight) = read_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 3 {
        return Err(CoreError::InvalidData(format!(
            "expected 3D conv1d `{prefix}.weight`, got {shape:?}"
        )));
    }
    let bias_name = format!("{prefix}.bias");
    let bias = if st.tensor(&bias_name).is_ok() {
        Some(read_f32(st, &bias_name)?.1)
    } else {
        None
    };
    Ok(Conv1dLayer {
        out_ch: shape[0],
        in_ch: shape[1],
        kernel: shape[2],
        stride,
        padding,
        weight,
        bias,
    })
}

fn read_conv_t1d(
    st: &SafeTensors<'_>,
    prefix: &str,
    stride: usize,
) -> Result<ConvTranspose1dLayer, CoreError> {
    let (shape, weight) = read_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 3 {
        return Err(CoreError::InvalidData(format!(
            "expected 3D conv_transpose1d `{prefix}.weight`, got {shape:?}"
        )));
    }
    let bias_name = format!("{prefix}.bias");
    let bias = if st.tensor(&bias_name).is_ok() {
        Some(read_f32(st, &bias_name)?.1)
    } else {
        None
    };
    Ok(ConvTranspose1dLayer {
        in_ch: shape[0],
        out_ch: shape[1],
        kernel: shape[2],
        stride,
        weight,
        bias,
    })
}

fn read_linear_fp32(st: &SafeTensors<'_>, prefix: &str) -> Result<LinearLayer, CoreError> {
    let (shape, floats) = read_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!(
            "expected 2D linear `{prefix}.weight`, got {shape:?}"
        )));
    }
    let weight = WeightMatrix::from_burn_linear(&floats, shape[0], shape[1], QuantMode::Fp32)?;
    let bias_name = format!("{prefix}.bias");
    let bias = if st.tensor(&bias_name).is_ok() {
        Some(read_f32(st, &bias_name)?.1)
    } else {
        None
    };
    Ok(LinearLayer { weight, bias })
}
