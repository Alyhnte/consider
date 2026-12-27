//! Robust Residual Finite Scalar Quantization (`RFSQ`, 2026) with Straight-Through Estimator (STE)
//! and per-stage learnable residual scaling to prevent residual magnitude decay.
//!
//! Uses a fixed 4-D integer grid `[8, 5, 5, 5]` (`1000` implicit discrete codes per stage):
//! - Zero learned codebook lookup tables -> **zero codebook collapse**
//! - Pure static elementwise ops (`tanh`, `round`, `Linear`) -> runs natively on GPUs, TPUs, and NPUs.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::sigmoid;

/// Scalar FSQ latent dimension per stage.
pub const FSQ_DIM: usize = 4;
/// Grid levels `[8, 5, 5, 5]` -> `8 * 5 * 5 * 5 = 1000` discrete token IDs per stage.
pub const FSQ_LEVELS: [usize; FSQ_DIM] = [8, 5, 5, 5];
/// Implicit discrete vocabulary size per RFSQ stage.
pub const FSQ_VOCAB_SIZE: usize = 1000;

/// Single RFSQ stage with learnable residual scale (`gamma`) to combat residual magnitude decay.
#[derive(Module, Debug)]
pub struct RfsqStage<B: Backend> {
    pub in_proj: Linear<B>,
    pub out_proj: Linear<B>,
    /// Per-coordinate learnable scale `[FSQ_DIM]` preventing residual decay across stages.
    pub scale: Param<Tensor<B, 1>>,
}

impl<B: Backend> RfsqStage<B> {
    pub fn new(latent_dim: usize, device: &B::Device) -> Self {
        Self {
            in_proj: LinearConfig::new(latent_dim, FSQ_DIM).init(device),
            out_proj: LinearConfig::new(FSQ_DIM, latent_dim).init(device),
            scale: Param::from_tensor(Tensor::ones([FSQ_DIM], device)),
        }
    }

    /// Quantizes `residual: [B, T, latent_dim]` onto the fixed `[8, 5, 5, 5]` FSQ grid with STE.
    ///
    /// Uses a deterministic geometric inverse-scale `inv_stage_scale = 1 / 0.6^stage_idx`
    /// paired with a bounded learnable gain `sigmoid(scale)` so deeper RFSQ stages keep full
    /// grid utilization (solving residual magnitude decay) without dynamic `1/rms` feedback blow-up.
    pub fn forward(&self, residual: Tensor<B, 3>, stage_idx: usize) -> (Tensor<B, 3>, Vec<Vec<u32>>) {
        let [batch, frames, _] = residual.dims();
        let device = residual.device();
        let stage_factor = 0.6_f32.powi(stage_idx as i32);

        // Rescale deeper residuals back up onto the full FSQ dynamic range (RFSQ).
        let rescaled = residual * (1.0 / stage_factor);
        let gain = sigmoid(self.scale.val()).reshape([1, 1, FSQ_DIM]);
        let z = self.in_proj.forward(rescaled);

        // Bound each coordinate d into [-half_d, +half_d] via tanh and round with STE.
        let half = Tensor::<B, 1>::from_floats(
            [
                (FSQ_LEVELS[0] as f32 - 1.0) * 0.5,
                (FSQ_LEVELS[1] as f32 - 1.0) * 0.5,
                (FSQ_LEVELS[2] as f32 - 1.0) * 0.5,
                (FSQ_LEVELS[3] as f32 - 1.0) * 0.5,
            ],
            &device,
        )
        .reshape([1, 1, FSQ_DIM]);

        let bounded = z.tanh() * half.clone();
        // Straight-Through Estimator: forward uses rounded grid, backward flows straight through `bounded`.
        let rounded = bounded.clone().round();
        let q_ste = bounded.clone() + (rounded.clone() - bounded).detach();

        // Extract discrete mixed-radix indices in 0..1000 from `rounded + half`.
        let shifted = rounded + half.clone();
        let flat_vals: Vec<f32> = shifted
            .into_data()
            .convert::<f32>()
            .into_vec()
            .unwrap_or_default();

        let mut indices = vec![vec![0_u32; frames]; batch];
        for (b, row) in indices.iter_mut().enumerate() {
            for (t, cell) in row.iter_mut().enumerate() {
                let off = (b * frames + t) * FSQ_DIM;
                let c0 = clamp_coord(flat_vals[off], FSQ_LEVELS[0]);
                let c1 = clamp_coord(flat_vals[off + 1], FSQ_LEVELS[1]);
                let c2 = clamp_coord(flat_vals[off + 2], FSQ_LEVELS[2]);
                let c3 = clamp_coord(flat_vals[off + 3], FSQ_LEVELS[3]);
                *cell = pack_fsq_coords(c0, c1, c2, c3);
            }
        }

        // Map quantized grid back into [-1, 1], apply bounded learnable gain & stage scale.
        let q_norm = (q_ste / half) * gain;
        let delta = self.out_proj.forward(q_norm) * stage_factor;
        (delta, indices)
    }

    /// Decodes discrete token IDs `[B][T]` (each in `0..1000`) directly into latent space
    /// without running the encoder (used for native TTS synthesis!).
    pub fn decode_indices(
        &self,
        indices: &[Vec<u32>],
        stage_idx: usize,
        device: &B::Device,
    ) -> Tensor<B, 3> {
        let batch = indices.len();
        let frames = indices.first().map_or(0, Vec::len);
        let stage_factor = 0.6_f32.powi(stage_idx as i32);
        let mut flat = Vec::with_capacity(batch * frames * FSQ_DIM);
        for row in indices {
            for &code in row {
                let [c0, c1, c2, c3] = unpack_fsq_coords(code);
                flat.push(coord_to_unit(c0, FSQ_LEVELS[0]));
                flat.push(coord_to_unit(c1, FSQ_LEVELS[1]));
                flat.push(coord_to_unit(c2, FSQ_LEVELS[2]));
                flat.push(coord_to_unit(c3, FSQ_LEVELS[3]));
            }
        }
        let gain = sigmoid(self.scale.val()).reshape([1, 1, FSQ_DIM]);
        let q_norm = Tensor::<B, 1>::from_floats(flat.as_slice(), device)
            .reshape([batch, frames, FSQ_DIM])
            * gain;
        self.out_proj.forward(q_norm) * stage_factor
    }
}

/// Output of multi-stage RFSQ quantization.
pub struct RfsqOutput<B: Backend> {
    /// Reconstructed continuous latent `[B, T, latent_dim]` (with STE gradient path).
    pub quantized: Tensor<B, 3>,
    /// Discrete token IDs `[stage][batch][frame]`, each in `0..FSQ_VOCAB_SIZE`.
    pub codes: Vec<Vec<Vec<u32>>>,
    /// Auxiliary residual energy loss encouraging crisp stage-by-stage compression.
    pub residual_loss: Tensor<B, 1>,
}

/// Multi-stage Robust Residual Finite Scalar Quantizer (`K` stages × `1000` codes/stage).
#[derive(Module, Debug)]
pub struct RfsqQuantizer<B: Backend> {
    pub stages: Vec<RfsqStage<B>>,
}

impl<B: Backend> RfsqQuantizer<B> {
    pub fn new(latent_dim: usize, num_stages: usize, device: &B::Device) -> Self {
        let stages = (0..num_stages.max(1))
            .map(|_| RfsqStage::new(latent_dim, device))
            .collect();
        Self { stages }
    }

    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    /// Quantizes `[B, T, latent_dim]` across `K` residual FSQ stages.
    pub fn forward(&self, latents: Tensor<B, 3>) -> RfsqOutput<B> {
        // Bound encoder latents smoothly into (-1, 1) once so residual scaling is strictly well-conditioned.
        let bounded_in = latents.tanh();
        let mut residual = bounded_in.clone();
        let mut quantized = Tensor::zeros_like(&bounded_in);
        let mut codes = Vec::with_capacity(self.stages.len());

        for (stage_idx, stage) in self.stages.iter().enumerate() {
            let (delta, stage_codes) = stage.forward(residual.clone(), stage_idx);
            quantized = quantized + delta.clone();
            residual = residual - delta;
            codes.push(stage_codes);
        }

        let res_diff = bounded_in.detach() - quantized.clone();
        let residual_loss = (res_diff.clone() * res_diff).mean();

        RfsqOutput {
            quantized,
            codes,
            residual_loss,
        }
    }

    /// Reconstructs `[B, T, latent_dim]` purely from discrete token IDs `[stage][batch][frame]`.
    pub fn decode_codes(&self, codes: &[Vec<Vec<u32>>], device: &B::Device) -> Tensor<B, 3> {
        let mut acc: Option<Tensor<B, 3>> = None;
        for (stage_idx, (stage, stage_codes)) in
            self.stages.iter().zip(codes.iter()).enumerate()
        {
            let delta = stage.decode_indices(stage_codes, stage_idx, device);
            acc = Some(match acc {
                Some(prev) => prev + delta,
                None => delta,
            });
        }
        acc.expect("RfsqQuantizer must have at least one stage")
    }
}

fn clamp_coord(v: f32, levels: usize) -> u32 {
    let max_idx = (levels - 1) as f32;
    v.round().clamp(0.0, max_idx) as u32
}

/// Packs 4 FSQ grid coordinates `(c0, c1, c2, c3)` into a discrete token ID in `0..1000`.
#[must_use]
pub fn pack_fsq_coords(c0: u32, c1: u32, c2: u32, c3: u32) -> u32 {
    let l0 = FSQ_LEVELS[0] as u32;
    let l1 = FSQ_LEVELS[1] as u32;
    let l2 = FSQ_LEVELS[2] as u32;
    c0 + c1 * l0 + c2 * (l0 * l1) + c3 * (l0 * l1 * l2)
}

/// Unpacks a discrete token ID in `0..1000` back into 4 FSQ grid coordinates.
#[must_use]
pub fn unpack_fsq_coords(code: u32) -> [u32; FSQ_DIM] {
    let l0 = FSQ_LEVELS[0] as u32;
    let l1 = FSQ_LEVELS[1] as u32;
    let l2 = FSQ_LEVELS[2] as u32;
    let l3 = FSQ_LEVELS[3] as u32;
    let clamped = code % (l0 * l1 * l2 * l3);
    let c0 = clamped % l0;
    let r1 = clamped / l0;
    let c1 = r1 % l1;
    let r2 = r1 / l1;
    let c2 = r2 % l2;
    let c3 = r2 / l2;
    [c0, c1, c2, c3]
}

fn coord_to_unit(c: u32, levels: usize) -> f32 {
    let half = (levels as f32 - 1.0) * 0.5;
    (c as f32 - half) / half
}
