//! Per-output-channel symmetric `INT8` (W8A32) and `FP32` linear operators for
//! low-latency 80 ms real-time inference on any CPU or edge host.
//!
//! Burn stores `Linear.weight` in `[in_dim, out_dim]` layout inside `model.safetensors`.
//! At load time we transpose into cache-friendly row-major `[out_dim, in_dim]` so each
//! output neuron is a contiguous SIMD-friendly dot product.

use cognitive_core::CoreError;

/// Runtime weight precision mode for `OmniLmEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantMode {
    /// Exact single-precision floating-point weights (matches Burn / ONNX to `< 1e-5`).
    #[default]
    Fp32,
    /// Per-output-channel symmetric `INT8` weights with `FP32` dequant scales (~3.8x smaller).
    Int8,
}

/// Footprint report comparing FP32 vs active quantized weight storage.
#[derive(Debug, Clone, Copy, Default)]
pub struct QuantStats {
    pub fp32_bytes: usize,
    pub active_bytes: usize,
    pub num_matrices: usize,
}

impl QuantStats {
    #[must_use]
    pub fn compression_ratio(&self) -> f32 {
        if self.active_bytes == 0 {
            return 1.0;
        }
        (self.fp32_bytes as f32) / (self.active_bytes as f32)
    }
}

/// Row-major `[out_dim, in_dim]` linear weight matrix in either `FP32` or `INT8` format.
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    Fp32 {
        out_dim: usize,
        in_dim: usize,
        /// Contiguous `[out_dim, in_dim]` row-major floats.
        data: Vec<f32>,
    },
    Int8 {
        out_dim: usize,
        in_dim: usize,
        /// Contiguous `[out_dim, in_dim]` signed 8-bit weights.
        data: Vec<i8>,
        /// Per-output-channel symmetric dequantization scale (`max_abs / 127.0`).
        scales: Vec<f32>,
    },
}

impl WeightMatrix {
    /// Builds a row-major `[out_dim, in_dim]` matrix from Burn's `[in_dim, out_dim]` tensor.
    pub fn from_burn_linear(
        burn_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
        mode: QuantMode,
    ) -> Result<Self, CoreError> {
        let expected = in_dim.saturating_mul(out_dim);
        if burn_weights.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: burn_weights.len(),
                context: "WeightMatrix::from_burn_linear",
            });
        }
        let mut row_major = vec![0.0_f32; expected];
        for i in 0..in_dim {
            let src_row = &burn_weights[i * out_dim..(i + 1) * out_dim];
            for o in 0..out_dim {
                row_major[o * in_dim + i] = src_row[o];
            }
        }
        Ok(Self::from_row_major(row_major, out_dim, in_dim, mode))
    }

    /// Builds a `WeightMatrix` from an already row-major `[out_dim, in_dim]` slice.
    #[must_use]
    pub fn from_row_major(
        row_major: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
        mode: QuantMode,
    ) -> Self {
        match mode {
            QuantMode::Fp32 => Self::Fp32 {
                out_dim,
                in_dim,
                data: row_major,
            },
            QuantMode::Int8 => {
                let mut data = Vec::with_capacity(row_major.len());
                let mut scales = Vec::with_capacity(out_dim);
                for o in 0..out_dim {
                    let row = &row_major[o * in_dim..(o + 1) * in_dim];
                    let max_abs = row.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
                    let scale = if max_abs > 1e-12 {
                        max_abs / 127.0
                    } else {
                        1.0
                    };
                    let inv_scale = 1.0 / scale;
                    scales.push(scale);
                    for &w in row {
                        let q = (w * inv_scale).round().clamp(-127.0, 127.0) as i8;
                        data.push(q);
                    }
                }
                Self::Int8 {
                    out_dim,
                    in_dim,
                    data,
                    scales,
                }
            }
        }
    }

    #[must_use]
    pub fn in_dim(&self) -> usize {
        match self {
            Self::Fp32 { in_dim, .. } | Self::Int8 { in_dim, .. } => *in_dim,
        }
    }

    #[must_use]
    pub fn out_dim(&self) -> usize {
        match self {
            Self::Fp32 { out_dim, .. } | Self::Int8 { out_dim, .. } => *out_dim,
        }
    }

    #[must_use]
    pub fn fp32_bytes(&self) -> usize {
        self.in_dim() * self.out_dim() * std::mem::size_of::<f32>()
    }

    #[must_use]
    pub fn active_bytes(&self) -> usize {
        match self {
            Self::Fp32 { data, .. } => data.len() * std::mem::size_of::<f32>(),
            Self::Int8 { data, scales, .. } => {
                data.len() + scales.len() * std::mem::size_of::<f32>()
            }
        }
    }

    /// Computes `out[o] = dot(W[o, :], x) + bias[o]` directly into a pre-allocated buffer.
    #[inline]
    pub fn matvec_into(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim());
        debug_assert_eq!(out.len(), self.out_dim());
        match self {
            Self::Fp32 {
                out_dim,
                in_dim,
                data,
            } => {
                for (o, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let row = &data[o * *in_dim..(o + 1) * *in_dim];
                    let mut acc = 0.0_f32;
                    for (&w, &xv) in row.iter().zip(x.iter()) {
                        acc += w * xv;
                    }
                    if let Some(b) = bias {
                        acc += b[o];
                    }
                    *dst = acc;
                }
            }
            Self::Int8 {
                out_dim,
                in_dim,
                data,
                scales,
            } => {
                for (o, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let row = &data[o * *in_dim..(o + 1) * *in_dim];
                    let mut acc = 0.0_f32;
                    for (&q, &xv) in row.iter().zip(x.iter()) {
                        acc += f32::from(q) * xv;
                    }
                    acc *= scales[o];
                    if let Some(b) = bias {
                        acc += b[o];
                    }
                    *dst = acc;
                }
            }
        }
    }

    /// Allocates and returns `W @ x + bias`.
    #[must_use]
    pub fn matvec(&self, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim()];
        self.matvec_into(x, bias, &mut out);
        out
    }
}

/// Linear layer wrapper storing `WeightMatrix` + optional `bias`.
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub weight: WeightMatrix,
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    #[inline]
    pub fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        self.weight.matvec_into(x, self.bias.as_deref(), out);
    }

    #[must_use]
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        self.weight.matvec(x, self.bias.as_deref())
    }
}

/// Embedding table stored row-major `[vocab_size, dim]`.
#[derive(Debug, Clone)]
pub struct EmbeddingTable {
    pub vocab_size: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl EmbeddingTable {
    pub fn new(vocab_size: usize, dim: usize, data: Vec<f32>) -> Result<Self, CoreError> {
        let expected = vocab_size.saturating_mul(dim);
        if data.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "EmbeddingTable::new",
            });
        }
        Ok(Self {
            vocab_size,
            dim,
            data,
        })
    }

    /// Clamps out-of-range IDs safely to the final valid index and returns the slice `[dim]`.
    #[inline]
    #[must_use]
    pub fn lookup(&self, id: u32) -> &[f32] {
        let idx = (id as usize).min(self.vocab_size.saturating_sub(1));
        &self.data[idx * self.dim..(idx + 1) * self.dim]
    }

    /// Accumulates `dst[i] += embedding[id][i]`.
    #[inline]
    pub fn add_into(&self, id: u32, dst: &mut [f32]) {
        let row = self.lookup(id);
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d += v;
        }
    }
}
