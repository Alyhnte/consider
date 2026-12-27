//! Trainable 2-layer residual MLP `RuleOperator` (`Phi_theta`) with analytical backpropagation,
//! global L2 gradient clipping, and `BLAKE3`-verified binary weight checkpointing.

use std::fs;
use std::path::Path;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cognitive_core::{CoreError, RuleOperator};

const CHECKPOINT_MAGIC: &[u8; 8] = b"PHIW0001";

/// Trainable latent-space rule operator implementing `cognitive_core::RuleOperator`:
///
/// ```text
/// x      = [q_hat; memory_out; step_phase] in R^{2*dim + 1}
/// h      = tanh(W1 * x + b1)               in R^{hidden_dim}
/// delta  = W2 * h + b2                     in R^{dim}
/// out    = tanh(0.5 * (q_hat + memory_out) + delta)
/// ```
///
/// The residual skip path `0.5 * (q_hat + memory_out)` guarantees stable conditioning from step 0,
/// while `(W1, b1, W2, b2)` can be trained online or offline via `train_step`.
#[derive(Debug, Clone)]
pub struct TrainableRuleOperator {
    dim: usize,
    hidden_dim: usize,
    input_dim: usize,
    /// Row-major `(hidden_dim x input_dim)`.
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// Row-major `(dim x hidden_dim)`.
    w2: Vec<f32>,
    b2: Vec<f32>,
}

impl TrainableRuleOperator {
    /// Creates a Xavier-initialized trainable `Phi_theta` with residual stability.
    pub fn new(dim: usize, hidden_dim: usize, seed: u64) -> Result<Self, CoreError> {
        if dim == 0 || hidden_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "TrainableRuleOperator dim and hidden_dim must be > 0".into(),
            ));
        }
        let input_dim = 2 * dim + 1;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let scale1 = (1.0 / input_dim as f32).sqrt() * 0.5;
        let scale2 = (1.0 / hidden_dim as f32).sqrt() * 0.25;

        let w1 = (0..(hidden_dim * input_dim))
            .map(|_| rng.gen_range(-scale1..scale1))
            .collect();
        let b1 = vec![0.0_f32; hidden_dim];
        let w2 = (0..(dim * hidden_dim))
            .map(|_| rng.gen_range(-scale2..scale2))
            .collect();
        let b2 = vec![0.0_f32; dim];

        Ok(Self {
            dim,
            hidden_dim,
            input_dim,
            w1,
            b1,
            w2,
            b2,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn build_input(&self, q_hat: &[f32], memory_out: &[f32], step: usize) -> Vec<f32> {
        let mut x = Vec::with_capacity(self.input_dim);
        x.extend_from_slice(q_hat);
        x.extend_from_slice(memory_out);
        let step_phase = ((step as f32) / 8.0).clamp(0.0, 1.0);
        x.push(step_phase);
        x
    }

    fn forward_cache(&self, x: &[f32], q_hat: &[f32], memory_out: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut h = vec![0.0_f32; self.hidden_dim];
        for (i, h_i) in h.iter_mut().enumerate() {
            let row = &self.w1[i * self.input_dim..(i + 1) * self.input_dim];
            let mut sum = f64::from(self.b1[i]);
            for (&w, &xi) in row.iter().zip(x.iter()) {
                sum += f64::from(w) * f64::from(xi);
            }
            *h_i = (sum as f32).tanh();
        }

        let mut out = vec![0.0_f32; self.dim];
        for (o, out_o) in out.iter_mut().enumerate() {
            let row = &self.w2[o * self.hidden_dim..(o + 1) * self.hidden_dim];
            let mut delta = f64::from(self.b2[o]);
            for (&w, &hi) in row.iter().zip(h.iter()) {
                delta += f64::from(w) * f64::from(hi);
            }
            let skip = 0.5 * (f64::from(q_hat[o]) + f64::from(memory_out[o]));
            *out_o = ((skip + delta) as f32).tanh();
        }
        (h, out)
    }

    /// Performs one analytical SGD backpropagation step on MSE loss `mean((y - target)^2)`
    /// with global L2 gradient clipping `grad_clip`. Returns the pre-update MSE loss.
    pub fn train_step(
        &mut self,
        q_hat: &[f32],
        memory_out: &[f32],
        target: &[f32],
        step: usize,
        learning_rate: f32,
        grad_clip: f32,
    ) -> Result<f32, CoreError> {
        if q_hat.len() != self.dim || memory_out.len() != self.dim || target.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len().max(memory_out.len()).max(target.len()),
                context: "TrainableRuleOperator::train_step",
            });
        }
        if learning_rate <= 0.0 || grad_clip <= 0.0 {
            return Err(CoreError::InvalidConfig(
                "learning_rate and grad_clip must be > 0".into(),
            ));
        }

        let x = self.build_input(q_hat, memory_out, step);
        let (h, out) = self.forward_cache(&x, q_hat, memory_out);

        let inv_d = 1.0 / (self.dim as f32);
        let mut mse = 0.0_f32;
        let mut d_pre_out = vec![0.0_f32; self.dim];
        for o in 0..self.dim {
            let err = out[o] - target[o];
            mse += err * err * inv_d;
            let d_loss_dy = 2.0 * err * inv_d;
            let dtanh = 1.0 - out[o] * out[o];
            d_pre_out[o] = d_loss_dy * dtanh;
        }

        let mut g_w2 = vec![0.0_f32; self.w2.len()];
        let mut g_b2 = vec![0.0_f32; self.b2.len()];
        let mut d_h = vec![0.0_f32; self.hidden_dim];

        for o in 0..self.dim {
            let g = d_pre_out[o];
            g_b2[o] = g;
            let row_off = o * self.hidden_dim;
            for i in 0..self.hidden_dim {
                g_w2[row_off + i] = g * h[i];
                d_h[i] += self.w2[row_off + i] * g;
            }
        }

        let mut g_w1 = vec![0.0_f32; self.w1.len()];
        let mut g_b1 = vec![0.0_f32; self.b1.len()];
        for i in 0..self.hidden_dim {
            let d_pre_h = d_h[i] * (1.0 - h[i] * h[i]);
            g_b1[i] = d_pre_h;
            let row_off = i * self.input_dim;
            for j in 0..self.input_dim {
                g_w1[row_off + j] = d_pre_h * x[j];
            }
        }

        // Global L2 gradient clipping for stability.
        let grad_sq: f64 = g_w1
            .iter()
            .chain(g_b1.iter())
            .chain(g_w2.iter())
            .chain(g_b2.iter())
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let grad_norm = grad_sq.sqrt() as f32;
        let scale = if grad_norm > grad_clip {
            grad_clip / (grad_norm + 1e-8)
        } else {
            1.0
        };
        let eff_lr = learning_rate * scale;

        for (w, &g) in self.w1.iter_mut().zip(g_w1.iter()) {
            *w -= eff_lr * g;
        }
        for (b, &g) in self.b1.iter_mut().zip(g_b1.iter()) {
            *b -= eff_lr * g;
        }
        for (w, &g) in self.w2.iter_mut().zip(g_w2.iter()) {
            *w -= eff_lr * g;
        }
        for (b, &g) in self.b2.iter_mut().zip(g_b2.iter()) {
            *b -= eff_lr * g;
        }

        Ok(mse)
    }

    /// Saves weights to a tamper-evident `PHIW0001` binary file signed with `BLAKE3`.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), CoreError> {
        let mut bytes = Vec::with_capacity(
            8 + 16 + (self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()) * 4 + 32,
        );
        bytes.extend_from_slice(CHECKPOINT_MAGIC);
        bytes.extend_from_slice(&(self.dim as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.hidden_dim as u64).to_le_bytes());
        for &v in self
            .w1
            .iter()
            .chain(self.b1.iter())
            .chain(self.w2.iter())
            .chain(self.b2.iter())
        {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let hash = blake3::hash(&bytes);
        bytes.extend_from_slice(hash.as_bytes());

        fs::write(path, bytes).map_err(|e| CoreError::Io(format!("checkpoint write failed: {e}")))
    }

    /// Loads and verifies a `PHIW0001` binary weight checkpoint, rejecting any 1-bit tampering.
    pub fn load_checkpoint(path: &Path) -> Result<Self, CoreError> {
        let bytes =
            fs::read(path).map_err(|e| CoreError::Io(format!("checkpoint read failed: {e}")))?;
        if bytes.len() < 8 + 16 + 32 {
            return Err(CoreError::InvalidConfig("checkpoint file too short".into()));
        }
        let payload_len = bytes.len() - 32;
        let expected_hash = blake3::hash(&bytes[..payload_len]);
        if expected_hash.as_bytes() != &bytes[payload_len..] {
            return Err(CoreError::InvalidConfig(
                "checkpoint BLAKE3 integrity check failed".into(),
            ));
        }
        if &bytes[..8] != CHECKPOINT_MAGIC {
            return Err(CoreError::InvalidConfig(
                "invalid checkpoint magic header".into(),
            ));
        }
        let dim = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .map_err(|_| CoreError::InvalidConfig("corrupt dim header".into()))?,
        ) as usize;
        let hidden_dim = u64::from_le_bytes(
            bytes[16..24]
                .try_into()
                .map_err(|_| CoreError::InvalidConfig("corrupt hidden_dim header".into()))?,
        ) as usize;
        if dim == 0 || hidden_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "checkpoint dimensions must be > 0".into(),
            ));
        }
        let input_dim = 2 * dim + 1;
        let w1_len = hidden_dim * input_dim;
        let b1_len = hidden_dim;
        let w2_len = dim * hidden_dim;
        let b2_len = dim;
        let expected_floats = w1_len + b1_len + w2_len + b2_len;
        if 24 + expected_floats * 4 != payload_len {
            return Err(CoreError::InvalidConfig(
                "checkpoint payload length mismatch".into(),
            ));
        }

        let mut floats = Vec::with_capacity(expected_floats);
        for &chunk in bytes[24..payload_len].as_chunks::<4>().0 {
            let val = f32::from_le_bytes(chunk);
            if !val.is_finite() {
                return Err(CoreError::InvalidConfig(
                    "checkpoint contains non-finite weight".into(),
                ));
            }
            floats.push(val);
        }

        let mut cursor = 0;
        let w1 = floats[cursor..cursor + w1_len].to_vec();
        cursor += w1_len;
        let b1 = floats[cursor..cursor + b1_len].to_vec();
        cursor += b1_len;
        let w2 = floats[cursor..cursor + w2_len].to_vec();
        cursor += w2_len;
        let b2 = floats[cursor..cursor + b2_len].to_vec();

        Ok(Self {
            dim,
            hidden_dim,
            input_dim,
            w1,
            b1,
            w2,
            b2,
        })
    }
}

impl RuleOperator for TrainableRuleOperator {
    fn apply(&self, q_hat: &[f32], memory_out: &[f32], step: usize) -> Result<Vec<f32>, CoreError> {
        if q_hat.len() != self.dim || memory_out.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len().max(memory_out.len()),
                context: "TrainableRuleOperator::apply",
            });
        }
        let x = self.build_input(q_hat, memory_out, step);
        let (_, out) = self.forward_cache(&x, q_hat, memory_out);
        Ok(out)
    }
}
