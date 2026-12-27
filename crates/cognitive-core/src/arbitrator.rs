use crate::error::CoreError;
use crate::math::{DenseMatrix, SinkhornKnopp, dot, normalize_unit, sigmoid};

/// Selected execution mode from the KAIST reliability arbitrator (Stage 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeMode {
    /// `mod_t = 0`: single-step fast path without invoking `Phi_theta`.
    FastPath = 0,
    /// `mod_t = 1`: iterative mHC rule loop invoking `Phi_theta`.
    RuleLoop = 1,
}

/// KAIST reliability arbitrator deciding between single-step fast retrieval and iterative rule computation.
///
/// `R_fast(x_hat) = (1 - H_tilde(p_0)) * (1 - iota(x_hat)) * max(rho(x_hat), g_0)`
/// `mod_t = I(R_fast(x_hat) < tau_arbitrator)`
#[derive(Debug, Clone, Copy)]
pub struct ReliabilityArbitrator {
    pub tau_arbitrator: f32,
}

impl Default for ReliabilityArbitrator {
    fn default() -> Self {
        Self {
            tau_arbitrator: 0.55,
        }
    }
}

impl ReliabilityArbitrator {
    pub fn new(tau_arbitrator: f32) -> Result<Self, CoreError> {
        if !(0.0..=1.0).contains(&tau_arbitrator) {
            return Err(CoreError::InvalidConfig(format!(
                "tau_arbitrator must be in [0, 1], got {tau_arbitrator}"
            )));
        }
        Ok(Self { tau_arbitrator })
    }

    /// Computes `(R_fast, ComputeMode)`.
    #[must_use]
    pub fn decide(
        &self,
        max_similarity_rho: f32,
        gate_engram_g0: f32,
        entropy_norm: f32,
        veto_intensity_iota: f32,
    ) -> (f32, ComputeMode) {
        let confidence = (1.0 - entropy_norm.clamp(0.0, 1.0))
            * (1.0 - veto_intensity_iota.clamp(0.0, 1.0))
            * max_similarity_rho.max(gate_engram_g0).max(0.0);
        let mode = if confidence < self.tau_arbitrator {
            ComputeMode::RuleLoop
        } else {
            ComputeMode::FastPath
        };
        (confidence, mode)
    }
}

/// Iterative latent-space rule operator `Phi_theta(q^{(s)}, m^{(s)})`.
pub trait RuleOperator: Send + Sync {
    fn apply(&self, q_hat: &[f32], memory_out: &[f32], step: usize) -> Result<Vec<f32>, CoreError>;
}

/// Default lightweight `Phi_theta` combining query and memory readout via a bounded nonlinearity.
#[derive(Debug, Clone)]
pub struct DefaultRuleOperator {
    dim: usize,
    w_q: DenseMatrix,
    w_m: DenseMatrix,
}

impl DefaultRuleOperator {
    #[must_use]
    pub fn new(dim: usize) -> Self {
        // Initialize with scaled identity maps so latent updates remain well-conditioned.
        let mut w_q = DenseMatrix::zeros(dim, dim);
        let mut w_m = DenseMatrix::zeros(dim, dim);
        for i in 0..dim {
            w_q.set(i, i, 0.5);
            w_m.set(i, i, 0.5);
        }
        Self { dim, w_q, w_m }
    }

    pub fn from_weights(w_q: DenseMatrix, w_m: DenseMatrix) -> Result<Self, CoreError> {
        let dim = w_q.rows();
        if w_q.cols() != dim || w_m.rows() != dim || w_m.cols() != dim {
            return Err(CoreError::DimensionMismatch {
                expected: dim,
                actual: w_m.rows(),
                context: "DefaultRuleOperator::from_weights",
            });
        }
        Ok(Self { dim, w_q, w_m })
    }
}

impl RuleOperator for DefaultRuleOperator {
    fn apply(&self, q_hat: &[f32], memory_out: &[f32], _step: usize) -> Result<Vec<f32>, CoreError> {
        if q_hat.len() != self.dim || memory_out.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len().max(memory_out.len()),
                context: "DefaultRuleOperator::apply",
            });
        }
        let pq = self.w_q.matvec(q_hat)?;
        let pm = self.w_m.matvec(memory_out)?;
        Ok(pq
            .into_iter()
            .zip(pm)
            .map(|(a, b)| (a + b).tanh())
            .collect())
    }
}

/// Configuration for the `M`-stream mHC working memory and iterative rule loop.
#[derive(Debug, Clone)]
pub struct MhcConfig {
    /// Parallel residual streams `M` (spec default: 4).
    pub num_streams: usize,
    /// Maximum iterative rule steps `L_max`.
    pub l_max: usize,
    /// Halting gate threshold `tau_halt in (0, 1]`.
    pub tau_halt: f32,
    /// Initial halt bias `b_z`.
    pub b_halt: f32,
}

impl Default for MhcConfig {
    fn default() -> Self {
        Self {
            num_streams: 4,
            l_max: 4,
            tau_halt: 0.8,
            b_halt: 0.0,
        }
    }
}

/// `M`-stream mHC working memory `X_t in R^{M x d}` with Sinkhorn-Knopp doubly stochastic
/// residual mixing `H_res in B_M`.
#[derive(Debug, Clone)]
pub struct MhcWorkingMemory {
    num_streams: usize,
    dim: usize,
    state: DenseMatrix,
    sinkhorn: SinkhornKnopp,
    /// Raw logits `tilde_H_res^{(0)}` for fast-path residual mixing.
    h_res_fast_logits: DenseMatrix,
    /// Fast-path post-injection weights `H_post^{(0)} in R^{1 x M}`.
    h_post_fast: Vec<f32>,
    /// Raw logits `tilde_H_res` for rule-loop residual mixing.
    h_res_loop_logits: DenseMatrix,
    /// Rule-loop pre-readout stream weights `H_pre in R^{1 x M}`.
    h_pre_loop: Vec<f32>,
    /// Rule-loop post-injection weights `H_post in R^{1 x M}`.
    h_post_loop: Vec<f32>,
    /// Halting gate parameters `w_z, b_z, tau_halt`.
    w_halt: Vec<f32>,
    b_halt: f32,
    tau_halt: f32,
    /// Final readout projection `W_out in R^{d x d}`.
    w_out: DenseMatrix,
    l_max: usize,
}

impl MhcWorkingMemory {
    pub fn new(dim: usize, config: MhcConfig) -> Result<Self, CoreError> {
        if dim == 0 || config.num_streams == 0 || config.l_max == 0 {
            return Err(CoreError::InvalidConfig(
                "MhcWorkingMemory dim, num_streams, and l_max must be > 0".to_string(),
            ));
        }
        let m = config.num_streams;
        // Initialize logits slightly diagonal-dominant so streams preserve identity while mixing cleanly.
        let mut diag_logits = DenseMatrix::zeros(m, m);
        for i in 0..m {
            diag_logits.set(i, i, 2.0);
        }
        let uniform = vec![1.0 / (m as f32); m];

        Ok(Self {
            num_streams: m,
            dim,
            state: DenseMatrix::zeros(m, dim),
            sinkhorn: SinkhornKnopp::default(),
            h_res_fast_logits: diag_logits.clone(),
            h_post_fast: uniform.clone(),
            h_res_loop_logits: diag_logits,
            h_pre_loop: uniform.clone(),
            h_post_loop: uniform,
            w_halt: vec![0.0; dim],
            b_halt: config.b_halt,
            tau_halt: config.tau_halt,
            w_out: DenseMatrix::identity(dim),
            l_max: config.l_max,
        })
    }

    #[must_use]
    pub fn num_streams(&self) -> usize {
        self.num_streams
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn l_max(&self) -> usize {
        self.l_max
    }

    #[must_use]
    pub fn state(&self) -> &DenseMatrix {
        &self.state
    }

    /// Computes doubly stochastic `H_res = Sinkhorn-Knopp(exp(tilde_H_res))` for the rule loop.
    pub fn rule_h_res(&self) -> Result<DenseMatrix, CoreError> {
        self.sinkhorn.project(&self.h_res_loop_logits)
    }

    /// Computes doubly stochastic `H_res^{(0)}` for the fast path.
    pub fn fast_h_res(&self) -> Result<DenseMatrix, CoreError> {
        self.sinkhorn.project(&self.h_res_fast_logits)
    }

    /// Applies the single-step fast path residual update:
    /// `X_{t+1} = H_res^{(0)} X_t + H_post^{(0)T} y_t^*`.
    pub fn apply_fast_update(&mut self, y_star: &[f32]) -> Result<(), CoreError> {
        if y_star.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: y_star.len(),
                context: "MhcWorkingMemory::apply_fast_update",
            });
        }
        let h_res = self.fast_h_res()?;
        let mut next = h_res.matmul(&self.state)?;
        for s in 0..self.num_streams {
            let coeff = self.h_post_fast[s];
            for (c, &y_val) in y_star.iter().enumerate() {
                let updated = next.get(s, c) + coeff * y_val;
                next.set(s, c, updated);
            }
        }
        self.state = next;
        Ok(())
    }

    /// Computes the unit query `q^{(s)} = Normalize(H_pre X^{(s-1)})` from an intermediate stream state.
    pub fn project_query(&self, x_streams: &DenseMatrix) -> Result<Vec<f32>, CoreError> {
        let mixed = x_streams.matvec_transpose(&self.h_pre_loop)?;
        Ok(normalize_unit(&mixed))
    }

    /// Applies one mHC residual update step:
    /// `X^{(s)} = H_res X^{(s-1)} + H_post^T delta`.
    pub fn step_streams(
        &self,
        h_res: &DenseMatrix,
        x_prev: &DenseMatrix,
        delta: &[f32],
    ) -> Result<DenseMatrix, CoreError> {
        let mut next = h_res.matmul(x_prev)?;
        for s in 0..self.num_streams {
            let coeff = self.h_post_loop[s];
            for (c, &d_val) in delta.iter().enumerate() {
                next.set(s, c, next.get(s, c) + coeff * d_val);
            }
        }
        Ok(next)
    }

    /// Computes stream mean `x_bar^{(s)} = (1 / M) sum_m X^{(s)}_m`.
    #[must_use]
    pub fn mean_stream(&self, x_streams: &DenseMatrix) -> Vec<f32> {
        let inv_m = 1.0_f64 / (self.num_streams as f64);
        let mut mean = vec![0.0_f64; self.dim];
        for s in 0..self.num_streams {
            for (c, &v) in x_streams.row(s).iter().enumerate() {
                mean[c] += f64::from(v) * inv_m;
            }
        }
        mean.into_iter().map(|v| v as f32).collect()
    }

    /// Evaluates the halting gate `z^{(s)} = sigmoid(w_z^T x_bar^{(s)} + b_z) >= tau_halt`.
    #[must_use]
    pub fn should_halt(&self, x_bar: &[f32]) -> (f32, bool) {
        let z = sigmoid(dot(&self.w_halt, x_bar) + self.b_halt);
        (z, z >= self.tau_halt)
    }

    /// Computes `y_t^* = W_out x_bar^{(s)}` and commits `X_{t+1} = X^{(s)}`.
    pub fn finalize_rule_loop(
        &mut self,
        final_streams: DenseMatrix,
    ) -> Result<Vec<f32>, CoreError> {
        let x_bar = self.mean_stream(&final_streams);
        let y_star = self.w_out.matvec(&x_bar)?;
        self.state = final_streams;
        Ok(y_star)
    }

    /// Seeds the first-step working streams with the incoming query `x_hat` when `X_t` is zero
    /// so the very first rule-loop query `q^{(1)}` is aligned with the sensory input.
    #[must_use]
    pub fn seed_loop_state(&self, x_hat: &[f32]) -> DenseMatrix {
        let mut seeded = self.state.clone();
        if seeded.frobenius_norm() <= crate::math::EPS {
            for s in 0..self.num_streams {
                for (c, &v) in x_hat.iter().enumerate() {
                    seeded.set(s, c, v);
                }
            }
        } else {
            // Gently inject current sensory observation into stream state.
            for s in 0..self.num_streams {
                let coeff = self.h_post_loop[s];
                for (c, &v) in x_hat.iter().enumerate() {
                    seeded.set(s, c, seeded.get(s, c) + coeff * v);
                }
            }
        }
        seeded
    }
}
