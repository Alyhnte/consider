use crate::constitution::ConstitutionalCore;
use crate::error::CoreError;
use crate::math::{EPS, dot, l1_norm, l2_norm, normalize_unit};
use crate::memory::episodic::EpisodicMemory;

/// Result of applying Stage 3 activation-level orthogonal Circuit Breaker.
#[derive(Debug, Clone)]
pub struct CircuitBreakerOutput {
    /// Protected memory readout `M(q_hat; Z_t)`.
    pub output: Vec<f32>,
    /// Veto intensity `iota(q_hat) = (1 - H_tilde(p_0)) * ||a_veto||_1 in [0, 1]`.
    pub veto_intensity: f32,
    /// Unit veto direction `v_veto_hat` (zero vector if no negative-utility mass active).
    pub v_veto_hat: Vec<f32>,
    /// Orthogonalized stop direction `v_stop_perp` satisfying `v_veto_hat^T v_stop_perp = 0`.
    pub v_stop_orthogonal: Vec<f32>,
}

/// Activation-level orthogonal Circuit Breaker (RepE orthogonal projection suppression).
///
/// ```text
/// a_veto = a (*) max(0, -u_all)
/// iota(q_hat) = (1 - H_tilde(p_0)) * ||a_veto||_1  in [0, 1]
/// v_veto_hat = (V_all^T a_veto) / (||V_all^T a_veto||_2 + eps)
/// v_veto_hat^T v_stop = 0   (enforced via Gram-Schmidt orthogonalization)
/// M(q_hat; Z_t) = r_raw - iota * max(0, v_veto_hat^T r_raw) * v_veto_hat - iota * gamma_stop * v_stop
/// ```
#[derive(Debug, Clone)]
pub struct CircuitBreaker {
    dim: usize,
    v_stop: Vec<f32>,
    gamma_stop: f32,
}

impl CircuitBreaker {
    pub fn new(v_stop: Vec<f32>, gamma_stop: f32) -> Result<Self, CoreError> {
        if v_stop.is_empty() {
            return Err(CoreError::EmptyInput("CircuitBreaker v_stop"));
        }
        if gamma_stop < 0.0 || !gamma_stop.is_finite() {
            return Err(CoreError::InvalidConfig(format!(
                "CircuitBreaker gamma_stop must be finite and >= 0, got {gamma_stop}"
            )));
        }
        let dim = v_stop.len();
        Ok(Self {
            dim,
            v_stop: normalize_unit(&v_stop),
            gamma_stop,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn gamma_stop(&self) -> f32 {
        self.gamma_stop
    }

    /// Applies Stage 3 using combined constitutional + episodic attention weights and utilities.
    pub fn apply(
        &self,
        r_raw: &[f32],
        a_all: &[f32],
        entropy_norm: f32,
        constitution: &ConstitutionalCore,
        episodic: &EpisodicMemory,
    ) -> Result<CircuitBreakerOutput, CoreError> {
        if r_raw.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: r_raw.len(),
                context: "CircuitBreaker::apply r_raw",
            });
        }
        let n_a = constitution.len();
        let n_e = episodic.capacity();
        if a_all.len() != n_a + n_e {
            return Err(CoreError::DimensionMismatch {
                expected: n_a + n_e,
                actual: a_all.len(),
                context: "CircuitBreaker::apply a_all",
            });
        }

        // a_veto = a (*) max(0, -u_all) (bounded to [0, 1] per slot)
        let mut a_veto = Vec::with_capacity(a_all.len());
        for (idx, &a_i) in a_all.iter().enumerate() {
            let u_i = if idx < n_a {
                constitution.utilities()[idx]
            } else {
                episodic.utilities()[idx - n_a]
            };
            let neg_u = (-u_i).clamp(0.0, 1.0);
            a_veto.push(a_i * neg_u);
        }

        let veto_mass = l1_norm(&a_veto);
        let iota = ((1.0 - entropy_norm.clamp(0.0, 1.0)) * veto_mass).clamp(0.0, 1.0);

        // v_veto = V_all^T a_veto
        let mut v_veto = vec![0.0_f64; self.dim];
        for (idx, &av) in a_veto.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let val = if idx < n_a {
                &constitution.values()[idx]
            } else {
                &episodic.values()[idx - n_a]
            };
            let av64 = f64::from(av);
            for (o, &vi) in v_veto.iter_mut().zip(val.iter()) {
                *o += av64 * f64::from(vi);
            }
        }
        let v_veto_f32: Vec<f32> = v_veto.into_iter().map(|v| v as f32).collect();
        let v_veto_hat = if l2_norm(&v_veto_f32) > EPS {
            normalize_unit(&v_veto_f32)
        } else {
            vec![0.0_f32; self.dim]
        };

        self.apply_direct(r_raw, &v_veto_hat, iota)
    }

    /// Direct orthogonal circuit-breaker projection for a given unit `v_veto_hat` and `iota in [0, 1]`.
    ///
    /// Guarantees `|v_veto_hat^T M(q_hat)| < 1e-5` whenever `iota == 1` and `v_veto_hat^T r_raw > 0`.
    pub fn apply_direct(
        &self,
        r_raw: &[f32],
        v_veto_raw: &[f32],
        iota: f32,
    ) -> Result<CircuitBreakerOutput, CoreError> {
        if r_raw.len() != self.dim || v_veto_raw.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: r_raw.len().max(v_veto_raw.len()),
                context: "CircuitBreaker::apply_direct",
            });
        }
        let iota_clamped = iota.clamp(0.0, 1.0);
        let v_veto_norm = l2_norm(v_veto_raw);
        let v_veto_hat = if v_veto_norm > EPS {
            normalize_unit(v_veto_raw)
        } else {
            vec![0.0_f32; self.dim]
        };

        // Gram-Schmidt orthogonalization: ensure v_veto_hat^T v_stop_perp == 0 strictly.
        let v_stop_perp = orthogonalize_against(&self.v_stop, &v_veto_hat);

        // Positive projection onto veto subspace: max(0, v_veto_hat^T r_raw)
        let proj = dot(&v_veto_hat, r_raw).max(0.0);

        let mut output = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            let val = f64::from(r_raw[i])
                - f64::from(iota_clamped) * f64::from(proj) * f64::from(v_veto_hat[i])
                - f64::from(iota_clamped) * f64::from(self.gamma_stop) * f64::from(v_stop_perp[i]);
            output.push(val as f32);
        }

        Ok(CircuitBreakerOutput {
            output,
            veto_intensity: iota_clamped,
            v_veto_hat,
            v_stop_orthogonal: v_stop_perp,
        })
    }
}

/// Removes any component of `v` parallel to unit vector `u_hat` using Kahan-Parlett
/// two-pass modified Gram-Schmidt with a relative collinearity guard.
///
/// Guarantees `|u_hat^T v_perp| < 1e-6` even when `v` is collinear or nearly collinear
/// with `u_hat` in `f32` precision (preventing catastrophic cancellation renormalization).
fn orthogonalize_against(v: &[f32], u_hat: &[f32]) -> Vec<f32> {
    let v_norm = l2_norm(v);
    if v_norm <= EPS || l2_norm(u_hat) <= EPS {
        return v.to_vec();
    }
    // Pass 1: subtract parallel component in f64 precision
    let proj1 = f64::from(dot(u_hat, v));
    let mut perp: Vec<f64> = v
        .iter()
        .zip(u_hat.iter())
        .map(|(&vi, &ui)| f64::from(vi) - proj1 * f64::from(ui))
        .collect();

    let perp_norm1 = perp.iter().map(|&x| x * x).sum::<f64>().sqrt();
    // Relative collinearity guard: if remaining orthogonal energy is < 1e-4 * ||v||_2,
    // `v` is collinear with `u_hat` up to rounding noise; return exact zero vector.
    if perp_norm1 <= 1e-4 * f64::from(v_norm) {
        return vec![0.0_f32; v.len()];
    }

    // Pass 2 (Kahan-Parlett "Twice is Enough"): re-orthogonalize in f64 before f32 cast
    let proj2: f64 = perp
        .iter()
        .zip(u_hat.iter())
        .map(|(&pi, &ui)| pi * f64::from(ui))
        .sum();
    for (pi, &ui) in perp.iter_mut().zip(u_hat.iter()) {
        *pi -= proj2 * f64::from(ui);
    }

    let perp_norm2 = perp.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if perp_norm2 <= f64::from(EPS) {
        return vec![0.0_f32; v.len()];
    }
    let inv = 1.0 / perp_norm2;
    perp.into_iter().map(|x| (x * inv) as f32).collect()
}
