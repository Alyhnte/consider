use crate::error::CoreError;
use crate::math::{
    DenseMatrix, EPS, l2_norm, normalize_unit, softmax, split_normalized_heads,
};

/// Configuration for the multi-timescale, multi-head CMS intuition matrix `S_t`.
#[derive(Debug, Clone)]
pub struct CmsConfig {
    /// Number of timescales `K_cms` (index `0` = fastest, `K_cms - 1` = slowest).
    pub num_timescales: usize,
    /// Number of attention heads `H` (`dim = H * head_dim`).
    pub num_heads: usize,
    /// Huber loss outlier clipping threshold `delta_huber > 0`.
    pub huber_delta: f32,
    /// Per-timescale diagonal retention factors `alpha_c in (0, 1]`.
    pub alphas_by_timescale: Vec<f32>,
    /// Per-timescale diagonal write step sizes `beta_c in [0, 1]`.
    pub betas_by_timescale: Vec<f32>,
}

impl CmsConfig {
    /// Standard 3-timescale Hope CMS configuration (fast, medium, slow consolidation).
    #[must_use]
    pub fn default_with_heads(num_heads: usize) -> Self {
        Self {
            num_timescales: 3,
            num_heads,
            huber_delta: 0.5,
            alphas_by_timescale: vec![0.85, 0.96, 0.995],
            betas_by_timescale: vec![0.35, 0.15, 0.08],
        }
    }
}

/// Diagnostics returned from a single head's Huber-Delta matrix update.
#[derive(Debug, Clone, Copy)]
pub struct HuberUpdateMetrics {
    pub raw_error_norm: f32,
    pub phi_scale: f32,
    /// `||S_{t+1} - S_dec||_F` (pure innovation step, always `<= delta_huber` when `beta <= 1`).
    pub innovation_frobenius_norm: f32,
    /// `||S_{t+1} - S_t||_F` (total matrix delta including decay).
    pub total_frobenius_norm: f32,
}

/// Hope CMS + MIRAS-YAAD (Huber) + RWKV-7 (decoupled erase/write keys) multi-head intuition matrix:
/// `S_t = { S_t^{(c, h)} in R^{d_h x d_h} }`.
#[derive(Debug, Clone)]
pub struct CmsIntuitionMatrix {
    dim: usize,
    num_timescales: usize,
    num_heads: usize,
    head_dim: usize,
    huber_delta: f32,
    /// `matrices[c][h]` has shape `head_dim x head_dim`.
    matrices: Vec<Vec<DenseMatrix>>,
    /// Per-(timescale, head) diagonal decay vectors `alpha^{(c, h)} in (0, 1]^{d_h}`.
    alphas: Vec<Vec<Vec<f32>>>,
    /// Per-(timescale, head) diagonal write vectors `beta^{(c, h)} in [0, 1]^{d_h}`.
    betas: Vec<Vec<Vec<f32>>>,
    /// Learned/configured projection for timescale mixture weights `omega(q_hat)`.
    omega_w: DenseMatrix,
    omega_b: Vec<f32>,
}

impl CmsIntuitionMatrix {
    pub fn new(dim: usize, config: CmsConfig) -> Result<Self, CoreError> {
        if dim == 0 || config.num_timescales == 0 || config.num_heads == 0 {
            return Err(CoreError::InvalidConfig(
                "CMS dim, num_timescales, and num_heads must be > 0".to_string(),
            ));
        }
        if !dim.is_multiple_of(config.num_heads) {
            return Err(CoreError::DimensionMismatch {
                expected: config.num_heads,
                actual: dim,
                context: "CmsIntuitionMatrix::new dim % num_heads",
            });
        }
        if config.huber_delta <= 0.0 || !config.huber_delta.is_finite() {
            return Err(CoreError::InvalidConfig(format!(
                "huber_delta must be finite and > 0, got {}",
                config.huber_delta
            )));
        }
        if config.alphas_by_timescale.len() != config.num_timescales
            || config.betas_by_timescale.len() != config.num_timescales
        {
            return Err(CoreError::InvalidConfig(
                "alphas_by_timescale and betas_by_timescale must match num_timescales".to_string(),
            ));
        }
        for &a in &config.alphas_by_timescale {
            if !(0.0..=1.0).contains(&a) {
                return Err(CoreError::InvalidConfig(format!(
                    "alpha must be in [0, 1], got {a}"
                )));
            }
        }
        for &b in &config.betas_by_timescale {
            if !(0.0..=1.0).contains(&b) {
                return Err(CoreError::InvalidConfig(format!(
                    "beta must be in [0, 1], got {b}"
                )));
            }
        }

        let head_dim = dim / config.num_heads;
        let mut matrices = Vec::with_capacity(config.num_timescales);
        let mut alphas = Vec::with_capacity(config.num_timescales);
        let mut betas = Vec::with_capacity(config.num_timescales);

        for c in 0..config.num_timescales {
            let mut heads = Vec::with_capacity(config.num_heads);
            let mut head_alphas = Vec::with_capacity(config.num_heads);
            let mut head_betas = Vec::with_capacity(config.num_heads);
            for _ in 0..config.num_heads {
                heads.push(DenseMatrix::zeros(head_dim, head_dim));
                head_alphas.push(vec![config.alphas_by_timescale[c]; head_dim]);
                head_betas.push(vec![config.betas_by_timescale[c]; head_dim]);
            }
            matrices.push(heads);
            alphas.push(head_alphas);
            betas.push(head_betas);
        }

        Ok(Self {
            dim,
            num_timescales: config.num_timescales,
            num_heads: config.num_heads,
            head_dim,
            huber_delta: config.huber_delta,
            matrices,
            alphas,
            betas,
            omega_w: DenseMatrix::zeros(config.num_timescales, dim),
            omega_b: vec![0.0; config.num_timescales],
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn num_timescales(&self) -> usize {
        self.num_timescales
    }

    #[must_use]
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[must_use]
    pub fn huber_delta(&self) -> f32 {
        self.huber_delta
    }

    #[must_use]
    pub fn matrix(&self, timescale: usize, head: usize) -> &DenseMatrix {
        &self.matrices[timescale][head]
    }

    pub(crate) fn matrix_mut(&mut self, timescale: usize, head: usize) -> &mut DenseMatrix {
        &mut self.matrices[timescale][head]
    }

    /// Reads `r_2^{(h)} = sum_{c=1..K_cms} omega_c(q_hat) * S_t^{(c, h)} q_hat^{(h)}`.
    pub fn read(&self, q_hat: &[f32]) -> Result<Vec<f32>, CoreError> {
        if q_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len(),
                context: "CmsIntuitionMatrix::read",
            });
        }
        let mut omega_logits = self.omega_w.matvec(q_hat)?;
        for (l, &b) in omega_logits.iter_mut().zip(self.omega_b.iter()) {
            *l += b;
        }
        let omega = softmax(&omega_logits);
        let q_heads = split_normalized_heads(q_hat, self.num_heads)?;

        let mut out = Vec::with_capacity(self.dim);
        for (h, q_h) in q_heads.iter().enumerate() {
            let mut acc = vec![0.0_f64; self.head_dim];
            for (c, &w_c) in omega.iter().enumerate() {
                let prod = self.matrices[c][h].matvec(q_h)?;
                let wc64 = f64::from(w_c);
                for (a, &p) in acc.iter_mut().zip(prod.iter()) {
                    *a += wc64 * f64::from(p);
                }
            }
            out.extend(acc.into_iter().map(|v| v as f32));
        }
        Ok(out)
    }

    /// Updates all timescales using MIRAS-YAAD Huber-delta rule with decoupled RWKV-7 erase/write keys.
    pub fn update_all(
        &mut self,
        k_erase: &[f32],
        k_write: &[f32],
        target_y: &[f32],
    ) -> Result<Vec<Vec<HuberUpdateMetrics>>, CoreError> {
        let mut metrics = Vec::with_capacity(self.num_timescales);
        for c in 0..self.num_timescales {
            metrics.push(self.update_timescale(c, k_erase, k_write, target_y)?);
        }
        Ok(metrics)
    }

    /// Updates a specific timescale `c` (e.g. `K_cms - 1` for slowest consolidation).
    pub fn update_timescale(
        &mut self,
        timescale: usize,
        k_erase: &[f32],
        k_write: &[f32],
        target_y: &[f32],
    ) -> Result<Vec<HuberUpdateMetrics>, CoreError> {
        if timescale >= self.num_timescales {
            return Err(CoreError::InvalidConfig(format!(
                "timescale index {timescale} out of bounds ({})",
                self.num_timescales
            )));
        }
        if k_erase.len() != self.dim || k_write.len() != self.dim || target_y.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: k_erase.len().max(k_write.len()).max(target_y.len()),
                context: "CmsIntuitionMatrix::update_timescale",
            });
        }

        let ke_heads = split_normalized_heads(k_erase, self.num_heads)?;
        let kw_heads = split_normalized_heads(k_write, self.num_heads)?;
        let mut out = Vec::with_capacity(self.num_heads);

        for h in 0..self.num_heads {
            let y_h = &target_y[h * self.head_dim..(h + 1) * self.head_dim];
            let m = Self::apply_head_huber_update(
                &mut self.matrices[timescale][h],
                &self.alphas[timescale][h],
                &self.betas[timescale][h],
                &ke_heads[h],
                &kw_heads[h],
                y_h,
                self.huber_delta,
            )?;
            out.push(m);
        }
        Ok(out)
    }

    /// Melts a consolidated `(key, neighbor_enriched_value)` pair into the slowest CMS timescale `K_cms - 1`.
    pub fn consolidate_into_slowest(
        &mut self,
        key: &[f32],
        enriched_value: &[f32],
    ) -> Result<Vec<HuberUpdateMetrics>, CoreError> {
        let slowest = self.num_timescales - 1;
        self.update_timescale(slowest, key, key, enriched_value)
    }

    /// Applies the exact MIRAS-YAAD Huber-delta + RWKV-7 update on a single `d_h x d_h` head matrix:
    ///
    /// `S_dec = diag(alpha) S_t`
    /// `e = y* - S_dec k_erase_hat`
    /// `phi_delta(e) = min(||e||_2, delta_huber) / (||e||_2 + eps)`
    /// `S_{t+1} = S_dec + diag(beta) (phi_delta(e) * e) k_write_hat^T`
    pub fn apply_head_huber_update(
        mat: &mut DenseMatrix,
        alpha: &[f32],
        beta: &[f32],
        k_erase_hat: &[f32],
        k_write_hat: &[f32],
        target_y_h: &[f32],
        huber_delta: f32,
    ) -> Result<HuberUpdateMetrics, CoreError> {
        let d_h = mat.rows();
        if mat.cols() != d_h
            || alpha.len() != d_h
            || beta.len() != d_h
            || k_erase_hat.len() != d_h
            || k_write_hat.len() != d_h
            || target_y_h.len() != d_h
        {
            return Err(CoreError::DimensionMismatch {
                expected: d_h,
                actual: target_y_h.len(),
                context: "CmsIntuitionMatrix::apply_head_huber_update",
            });
        }

        let ke = normalize_unit(k_erase_hat);
        let kw = normalize_unit(k_write_hat);
        let before = mat.clone();

        // S_dec = diag(alpha) * S_t
        let mut s_dec = DenseMatrix::zeros(d_h, d_h);
        for (r, &a_r) in alpha.iter().enumerate() {
            for c in 0..d_h {
                s_dec.set(r, c, a_r * before.get(r, c));
            }
        }

        // e = y* - S_dec * k_erase_hat
        let pred = s_dec.matvec(&ke)?;
        let err: Vec<f32> = target_y_h
            .iter()
            .zip(pred.iter())
            .map(|(&y, &p)| y - p)
            .collect();

        let err_norm = l2_norm(&err);
        let phi = (f64::from(err_norm.min(huber_delta))
            / (f64::from(err_norm) + f64::from(EPS))) as f32;

        // S_{t+1} = S_dec + diag(beta) * (phi * e) * k_write_hat^T
        let mut innovation_sq_sum = 0.0_f64;
        for r in 0..d_h {
            let scaled_err_r = f64::from(beta[r]) * f64::from(phi) * f64::from(err[r]);
            for (c, &kw_c) in kw.iter().enumerate() {
                let delta_rc = scaled_err_r * f64::from(kw_c);
                innovation_sq_sum += delta_rc * delta_rc;
                mat.set(r, c, (f64::from(s_dec.get(r, c)) + delta_rc) as f32);
            }
        }

        let total_frob = mat.frobenius_diff(&before)?;
        Ok(HuberUpdateMetrics {
            raw_error_norm: err_norm,
            phi_scale: phi,
            innovation_frobenius_norm: innovation_sq_sum.sqrt() as f32,
            total_frobenius_norm: total_frob,
        })
    }
}
