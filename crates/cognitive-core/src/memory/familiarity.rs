use crate::error::CoreError;
use crate::math::{DenseMatrix, dot, split_normalized_heads};

/// Fixed-size head-wise symmetric familiarity tracker `C_t = { C_t^{(h)} in R^{d_h x d_h} }`
/// with `C_0^{(h)} = 0`.
///
/// Tracks repeated encounters without allocating slots:
/// `nu_t = (1 / H) * sum_{h=1..H} x_hat^{(h)T} C_t^{(h)} x_hat^{(h)}`
/// `C_{t+1}^{(h)} = gamma_c * C_t^{(h)} + (1 - gamma_c) * x_hat^{(h)} x_hat^{(h)T}`
///
/// Because `C_0 = 0`, `gamma_c in [0, 1)`, and `||x_hat^{(h)}||_2 <= 1`, every `C_t^{(h)}`
/// stays symmetric PSD with spectral radius `<= 1`, so `nu_t in [0, 1]` holds algebraically
/// without clamping.
#[derive(Debug, Clone)]
pub struct FamiliarityTracker {
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    gamma_c: f32,
    matrices: Vec<DenseMatrix>,
}

impl FamiliarityTracker {
    pub fn new(dim: usize, num_heads: usize, gamma_c: f32) -> Result<Self, CoreError> {
        if dim == 0 || num_heads == 0 || !dim.is_multiple_of(num_heads) {
            return Err(CoreError::DimensionMismatch {
                expected: num_heads,
                actual: dim,
                context: "FamiliarityTracker::new",
            });
        }
        if !(0.0..1.0).contains(&gamma_c) {
            return Err(CoreError::InvalidConfig(format!(
                "familiarity gamma_c must be in [0, 1), got {gamma_c}"
            )));
        }
        let head_dim = dim / num_heads;
        let matrices = (0..num_heads)
            .map(|_| DenseMatrix::zeros(head_dim, head_dim))
            .collect();
        Ok(Self {
            dim,
            num_heads,
            head_dim,
            gamma_c,
            matrices,
        })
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
    pub fn gamma_c(&self) -> f32 {
        self.gamma_c
    }

    #[must_use]
    pub fn matrix(&self, head: usize) -> &DenseMatrix {
        &self.matrices[head]
    }

    pub(crate) fn matrix_mut(&mut self, head: usize) -> &mut DenseMatrix {
        &mut self.matrices[head]
    }

    /// Evaluates current familiarity `nu_t in [0, 1]` without mutating `C_t`.
    pub fn score(&self, x_hat: &[f32]) -> Result<f32, CoreError> {
        if x_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: x_hat.len(),
                context: "FamiliarityTracker::score",
            });
        }
        let heads = split_normalized_heads(x_hat, self.num_heads)?;
        let mut total = 0.0_f64;
        for (h, x_h) in heads.iter().enumerate() {
            let cx = self.matrices[h].matvec(x_h)?;
            total += f64::from(dot(x_h, &cx));
        }
        Ok((total / (self.num_heads as f64)) as f32)
    }

    /// Computes `nu_t` **before** updating `C_t`, then applies:
    /// `C_{t+1}^{(h)} = gamma_c * C_t^{(h)} + (1 - gamma_c) * x_hat^{(h)} x_hat^{(h)T}`.
    pub fn observe(&mut self, x_hat: &[f32]) -> Result<f32, CoreError> {
        let nu = self.score(x_hat)?;
        let heads = split_normalized_heads(x_hat, self.num_heads)?;
        let gamma = f64::from(self.gamma_c);
        let one_minus_gamma = 1.0 - gamma;

        for (h, x_h) in heads.iter().enumerate() {
            let mat = &mut self.matrices[h];
            for r in 0..self.head_dim {
                let xr = f64::from(x_h[r]);
                for (c, &x_hc) in x_h.iter().enumerate() {
                    let prev = f64::from(mat.get(r, c));
                    let next = gamma * prev + one_minus_gamma * xr * f64::from(x_hc);
                    mat.set(r, c, next as f32);
                }
            }
        }
        Ok(nu)
    }
}
