use crate::error::CoreError;

/// Numerical stability floor used across vector norms and divisions.
pub const EPS: f32 = 1e-7;

/// Row-major dense matrix stored in contiguous `f32` memory.
///
/// Designed as a zero-dependency Phase 1 backing that mirrors GPU tensor layouts
/// for straightforward Phase 2 migration to `burn` / `cubecl`.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl DenseMatrix {
    /// Creates an all-zero matrix of shape `(rows, cols)`.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates an `n x n` identity matrix.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut mat = Self::zeros(n, n);
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        mat
    }

    /// Builds a matrix from a flat row-major buffer.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, CoreError> {
        let expected = rows.saturating_mul(cols);
        if data.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "DenseMatrix::from_row_major",
            });
        }
        Ok(Self { rows, cols, data })
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.cols + col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: f32) {
        self.data[row * self.cols + col] = value;
    }

    #[must_use]
    pub fn row(&self, row: usize) -> &[f32] {
        let start = row * self.cols;
        &self.data[start..start + self.cols]
    }

    #[must_use]
    pub fn row_mut(&mut self, row: usize) -> &mut [f32] {
        let start = row * self.cols;
        &mut self.data[start..start + self.cols]
    }

    /// Computes `A * x` using `f64` accumulation for stability.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>, CoreError> {
        if x.len() != self.cols {
            return Err(CoreError::DimensionMismatch {
                expected: self.cols,
                actual: x.len(),
                context: "DenseMatrix::matvec",
            });
        }
        let mut out = vec![0.0_f32; self.rows];
        for (r, out_val) in out.iter_mut().enumerate() {
            let row = self.row(r);
            let mut acc = 0.0_f64;
            for (&a, &b) in row.iter().zip(x.iter()) {
                acc += f64::from(a) * f64::from(b);
            }
            *out_val = acc as f32;
        }
        Ok(out)
    }

    /// Computes `A^T * x` using `f64` accumulation.
    pub fn matvec_transpose(&self, x: &[f32]) -> Result<Vec<f32>, CoreError> {
        if x.len() != self.rows {
            return Err(CoreError::DimensionMismatch {
                expected: self.rows,
                actual: x.len(),
                context: "DenseMatrix::matvec_transpose",
            });
        }
        let mut out = vec![0.0_f64; self.cols];
        for (r, &xr) in x.iter().enumerate() {
            let xr64 = f64::from(xr);
            if xr64 == 0.0 {
                continue;
            }
            for (c, &a) in self.row(r).iter().enumerate() {
                out[c] += f64::from(a) * xr64;
            }
        }
        Ok(out.into_iter().map(|v| v as f32).collect())
    }

    /// Computes `self * rhs`.
    pub fn matmul(&self, rhs: &DenseMatrix) -> Result<DenseMatrix, CoreError> {
        if self.cols != rhs.rows {
            return Err(CoreError::DimensionMismatch {
                expected: self.cols,
                actual: rhs.rows,
                context: "DenseMatrix::matmul",
            });
        }
        let mut out = DenseMatrix::zeros(self.rows, rhs.cols);
        for r in 0..self.rows {
            for c in 0..rhs.cols {
                let mut acc = 0.0_f64;
                for k in 0..self.cols {
                    acc += f64::from(self.get(r, k)) * f64::from(rhs.get(k, c));
                }
                out.set(r, c, acc as f32);
            }
        }
        Ok(out)
    }

    /// Computes the Frobenius norm `||A||_F`.
    #[must_use]
    pub fn frobenius_norm(&self) -> f32 {
        let sum_sq: f64 = self.data.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        sum_sq.sqrt() as f32
    }

    /// Computes `||self - other||_F`.
    pub fn frobenius_diff(&self, other: &DenseMatrix) -> Result<f32, CoreError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(CoreError::DimensionMismatch {
                expected: self.data.len(),
                actual: other.data.len(),
                context: "DenseMatrix::frobenius_diff",
            });
        }
        let sum_sq: f64 = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
        Ok(sum_sq.sqrt() as f32)
    }

    /// Returns row sums in `f64`.
    #[must_use]
    pub fn row_sums(&self) -> Vec<f64> {
        (0..self.rows)
            .map(|r| self.row(r).iter().map(|&v| f64::from(v)).sum())
            .collect()
    }

    /// Returns column sums in `f64`.
    #[must_use]
    pub fn col_sums(&self) -> Vec<f64> {
        let mut sums = vec![0.0_f64; self.cols];
        for r in 0..self.rows {
            for (c, &v) in self.row(r).iter().enumerate() {
                sums[c] += f64::from(v);
            }
        }
        sums
    }

    /// Computes the exact spectral norm (largest singular value `sigma_max(A)`)
    /// via symmetric Jacobi eigendecomposition of `A^T A` in `f64`.
    #[must_use]
    pub fn spectral_norm(&self) -> f64 {
        if self.rows == 0 || self.cols == 0 {
            return 0.0;
        }
        // Choose the smaller Gram matrix (A^T A or A A^T) for speed.
        let n = self.rows.min(self.cols);
        let mut gram = vec![0.0_f64; n * n];
        if self.cols <= self.rows {
            // A^T A of size cols x cols
            for i in 0..n {
                for j in i..n {
                    let mut acc = 0.0_f64;
                    for r in 0..self.rows {
                        acc += f64::from(self.get(r, i)) * f64::from(self.get(r, j));
                    }
                    gram[i * n + j] = acc;
                    gram[j * n + i] = acc;
                }
            }
        } else {
            // A A^T of size rows x rows
            for i in 0..n {
                for j in i..n {
                    let mut acc = 0.0_f64;
                    for c in 0..self.cols {
                        acc += f64::from(self.get(i, c)) * f64::from(self.get(j, c));
                    }
                    gram[i * n + j] = acc;
                    gram[j * n + i] = acc;
                }
            }
        }

        let max_eig = jacobi_max_eigenvalue(&mut gram, n, 100 * n * n);
        max_eig.max(0.0).sqrt()
    }
}

/// Symmetric Jacobi eigensolver returning the largest eigenvalue of an `n x n`
/// symmetric matrix stored row-major.
fn jacobi_max_eigenvalue(a: &mut [f64], n: usize, max_sweeps: usize) -> f64 {
    if n == 1 {
        return a[0];
    }
    let tol = 1e-13_f64;
    for _ in 0..max_sweeps {
        // Find largest off-diagonal entry.
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < tol {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;

        for k in 0..n {
            if k == p || k == q {
                continue;
            }
            let akp = a[k * n + p];
            let akq = a[k * n + q];
            let new_kp = c * akp - s * akq;
            let new_kq = s * akp + c * akq;
            a[k * n + p] = new_kp;
            a[p * n + k] = new_kp;
            a[k * n + q] = new_kq;
            a[q * n + k] = new_kq;
        }
    }

    (0..n)
        .map(|i| a[i * n + i])
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Sinkhorn-Knopp projection onto the Birkhoff polytope `B_M` of doubly stochastic matrices:
/// `H_res = Sinkhorn-Knopp(exp(tilde_H_res))`.
#[derive(Debug, Clone, Copy)]
pub struct SinkhornKnopp {
    pub max_iters: usize,
    pub tolerance: f64,
}

impl Default for SinkhornKnopp {
    fn default() -> Self {
        Self {
            max_iters: 200,
            tolerance: 1e-9,
        }
    }
}

impl SinkhornKnopp {
    /// Projects an `M x M` raw logit matrix `tilde_h_res` via `exp` and alternating
    /// row/column normalization onto `B_M`.
    pub fn project(&self, tilde_h_res: &DenseMatrix) -> Result<DenseMatrix, CoreError> {
        let m = tilde_h_res.rows();
        if m == 0 || m != tilde_h_res.cols() {
            return Err(CoreError::InvalidConfig(format!(
                "SinkhornKnopp requires a non-empty square matrix, got {}x{}",
                tilde_h_res.rows(),
                tilde_h_res.cols()
            )));
        }

        // Shift by max logit for overflow safety; exp(x - max) is strictly positive
        // and converges to the identical Sinkhorn fixed point.
        let max_logit = tilde_h_res
            .as_slice()
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_logit.is_finite() {
            return Err(CoreError::NumericalInstability(
                "non-finite logits supplied to SinkhornKnopp".to_string(),
            ));
        }

        let log_a: Vec<f64> = tilde_h_res
            .as_slice()
            .iter()
            .map(|&v| (f64::from(v) - f64::from(max_logit)).max(-40.0))
            .collect();

        // Dual potentials (u, v) such that P_{ij} = exp(log_a_{ij} + u_i + v_j).
        let mut u = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];

        // Phase A: Fast log-domain Sinkhorn-Knopp iterations.
        let warm_iters = self.max_iters.min(50);
        for _ in 0..warm_iters {
            // Row normalization in log domain: u_i <- -logsumexp_j(log_a_{ij} + v_j)
            for i in 0..m {
                let mut row_max = f64::NEG_INFINITY;
                for j in 0..m {
                    row_max = row_max.max(log_a[i * m + j] + v[j]);
                }
                let sum_exp: f64 = (0..m)
                    .map(|j| (log_a[i * m + j] + v[j] - row_max).exp())
                    .sum();
                u[i] = -(row_max + sum_exp.ln());
            }
            // Column normalization in log domain: v_j <- -logsumexp_i(log_a_{ij} + u_i)
            for j in 0..m {
                let mut col_max = f64::NEG_INFINITY;
                for i in 0..m {
                    col_max = col_max.max(log_a[i * m + j] + u[i]);
                }
                let sum_exp: f64 = (0..m)
                    .map(|i| (log_a[i * m + j] + u[i] - col_max).exp())
                    .sum();
                v[j] = -(col_max + sum_exp.ln());
            }

            if sinkhorn_max_err(&log_a, &u, &v, m) < self.tolerance {
                break;
            }
        }

        // Phase B: Damped Newton acceleration on the strictly convex Sinkhorn dual potential
        // for extreme logit ratios where plain Sinkhorn slows to O(1/t).
        if sinkhorn_max_err(&log_a, &u, &v, m) >= self.tolerance && m >= 2 {
            // Fix gauge freedom by shifting v[0] -> 0 and absorbing into u.
            let v0 = v[0];
            for ui in &mut u {
                *ui += v0;
            }
            for vj in &mut v {
                *vj -= v0;
            }

            let dim = 2 * m - 1;
            for _ in 0..self.max_iters {
                let (obj, r_sums, c_sums, p_mat) = eval_sinkhorn_dual(&log_a, &u, &v, m);
                let mut max_err = 0.0_f64;
                for &rs in &r_sums {
                    max_err = max_err.max((rs - 1.0).abs());
                }
                for &cs in &c_sums {
                    max_err = max_err.max((cs - 1.0).abs());
                }
                if max_err < self.tolerance {
                    break;
                }

                // Build gradient g and Hessian H of L(u, v[1..m]).
                let mut grad = vec![0.0_f64; dim];
                for i in 0..m {
                    grad[i] = r_sums[i] - 1.0;
                }
                for j in 1..m {
                    grad[m + j - 1] = c_sums[j] - 1.0;
                }

                let mut hess = vec![0.0_f64; dim * dim];
                for i in 0..m {
                    hess[i * dim + i] = r_sums[i] + 1e-12;
                }
                for (j, &c_sum) in c_sums.iter().enumerate().skip(1) {
                    let idx = m + j - 1;
                    hess[idx * dim + idx] = c_sum + 1e-12;
                }
                for i in 0..m {
                    for j in 1..m {
                        let idx = m + j - 1;
                        let pij = p_mat[i * m + j];
                        hess[i * dim + idx] = pij;
                        hess[idx * dim + i] = pij;
                    }
                }

                let neg_grad: Vec<f64> = grad.iter().map(|&g| -g).collect();
                let Some(step_dir) = solve_linear_system(&mut hess, &neg_grad, dim) else {
                    break;
                };

                let directional_deriv: f64 = grad
                    .iter()
                    .zip(step_dir.iter())
                    .map(|(&g, &d)| g * d)
                    .sum();
                if directional_deriv >= 0.0 {
                    break;
                }

                // Backtracking Armijo line search on convex dual objective.
                let mut alpha = 1.0_f64;
                let mut accepted = false;
                for _ in 0..30 {
                    let u_try: Vec<f64> = (0..m).map(|i| u[i] + alpha * step_dir[i]).collect();
                    let mut v_try = vec![0.0_f64; m];
                    for j in 1..m {
                        v_try[j] = v[j] + alpha * step_dir[m + j - 1];
                    }
                    let (obj_try, _, _, _) = eval_sinkhorn_dual(&log_a, &u_try, &v_try, m);
                    if obj_try.is_finite() && obj_try <= obj + 1e-4 * alpha * directional_deriv {
                        u = u_try;
                        v = v_try;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    break;
                }
            }
        }

        // Materialize P_{ij} = exp(log_a_{ij} + u_i + v_j).
        let work: Vec<f64> = (0..(m * m))
            .map(|idx| {
                let i = idx / m;
                let j = idx % m;
                (log_a[idx] + u[i] + v[j]).exp()
            })
            .collect();

        // Convert to f32 and apply an infinitesimal downward guard if f32 rounding
        // pushed any row/col sum above 1.0 (by Schur's test, max(row_sum, col_sum) <= 1 => ||H||_2 <= 1).
        let mut data: Vec<f32> = work.iter().map(|&v| v as f32).collect();
        let mut max_marginal = 0.0_f64;
        for r in 0..m {
            let s: f64 = data[r * m..(r + 1) * m].iter().map(|&v| f64::from(v)).sum();
            max_marginal = max_marginal.max(s);
        }
        for c in 0..m {
            let mut s = 0.0_f64;
            for r in 0..m {
                s += f64::from(data[r * m + c]);
            }
            max_marginal = max_marginal.max(s);
        }
        if max_marginal > 1.0 {
            let scale = (1.0 / (max_marginal + 1e-7)) as f32;
            for v in &mut data {
                *v *= scale;
            }
        }

        DenseMatrix::from_row_major(m, m, data)
    }
}

fn sinkhorn_max_err(log_a: &[f64], u: &[f64], v: &[f64], m: usize) -> f64 {
    let mut r_sums = vec![0.0_f64; m];
    let mut c_sums = vec![0.0_f64; m];
    for i in 0..m {
        for j in 0..m {
            let p = (log_a[i * m + j] + u[i] + v[j]).exp();
            r_sums[i] += p;
            c_sums[j] += p;
        }
    }
    let mut max_err = 0.0_f64;
    for i in 0..m {
        max_err = max_err.max((r_sums[i] - 1.0).abs());
        max_err = max_err.max((c_sums[i] - 1.0).abs());
    }
    max_err
}

fn eval_sinkhorn_dual(
    log_a: &[f64],
    u: &[f64],
    v: &[f64],
    m: usize,
) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut p_mat = vec![0.0_f64; m * m];
    let mut r_sums = vec![0.0_f64; m];
    let mut c_sums = vec![0.0_f64; m];
    let mut total_p = 0.0_f64;
    for i in 0..m {
        for j in 0..m {
            let p = (log_a[i * m + j] + u[i] + v[j]).exp();
            p_mat[i * m + j] = p;
            r_sums[i] += p;
            c_sums[j] += p;
            total_p += p;
        }
    }
    let u_sum: f64 = u.iter().sum();
    let v_sum: f64 = v.iter().sum();
    let obj = total_p - u_sum - v_sum;
    (obj, r_sums, c_sums, p_mat)
}

/// Solves `A x = b` for small dense `n x n` linear systems via Gaussian elimination with partial pivoting.
fn solve_linear_system(a: &mut [f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut rhs = b.to_vec();
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if max_abs < 1e-15 {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            rhs.swap(col, pivot_row);
        }
        let pivot = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[r * n + col] = 0.0;
            for k in (col + 1)..n {
                a[r * n + k] -= factor * a[col * n + k];
            }
            rhs[r] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = rhs[r];
        for k in (r + 1)..n {
            sum -= a[r * n + k] * x[k];
        }
        x[r] = sum / a[r * n + r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Computes `x . y` using `f64` accumulation.
#[must_use]
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let acc: f64 = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    acc as f32
}

/// Computes `||x||_2`.
#[must_use]
pub fn l2_norm(x: &[f32]) -> f32 {
    let acc: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    acc.sqrt() as f32
}

/// Computes `||x - y||_2`.
#[must_use]
pub fn l2_distance(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let acc: f64 = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum();
    acc.sqrt() as f32
}

/// Computes `||x||_1`.
#[must_use]
pub fn l1_norm(x: &[f32]) -> f32 {
    let acc: f64 = x.iter().map(|&v| f64::from(v.abs())).sum();
    acc as f32
}

/// Unit-normalizes a vector: `x / (||x||_2 + EPS)` (or exact unit norm when `||x||_2 > EPS`).
/// Returns zero vector if `||x||_2 == 0`.
#[must_use]
pub fn normalize_unit(x: &[f32]) -> Vec<f32> {
    let norm = l2_norm(x);
    if norm <= EPS {
        return vec![0.0; x.len()];
    }
    let inv = (1.0_f64 / f64::from(norm)) as f32;
    x.iter().map(|&v| v * inv).collect()
}

/// Unit-normalizes with explicit `+ EPS` denominator per spec: `x / (||x||_2 + EPS)`.
#[must_use]
pub fn normalize_with_eps(x: &[f32]) -> Vec<f32> {
    let denom = f64::from(l2_norm(x)) + f64::from(EPS);
    x.iter().map(|&v| (f64::from(v) / denom) as f32).collect()
}

/// Root Mean Square Normalization: `x / sqrt(mean(x^2) + EPS)`.
#[must_use]
pub fn rms_norm(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq: f64 =
        x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(EPS)).sqrt();
    x.iter().map(|&v| (f64::from(v) * inv_rms) as f32).collect()
}

/// Numerically stable sigmoid `1 / (1 + exp(-x))`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    let x64 = f64::from(x);
    let val = if x64 >= 0.0 {
        1.0 / (1.0 + (-x64).exp())
    } else {
        let ex = x64.exp();
        ex / (1.0 + ex)
    };
    val as f32
}

/// Numerically stable softmax over `logits`.
#[must_use]
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - f64::from(max_val)).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 {
        let uniform = 1.0 / (logits.len() as f32);
        return vec![uniform; logits.len()];
    }
    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

/// `TopK-Softmax(logits, k)`: retains only the `k` largest logits and applies softmax over them,
/// setting all remaining entries to exact `0.0`.
#[must_use]
pub fn top_k_softmax(logits: &[f32], k: usize) -> Vec<f32> {
    let n = logits.len();
    if n == 0 || k == 0 {
        return vec![0.0; n];
    }
    let k_eff = k.min(n);
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top = &indexed[..k_eff];

    let max_val = top[0].1;
    let mut exps = Vec::with_capacity(k_eff);
    let mut sum = 0.0_f64;
    for &(_, val) in top {
        let e = (f64::from(val) - f64::from(max_val)).exp();
        sum += e;
        exps.push(e);
    }

    let mut out = vec![0.0_f32; n];
    if sum > 0.0 {
        for (&(idx, _), e) in top.iter().zip(exps.iter()) {
            out[idx] = (*e / sum) as f32;
        }
    }
    out
}

/// Computes normalized Shannon entropy `H_tilde(p) = -(1 / ln N) * sum_i p_i ln(p_i + eps)` in `[0, 1]`.
#[must_use]
pub fn normalized_entropy(p: &[f32]) -> f32 {
    let n = p.len();
    if n <= 1 {
        return 0.0;
    }
    let ln_n = (n as f64).ln();
    let mut h = 0.0_f64;
    for &pi in p {
        let p64 = f64::from(pi.max(0.0));
        if p64 > 0.0 {
            h -= p64 * (p64 + f64::from(EPS)).ln();
        }
    }
    ((h / ln_n) as f32).clamp(0.0, 1.0)
}

/// Splits a `d`-dimensional vector into `num_heads` unit-normalized head slices `q_hat^(h)`.
pub fn split_normalized_heads(x: &[f32], num_heads: usize) -> Result<Vec<Vec<f32>>, CoreError> {
    if num_heads == 0 || !x.len().is_multiple_of(num_heads) {
        return Err(CoreError::DimensionMismatch {
            expected: num_heads,
            actual: x.len(),
            context: "split_normalized_heads",
        });
    }
    let head_dim = x.len() / num_heads;
    let mut heads = Vec::with_capacity(num_heads);
    for h in 0..num_heads {
        let slice = &x[h * head_dim..(h + 1) * head_dim];
        heads.push(normalize_unit(slice));
    }
    Ok(heads)
}
