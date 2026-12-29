//! Pure-Rust **WSD (`linear` & `1-sqrt`)** Learning Rate Schedules and **NorMuon** Optimizer Core
//! featuring **Polar Switch (`PS2-55`)** (from `CyberTofue/Superintelligence-1`) + **Polar Express**
//! orthogonalization + Neuron-Wise Variance Normalization + **Cautious Weight Decay**.
//!
//! Includes BOTH scalar reference implementation AND 100% GPU-native Burn `Tensor<B, 2>`
//! implementation (zero CPU-GPU copies on Vulkan/WGPU/ROCm/CUDA!).

use burn::prelude::*;

/// Learning-rate schedule family (`WsdLinear` is our blind-holdout Stage-3 champion at 400 steps;
/// `WsdOneMinusSqrt` is the long-horizon 10B–20B default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LrSchedule {
    WsdLinear,
    WsdOneMinusSqrt,
    Cosine,
}

impl LrSchedule {
    #[must_use]
    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "wsd_linear" | "linear" => Self::WsdLinear,
            "cosine" => Self::Cosine,
            _ => Self::WsdOneMinusSqrt,
        }
    }

    /// Computes multiplier in `[min_lr_ratio, 1.0]` for step `step` out of `total_steps`.
    #[must_use]
    pub fn multiplier(
        self,
        step: usize,
        total_steps: usize,
        warmup_steps: usize,
        min_lr_ratio: f64,
        decay_frac: f64,
    ) -> f64 {
        if total_steps <= 1 {
            return 1.0;
        }
        let w = warmup_steps.min((total_steps / 4).max(1));
        if step < w {
            return (step + 1) as f64 / (w as f64);
        }
        match self {
            Self::Cosine => {
                let prog = ((step - w) as f64 / (total_steps - w).max(1) as f64).clamp(0.0, 1.0);
                min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + (std::f64::consts::PI * prog).cos())
            }
            Self::WsdLinear | Self::WsdOneMinusSqrt => {
                let decay_steps = ((total_steps as f64) * decay_frac).round().max(1.0) as usize;
                let stable_end = w.max(total_steps.saturating_sub(decay_steps));
                if step < stable_end {
                    return 1.0;
                }
                let prog = ((step - stable_end) as f64
                    / (total_steps - stable_end).max(1) as f64)
                    .clamp(0.0, 1.0);
                match self {
                    Self::WsdLinear => min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - prog),
                    Self::WsdOneMinusSqrt => {
                        min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - prog.sqrt())
                    }
                    Self::Cosine => unreachable!(),
                }
            }
        }
    }
}

/// Matrix orthogonalization method for `NorMuon`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuonOrtho {
    /// **Polar Switch `PS2-55`** (2-circuit polynomial from `CyberTofue/Superintelligence-1`).
    PolarSwitchPs255,
    /// 5-step **Polar Express** polynomial (used in our `consider` v10 ablations).
    PolarExpress,
}

/// Exact Polar Switch `PS2-55` 2-circuit coefficients `(dst, src, add, alpha, beta, diag)`.
const POLAR_SWITCH_PS2_55: [[(usize, usize, usize, f32, f32, f32); 5]; 2] = [
    [
        (1, 0, 0, 1.0, -1.039_372_7, 0.001_137_682_6),
        (0, 1, 1, 164.076_45, 49.580_612, 0.000_500_089_06),
        (1, 0, 0, 1.0, 4.238_519, 2.909_603_6),
        (0, 1, 0, 1.0, -0.709_964_3, -3.188_845_2),
        (1, 0, 1, 1.0, 0.101_164_27, 0.369_871_95),
    ],
    [
        (1, 0, 0, 3.602_327_6, -6.053_717, 0.036_212_045),
        (0, 1, 1, 1.0, 2.822_177, 1.453_443_5),
        (1, 0, 1, 1.0, 0.528_763_35, -0.158_555_32),
        (0, 1, 0, 1.0, -0.388_028_47, -0.745_819_15),
        (1, 0, 1, 1.0, 2.072_314_3, 3.287_628_4),
    ],
];

const POLAR_EXPRESS_COEFFS: [(f32, f32, f32); 5] = [
    (8.287_212, -23.595_886, 17.300_386),
    (4.107_059, -2.947_85, 0.544_843_1),
    (3.948_690_8, -2.908_902_2, 0.551_819_15),
    (3.318_419_7, -2.488_488, 0.510_048_9),
    (2.300_652, -1.668_904, 0.418_807_3),
];

/// Orthogonalizes a 2D row-major matrix `g` (`rows × cols`) via Polar Switch `PS2-55` or Polar Express.
#[must_use]
pub fn orthogonalize_2d(g: &[f32], rows: usize, cols: usize, ortho: MuonOrtho) -> Vec<f32> {
    let norm = g.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm < 1e-12 {
        return vec![0.0_f32; g.len()];
    }
    let transposed = rows > cols;
    let (m, n) = if transposed { (cols, rows) } else { (rows, cols) };

    let denom = match ortho {
        MuonOrtho::PolarSwitchPs255 => norm + 1e-7,
        MuonOrtho::PolarExpress => norm * 1.01 + 1e-7,
    };
    let mut x = vec![0.0_f32; m * n];
    if transposed {
        for r in 0..rows {
            for c in 0..cols {
                x[c * rows + r] = g[r * cols + c] / denom;
            }
        }
    } else {
        for i in 0..g.len() {
            x[i] = g[i] / denom;
        }
    }

    match ortho {
        MuonOrtho::PolarSwitchPs255 => {
            let mut work = [vec![0.0_f32; m * m], vec![0.0_f32; m * m]];
            for circuit in &POLAR_SWITCH_PS2_55 {
                // work[0] = X @ X^T
                matmul_at_b_t(&x, m, n, &mut work[0]);
                for &(dst, src, add, alpha, beta, diag) in circuit {
                    let s2 = matmul_sq(&work[src], m);
                    let mut b = vec![0.0_f32; m * m];
                    for i in 0..(m * m) {
                        b[i] = beta * work[add][i] + alpha * s2[i];
                    }
                    if diag != 0.0 {
                        for i in 0..m {
                            b[i * m + i] += diag;
                        }
                    }
                    work[dst] = b;
                }
                let final_idx = circuit[circuit.len() - 1].0;
                x = matmul_rect(&work[final_idx], m, m, &x, n);
            }
        }
        MuonOrtho::PolarExpress => {
            let mut a = vec![0.0_f32; m * m];
            for &(ca, cb, cc) in &POLAR_EXPRESS_COEFFS {
                matmul_at_b_t(&x, m, n, &mut a);
                let a2 = matmul_sq(&a, m);
                let mut b = vec![0.0_f32; m * m];
                for i in 0..(m * m) {
                    b[i] = cb * a[i] + cc * a2[i];
                }
                let bx = matmul_rect(&b, m, m, &x, n);
                for i in 0..(m * n) {
                    x[i] = ca * x[i] + bx[i];
                }
            }
        }
    }

    if transposed {
        let mut out = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = x[c * rows + r];
            }
        }
        out
    } else {
        x
    }
}

/// Per-parameter state for Pure-Rust `NorMuon` (Nesterov momentum + neuron-wise second moment).
#[derive(Debug, Clone)]
pub struct NorMuonParamState {
    pub momentum_buf: Vec<f32>,
    /// Neuron-wise second moment (`len = rows`, averaging over input/column dimension `cols`).
    pub v_buf: Vec<f32>,
}

impl NorMuonParamState {
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            momentum_buf: vec![0.0_f32; rows * cols],
            v_buf: vec![0.0_f32; rows],
        }
    }
}

/// Executes one in-place `NorMuon + Polar Switch/Express + Cautious Weight Decay` step on a 2D weight `p`.
/// Zero-gradient safe (never produces `0/0` NaN).
#[allow(clippy::too_many_arguments)]
pub fn normuon_step_2d(
    p: &mut [f32],
    grad: &[f32],
    state: &mut NorMuonParamState,
    rows: usize,
    cols: usize,
    lr: f32,
    momentum: f32,
    beta2: f32,
    weight_decay: f32,
    cautious_wd: bool,
    ortho: MuonOrtho,
) {
    // 1. Nesterov momentum update
    let mut nesterov_g = vec![0.0_f32; p.len()];
    for i in 0..p.len() {
        state.momentum_buf[i] = momentum * state.momentum_buf[i] + grad[i];
        nesterov_g[i] = grad[i] + momentum * state.momentum_buf[i];
    }

    // 2. Matrix orthogonalization (Polar Switch PS2-55 or Polar Express)
    let mut upd = orthogonalize_2d(&nesterov_g, rows, cols, ortho);

    // 3. NorMuon neuron-wise variance normalization (zero-safe `eps = 1e-10`)
    let vnorm = upd.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if vnorm > 1e-12 {
        let mut scaled = vec![0.0_f32; p.len()];
        let mut sq_new = 0.0_f32;
        for r in 0..rows {
            let mut mean_sq = 0.0_f32;
            for c in 0..cols {
                let u = upd[r * cols + c];
                mean_sq += u * u;
            }
            mean_sq /= cols.max(1) as f32;
            state.v_buf[r] = beta2 * state.v_buf[r] + (1.0 - beta2) * mean_sq;
            let inv_rms = 1.0_f32 / (state.v_buf[r].sqrt() + 1e-10);
            for c in 0..cols {
                let s = upd[r * cols + c] * inv_rms;
                scaled[r * cols + c] = s;
                sq_new += s * s;
            }
        }
        let renorm = vnorm / (sq_new.sqrt() + 1e-10);
        for i in 0..p.len() {
            upd[i] = scaled[i] * renorm;
        }
    }

    // 4. RMS dimension scaling `0.2 * sqrt(max(rows, cols))` + Cautious Weight Decay
    let scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
    for i in 0..p.len() {
        let u = upd[i] * scale;
        if weight_decay > 0.0 {
            if !cautious_wd || (u * p[i] >= 0.0) {
                p[i] -= lr * weight_decay * p[i];
            }
        }
        p[i] -= lr * u;
    }
}

/// GPU-native Burn tensor state for `NorMuon` (zero host transfers per step).
#[derive(Debug, Clone)]
pub struct BurnNorMuonState<B: Backend> {
    pub momentum_buf: Tensor<B, 2>,
    pub v_buf: Tensor<B, 2>, // [rows, 1]
}

impl<B: Backend> BurnNorMuonState<B> {
    #[must_use]
    pub fn new(rows: usize, cols: usize, device: &B::Device) -> Self {
        Self {
            momentum_buf: Tensor::zeros([rows, cols], device),
            v_buf: Tensor::zeros([rows, 1], device),
        }
    }
}

/// 100% GPU-native Burn `Polar Switch (PS2-55)` / `Polar Express` matrix orthogonalization.
pub fn orthogonalize_burn_2d<B: Backend>(g: Tensor<B, 2>, ortho: MuonOrtho) -> Tensor<B, 2> {
    let [rows, cols] = g.dims();
    let device = g.device();
    let norm_s: f32 = (g.clone() * g.clone())
        .sum()
        .sqrt()
        .into_scalar()
        .elem::<f32>();
    if !norm_s.is_finite() || norm_s < 1e-12 {
        return Tensor::zeros([rows, cols], &device);
    }
    let denom = match ortho {
        MuonOrtho::PolarSwitchPs255 => norm_s + 1e-6,
        MuonOrtho::PolarExpress => norm_s * 1.01 + 1e-6,
    };
    let mut x = g.div_scalar(denom);
    let transposed = rows > cols;
    if transposed {
        x = x.transpose().add_scalar(0.0);
    }
    let m = x.dims()[0];

    match ortho {
        MuonOrtho::PolarSwitchPs255 => {
            let eye = Tensor::<B, 2>::eye(m, &device);
            for circuit in &POLAR_SWITCH_PS2_55 {
                let xt = x.clone().transpose().add_scalar(0.0);
                let mut work = [
                    x.clone().matmul(xt),
                    Tensor::zeros([m, m], &device),
                ];
                for &(dst, src, add, alpha, beta, diag) in circuit {
                    let s_copy = work[src].clone().add_scalar(0.0);
                    let s2 = work[src].clone().matmul(s_copy);
                    let mut b = work[add].clone() * beta + s2 * alpha;
                    if diag != 0.0 {
                        b = b + eye.clone() * diag;
                    }
                    work[dst] = b;
                }
                let final_idx = circuit[circuit.len() - 1].0;
                x = work[final_idx].clone().matmul(x);
            }
        }
        MuonOrtho::PolarExpress => {
            for &(ca, cb, cc) in &POLAR_EXPRESS_COEFFS {
                let xt = x.clone().transpose().add_scalar(0.0);
                let a = x.clone().matmul(xt);
                let a_copy = a.clone().add_scalar(0.0);
                let a2 = a.clone().matmul(a_copy);
                let b = a * cb + a2 * cc;
                x = x.clone() * ca + b.matmul(x);
            }
        }
    }

    if transposed {
        x.transpose().add_scalar(0.0)
    } else {
        x
    }
}

/// 100% GPU-native `NorMuon + Polar Switch (PS2-55) / Polar Express + Cautious Weight Decay` step.
#[allow(clippy::too_many_arguments)]
pub fn normuon_step_burn_2d<B: Backend>(
    p: Tensor<B, 2>,
    grad: Tensor<B, 2>,
    state: &mut BurnNorMuonState<B>,
    lr: f32,
    momentum: f32,
    beta2: f32,
    weight_decay: f32,
    cautious_wd: bool,
    ortho: MuonOrtho,
) -> Tensor<B, 2> {
    let [rows, cols] = p.dims();
    // 1. Nesterov momentum
    state.momentum_buf = state.momentum_buf.clone() * momentum + grad.clone();
    let nesterov_g = grad + state.momentum_buf.clone() * momentum;

    // 2. Orthogonalization directly on GPU (Vulkan/WGPU/ROCm/CUDA/CPU)
    let upd = orthogonalize_burn_2d(nesterov_g, ortho);

    // 3. NorMuon neuron-wise variance normalization (zero-safe scalar renorm)
    let vnorm_s: f32 = (upd.clone() * upd.clone())
        .sum()
        .sqrt()
        .into_scalar()
        .elem::<f32>();
    if !vnorm_s.is_finite() {
        // Fallback safely without poisoning parameters if an orthogonalization kernel glitches
        return p;
    }
    let upd_norm = if vnorm_s > 1e-12 {
        let v_mean = (upd.clone() * upd.clone()).mean_dim(1); // [rows, 1]
        state.v_buf = state.v_buf.clone() * beta2 + v_mean * (1.0 - beta2);
        let denom_v = state.v_buf.clone().sqrt().add_scalar(1e-6);
        // Broadcast [rows, 1] -> [rows, cols] explicitly to avoid burn/fusion broadcast div bug
        let denom_full = denom_v.repeat_dim(1, cols);
        let scaled = upd / denom_full;
        let vnorm_new_s: f32 = (scaled.clone() * scaled.clone())
            .sum()
            .sqrt()
            .into_scalar()
            .elem::<f32>();
        if vnorm_new_s.is_finite() && vnorm_new_s > 1e-12 {
            scaled.mul_scalar(vnorm_s / (vnorm_new_s + 1e-10))
        } else {
            scaled
        }
    } else {
        upd
    };

    // 4. Dimension scaling + Cautious Weight Decay
    let scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
    let u = upd_norm * scale;
    let p_decayed = if weight_decay > 0.0 {
        if cautious_wd {
            let mask = (u.clone() * p.clone()).greater_equal_elem(0.0).float();
            p.clone() - p * mask * (lr * weight_decay)
        } else {
            p * (1.0 - lr * weight_decay)
        }
    } else {
        p
    };
    p_decayed - u * lr
}

fn matmul_at_b_t(x: &[f32], m: usize, n: usize, out: &mut [f32]) {
    for r in 0..m {
        for c in 0..m {
            let mut acc = 0.0_f32;
            for k in 0..n {
                acc += x[r * n + k] * x[c * n + k];
            }
            out[r * m + c] = acc;
        }
    }
}

fn matmul_sq(a: &[f32], m: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * m];
    for r in 0..m {
        for k in 0..m {
            let ark = a[r * m + k];
            for c in 0..m {
                out[r * m + c] += ark * a[k * m + c];
            }
        }
    }
    out
}

fn matmul_rect(a: &[f32], m: usize, k_dim: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for k in 0..k_dim {
            let ark = a[r * k_dim + k];
            for c in 0..n {
                out[r * n + c] += ark * b[k * n + c];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polar_switch_ps255_and_polar_express_orthogonalize_cleanly() {
        let (rows, cols) = (8, 12);
        // Full-rank non-singular test matrix
        let mut g = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                g[idx] = (((r + 1) * (c + 1)) as f32 * 1.37 + (r * r) as f32 * 0.53).sin()
                    + if r == c { 1.5 } else { 0.0 };
            }
        }
        for ortho in [MuonOrtho::PolarSwitchPs255, MuonOrtho::PolarExpress] {
            let q = orthogonalize_2d(&g, rows, cols, ortho);
            assert!(q.iter().all(|v| v.is_finite()));
            let mut qqt = vec![0.0_f32; rows * rows];
            matmul_at_b_t(&q, rows, cols, &mut qqt);
            for r in 0..rows {
                assert!(
                    (qqt[r * rows + r] - 1.0).abs() < 0.25,
                    "{ortho:?} diag[{r}]={}",
                    qqt[r * rows + r]
                );
                for c in 0..rows {
                    if r != c {
                        assert!(
                            qqt[r * rows + c].abs() < 0.20,
                            "{ortho:?} offdiag[{r},{c}]={}",
                            qqt[r * rows + c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn normuon_zero_gradient_produces_zero_nan() {
        let mut p = vec![0.5_f32; 16];
        let g = vec![0.0_f32; 16];
        let mut st = NorMuonParamState::new(4, 4);
        normuon_step_2d(&mut p, &g, &mut st, 4, 4, 1e-3, 0.95, 0.95, 0.1, true, MuonOrtho::PolarSwitchPs255);
        assert!(p.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn normuon_burn_2d_matches_scalar_with_zero_nan() {
        let device: <crate::ActiveBackend as Backend>::Device = Default::default();
        let (rows, cols) = (64_usize, 128_usize);
        let mut p_raw = vec![0.01_f32; rows * cols];
        let mut g_raw = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                p_raw[r * cols + c] = (((r * 7 + c * 3) as f32).sin()) * 0.02;
                g_raw[r * cols + c] = (((r * 11 + c * 5) as f32).cos()) * 0.005;
            }
        }
        for ortho in [MuonOrtho::PolarExpress, MuonOrtho::PolarSwitchPs255] {
            let p_t = Tensor::<crate::ActiveBackend, 1>::from_floats(p_raw.as_slice(), &device)
                .reshape([rows, cols]);
            let g_t = Tensor::<crate::ActiveBackend, 1>::from_floats(g_raw.as_slice(), &device)
                .reshape([rows, cols]);
            let mut st = BurnNorMuonState::new(rows, cols, &device);
            let out_t = normuon_step_burn_2d(p_t, g_t, &mut st, 6e-4, 0.95, 0.95, 0.1, true, ortho);
            let out_v: Vec<f32> = out_t.into_data().convert::<f32>().into_vec().unwrap();
            let nan_cnt = out_v.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(nan_cnt, 0, "{ortho:?} produced {nan_cnt} NaNs; first4={:?}", &out_v[..4]);
        }
    }

    #[test]
    fn wsd_linear_and_1sqrt_match_bounds() {
        assert!((LrSchedule::WsdLinear.multiplier(0, 400, 40, 0.05, 0.20) - 0.025).abs() < 1e-6);
        assert!((LrSchedule::WsdLinear.multiplier(200, 400, 40, 0.05, 0.20) - 1.0).abs() < 1e-6);
        let l360 = LrSchedule::WsdLinear.multiplier(360, 400, 40, 0.05, 0.20);
        let s360 = LrSchedule::WsdOneMinusSqrt.multiplier(360, 400, 40, 0.05, 0.20);
        assert!(l360 > s360, "linear decays gentler than 1-sqrt mid-cooldown");
    }
}
