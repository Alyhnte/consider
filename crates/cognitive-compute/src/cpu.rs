use cognitive_core::{CoreError, EPS};

use crate::{CmsBatchParams, ComputeBackend};

/// Reference pure-Rust CPU compute backend for `cognitive-core` kernels.
#[derive(Debug, Clone, Default)]
pub struct CpuBackend;

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn episodic_cosine_similarities(
        &self,
        keys_flat: &[f32],
        query: &[f32],
        num_slots: usize,
        dim: usize,
    ) -> Result<Vec<f32>, CoreError> {
        if query.len() != dim || keys_flat.len() != num_slots * dim {
            return Err(CoreError::DimensionMismatch {
                expected: num_slots * dim,
                actual: keys_flat.len(),
                context: "CpuBackend::episodic_cosine_similarities",
            });
        }
        let mut out = vec![0.0_f32; num_slots];
        for (slot, out_val) in out.iter_mut().enumerate() {
            let row = &keys_flat[slot * dim..(slot + 1) * dim];
            let mut acc = 0.0_f64;
            for (&k, &q) in row.iter().zip(query.iter()) {
                acc += f64::from(k) * f64::from(q);
            }
            *out_val = acc as f32;
        }
        Ok(out)
    }

    fn cms_huber_update_batch(
        &self,
        matrices_flat: &mut [f32],
        alphas: &[f32],
        betas: &[f32],
        k_erase: &[f32],
        k_write: &[f32],
        target_y: &[f32],
        params: CmsBatchParams,
    ) -> Result<(), CoreError> {
        let h_count = params.num_heads;
        let d_h = params.head_dim;
        let vec_len = h_count * d_h;
        let mat_len = h_count * d_h * d_h;

        if matrices_flat.len() != mat_len
            || alphas.len() != vec_len
            || betas.len() != vec_len
            || k_erase.len() != vec_len
            || k_write.len() != vec_len
            || target_y.len() != vec_len
        {
            return Err(CoreError::DimensionMismatch {
                expected: mat_len,
                actual: matrices_flat.len(),
                context: "CpuBackend::cms_huber_update_batch",
            });
        }

        for h in 0..h_count {
            let vec_off = h * d_h;
            let mat_off = h * d_h * d_h;

            // Pass 1: error vector and L2 norm
            let mut errs = vec![0.0_f64; d_h];
            let mut err_sq_sum = 0.0_f64;
            for r in 0..d_h {
                let a_r = f64::from(alphas[vec_off + r]);
                let row_off = mat_off + r * d_h;
                let mut pred = 0.0_f64;
                for c in 0..d_h {
                    pred += (a_r * f64::from(matrices_flat[row_off + c]))
                        * f64::from(k_erase[vec_off + c]);
                }
                let e_r = f64::from(target_y[vec_off + r]) - pred;
                errs[r] = e_r;
                err_sq_sum += e_r * e_r;
            }

            let err_norm = err_sq_sum.sqrt();
            let phi = err_norm.min(f64::from(params.huber_delta)) / (err_norm + f64::from(EPS));

            // Pass 2: fused decay + rank-1 Huber-clipped write
            for (r, &e_r) in errs.iter().enumerate() {
                let a_r = f64::from(alphas[vec_off + r]);
                let b_r = f64::from(betas[vec_off + r]);
                let row_off = mat_off + r * d_h;
                let scale_r = b_r * phi * e_r;
                for c in 0..d_h {
                    let s_dec = a_r * f64::from(matrices_flat[row_off + c]);
                    let updated = s_dec + scale_r * f64::from(k_write[vec_off + c]);
                    matrices_flat[row_off + c] = updated as f32;
                }
            }
        }

        Ok(())
    }

    fn hebbian_csr_spmv(
        &self,
        row_ptr: &[u32],
        col_idx: &[u32],
        values: &[f32],
        inv_sqrt_d: &[f32],
        a_ep: &[f32],
    ) -> Result<Vec<f32>, CoreError> {
        let n = a_ep.len();
        if row_ptr.len() != n + 1 || inv_sqrt_d.len() != n || col_idx.len() != values.len() {
            return Err(CoreError::DimensionMismatch {
                expected: n + 1,
                actual: row_ptr.len(),
                context: "CpuBackend::hebbian_csr_spmv",
            });
        }
        let mut out = vec![0.0_f32; n];
        for (i, out_i) in out.iter_mut().enumerate() {
            let start = row_ptr[i] as usize;
            let end = row_ptr[i + 1] as usize;
            let inv_i = f64::from(inv_sqrt_d[i]);
            let mut acc = 0.0_f64;
            for idx in start..end {
                let j = col_idx[idx] as usize;
                acc += inv_i * f64::from(values[idx]) * f64::from(inv_sqrt_d[j]) * f64::from(a_ep[j]);
            }
            *out_i = acc as f32;
        }
        Ok(out)
    }
}
