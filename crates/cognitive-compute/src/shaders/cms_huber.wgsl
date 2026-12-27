struct CmsParams {
    num_heads: u32,
    head_dim: u32,
    huber_delta: f32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> params: CmsParams;
@group(0) @binding(1) var<storage, read_write> matrices: array<f32>;
@group(0) @binding(2) var<storage, read> alphas: array<f32>;
@group(0) @binding(3) var<storage, read> betas: array<f32>;
@group(0) @binding(4) var<storage, read> k_erase: array<f32>;
@group(0) @binding(5) var<storage, read> k_write: array<f32>;
@group(0) @binding(6) var<storage, read> target_y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    if (h >= params.num_heads) {
        return;
    }
    let d_h = params.head_dim;
    let vec_off = h * d_h;
    let mat_off = h * d_h * d_h;

    // Pass 1: compute decayed prediction error norm ||e||_2
    var err_sq_sum: f32 = 0.0;
    for (var r: u32 = 0u; r < d_h; r = r + 1u) {
        let a_r = alphas[vec_off + r];
        let row_off = mat_off + r * d_h;
        var pred: f32 = 0.0;
        for (var c: u32 = 0u; c < d_h; c = c + 1u) {
            pred = pred + (a_r * matrices[row_off + c]) * k_erase[vec_off + c];
        }
        let e_r = target_y[vec_off + r] - pred;
        err_sq_sum = err_sq_sum + e_r * e_r;
    }

    let err_norm = sqrt(err_sq_sum);
    let phi = min(err_norm, params.huber_delta) / (err_norm + params.eps);

    // Pass 2: fused decay + Huber-clipped RWKV-7 outer update
    for (var r: u32 = 0u; r < d_h; r = r + 1u) {
        let a_r = alphas[vec_off + r];
        let b_r = betas[vec_off + r];
        let row_off = mat_off + r * d_h;
        var pred: f32 = 0.0;
        for (var c: u32 = 0u; c < d_h; c = c + 1u) {
            pred = pred + (a_r * matrices[row_off + c]) * k_erase[vec_off + c];
        }
        let e_r = target_y[vec_off + r] - pred;
        let scale_r = b_r * phi * e_r;
        for (var c: u32 = 0u; c < d_h; c = c + 1u) {
            let s_dec = a_r * matrices[row_off + c];
            matrices[row_off + c] = s_dec + scale_r * k_write[vec_off + c];
        }
    }
}
