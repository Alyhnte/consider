struct PhiParams {
    batch_size: u32,
    dim: u32,
    hidden_dim: u32,
    in_dim: u32,
    lr: f32,
    grad_clip: f32,
    w1_off: u32,
    b1_off: u32,
    w2_off: u32,
    b2_off: u32,
    total_params: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: PhiParams;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> h_cache: array<f32>;
@group(0) @binding(3) var<storage, read> d_pre_h: array<f32>;
@group(0) @binding(4) var<storage, read> d_pre_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> weights: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.total_params) {
        return;
    }

    let batch = params.batch_size;
    let dim = params.dim;
    let hidden = params.hidden_dim;
    let in_dim = params.in_dim;
    let inv_batch = 1.0 / f32(batch);

    var grad: f32 = 0.0;

    if (p < params.b1_off) {
        // W1[i, j]
        let idx = p - params.w1_off;
        let i = idx / in_dim;
        let j = idx - i * in_dim;
        for (var s: u32 = 0u; s < batch; s = s + 1u) {
            grad = grad + d_pre_h[s * hidden + i] * inputs[s * in_dim + j];
        }
    } else if (p < params.w2_off) {
        // b1[i]
        let i = p - params.b1_off;
        for (var s: u32 = 0u; s < batch; s = s + 1u) {
            grad = grad + d_pre_h[s * hidden + i];
        }
    } else if (p < params.b2_off) {
        // W2[o, i]
        let idx = p - params.w2_off;
        let o = idx / hidden;
        let i = idx - o * hidden;
        for (var s: u32 = 0u; s < batch; s = s + 1u) {
            grad = grad + d_pre_out[s * dim + o] * h_cache[s * hidden + i];
        }
    } else {
        // b2[o]
        let o = p - params.b2_off;
        for (var s: u32 = 0u; s < batch; s = s + 1u) {
            grad = grad + d_pre_out[s * dim + o];
        }
    }

    let mean_grad = clamp(grad * inv_batch, -params.grad_clip, params.grad_clip);
    weights[p] = weights[p] - params.lr * mean_grad;
}
