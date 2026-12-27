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
@group(0) @binding(2) var<storage, read> targets: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> h_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> d_pre_h: array<f32>;
@group(0) @binding(6) var<storage, read_write> d_pre_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> sample_losses: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.batch_size) {
        return;
    }

    let dim = params.dim;
    let hidden = params.hidden_dim;
    let in_dim = params.in_dim;
    let x_off = s * in_dim;
    let h_off = s * hidden;
    let y_off = s * dim;

    // 1. Hidden layer forward: h = tanh(W1 * x + b1)
    for (var i: u32 = 0u; i < hidden; i = i + 1u) {
        var acc: f32 = weights[params.b1_off + i];
        let w_row = params.w1_off + i * in_dim;
        for (var j: u32 = 0u; j < in_dim; j = j + 1u) {
            acc = acc + weights[w_row + j] * inputs[x_off + j];
        }
        h_cache[h_off + i] = tanh(acc);
    }

    // 2. Output residual forward + MSE loss + d_pre_out
    let inv_dim = 1.0 / f32(dim);
    var mse: f32 = 0.0;
    for (var o: u32 = 0u; o < dim; o = o + 1u) {
        var delta: f32 = weights[params.b2_off + o];
        let w_row = params.w2_off + o * hidden;
        for (var i: u32 = 0u; i < hidden; i = i + 1u) {
            delta = delta + weights[w_row + i] * h_cache[h_off + i];
        }
        let skip = 0.5 * (inputs[x_off + o] + inputs[x_off + dim + o]);
        let out_o = tanh(skip + delta);
        let err = out_o - targets[y_off + o];
        mse = mse + err * err * inv_dim;
        let d_loss = 2.0 * err * inv_dim;
        d_pre_out[y_off + o] = d_loss * (1.0 - out_o * out_o);
    }
    sample_losses[s] = mse;

    // 3. Backpropagate into hidden pre-activations: d_pre_h = (W2^T * d_pre_out) * (1 - h^2)
    for (var i: u32 = 0u; i < hidden; i = i + 1u) {
        var dh: f32 = 0.0;
        for (var o: u32 = 0u; o < dim; o = o + 1u) {
            dh = dh + weights[params.w2_off + o * hidden + i] * d_pre_out[y_off + o];
        }
        let hi = h_cache[h_off + i];
        d_pre_h[h_off + i] = dh * (1.0 - hi * hi);
    }
}
