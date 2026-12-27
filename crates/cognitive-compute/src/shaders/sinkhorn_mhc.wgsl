struct SinkhornParams {
    batch_size: u32,
    m: u32,
    iters: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> params: SinkhornParams;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_mats: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) {
        return;
    }
    let m = params.m;
    if (m == 0u || m > 16u) {
        return;
    }
    let base = b * m * m;

    // 1. Find max logit for numerical stability
    var max_l: f32 = logits[base];
    for (var k: u32 = 1u; k < m * m; k = k + 1u) {
        max_l = max(max_l, logits[base + k]);
    }

    // 2. Precompute shifted positive kernel A = exp(max(L - max_l, -40.0)) once
    var a: array<f32, 256>;
    for (var k: u32 = 0u; k < m * m; k = k + 1u) {
        let shifted = max(logits[base + k] - max_l, -40.0);
        a[k] = exp(shifted);
    }

    var r: array<f32, 16>;
    var c: array<f32, 16>;
    for (var i: u32 = 0u; i < m; i = i + 1u) {
        r[i] = 1.0;
        c[i] = 1.0;
    }

    // 3. Zero-exp linear Sinkhorn-Knopp scaling iterations
    for (var it: u32 = 0u; it < params.iters; it = it + 1u) {
        for (var i: u32 = 0u; i < m; i = i + 1u) {
            var s: f32 = 0.0;
            for (var j: u32 = 0u; j < m; j = j + 1u) {
                s = s + a[i * m + j] * c[j];
            }
            r[i] = 1.0 / (s + params.eps);
        }
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            var s: f32 = 0.0;
            for (var i: u32 = 0u; i < m; i = i + 1u) {
                s = s + a[i * m + j] * r[i];
            }
            c[j] = 1.0 / (s + params.eps);
        }
    }

    // 4. Materialize doubly stochastic matrix P_ij = r_i * A_ij * c_j
    for (var i: u32 = 0u; i < m; i = i + 1u) {
        for (var j: u32 = 0u; j < m; j = j + 1u) {
            out_mats[base + i * m + j] = r[i] * a[i * m + j] * c[j];
        }
    }
}
