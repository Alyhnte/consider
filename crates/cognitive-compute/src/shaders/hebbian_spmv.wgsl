struct HebbianParams {
    num_nodes: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: HebbianParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> inv_sqrt_d: array<f32>;
@group(0) @binding(5) var<storage, read> a_ep: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_nodes) {
        return;
    }
    let start = row_ptr[i];
    let end = row_ptr[i + 1u];
    let inv_i = inv_sqrt_d[i];
    var acc: f32 = 0.0;
    for (var idx: u32 = start; idx < end; idx = idx + 1u) {
        let j = col_idx[idx];
        acc = acc + inv_i * values[idx] * inv_sqrt_d[j] * a_ep[j];
    }
    out[i] = acc;
}
