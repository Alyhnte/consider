struct Params {
    num_slots: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> query: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_sims: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= params.num_slots) {
        return;
    }
    let row_off = slot * params.dim;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
        acc = acc + keys[row_off + j] * query[j];
    }
    out_sims[slot] = acc;
}
