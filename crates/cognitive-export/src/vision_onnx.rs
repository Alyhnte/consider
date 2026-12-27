//! Pure-Rust binary ONNX (IR v9, Opset 18) static-graph exporter for `ConsiderVisionEncoder`.
//!
//! Exports `vision_dir/{vision.safetensors, vision_config.json, vision.blake3}` into a
//! zero-warning `vision.onnx` (+ `vision.onnx.blake3`) runnable on ONNX Runtime, DirectML,
//! CoreML, AMD/Intel/Qualcomm NPUs, and OpenXLA TPUs.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use safetensors::tensor::SafeTensors;

use cognitive_core::CoreError;
use cognitive_vision::{VISION_BLAKE3_DOMAIN, VisionEncoderConfig};

use crate::proto::{DimSpec, OnnxAttribute, OnnxDtype, OnnxGraphBuilder, OnnxTensor, OnnxValueInfo};

/// Exports `ConsiderVisionEncoder` into a static-shape ONNX Opset 18 model.
pub fn export_vision_to_onnx(
    vision_dir: impl AsRef<Path>,
    out_onnx: impl AsRef<Path>,
) -> Result<usize, CoreError> {
    let dir = vision_dir.as_ref();
    let st_bytes = fs::read(dir.join("vision.safetensors"))
        .map_err(|e| CoreError::Io(format!("read vision.safetensors failed: {e}")))?;
    let cfg_json = fs::read_to_string(dir.join("vision_config.json"))
        .map_err(|e| CoreError::Io(format!("read vision_config.json failed: {e}")))?;
    let stored_hex = fs::read_to_string(dir.join("vision.blake3"))
        .map_err(|e| CoreError::Io(format!("read vision.blake3 failed: {e}")))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(VISION_BLAKE3_DOMAIN);
    hasher.update(cfg_json.as_bytes());
    hasher.update(&st_bytes);
    if hasher.finalize().to_hex().as_str() != stored_hex.trim() {
        return Err(CoreError::ChecksumMismatch(
            "vision.safetensors BLAKE3 verification failed before ONNX export".into(),
        ));
    }

    let cfg: VisionEncoderConfig = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid vision_config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid vision safetensors: {e}")))?;

    let mut g = OnnxGraphBuilder::new("consider_foveated_vision_encoder");
    let grid = cfg.grid_side() as i64;
    let mg = (grid / 2).max(1);
    let m_tok = mg * mg;
    let n_patches = grid * grid;
    let n_tok = 2 * m_tok;
    let p_dim = cfg.patch_raw_dim() as i64;
    let d = cfg.embed_dim as i64;
    let h = cfg.num_heads as i64;
    let head_dim = d / h;
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let out_dim = cfg.out_dim as i64;

    g.inputs.push(OnnxValueInfo {
        name: "global_patches".into(),
        dtype: OnnxDtype::Float,
        dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(n_patches), DimSpec::Fixed(p_dim)],
    });
    g.inputs.push(OnnxValueInfo {
        name: "fovea_patches".into(),
        dtype: OnnxDtype::Float,
        dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(n_patches), DimSpec::Fixed(p_dim)],
    });

    // Exclude training-only `recon_head` initializers so ONNX Runtime loads with 0 warnings!
    let mut tensor_names = HashSet::new();
    for (name, view) in st.tensors() {
        tensor_names.insert(name.clone());
        if name.starts_with("recon_head.") || name == "stream_embed" {
            continue;
        }
        let dims: Vec<i64> = view.shape().iter().map(|&x| x as i64).collect();
        g.add_initializer(OnnxTensor::from_raw_f32(name, dims, view.data().to_vec()));
    }

    // Split `stream_embed [2, D]` into two clean `[1, 1, D]` initializers
    let se_view = st
        .tensor("stream_embed")
        .map_err(|e| CoreError::InvalidData(format!("missing stream_embed: {e}")))?;
    let se_floats: Vec<f32> = se_view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let d_usize = d as usize;
    let g_tag = g.add_initializer(OnnxTensor::from_f32(
        "stream_embed_global",
        vec![1, 1, d],
        &se_floats[0..d_usize],
    ));
    let f_tag = g.add_initializer(OnnxTensor::from_f32(
        "stream_embed_fovea",
        vec![1, 1, d],
        &se_floats[d_usize..2 * d_usize],
    ));

    // Precompute static 2D-RoPE tables `[1, 1, n_tok, half]`
    let mut cos_vals = Vec::with_capacity((n_tok * half) as usize);
    let mut sin_vals = Vec::with_capacity((n_tok * half) as usize);
    for idx in 0..(n_tok as usize) {
        let local = idx % (m_tok as usize);
        let gy = (local / (mg as usize)) as f32;
        let gx = (local % (mg as usize)) as f32;
        for i in 0..(quarter as usize) {
            let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half as f32));
            let th = gy * freq;
            cos_vals.push(th.cos());
            sin_vals.push(th.sin());
        }
        for i in 0..((half - quarter) as usize) {
            let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half as f32));
            let th = gx * freq;
            cos_vals.push(th.cos());
            sin_vals.push(th.sin());
        }
    }
    let rope_cos = g.add_initializer(OnnxTensor::from_f32(
        "rope2d_cos",
        vec![1, 1, n_tok, half],
        &cos_vals,
    ));
    let rope_sin = g.add_initializer(OnnxTensor::from_f32(
        "rope2d_sin",
        vec![1, 1, n_tok, half],
        &sin_vals,
    ));

    // Patch stem + 2×2 PixelUnshuffle merge for Global and Fovea
    let g_emb = emit_patch_stem(&mut g, "global_patches", &tensor_names);
    let f_emb = emit_patch_stem(&mut g, "fovea_patches", &tensor_names);
    let g_merged = emit_pixel_unshuffle(&mut g, &g_emb, mg, d, &tensor_names);
    let f_merged = emit_pixel_unshuffle(&mut g, &f_emb, mg, d, &tensor_names);

    let g_stream = g.add_node("Add", vec![g_merged, g_tag], vec![]);
    let f_stream = g.add_node("Add", vec![f_merged, f_tag], vec![]);
    let mut x = g.add_node(
        "Concat",
        vec![g_stream, f_stream],
        vec![OnnxAttribute::Int {
            name: "axis".into(),
            value: 1,
        }],
    );

    // Stacked 2D-RoPE spatial VisionBlocks
    for l in 0..cfg.num_layers {
        let p = format!("blocks.{l}");
        let h_norm = g.rms_norm(&x, &format!("{p}.norm1.gamma"));
        let q_lin = emit_linear(&mut g, &h_norm, &format!("{p}.w_q"), &tensor_names);
        let k_lin = emit_linear(&mut g, &h_norm, &format!("{p}.w_k"), &tensor_names);
        let v_lin = emit_linear(&mut g, &h_norm, &format!("{p}.w_v"), &tensor_names);

        let shape_bnhd = g.add_i64_1d("v_bnhd", &[1, n_tok, h, head_dim]);
        let q_4d = g.add_node("Reshape", vec![q_lin, shape_bnhd.clone()], vec![]);
        let k_4d = g.add_node("Reshape", vec![k_lin, shape_bnhd.clone()], vec![]);
        let v_4d = g.add_node("Reshape", vec![v_lin, shape_bnhd], vec![]);

        let perm_0213 = OnnxAttribute::Ints {
            name: "perm".into(),
            values: vec![0, 2, 1, 3],
        };
        let q_bh = g.add_node("Transpose", vec![q_4d], vec![perm_0213.clone()]);
        let k_bh = g.add_node("Transpose", vec![k_4d], vec![perm_0213.clone()]);
        let v_bh = g.add_node("Transpose", vec![v_4d], vec![perm_0213.clone()]);

        let q_rot = emit_rope(&mut g, &q_bh, &rope_cos, &rope_sin, half, head_dim);
        let k_rot = emit_rope(&mut g, &k_bh, &rope_cos, &rope_sin, half, head_dim);
        let k_t = g.add_node(
            "Transpose",
            vec![k_rot],
            vec![OnnxAttribute::Ints {
                name: "perm".into(),
                values: vec![0, 1, 3, 2],
            }],
        );
        let qk = g.add_node("MatMul", vec![q_rot, k_t], vec![]);
        let scale = g.add_scalar_f32("v_scale", 1.0_f32 / (head_dim as f32).sqrt());
        let scores = g.add_node("Mul", vec![qk, scale], vec![]);
        let attn = g.add_node(
            "Softmax",
            vec![scores],
            vec![OnnxAttribute::Int {
                name: "axis".into(),
                value: -1,
            }],
        );
        let ctx_bh = g.add_node("MatMul", vec![attn, v_bh], vec![]);
        let ctx_bn = g.add_node("Transpose", vec![ctx_bh], vec![perm_0213]);
        let shape_bnd = g.add_i64_1d("v_bnd", &[1, n_tok, d]);
        let ctx = g.add_node("Reshape", vec![ctx_bn, shape_bnd], vec![]);
        let attn_out = emit_linear(&mut g, &ctx, &format!("{p}.w_o"), &tensor_names);
        let x_mid = g.add_node("Add", vec![x, attn_out], vec![]);

        let f_in = g.rms_norm(&x_mid, &format!("{p}.norm2.gamma"));
        let fg = emit_linear(&mut g, &f_in, &format!("{p}.ffn_gate"), &tensor_names);
        let fg_silu = g.silu(&fg);
        let fu = emit_linear(&mut g, &f_in, &format!("{p}.ffn_up"), &tensor_names);
        let f_hid = g.add_node("Mul", vec![fg_silu, fu], vec![]);
        let f_out = emit_linear(&mut g, &f_hid, &format!("{p}.ffn_down"), &tensor_names);
        x = g.add_node("Add", vec![x_mid, f_out], vec![]);
    }

    let normed = g.rms_norm(&x, "final_norm.gamma");
    let vis_tokens = emit_linear(&mut g, &normed, "out_proj", &tensor_names);

    let axis1 = g.add_i64_1d("v_axis1", &[1]);
    let pooled = g.add_node(
        "ReduceMean",
        vec![vis_tokens, axis1],
        vec![OnnxAttribute::Int {
            name: "keepdims".into(),
            value: 0,
        }],
    );
    let sal_logits = emit_linear(&mut g, &pooled, "salience_head", &tensor_names);
    let salience_prob = g.add_node("Sigmoid", vec![sal_logits], vec![]);

    g.outputs.push(OnnxValueInfo {
        name: pooled,
        dtype: OnnxDtype::Float,
        dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(out_dim)],
    });
    g.outputs.push(OnnxValueInfo {
        name: salience_prob,
        dtype: OnnxDtype::Float,
        dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(1)],
    });

    let bytes = g.serialize_model_proto();
    let out_path = out_onnx.as_ref();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::Io(format!("create vision onnx dir failed: {e}")))?;
    }
    fs::write(out_path, &bytes)
        .map_err(|e| CoreError::Io(format!("write vision.onnx failed: {e}")))?;

    let digest = blake3::hash(&bytes).to_hex().to_string();
    let hash_path = Path::new(&format!("{}.blake3", out_path.display())).to_path_buf();
    fs::write(hash_path, digest)
        .map_err(|e| CoreError::Io(format!("write vision.onnx.blake3 failed: {e}")))?;

    Ok(bytes.len())
}

fn emit_patch_stem(
    g: &mut OnnxGraphBuilder,
    input: &str,
    tensors: &HashSet<String>,
) -> String {
    let h0 = emit_linear(g, input, "patch_proj", tensors);
    let h1 = g.silu(&h0);
    let r0 = emit_linear(g, &h1, "patch_refine", tensors);
    let r1 = g.silu(&r0);
    g.add_node("Add", vec![h1, r1], vec![])
}

fn emit_pixel_unshuffle(
    g: &mut OnnxGraphBuilder,
    patches: &str,
    mg: i64,
    d: i64,
    tensors: &HashSet<String>,
) -> String {
    let sh6 = g.add_i64_1d("v_sh6", &[1, mg, 2, mg, 2, d]);
    let r6 = g.add_node("Reshape", vec![patches.to_string(), sh6], vec![]);
    let t6 = g.add_node(
        "Transpose",
        vec![r6],
        vec![OnnxAttribute::Ints {
            name: "perm".into(),
            values: vec![0, 1, 3, 2, 4, 5],
        }],
    );
    let sh3 = g.add_i64_1d("v_sh3", &[1, mg * mg, 4 * d]);
    let flat = g.add_node("Reshape", vec![t6, sh3], vec![]);
    let merged = emit_linear(g, &flat, "merge_proj", tensors);
    g.silu(&merged)
}

fn emit_linear(
    g: &mut OnnxGraphBuilder,
    x: &str,
    prefix: &str,
    tensors: &HashSet<String>,
) -> String {
    let w_name = format!("{prefix}.weight");
    let mm = g.add_node("MatMul", vec![x.to_string(), w_name], vec![]);
    let b_name = format!("{prefix}.bias");
    if tensors.contains(&b_name) {
        g.add_node("Add", vec![mm, b_name], vec![])
    } else {
        mm
    }
}

fn emit_rope(
    g: &mut OnnxGraphBuilder,
    x: &str,
    cos: &str,
    sin: &str,
    half: i64,
    head_dim: i64,
) -> String {
    let s0 = g.add_i64_1d("v_s0", &[0]);
    let e0 = g.add_i64_1d("v_e0", &[half]);
    let s1 = g.add_i64_1d("v_s1", &[half]);
    let e1 = g.add_i64_1d("v_e1", &[head_dim]);
    let ax = g.add_i64_1d("v_ax3", &[3]);

    let even = g.add_node("Slice", vec![x.to_string(), s0, e0, ax.clone()], vec![]);
    let odd = g.add_node("Slice", vec![x.to_string(), s1, e1, ax], vec![]);

    let ec = g.add_node("Mul", vec![even.clone(), cos.to_string()], vec![]);
    let os = g.add_node("Mul", vec![odd.clone(), sin.to_string()], vec![]);
    let rot_even = g.add_node("Sub", vec![ec, os], vec![]);

    let es = g.add_node("Mul", vec![even, sin.to_string()], vec![]);
    let oc = g.add_node("Mul", vec![odd, cos.to_string()], vec![]);
    let rot_odd = g.add_node("Add", vec![es, oc], vec![]);

    g.add_node(
        "Concat",
        vec![rot_even, rot_odd],
        vec![OnnxAttribute::Int {
            name: "axis".into(),
            value: 3,
        }],
    )
}
