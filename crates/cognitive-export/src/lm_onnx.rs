//! Exports a `BLAKE3`-verified `CognitiveLm` SafeTensors checkpoint directly into
//! a standard binary ONNX (IR v9, Opset 17) static computation graph for universal
//! GPU, NPU, TPU, DirectML, CoreML, and OpenXLA execution.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use safetensors::tensor::SafeTensors;

use cognitive_core::CoreError;
use cognitive_lm::CognitiveLmConfig;

use crate::proto::{DimSpec, OnnxAttribute, OnnxDtype, OnnxGraphBuilder, OnnxTensor, OnnxValueInfo};

/// Exports `lm_dir/{model.safetensors, config.json, model.blake3}` into a static-shape
/// ONNX Opset 17 model for sequence length `seq_len` (and `extra_rule_steps` recurrence)
/// at `out_onnx` (plus `out_onnx.blake3`).
pub fn export_lm_to_onnx(
    lm_dir: impl AsRef<Path>,
    out_onnx: impl AsRef<Path>,
    seq_len: usize,
    extra_rule_steps: usize,
) -> Result<usize, CoreError> {
    if seq_len == 0 {
        return Err(CoreError::InvalidConfig("export seq_len must be > 0".into()));
    }
    let dir = lm_dir.as_ref();
    let st_bytes = fs::read(dir.join("model.safetensors"))
        .map_err(|e| CoreError::Io(format!("read model.safetensors failed: {e}")))?;
    let cfg_json = fs::read_to_string(dir.join("config.json"))
        .map_err(|e| CoreError::Io(format!("read config.json failed: {e}")))?;
    let stored_hex = fs::read_to_string(dir.join("model.blake3"))
        .map_err(|e| CoreError::Io(format!("read model.blake3 failed: {e}")))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"consider::lm-safetensors-v1");
    hasher.update(cfg_json.as_bytes());
    hasher.update(&st_bytes);
    if hasher.finalize().to_hex().as_str() != stored_hex.trim() {
        return Err(CoreError::ChecksumMismatch(
            "model.safetensors BLAKE3 verification failed before ONNX export".into(),
        ));
    }

    let cfg: CognitiveLmConfig = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid safetensors: {e}")))?;

    let mut g = OnnxGraphBuilder::new("consider_cognitive_lm_omni");
    let seq_i64 = seq_len as i64;
    let d = cfg.d_model as i64;
    let h = cfg.num_heads as i64;
    let head_dim = (cfg.d_model / cfg.num_heads) as i64;
    let half = head_dim / 2;
    let m = cfg.mhc_streams as i64;

    // Graph inputs: text_ids + K user RFSQ audio streams + K agent RFSQ self-voice streams
    g.inputs.push(OnnxValueInfo {
        name: "text_ids".into(),
        dtype: OnnxDtype::Int64,
        dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(seq_i64)],
    });
    for k in 0..cfg.num_audio_codebooks {
        g.inputs.push(OnnxValueInfo {
            name: format!("user_audio_{k}"),
            dtype: OnnxDtype::Int64,
            dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(seq_i64)],
        });
    }
    for k in 0..cfg.num_audio_codebooks {
        g.inputs.push(OnnxValueInfo {
            name: format!("agent_audio_{k}"),
            dtype: OnnxDtype::Int64,
            dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(seq_i64)],
        });
    }

    // Track which tensors exist & embed only runtime-referenced weights as initializers
    // (raw mhc logits are baked into doubly stochastic H_res/softmax constants; last depth embed is unused).
    let last_depth_embed = format!("depth.embed.{}.weight", cfg.num_audio_codebooks.saturating_sub(1));
    let mut tensor_names = HashSet::new();
    for (name, view) in st.tensors() {
        tensor_names.insert(name.clone());
        let is_baked_mhc = name.contains(".mhc1.") || name.contains(".mhc2.");
        if is_baked_mhc || name == last_depth_embed {
            continue;
        }
        let dims: Vec<i64> = view.shape().iter().map(|&x| x as i64).collect();
        g.add_initializer(OnnxTensor::from_raw_f32(name, dims, view.data().to_vec()));
    }

    // Precompute static TMRoPE cos/sin [1, 1, T, half] and causal mask [1, 1, T, T].
    let mut cos_vals = Vec::with_capacity(seq_len * (half as usize));
    let mut sin_vals = Vec::with_capacity(seq_len * (half as usize));
    for t in 0..seq_len {
        let pos = t as f32;
        for i in 0..(half as usize) {
            let freq = 1.0_f32 / 10_000.0_f32.powf((2 * i) as f32 / (head_dim as f32));
            let theta = pos * freq;
            cos_vals.push(theta.cos());
            sin_vals.push(theta.sin());
        }
    }
    let rope_cos = g.add_initializer(OnnxTensor::from_f32(
        "tmrope_cos",
        vec![1, 1, seq_i64, half],
        &cos_vals,
    ));
    let rope_sin = g.add_initializer(OnnxTensor::from_f32(
        "tmrope_sin",
        vec![1, 1, seq_i64, half],
        &sin_vals,
    ));

    let mut causal_mask = vec![0.0_f32; seq_len * seq_len];
    for r in 0..seq_len {
        for c in (r + 1)..seq_len {
            causal_mask[r * seq_len + c] = -1e9_f32;
        }
    }
    let mask_init = g.add_initializer(OnnxTensor::from_f32(
        "causal_mask",
        vec![1, 1, seq_i64, seq_i64],
        &causal_mask,
    ));

    // 1. Multi-stream input fusion: text_embed + sum(user_audio) + sum(agent_audio)
    let text_e = g.add_node(
        "Gather",
        vec!["text_embed.weight".into(), "text_ids".into()],
        vec![OnnxAttribute::Int {
            name: "axis".into(),
            value: 0,
        }],
    );
    let mut fused = text_e;
    for k in 0..cfg.num_audio_codebooks {
        let ue = g.add_node(
            "Gather",
            vec![format!("user_audio_embed.{k}.weight"), format!("user_audio_{k}")],
            vec![OnnxAttribute::Int {
                name: "axis".into(),
                value: 0,
            }],
        );
        fused = g.add_node("Add", vec![fused, ue], vec![]);
    }
    for k in 0..cfg.num_audio_codebooks {
        let ae = g.add_node(
            "Gather",
            vec![format!("agent_audio_embed.{k}.weight"), format!("agent_audio_{k}")],
            vec![OnnxAttribute::Int {
                name: "axis".into(),
                value: 0,
            }],
        );
        fused = g.add_node("Add", vec![fused, ae], vec![]);
    }

    // Replicate [1, T, D] into M parallel mHC streams -> [1, M, T, D]
    let unsq_axis = g.add_i64_1d("mhc_unsq_axis", &[1]);
    let fused_4d = g.add_node("Unsqueeze", vec![fused, unsq_axis], vec![]);
    let mut x_streams = g.add_node(
        "Concat",
        vec![fused_4d; cfg.mhc_streams],
        vec![OnnxAttribute::Int {
            name: "axis".into(),
            value: 1,
        }],
    );

    // Precompute baked Sinkhorn-Knopp H_res, h_pre, h_post for each layer so inference is pure MatMul!
    let mut block_indices: Vec<usize> = (0..cfg.num_layers).collect();
    if let Some(&last_l) = block_indices.last() {
        for _ in 0..extra_rule_steps {
            block_indices.push(last_l);
        }
    }

    for (exec_idx, &l) in block_indices.iter().enumerate() {
        let p = format!("blocks.{l}");
        let h_res1 = bake_sinkhorn(&st, &format!("{p}.mhc1.h_res"), cfg.mhc_streams)?;
        let h_pre1 = bake_softmax(&st, &format!("{p}.mhc1.h_pre"))?;
        let h_post1 = bake_softmax(&st, &format!("{p}.mhc1.h_post"))?;
        let h_res2 = bake_sinkhorn(&st, &format!("{p}.mhc2.h_res"), cfg.mhc_streams)?;
        let h_pre2 = bake_softmax(&st, &format!("{p}.mhc2.h_pre"))?;
        let h_post2 = bake_softmax(&st, &format!("{p}.mhc2.h_post"))?;

        let h_res1_t = g.add_initializer(OnnxTensor::from_f32(
            format!("baked_{exec_idx}_h_res1"),
            vec![1, m, m],
            &h_res1,
        ));
        let h_pre1_t = g.add_initializer(OnnxTensor::from_f32(
            format!("baked_{exec_idx}_h_pre1"),
            vec![1, m, 1, 1],
            &h_pre1,
        ));
        let h_post1_t = g.add_initializer(OnnxTensor::from_f32(
            format!("baked_{exec_idx}_h_post1"),
            vec![1, m, 1, 1],
            &h_post1,
        ));

        let h_in = mhc_read_stream(&mut g, &x_streams, &h_pre1_t, seq_i64, d);
        let h_norm = g.rms_norm(&h_in, &format!("{p}.norm1.gamma"));

        // Causal TMRoPE Multi-Head Self-Attention
        let q = add_linear_opt(&mut g, &h_norm, &format!("{p}.w_q"), &tensor_names);
        let k = add_linear_opt(&mut g, &h_norm, &format!("{p}.w_k"), &tensor_names);
        let v = add_linear_opt(&mut g, &h_norm, &format!("{p}.w_v"), &tensor_names);

        let q = reshape_heads(&mut g, &q, seq_i64, h, head_dim);
        let k = reshape_heads(&mut g, &k, seq_i64, h, head_dim);
        let v = reshape_heads(&mut g, &v, seq_i64, h, head_dim);

        let q = apply_onnx_tmrope(&mut g, &q, &rope_cos, &rope_sin, half, head_dim);
        let k = apply_onnx_tmrope(&mut g, &k, &rope_cos, &rope_sin, half, head_dim);

        let k_t = g.add_node(
            "Transpose",
            vec![k],
            vec![OnnxAttribute::Ints {
                name: "perm".into(),
                values: vec![0, 1, 3, 2],
            }],
        );
        let raw_scores = g.add_node("MatMul", vec![q, k_t], vec![]);
        let scale_s = g.add_scalar_f32("attn_scale", 1.0_f32 / (head_dim as f32).sqrt());
        let scaled = g.add_node("Mul", vec![raw_scores, scale_s], vec![]);
        let masked = if seq_len > 1 {
            g.add_node("Add", vec![scaled, mask_init.clone()], vec![])
        } else {
            scaled
        };
        let attn = g.add_node(
            "Softmax",
            vec![masked],
            vec![OnnxAttribute::Int {
                name: "axis".into(),
                value: -1,
            }],
        );
        let ctx = g.add_node("MatMul", vec![attn, v], vec![]);
        let ctx = g.add_node(
            "Transpose",
            vec![ctx],
            vec![OnnxAttribute::Ints {
                name: "perm".into(),
                values: vec![0, 2, 1, 3],
            }],
        );
        let shape_btd = g.add_i64_1d("shape_btd", &[1, seq_i64, d]);
        let ctx = g.add_node("Reshape", vec![ctx, shape_btd], vec![]);
        let attn_out = add_linear_opt(&mut g, &ctx, &format!("{p}.w_o"), &tensor_names);

        // Bounded CMS intuition branch
        let cms_g_raw = add_linear_opt(&mut g, &h_norm, &format!("{p}.cms_gate"), &tensor_names);
        let cms_g = g.add_node("Sigmoid", vec![cms_g_raw], vec![]);
        let cms_p_raw = add_linear_opt(&mut g, &h_norm, &format!("{p}.cms_proj"), &tensor_names);
        let cms_p = g.add_node("Tanh", vec![cms_p_raw], vec![]);
        let cms_out = g.add_node("Mul", vec![cms_g, cms_p], vec![]);

        let sub1 = g.add_node("Add", vec![attn_out, cms_out], vec![]);
        let x_mid = mhc_mix_and_inject(&mut g, &x_streams, &sub1, &h_res1_t, &h_post1_t, m, seq_i64, d);

        // SwiGLU FFN + mHC2
        let h_res2_t = g.add_initializer(OnnxTensor::from_f32(
            format!("baked_{exec_idx}_h_res2"),
            vec![1, m, m],
            &h_res2,
        ));
        let h_pre2_t = g.add_initializer(OnnxTensor::from_f32(
            format!("baked_{exec_idx}_h_pre2"),
            vec![1, m, 1, 1],
            &h_pre2,
        ));
        let h_post2_t = g.add_initializer(OnnxTensor::from_f32(
            format!("baked_{exec_idx}_h_post2"),
            vec![1, m, 1, 1],
            &h_post2,
        ));

        let f_in = mhc_read_stream(&mut g, &x_mid, &h_pre2_t, seq_i64, d);
        let f_norm = g.rms_norm(&f_in, &format!("{p}.norm2.gamma"));
        let fg = add_linear_opt(&mut g, &f_norm, &format!("{p}.ffn_gate"), &tensor_names);
        let fg_silu = g.silu(&fg);
        let fu = add_linear_opt(&mut g, &f_norm, &format!("{p}.ffn_up"), &tensor_names);
        let f_hid = g.add_node("Mul", vec![fg_silu, fu], vec![]);
        let f_out = add_linear_opt(&mut g, &f_hid, &format!("{p}.ffn_down"), &tensor_names);

        x_streams = mhc_mix_and_inject(&mut g, &x_mid, &f_out, &h_res2_t, &h_post2_t, m, seq_i64, d);
    }

    // Stream mean [1, M, T, D] -> [1, T, D] -> final RmsNorm
    let mean_axes = g.add_i64_1d("stream_mean_axis", &[1]);
    let mean_stream = g.add_node(
        "ReduceMean",
        vec![x_streams, mean_axes],
        vec![OnnxAttribute::Int {
            name: "keepdims".into(),
            value: 0,
        }],
    );
    let hidden = g.rms_norm(&mean_stream, "final_norm.gamma");

    // Output 1: Inner Monologue / Text / Native STT logits [1, T, vocab_size]
    let text_logits = g.add_node_named_out(
        "MatMul",
        vec![hidden.clone(), "lm_head.weight".into()],
        "text_logits",
        vec![],
    );

    // Output 2: Multilingual Turn-Taking & Emergency Head [1, T, 3]
    let dup_raw = add_linear_opt(&mut g, &hidden, "duplex_head", &tensor_names);
    let duplex_probs = g.add_node_named_out("Sigmoid", vec![dup_raw], "duplex_probs", vec![]);

    // Output 3: Acoustic Depth Head greedy RFSQ audio logits [1, T, audio_vocab_size] x K
    let pred_text_ids = g.add_node(
        "ArgMax",
        vec![text_logits.clone()],
        vec![
            OnnxAttribute::Int {
                name: "axis".into(),
                value: -1,
            },
            OnnxAttribute::Int {
                name: "keepdims".into(),
                value: 0,
            },
        ],
    );
    let pred_text_emb = g.add_node(
        "Gather",
        vec!["text_embed.weight".into(), pred_text_ids],
        vec![OnnxAttribute::Int {
            name: "axis".into(),
            value: 0,
        }],
    );
    let joined = g.add_node(
        "Concat",
        vec![hidden, pred_text_emb],
        vec![OnnxAttribute::Int {
            name: "axis".into(),
            value: 2,
        }],
    );
    let depth_in = add_linear_opt(&mut g, &joined, "depth.in_proj", &tensor_names);
    let mut depth_state = g.silu(&depth_in);

    g.outputs.push(OnnxValueInfo {
        name: text_logits,
        dtype: OnnxDtype::Float,
        dims: vec![
            DimSpec::Fixed(1),
            DimSpec::Fixed(seq_i64),
            DimSpec::Fixed(cfg.vocab_size as i64),
        ],
    });
    g.outputs.push(OnnxValueInfo {
        name: duplex_probs,
        dtype: OnnxDtype::Float,
        dims: vec![DimSpec::Fixed(1), DimSpec::Fixed(seq_i64), DimSpec::Fixed(3)],
    });

    for k in 0..cfg.num_audio_codebooks {
        let ffn_k = add_linear_opt(&mut g, &depth_state, &format!("depth.ffn.{k}"), &tensor_names);
        let ffn_k = g.silu(&ffn_k);
        let h_k = g.add_node("Add", vec![depth_state, ffn_k], vec![]);
        let head_mm = g.add_node(
            "MatMul",
            vec![h_k.clone(), format!("depth.head.{k}.weight")],
            vec![],
        );
        let logits_k = g.add_node_named_out(
            "Add",
            vec![head_mm, format!("depth.head.{k}.bias")],
            format!("audio_logits_{k}"),
            vec![],
        );
        g.outputs.push(OnnxValueInfo {
            name: logits_k.clone(),
            dtype: OnnxDtype::Float,
            dims: vec![
                DimSpec::Fixed(1),
                DimSpec::Fixed(seq_i64),
                DimSpec::Fixed(cfg.audio_vocab_size as i64),
            ],
        });

        if k + 1 < cfg.num_audio_codebooks {
            let argmax_k = g.add_node(
                "ArgMax",
                vec![logits_k],
                vec![
                    OnnxAttribute::Int {
                        name: "axis".into(),
                        value: -1,
                    },
                    OnnxAttribute::Int {
                        name: "keepdims".into(),
                        value: 0,
                    },
                ],
            );
            let emb_k = g.add_node(
                "Gather",
                vec![format!("depth.embed.{k}.weight"), argmax_k],
                vec![OnnxAttribute::Int {
                    name: "axis".into(),
                    value: 0,
                }],
            );
            depth_state = g.add_node("Add", vec![h_k, emb_k], vec![]);
        } else {
            depth_state = h_k;
        }
    }

    let onnx_bytes = g.serialize_model_proto();
    let out_path = out_onnx.as_ref();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::Io(format!("create onnx dir failed: {e}")))?;
    }
    fs::write(out_path, &onnx_bytes)
        .map_err(|e| CoreError::Io(format!("write model.onnx failed: {e}")))?;
    let digest = blake3::hash(&onnx_bytes).to_hex().to_string();
    let mut b3_path = out_path.as_os_str().to_os_string();
    b3_path.push(".blake3");
    fs::write(&b3_path, &digest)
        .map_err(|e| CoreError::Io(format!("write model.onnx.blake3 failed: {e}")))?;

    Ok(onnx_bytes.len())
}

fn add_linear_opt(
    g: &mut OnnxGraphBuilder,
    x: &str,
    prefix: &str,
    tensor_names: &HashSet<String>,
) -> String {
    let mm = g.add_node(
        "MatMul",
        vec![x.to_string(), format!("{prefix}.weight")],
        vec![],
    );
    let bias = format!("{prefix}.bias");
    if tensor_names.contains(&bias) {
        g.add_node("Add", vec![mm, bias], vec![])
    } else {
        mm
    }
}

fn reshape_heads(
    g: &mut OnnxGraphBuilder,
    x: &str,
    seq_len: i64,
    num_heads: i64,
    head_dim: i64,
) -> String {
    let sh = g.add_i64_1d("head_shape", &[1, seq_len, num_heads, head_dim]);
    let r = g.add_node("Reshape", vec![x.to_string(), sh], vec![]);
    g.add_node(
        "Transpose",
        vec![r],
        vec![OnnxAttribute::Ints {
            name: "perm".into(),
            values: vec![0, 2, 1, 3],
        }],
    )
}

fn apply_onnx_tmrope(
    g: &mut OnnxGraphBuilder,
    x: &str,
    cos: &str,
    sin: &str,
    half: i64,
    head_dim: i64,
) -> String {
    let s0 = g.add_i64_1d("rope_s0", &[0]);
    let e0 = g.add_i64_1d("rope_e0", &[half]);
    let s1 = g.add_i64_1d("rope_s1", &[half]);
    let e1 = g.add_i64_1d("rope_e1", &[head_dim]);
    let ax = g.add_i64_1d("rope_ax", &[3]);

    let x_even = g.add_node("Slice", vec![x.to_string(), s0, e0, ax.clone()], vec![]);
    let x_odd = g.add_node("Slice", vec![x.to_string(), s1, e1, ax], vec![]);

    let ec = g.add_node("Mul", vec![x_even.clone(), cos.to_string()], vec![]);
    let os = g.add_node("Mul", vec![x_odd.clone(), sin.to_string()], vec![]);
    let rot_even = g.add_node("Sub", vec![ec, os], vec![]);

    let es = g.add_node("Mul", vec![x_even, sin.to_string()], vec![]);
    let oc = g.add_node("Mul", vec![x_odd, cos.to_string()], vec![]);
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

fn mhc_read_stream(
    g: &mut OnnxGraphBuilder,
    x_streams: &str,
    h_pre: &str,
    seq_len: i64,
    d: i64,
) -> String {
    let weighted = g.add_node("Mul", vec![x_streams.to_string(), h_pre.to_string()], vec![]);
    let ax = g.add_i64_1d("mhc_sum_ax", &[1]);
    let summed = g.add_node(
        "ReduceSum",
        vec![weighted, ax],
        vec![OnnxAttribute::Int {
            name: "keepdims".into(),
            value: 0,
        }],
    );
    let sh = g.add_i64_1d("mhc_read_sh", &[1, seq_len, d]);
    g.add_node("Reshape", vec![summed, sh], vec![])
}

#[allow(clippy::too_many_arguments)]
fn mhc_mix_and_inject(
    g: &mut OnnxGraphBuilder,
    x_streams: &str,
    delta: &str,
    h_res: &str,
    h_post: &str,
    m: i64,
    seq_len: i64,
    d: i64,
) -> String {
    let sh_flat = g.add_i64_1d("mhc_flat", &[1, m, seq_len * d]);
    let x_flat = g.add_node("Reshape", vec![x_streams.to_string(), sh_flat], vec![]);
    let mixed_flat = g.add_node("MatMul", vec![h_res.to_string(), x_flat], vec![]);
    let sh_4d = g.add_i64_1d("mhc_4d", &[1, m, seq_len, d]);
    let mixed = g.add_node("Reshape", vec![mixed_flat, sh_4d], vec![]);

    let sh_d4 = g.add_i64_1d("mhc_d4", &[1, 1, seq_len, d]);
    let d4 = g.add_node("Reshape", vec![delta.to_string(), sh_d4], vec![]);
    let inj = g.add_node("Mul", vec![d4, h_post.to_string()], vec![]);
    g.add_node("Add", vec![mixed, inj], vec![])
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, CoreError> {
    let view = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing tensor `{name}`: {e}")))?;
    Ok(view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn bake_softmax(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, CoreError> {
    let vals = read_f32_tensor(st, name)?;
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = vals.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    Ok(exps.into_iter().map(|e| e / (sum + 1e-6)).collect())
}

fn bake_sinkhorn(st: &SafeTensors<'_>, name: &str, m: usize) -> Result<Vec<f32>, CoreError> {
    let vals = read_f32_tensor(st, name)?;
    let mut p: Vec<f32> = vals.into_iter().map(|v| v.clamp(-10.0, 10.0).exp()).collect();
    for _ in 0..6 {
        for r in 0..m {
            let s: f32 = (0..m).map(|c| p[r * m + c]).sum::<f32>() + 1e-6;
            for c in 0..m {
                p[r * m + c] /= s;
            }
        }
        for c in 0..m {
            let s: f32 = (0..m).map(|r| p[r * m + c]).sum::<f32>() + 1e-6;
            for r in 0..m {
                p[r * m + c] /= s;
            }
        }
    }
    Ok(p)
}
