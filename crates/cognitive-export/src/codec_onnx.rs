//! Exports a `BLAKE3`-verified `RfsqAudioCodec` SafeTensors checkpoint directly into
//! a standard binary ONNX (IR v9, Opset 17) static computation graph.

use std::fs;
use std::path::Path;

use safetensors::tensor::SafeTensors;

use cognitive_codec::{AudioCodecConfig, FSQ_DIM, FSQ_LEVELS};
use cognitive_core::CoreError;

use crate::proto::{DimSpec, OnnxAttribute, OnnxDtype, OnnxGraphBuilder, OnnxTensor, OnnxValueInfo};

/// Exports `codec_dir/{codec.safetensors, codec_config.json, codec.blake3}` into a standard
/// ONNX Opset 17 model file at `out_onnx` (plus `out_onnx.blake3` integrity digest).
pub fn export_codec_to_onnx(
    codec_dir: impl AsRef<Path>,
    out_onnx: impl AsRef<Path>,
) -> Result<usize, CoreError> {
    let dir = codec_dir.as_ref();
    let st_bytes = fs::read(dir.join("codec.safetensors"))
        .map_err(|e| CoreError::Io(format!("read codec.safetensors failed: {e}")))?;
    let cfg_json = fs::read_to_string(dir.join("codec_config.json"))
        .map_err(|e| CoreError::Io(format!("read codec_config.json failed: {e}")))?;
    let stored_hex = fs::read_to_string(dir.join("codec.blake3"))
        .map_err(|e| CoreError::Io(format!("read codec.blake3 failed: {e}")))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"consider::codec-safetensors-v1");
    hasher.update(cfg_json.as_bytes());
    hasher.update(&st_bytes);
    if hasher.finalize().to_hex().as_str() != stored_hex.trim() {
        return Err(CoreError::ChecksumMismatch(
            "codec.safetensors BLAKE3 verification failed before ONNX export".into(),
        ));
    }

    let cfg: AudioCodecConfig = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid codec_config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid safetensors: {e}")))?;

    let mut g = OnnxGraphBuilder::new("consider_rfsq_audio_codec_12_5hz");
    g.inputs.push(OnnxValueInfo {
        name: "waveform".into(),
        dtype: OnnxDtype::Float,
        dims: vec![
            DimSpec::Symbolic("batch".into()),
            DimSpec::Fixed(1),
            DimSpec::Symbolic("samples".into()),
        ],
    });

    // Embed every SafeTensors weight as an ONNX TensorProto initializer.
    for (name, view) in st.tensors() {
        let dims: Vec<i64> = view.shape().iter().map(|&d| d as i64).collect();
        g.add_initializer(OnnxTensor::from_raw_f32(name, dims, view.data().to_vec()));
    }

    // Encoder: strides [4, 5, 8, 8] + k=7 residual blocks
    let h1 = add_conv1d(&mut g, "waveform", "enc_down1", 4, 4, 0);
    let h1 = g.silu(&h1);
    let h1_r = add_conv1d(&mut g, &h1, "enc_res1", 7, 1, 3);
    let h1_r = g.silu(&h1_r);
    let h1 = g.add_node("Add", vec![h1, h1_r], vec![]);

    let h2 = add_conv1d(&mut g, &h1, "enc_down2", 5, 5, 0);
    let h2 = g.silu(&h2);
    let h2_r = add_conv1d(&mut g, &h2, "enc_res2", 7, 1, 3);
    let h2_r = g.silu(&h2_r);
    let h2 = g.add_node("Add", vec![h2, h2_r], vec![]);

    let h3 = add_conv1d(&mut g, &h2, "enc_down3", 8, 8, 0);
    let h3 = g.silu(&h3);
    let h3_r = add_conv1d(&mut g, &h3, "enc_res3", 7, 1, 3);
    let h3_r = g.silu(&h3_r);
    let h3 = g.add_node("Add", vec![h3, h3_r], vec![]);

    let z_bdt = add_conv1d(&mut g, &h3, "enc_down4", 8, 8, 0);
    let z_btd = g.add_node(
        "Transpose",
        vec![z_bdt],
        vec![OnnxAttribute::Ints {
            name: "perm".into(),
            values: vec![0, 2, 1],
        }],
    );

    // RFSQ Quantizer: single tanh input bound + K geometric-scaled residual FSQ stages
    let bounded_in = g.add_node("Tanh", vec![z_btd], vec![]);
    let half_vals = [
        (FSQ_LEVELS[0] as f32 - 1.0) * 0.5,
        (FSQ_LEVELS[1] as f32 - 1.0) * 0.5,
        (FSQ_LEVELS[2] as f32 - 1.0) * 0.5,
        (FSQ_LEVELS[3] as f32 - 1.0) * 0.5,
    ];
    let half_t = g.add_initializer(OnnxTensor::from_f32(
        "rfsq_half",
        vec![1, 1, FSQ_DIM as i64],
        &half_vals,
    ));

    let mut residual = bounded_in;
    let mut quantized: Option<String> = None;

    for k in 0..cfg.num_rfsq_stages {
        let factor = 0.6_f32.powi(k as i32);
        let inv_f = g.add_scalar_f32("rfsq_inv_f", 1.0 / factor);
        let fwd_f = g.add_scalar_f32("rfsq_fwd_f", factor);

        let rescaled = g.add_node("Mul", vec![residual.clone(), inv_f], vec![]);
        let proj_in = add_linear(&mut g, &rescaled, &format!("rfsq.s{k}.in_proj"));
        let z_t = g.add_node("Tanh", vec![proj_in], vec![]);
        let scaled = g.add_node("Mul", vec![z_t, half_t.clone()], vec![]);
        let rounded = g.add_node("Round", vec![scaled], vec![]);
        let q_unit = g.add_node("Div", vec![rounded, half_t.clone()], vec![]);
        let gain = g.add_node("Sigmoid", vec![format!("rfsq.s{k}.scale")], vec![]);
        let q_gained = g.add_node("Mul", vec![q_unit, gain], vec![]);
        let proj_out = add_linear(&mut g, &q_gained, &format!("rfsq.s{k}.out_proj"));
        let delta = g.add_node("Mul", vec![proj_out, fwd_f], vec![]);

        quantized = Some(match quantized {
            Some(prev) => g.add_node("Add", vec![prev, delta.clone()], vec![]),
            None => delta.clone(),
        });
        residual = g.add_node("Sub", vec![residual, delta], vec![]);
    }

    let q_latents = g.add_node_named_out(
        "Identity",
        vec![quantized.expect("at least one RFSQ stage")],
        "quantized_latents",
        vec![],
    );

    // Decoder mirror: strides [8, 8, 5, 4] + k=7 residual blocks
    let q_bdt = g.add_node(
        "Transpose",
        vec![q_latents.clone()],
        vec![OnnxAttribute::Ints {
            name: "perm".into(),
            values: vec![0, 2, 1],
        }],
    );

    let d1 = add_conv_t1d(&mut g, &q_bdt, "dec_up1", 8, 8);
    let d1 = g.silu(&d1);
    let d1_r = add_conv1d(&mut g, &d1, "dec_res1", 7, 1, 3);
    let d1_r = g.silu(&d1_r);
    let d1 = g.add_node("Add", vec![d1, d1_r], vec![]);

    let d2 = add_conv_t1d(&mut g, &d1, "dec_up2", 8, 8);
    let d2 = g.silu(&d2);
    let d2_r = add_conv1d(&mut g, &d2, "dec_res2", 7, 1, 3);
    let d2_r = g.silu(&d2_r);
    let d2 = g.add_node("Add", vec![d2, d2_r], vec![]);

    let d3 = add_conv_t1d(&mut g, &d2, "dec_up3", 5, 5);
    let d3 = g.silu(&d3);
    let d3_r = add_conv1d(&mut g, &d3, "dec_res3", 7, 1, 3);
    let d3_r = g.silu(&d3_r);
    let d3 = g.add_node("Add", vec![d3, d3_r], vec![]);

    let recon = add_conv_t1d_named(&mut g, &d3, "dec_up4", 4, 4, "reconstructed");

    g.outputs.push(OnnxValueInfo {
        name: recon,
        dtype: OnnxDtype::Float,
        dims: vec![
            DimSpec::Symbolic("batch".into()),
            DimSpec::Fixed(1),
            DimSpec::Symbolic("samples".into()),
        ],
    });
    g.outputs.push(OnnxValueInfo {
        name: q_latents,
        dtype: OnnxDtype::Float,
        dims: vec![
            DimSpec::Symbolic("batch".into()),
            DimSpec::Symbolic("frames".into()),
            DimSpec::Fixed(cfg.latent_dim as i64),
        ],
    });

    let onnx_bytes = g.serialize_model_proto();
    let out_path = out_onnx.as_ref();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::Io(format!("create onnx dir failed: {e}")))?;
    }
    fs::write(out_path, &onnx_bytes)
        .map_err(|e| CoreError::Io(format!("write codec.onnx failed: {e}")))?;
    let digest = blake3::hash(&onnx_bytes).to_hex().to_string();
    let mut b3_path = out_path.as_os_str().to_os_string();
    b3_path.push(".blake3");
    fs::write(&b3_path, &digest)
        .map_err(|e| CoreError::Io(format!("write codec.onnx.blake3 failed: {e}")))?;

    Ok(onnx_bytes.len())
}

fn add_linear(g: &mut OnnxGraphBuilder, x: &str, prefix: &str) -> String {
    let mm = g.add_node(
        "MatMul",
        vec![x.to_string(), format!("{prefix}.weight")],
        vec![],
    );
    g.add_node("Add", vec![mm, format!("{prefix}.bias")], vec![])
}

fn add_conv1d(
    g: &mut OnnxGraphBuilder,
    x: &str,
    prefix: &str,
    kernel: i64,
    stride: i64,
    pad: i64,
) -> String {
    g.add_node(
        "Conv",
        vec![
            x.to_string(),
            format!("{prefix}.weight"),
            format!("{prefix}.bias"),
        ],
        vec![
            OnnxAttribute::Ints {
                name: "kernel_shape".into(),
                values: vec![kernel],
            },
            OnnxAttribute::Ints {
                name: "strides".into(),
                values: vec![stride],
            },
            OnnxAttribute::Ints {
                name: "pads".into(),
                values: vec![pad, pad],
            },
        ],
    )
}

fn add_conv_t1d(
    g: &mut OnnxGraphBuilder,
    x: &str,
    prefix: &str,
    kernel: i64,
    stride: i64,
) -> String {
    g.add_node(
        "ConvTranspose",
        vec![
            x.to_string(),
            format!("{prefix}.weight"),
            format!("{prefix}.bias"),
        ],
        vec![
            OnnxAttribute::Ints {
                name: "kernel_shape".into(),
                values: vec![kernel],
            },
            OnnxAttribute::Ints {
                name: "strides".into(),
                values: vec![stride],
            },
            OnnxAttribute::Ints {
                name: "pads".into(),
                values: vec![0, 0],
            },
        ],
    )
}

fn add_conv_t1d_named(
    g: &mut OnnxGraphBuilder,
    x: &str,
    prefix: &str,
    kernel: i64,
    stride: i64,
    out_name: &str,
) -> String {
    g.add_node_named_out(
        "ConvTranspose",
        vec![
            x.to_string(),
            format!("{prefix}.weight"),
            format!("{prefix}.bias"),
        ],
        out_name,
        vec![
            OnnxAttribute::Ints {
                name: "kernel_shape".into(),
                values: vec![kernel],
            },
            OnnxAttribute::Ints {
                name: "strides".into(),
                values: vec![stride],
            },
            OnnxAttribute::Ints {
                name: "pads".into(),
                values: vec![0, 0],
            },
        ],
    )
}
