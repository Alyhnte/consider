//! PyTorch-interoperable `SafeTensors` + `config.json` + `BLAKE3` I/O for `ConsiderV10Lm`.
//!
//! Directly reads and writes the exact Burn `[in, out]` tensor layout produced by
//! `integrations/pytorch/consider_hf/modeling_consider.py` (including `v10-final` and `v10-si1`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::{Embedding, Linear};
use burn::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use cognitive_core::CoreError;

use crate::v10::{ConsiderV10Config, ConsiderV10Lm};

/// Saves `ConsiderV10Lm` weights into `model.safetensors`, `config.json`, and `model.blake3`.
pub fn save_v10_safetensors<B: Backend>(
    model: &ConsiderV10Lm<B>,
    cfg: &ConsiderV10Config,
    dir: impl AsRef<Path>,
) -> Result<(), CoreError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::Io(format!("failed to create v10 checkpoint dir: {e}")))?;

    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    insert_embedding(&mut owned, "text_embed", &model.text_embed);

    for (l, blk) in model.blocks.iter().enumerate() {
        let p = format!("blocks.{l}");
        insert_1d(&mut owned, &format!("{p}.norm1.gamma"), blk.norm1.gamma.val());
        insert_linear(&mut owned, &format!("{p}.w_q"), &blk.w_q);
        insert_linear(&mut owned, &format!("{p}.w_k"), &blk.w_k);
        insert_linear(&mut owned, &format!("{p}.w_v"), &blk.w_v);
        insert_linear(&mut owned, &format!("{p}.w_o"), &blk.w_o);
        insert_1d(&mut owned, &format!("{p}.q_norm.gamma"), blk.q_norm.gamma.val());
        insert_1d(&mut owned, &format!("{p}.k_norm.gamma"), blk.k_norm.gamma.val());
        if let Some(gate) = &blk.attn_gate {
            insert_linear(&mut owned, &format!("{p}.attn_gate"), gate);
        }
        if let Some(sink) = &blk.attn_sink {
            insert_1d(&mut owned, &format!("{p}.attn_sink"), sink.val());
        }
        if let Some(ss) = &blk.ssmax_raw {
            insert_1d(&mut owned, &format!("{p}.ssmax_raw"), ss.val());
        }
        if let Some(vr) = &blk.v_res_logit {
            insert_scalar_from_1d(&mut owned, &format!("{p}.v_res_logit"), vr.val());
        }
        if let Some(pn1) = &blk.post_norm1 {
            insert_1d(&mut owned, &format!("{p}.post_norm1.gamma"), pn1.gamma.val());
        }
        if let Some(rd) = &blk.reslorb_down {
            insert_linear(&mut owned, &format!("{p}.reslorb_down"), rd);
        }
        if let Some(ru) = &blk.reslorb_up {
            insert_linear(&mut owned, &format!("{p}.reslorb_up"), ru);
        }
        insert_1d(&mut owned, &format!("{p}.norm2.gamma"), blk.norm2.gamma.val());
        insert_linear(&mut owned, &format!("{p}.ffn_gate"), &blk.ffn_gate);
        insert_linear(&mut owned, &format!("{p}.ffn_up"), &blk.ffn_up);
        insert_linear(&mut owned, &format!("{p}.ffn_down"), &blk.ffn_down);
        if let Some(pn2) = &blk.post_norm2 {
            insert_1d(&mut owned, &format!("{p}.post_norm2.gamma"), pn2.gamma.val());
        }
    }

    for (i, mx) in model.attn_res_mixers.iter().enumerate() {
        insert_1d(&mut owned, &format!("attn_res.{i}.query"), mx.query.val());
    }
    insert_2d(&mut owned, "loop_scales", model.loop_scales.val());
    insert_1d(&mut owned, "final_norm.gamma", model.final_norm.gamma.val());

    if let Some(mh) = &model.mtp_head {
        insert_1d(&mut owned, "mtp_h_norm.gamma", mh.h_norm.gamma.val());
        insert_1d(&mut owned, "mtp_e_norm.gamma", mh.e_norm.gamma.val());
        insert_linear(&mut owned, "mtp_proj", &mh.proj);
        insert_linear(&mut owned, "mtp_gate", &mh.gate);
        insert_linear(&mut owned, "mtp_up", &mh.up);
        insert_linear(&mut owned, "mtp_down", &mh.down);
        insert_1d(&mut owned, "mtp_norm.gamma", mh.out_norm.gamma.val());
    }

    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(name, (shape, bytes))| {
            let tv = TensorView::new(Dtype::F32, shape.clone(), bytes.as_slice())
                .map_err(|e| CoreError::Io(format!("safetensors view error on {name}: {e}")))?;
            Ok((name.clone(), tv))
        })
        .collect::<Result<Vec<_>, CoreError>>()?;

    let st_bytes = safetensors::serialize(views, None)
        .map_err(|e| CoreError::Io(format!("safetensors serialize failed: {e}")))?;
    let cfg_json = serde_json::to_string_pretty(cfg)
        .map_err(|e| CoreError::Io(format!("v10 config json failed: {e}")))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"consider::lm-safetensors-v1");
    hasher.update(cfg_json.as_bytes());
    hasher.update(&st_bytes);
    let digest_hex = hasher.finalize().to_hex().to_string();

    fs::write(dir.join("model.safetensors"), &st_bytes)
        .map_err(|e| CoreError::Io(format!("write model.safetensors failed: {e}")))?;
    fs::write(dir.join("config.json"), &cfg_json)
        .map_err(|e| CoreError::Io(format!("write config.json failed: {e}")))?;
    fs::write(dir.join("model.blake3"), &digest_hex)
        .map_err(|e| CoreError::Io(format!("write model.blake3 failed: {e}")))?;
    Ok(())
}

/// Loads `ConsiderV10Lm` from a Pure-Rust or PyTorch `v10-final` SafeTensors checkpoint.
pub fn load_v10_safetensors<B: Backend>(
    dir: impl AsRef<Path>,
    device: &B::Device,
) -> Result<(ConsiderV10Lm<B>, ConsiderV10Config), CoreError> {
    let dir = dir.as_ref();
    let st_bytes = fs::read(dir.join("model.safetensors"))
        .map_err(|e| CoreError::Io(format!("read model.safetensors failed: {e}")))?;
    let cfg_json = fs::read_to_string(dir.join("config.json"))
        .map_err(|e| CoreError::Io(format!("read config.json failed: {e}")))?;

    let b3_path = dir.join("model.blake3");
    if b3_path.is_file() {
        let stored_hex = fs::read_to_string(&b3_path)
            .map_err(|e| CoreError::Io(format!("read model.blake3 failed: {e}")))?;
        let mut h_raw = blake3::Hasher::new();
        h_raw.update(b"consider::lm-safetensors-v1");
        h_raw.update(cfg_json.as_bytes());
        h_raw.update(&st_bytes);
        let c_raw = h_raw.finalize().to_hex().to_string();
        let cfg_lf = cfg_json.replace("\r\n", "\n");
        let mut h_lf = blake3::Hasher::new();
        h_lf.update(b"consider::lm-safetensors-v1");
        h_lf.update(cfg_lf.as_bytes());
        h_lf.update(&st_bytes);
        let c_lf = h_lf.finalize().to_hex().to_string();
        if c_raw != stored_hex.trim() && c_lf != stored_hex.trim() {
            return Err(CoreError::ChecksumMismatch(
                "v10 model.safetensors BLAKE3 checksum mismatch".into(),
            ));
        }
    }

    let cfg: ConsiderV10Config = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid v10 config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid safetensors file: {e}")))?;

    let mut model = ConsiderV10Lm::new(&cfg, device);
    load_embedding(&st, "text_embed", &mut model.text_embed, device)?;

    for (l, blk) in model.blocks.iter_mut().enumerate() {
        let p = format!("blocks.{l}");
        blk.norm1.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.norm1.gamma"), device)?);
        load_linear(&st, &format!("{p}.w_q"), &mut blk.w_q, device)?;
        load_linear(&st, &format!("{p}.w_k"), &mut blk.w_k, device)?;
        load_linear(&st, &format!("{p}.w_v"), &mut blk.w_v, device)?;
        load_linear(&st, &format!("{p}.w_o"), &mut blk.w_o, device)?;
        blk.q_norm.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.q_norm.gamma"), device)?);
        blk.k_norm.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.k_norm.gamma"), device)?);
        if let Some(gate) = &mut blk.attn_gate {
            load_linear(&st, &format!("{p}.attn_gate"), gate, device)?;
        }
        if let Some(sink) = &mut blk.attn_sink {
            *sink = Param::from_tensor(read_1d(&st, &format!("{p}.attn_sink"), device)?);
        }
        if let Some(ss) = &mut blk.ssmax_raw {
            *ss = Param::from_tensor(read_1d(&st, &format!("{p}.ssmax_raw"), device)?);
        }
        if let Some(vr) = &mut blk.v_res_logit {
            *vr = Param::from_tensor(read_scalar_as_1d(&st, &format!("{p}.v_res_logit"), device)?);
        }
        if let Some(pn1) = &mut blk.post_norm1 {
            pn1.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.post_norm1.gamma"), device)?);
        }
        if let Some(rd) = &mut blk.reslorb_down {
            load_linear(&st, &format!("{p}.reslorb_down"), rd, device)?;
        }
        if let Some(ru) = &mut blk.reslorb_up {
            load_linear(&st, &format!("{p}.reslorb_up"), ru, device)?;
        }
        blk.norm2.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.norm2.gamma"), device)?);
        load_linear(&st, &format!("{p}.ffn_gate"), &mut blk.ffn_gate, device)?;
        load_linear(&st, &format!("{p}.ffn_up"), &mut blk.ffn_up, device)?;
        load_linear(&st, &format!("{p}.ffn_down"), &mut blk.ffn_down, device)?;
        if let Some(pn2) = &mut blk.post_norm2 {
            pn2.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.post_norm2.gamma"), device)?);
        }
    }

    for (i, mx) in model.attn_res_mixers.iter_mut().enumerate() {
        mx.query = Param::from_tensor(read_1d(&st, &format!("attn_res.{i}.query"), device)?);
    }
    if st.tensor("loop_scales").is_ok() {
        model.loop_scales = Param::from_tensor(read_2d(&st, "loop_scales", device)?);
    }
    model.final_norm.gamma = Param::from_tensor(read_1d(&st, "final_norm.gamma", device)?);

    if let Some(mh) = &mut model.mtp_head {
        mh.h_norm.gamma = Param::from_tensor(read_1d(&st, "mtp_h_norm.gamma", device)?);
        mh.e_norm.gamma = Param::from_tensor(read_1d(&st, "mtp_e_norm.gamma", device)?);
        load_linear(&st, "mtp_proj", &mut mh.proj, device)?;
        load_linear(&st, "mtp_gate", &mut mh.gate, device)?;
        load_linear(&st, "mtp_up", &mut mh.up, device)?;
        load_linear(&st, "mtp_down", &mut mh.down, device)?;
        mh.out_norm.gamma = Param::from_tensor(read_1d(&st, "mtp_norm.gamma", device)?);
    }

    Ok((model, cfg))
}

fn tensor_to_le_bytes(floats: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for &f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

fn le_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, CoreError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(CoreError::InvalidData("invalid f32 tensor byte length".into()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn insert_1d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, 1>,
) {
    let [n] = t.dims();
    let vals: Vec<f32> = t.into_data().convert::<f32>().into_vec().unwrap_or_default();
    map.insert(name.to_string(), (vec![n], tensor_to_le_bytes(&vals)));
}

fn insert_scalar_from_1d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, 1>,
) {
    let vals: Vec<f32> = t.into_data().convert::<f32>().into_vec().unwrap_or_default();
    map.insert(name.to_string(), (vec![], tensor_to_le_bytes(&vals[..1])));
}

fn insert_2d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, 2>,
) {
    let [r, c] = t.dims();
    let vals: Vec<f32> = t.into_data().convert::<f32>().into_vec().unwrap_or_default();
    map.insert(name.to_string(), (vec![r, c], tensor_to_le_bytes(&vals)));
}

fn insert_linear<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    lin: &Linear<B>,
) {
    insert_2d(map, &format!("{prefix}.weight"), lin.weight.val());
    if let Some(bias) = &lin.bias {
        insert_1d(map, &format!("{prefix}.bias"), bias.val());
    }
}

fn insert_embedding<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    emb: &Embedding<B>,
) {
    insert_2d(map, &format!("{prefix}.weight"), emb.weight.val());
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let tv = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing tensor `{name}`: {e}")))?;
    if tv.dtype() != Dtype::F32 {
        return Err(CoreError::InvalidData(format!(
            "tensor `{name}` dtype {:?} unsupported (expected F32)",
            tv.dtype()
        )));
    }
    Ok((tv.shape().to_vec(), le_bytes_to_f32(tv.data())?))
}

fn read_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>, CoreError> {
    let (shape, vals) = read_f32_tensor(st, name)?;
    if shape.len() != 1 {
        return Err(CoreError::InvalidData(format!("expected 1D `{name}`, got {shape:?}")));
    }
    Ok(Tensor::<B, 1>::from_floats(vals.as_slice(), device))
}

fn read_scalar_as_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>, CoreError> {
    let (shape, vals) = read_f32_tensor(st, name)?;
    if vals.len() != 1 || shape.len() > 1 {
        return Err(CoreError::InvalidData(format!(
            "expected scalar/1-elem `{name}`, got {shape:?}"
        )));
    }
    Ok(Tensor::<B, 1>::from_floats(vals.as_slice(), device))
}

fn read_2d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>, CoreError> {
    let (shape, vals) = read_f32_tensor(st, name)?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!("expected 2D `{name}`, got {shape:?}")));
    }
    Ok(Tensor::<B, 1>::from_floats(vals.as_slice(), device).reshape([shape[0], shape[1]]))
}

fn load_linear<B: Backend>(
    st: &SafeTensors<'_>,
    prefix: &str,
    lin: &mut Linear<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    lin.weight = Param::from_tensor(read_2d(st, &format!("{prefix}.weight"), device)?);
    if let Some(bias) = &mut lin.bias {
        *bias = Param::from_tensor(read_1d(st, &format!("{prefix}.bias"), device)?);
    }
    Ok(())
}

fn load_embedding<B: Backend>(
    st: &SafeTensors<'_>,
    prefix: &str,
    emb: &mut Embedding<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    emb.weight = Param::from_tensor(read_2d(st, &format!("{prefix}.weight"), device)?);
    Ok(())
}
