//! Universal hardware- and framework-agnostic `SafeTensors` + `config.json` + `BLAKE3`
//! checkpoint export and import for `CognitiveLm`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::{Embedding, Linear};
use burn::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use cognitive_core::CoreError;

use crate::config::CognitiveLmConfig;
use crate::model::CognitiveLm;

/// Saves all `CognitiveLm` weights into standard `model.safetensors`, `config.json`,
/// and `model.blake3` inside `dir`.
pub fn save_lm_safetensors<B: Backend>(
    model: &CognitiveLm<B>,
    cfg: &CognitiveLmConfig,
    dir: impl AsRef<Path>,
) -> Result<(), CoreError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::Io(format!("failed to create lm checkpoint dir: {e}")))?;

    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

    insert_embedding(&mut owned, "text_embed", &model.text_embed);
    for (k, emb) in model.user_audio_embeds.iter().enumerate() {
        insert_embedding(&mut owned, &format!("user_audio_embed.{k}"), emb);
    }
    for (k, emb) in model.agent_audio_embeds.iter().enumerate() {
        insert_embedding(&mut owned, &format!("agent_audio_embed.{k}"), emb);
    }

    for (l, blk) in model.blocks.iter().enumerate() {
        let p = format!("blocks.{l}");
        insert_1d(&mut owned, &format!("{p}.norm1.gamma"), blk.norm1.gamma.val());
        insert_linear(&mut owned, &format!("{p}.w_q"), &blk.w_q);
        insert_linear(&mut owned, &format!("{p}.w_k"), &blk.w_k);
        insert_linear(&mut owned, &format!("{p}.w_v"), &blk.w_v);
        insert_linear(&mut owned, &format!("{p}.w_o"), &blk.w_o);
        insert_linear(&mut owned, &format!("{p}.cms_proj"), &blk.cms_proj);
        insert_linear(&mut owned, &format!("{p}.cms_gate"), &blk.cms_gate);
        insert_2d(&mut owned, &format!("{p}.mhc1.h_res"), blk.mhc1.h_res_logits.val());
        insert_1d(&mut owned, &format!("{p}.mhc1.h_pre"), blk.mhc1.h_pre_logits.val());
        insert_1d(&mut owned, &format!("{p}.mhc1.h_post"), blk.mhc1.h_post_logits.val());
        insert_1d(&mut owned, &format!("{p}.norm2.gamma"), blk.norm2.gamma.val());
        insert_linear(&mut owned, &format!("{p}.ffn_gate"), &blk.ffn_gate);
        insert_linear(&mut owned, &format!("{p}.ffn_up"), &blk.ffn_up);
        insert_linear(&mut owned, &format!("{p}.ffn_down"), &blk.ffn_down);
        insert_2d(&mut owned, &format!("{p}.mhc2.h_res"), blk.mhc2.h_res_logits.val());
        insert_1d(&mut owned, &format!("{p}.mhc2.h_pre"), blk.mhc2.h_pre_logits.val());
        insert_1d(&mut owned, &format!("{p}.mhc2.h_post"), blk.mhc2.h_post_logits.val());
    }

    insert_1d(&mut owned, "final_norm.gamma", model.final_norm.gamma.val());
    insert_linear(&mut owned, "lm_head", &model.lm_head);
    insert_linear(&mut owned, "depth.in_proj", &model.depth_head.in_proj);
    for k in 0..model.depth_head.stage_heads.len() {
        insert_embedding(&mut owned, &format!("depth.embed.{k}"), &model.depth_head.stage_embeds[k]);
        insert_linear(&mut owned, &format!("depth.ffn.{k}"), &model.depth_head.stage_ffns[k]);
        insert_linear(&mut owned, &format!("depth.head.{k}"), &model.depth_head.stage_heads[k]);
    }
    insert_linear(&mut owned, "duplex_head", &model.duplex_head);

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
        .map_err(|e| CoreError::Io(format!("lm config json failed: {e}")))?;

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

/// Loads and verifies `CognitiveLm` from `model.safetensors` + `config.json` + `model.blake3`.
pub fn load_lm_safetensors<B: Backend>(
    dir: impl AsRef<Path>,
    device: &B::Device,
) -> Result<(CognitiveLm<B>, CognitiveLmConfig), CoreError> {
    let dir = dir.as_ref();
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
    let computed_hex = hasher.finalize().to_hex().to_string();
    if computed_hex != stored_hex.trim() {
        return Err(CoreError::ChecksumMismatch(
            "model.safetensors BLAKE3 integrity verification failed".into(),
        ));
    }

    let cfg: CognitiveLmConfig = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid safetensors file: {e}")))?;

    let mut model = CognitiveLm::new(&cfg, device);
    load_embedding(&st, "text_embed", &mut model.text_embed, device)?;
    for (k, emb) in model.user_audio_embeds.iter_mut().enumerate() {
        load_embedding(&st, &format!("user_audio_embed.{k}"), emb, device)?;
    }
    for (k, emb) in model.agent_audio_embeds.iter_mut().enumerate() {
        load_embedding(&st, &format!("agent_audio_embed.{k}"), emb, device)?;
    }

    for (l, blk) in model.blocks.iter_mut().enumerate() {
        let p = format!("blocks.{l}");
        blk.norm1.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.norm1.gamma"), device)?);
        load_linear(&st, &format!("{p}.w_q"), &mut blk.w_q, device)?;
        load_linear(&st, &format!("{p}.w_k"), &mut blk.w_k, device)?;
        load_linear(&st, &format!("{p}.w_v"), &mut blk.w_v, device)?;
        load_linear(&st, &format!("{p}.w_o"), &mut blk.w_o, device)?;
        load_linear(&st, &format!("{p}.cms_proj"), &mut blk.cms_proj, device)?;
        load_linear(&st, &format!("{p}.cms_gate"), &mut blk.cms_gate, device)?;
        blk.mhc1.h_res_logits = Param::from_tensor(read_2d(&st, &format!("{p}.mhc1.h_res"), device)?);
        blk.mhc1.h_pre_logits = Param::from_tensor(read_1d(&st, &format!("{p}.mhc1.h_pre"), device)?);
        blk.mhc1.h_post_logits = Param::from_tensor(read_1d(&st, &format!("{p}.mhc1.h_post"), device)?);
        blk.norm2.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.norm2.gamma"), device)?);
        load_linear(&st, &format!("{p}.ffn_gate"), &mut blk.ffn_gate, device)?;
        load_linear(&st, &format!("{p}.ffn_up"), &mut blk.ffn_up, device)?;
        load_linear(&st, &format!("{p}.ffn_down"), &mut blk.ffn_down, device)?;
        blk.mhc2.h_res_logits = Param::from_tensor(read_2d(&st, &format!("{p}.mhc2.h_res"), device)?);
        blk.mhc2.h_pre_logits = Param::from_tensor(read_1d(&st, &format!("{p}.mhc2.h_pre"), device)?);
        blk.mhc2.h_post_logits = Param::from_tensor(read_1d(&st, &format!("{p}.mhc2.h_post"), device)?);
    }

    model.final_norm.gamma = Param::from_tensor(read_1d(&st, "final_norm.gamma", device)?);
    load_linear(&st, "lm_head", &mut model.lm_head, device)?;
    load_linear(&st, "depth.in_proj", &mut model.depth_head.in_proj, device)?;
    for k in 0..model.depth_head.stage_heads.len() {
        load_embedding(&st, &format!("depth.embed.{k}"), &mut model.depth_head.stage_embeds[k], device)?;
        load_linear(&st, &format!("depth.ffn.{k}"), &mut model.depth_head.stage_ffns[k], device)?;
        load_linear(&st, &format!("depth.head.{k}"), &mut model.depth_head.stage_heads[k], device)?;
    }
    load_linear(&st, "duplex_head", &mut model.duplex_head, device)?;

    Ok((model, cfg))
}

fn tensor_to_le<B: Backend, const D: usize>(t: Tensor<B, D>) -> (Vec<usize>, Vec<u8>) {
    let shape = t.dims().to_vec();
    let floats: Vec<f32> = t
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap_or_default();
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    (shape, bytes)
}

fn insert_1d<B: Backend>(map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>, name: &str, t: Tensor<B, 1>) {
    map.insert(name.to_string(), tensor_to_le(t));
}

fn insert_2d<B: Backend>(map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>, name: &str, t: Tensor<B, 2>) {
    map.insert(name.to_string(), tensor_to_le(t));
}

fn insert_embedding<B: Backend>(map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>, name: &str, emb: &Embedding<B>) {
    map.insert(format!("{name}.weight"), tensor_to_le(emb.weight.val()));
}

fn insert_linear<B: Backend>(map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>, name: &str, lin: &Linear<B>) {
    map.insert(format!("{name}.weight"), tensor_to_le(lin.weight.val()));
    if let Some(ref b) = lin.bias {
        map.insert(format!("{name}.bias"), tensor_to_le(b.val()));
    }
}

fn read_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let view = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing tensor `{name}`: {e}")))?;
    if view.dtype() != Dtype::F32 {
        return Err(CoreError::InvalidData(format!("tensor `{name}` expected F32")));
    }
    let floats: Vec<f32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    Ok((view.shape().to_vec(), floats))
}

fn read_1d<B: Backend>(st: &SafeTensors<'_>, name: &str, device: &B::Device) -> Result<Tensor<B, 1>, CoreError> {
    let (shape, floats) = read_f32(st, name)?;
    if shape.len() != 1 {
        return Err(CoreError::InvalidData(format!("expected 1D tensor `{name}`")));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device))
}

fn read_2d<B: Backend>(st: &SafeTensors<'_>, name: &str, device: &B::Device) -> Result<Tensor<B, 2>, CoreError> {
    let (shape, floats) = read_f32(st, name)?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!("expected 2D tensor `{name}`")));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device).reshape([shape[0], shape[1]]))
}

fn load_embedding<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    emb: &mut Embedding<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    emb.weight = Param::from_tensor(read_2d(st, &format!("{name}.weight"), device)?);
    Ok(())
}

fn load_linear<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    lin: &mut Linear<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    lin.weight = Param::from_tensor(read_2d(st, &format!("{name}.weight"), device)?);
    if lin.bias.is_some() {
        lin.bias = Some(Param::from_tensor(read_1d(st, &format!("{name}.bias"), device)?));
    }
    Ok(())
}
