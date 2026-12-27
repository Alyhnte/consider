//! Universal hardware- and framework-agnostic `SafeTensors` + `vision_config.json` + `BLAKE3`
//! checkpoint export and import for `ConsiderVisionEncoder`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::Linear;
use burn::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use cognitive_core::CoreError;

use crate::encoder::{ConsiderVisionEncoder, VisionEncoderConfig};

/// Domain separator for `ConsiderVisionEncoder` `BLAKE3` integrity digests.
pub const VISION_BLAKE3_DOMAIN: &[u8] = b"consider::vision-safetensors-v1";

/// Saves all `ConsiderVisionEncoder` weights into `vision.safetensors`, `vision_config.json`,
/// and `vision.blake3` inside `dir`.
pub fn save_vision_safetensors<B: Backend>(
    model: &ConsiderVisionEncoder<B>,
    cfg: &VisionEncoderConfig,
    dir: impl AsRef<Path>,
) -> Result<(), CoreError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::Io(format!("create vision checkpoint dir failed: {e}")))?;

    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

    insert_linear(&mut owned, "patch_proj", &model.patch_proj);
    insert_linear(&mut owned, "patch_refine", &model.patch_refine);
    insert_2d(&mut owned, "stream_embed", model.stream_embed.val());
    insert_linear(&mut owned, "merge_proj", &model.merge_proj);

    for (l, blk) in model.blocks.iter().enumerate() {
        let p = format!("blocks.{l}");
        insert_1d(&mut owned, &format!("{p}.norm1.gamma"), blk.norm1.gamma.val());
        insert_linear(&mut owned, &format!("{p}.w_q"), &blk.w_q);
        insert_linear(&mut owned, &format!("{p}.w_k"), &blk.w_k);
        insert_linear(&mut owned, &format!("{p}.w_v"), &blk.w_v);
        insert_linear(&mut owned, &format!("{p}.w_o"), &blk.w_o);
        insert_1d(&mut owned, &format!("{p}.norm2.gamma"), blk.norm2.gamma.val());
        insert_linear(&mut owned, &format!("{p}.ffn_gate"), &blk.ffn_gate);
        insert_linear(&mut owned, &format!("{p}.ffn_up"), &blk.ffn_up);
        insert_linear(&mut owned, &format!("{p}.ffn_down"), &blk.ffn_down);
    }

    insert_1d(&mut owned, "final_norm.gamma", model.final_norm.gamma.val());
    insert_linear(&mut owned, "out_proj", &model.out_proj);
    insert_linear(&mut owned, "salience_head", &model.salience_head);
    insert_linear(&mut owned, "recon_up", &model.recon_up);
    insert_linear(&mut owned, "recon_head", &model.recon_head);

    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(name, (shape, bytes))| {
            let tv = TensorView::new(Dtype::F32, shape.clone(), bytes.as_slice())
                .map_err(|e| CoreError::Io(format!("safetensors view error on {name}: {e}")))?;
            Ok((name.clone(), tv))
        })
        .collect::<Result<Vec<_>, CoreError>>()?;

    let st_bytes = safetensors::serialize(views, None)
        .map_err(|e| CoreError::Io(format!("vision safetensors serialize failed: {e}")))?;
    let cfg_json = serde_json::to_string_pretty(cfg)
        .map_err(|e| CoreError::Io(format!("vision config json failed: {e}")))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(VISION_BLAKE3_DOMAIN);
    hasher.update(cfg_json.as_bytes());
    hasher.update(&st_bytes);
    let digest_hex = hasher.finalize().to_hex().to_string();

    fs::write(dir.join("vision.safetensors"), &st_bytes)
        .map_err(|e| CoreError::Io(format!("write vision.safetensors failed: {e}")))?;
    fs::write(dir.join("vision_config.json"), &cfg_json)
        .map_err(|e| CoreError::Io(format!("write vision_config.json failed: {e}")))?;
    fs::write(dir.join("vision.blake3"), &digest_hex)
        .map_err(|e| CoreError::Io(format!("write vision.blake3 failed: {e}")))?;
    Ok(())
}

/// Loads and `BLAKE3`-verifies `ConsiderVisionEncoder` from `dir`.
pub fn load_vision_safetensors<B: Backend>(
    dir: impl AsRef<Path>,
    device: &B::Device,
) -> Result<(ConsiderVisionEncoder<B>, VisionEncoderConfig), CoreError> {
    let dir = dir.as_ref();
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
    let computed_hex = hasher.finalize().to_hex().to_string();
    if computed_hex != stored_hex.trim() {
        return Err(CoreError::ChecksumMismatch(
            "vision.safetensors BLAKE3 integrity verification failed".into(),
        ));
    }

    let cfg: VisionEncoderConfig = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid vision_config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid vision safetensors: {e}")))?;

    let mut model = ConsiderVisionEncoder::new(&cfg, device);
    load_linear(&st, "patch_proj", &mut model.patch_proj, device)?;
    load_linear(&st, "patch_refine", &mut model.patch_refine, device)?;
    model.stream_embed = Param::from_tensor(read_2d(&st, "stream_embed", device)?);
    load_linear(&st, "merge_proj", &mut model.merge_proj, device)?;

    for (l, blk) in model.blocks.iter_mut().enumerate() {
        let p = format!("blocks.{l}");
        blk.norm1.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.norm1.gamma"), device)?);
        load_linear(&st, &format!("{p}.w_q"), &mut blk.w_q, device)?;
        load_linear(&st, &format!("{p}.w_k"), &mut blk.w_k, device)?;
        load_linear(&st, &format!("{p}.w_v"), &mut blk.w_v, device)?;
        load_linear(&st, &format!("{p}.w_o"), &mut blk.w_o, device)?;
        blk.norm2.gamma = Param::from_tensor(read_1d(&st, &format!("{p}.norm2.gamma"), device)?);
        load_linear(&st, &format!("{p}.ffn_gate"), &mut blk.ffn_gate, device)?;
        load_linear(&st, &format!("{p}.ffn_up"), &mut blk.ffn_up, device)?;
        load_linear(&st, &format!("{p}.ffn_down"), &mut blk.ffn_down, device)?;
    }

    model.final_norm.gamma = Param::from_tensor(read_1d(&st, "final_norm.gamma", device)?);
    load_linear(&st, "out_proj", &mut model.out_proj, device)?;
    load_linear(&st, "salience_head", &mut model.salience_head, device)?;
    load_linear(&st, "recon_up", &mut model.recon_up, device)?;
    load_linear(&st, "recon_head", &mut model.recon_head, device)?;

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

fn insert_1d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, 1>,
) {
    map.insert(name.to_string(), tensor_to_le(t));
}

fn insert_2d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, 2>,
) {
    map.insert(name.to_string(), tensor_to_le(t));
}

fn insert_linear<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    lin: &Linear<B>,
) {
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
        return Err(CoreError::InvalidData(format!(
            "tensor `{name}` expected F32"
        )));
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

fn read_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>, CoreError> {
    let (shape, floats) = read_f32(st, name)?;
    if shape.len() != 1 {
        return Err(CoreError::InvalidData(format!(
            "expected 1D tensor `{name}`"
        )));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device))
}

fn read_2d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>, CoreError> {
    let (shape, floats) = read_f32(st, name)?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!(
            "expected 2D tensor `{name}`"
        )));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device).reshape([shape[0], shape[1]]))
}

fn load_linear<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    lin: &mut Linear<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    lin.weight = Param::from_tensor(read_2d(st, &format!("{name}.weight"), device)?);
    if lin.bias.is_some() {
        lin.bias = Some(Param::from_tensor(read_1d(
            st,
            &format!("{name}.bias"),
            device,
        )?));
    }
    Ok(())
}
