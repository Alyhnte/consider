//! Universal hardware- and framework-agnostic `SafeTensors` + `config.json` + `BLAKE3`
//! serialization for `RfsqAudioCodec`.
//!
//! Ensures weights trained on AMD RX 7900 XTX (Vulkan) can be loaded identically on
//! NVIDIA CUDA, Apple Metal, Intel Arc, CPUs, or exported to NPUs/TPUs without lock-in.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::Linear;
use burn::nn::conv::{Conv1d, ConvTranspose1d};
use burn::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use cognitive_core::CoreError;

use crate::codec::{AudioCodecConfig, RfsqAudioCodec};

/// Saves `RfsqAudioCodec` weights as standard `codec.safetensors`, `codec_config.json`,
/// and a `codec.blake3` integrity digest inside `dir`.
pub fn save_codec_safetensors<B: Backend>(
    codec: &RfsqAudioCodec<B>,
    cfg: &AudioCodecConfig,
    dir: impl AsRef<Path>,
) -> Result<(), CoreError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::Io(format!("failed to create codec checkpoint dir: {e}")))?;

    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

    insert_conv1d(&mut owned, "enc_down1", &codec.enc_down1);
    insert_conv1d(&mut owned, "enc_res1", &codec.enc_res1);
    insert_conv1d(&mut owned, "enc_down2", &codec.enc_down2);
    insert_conv1d(&mut owned, "enc_res2", &codec.enc_res2);
    insert_conv1d(&mut owned, "enc_down3", &codec.enc_down3);
    insert_conv1d(&mut owned, "enc_res3", &codec.enc_res3);
    insert_conv1d(&mut owned, "enc_down4", &codec.enc_down4);

    for (idx, st) in codec.quantizer.stages.iter().enumerate() {
        insert_linear(&mut owned, &format!("rfsq.s{idx}.in_proj"), &st.in_proj);
        insert_linear(&mut owned, &format!("rfsq.s{idx}.out_proj"), &st.out_proj);
        insert_tensor_1d(&mut owned, &format!("rfsq.s{idx}.scale"), st.scale.val());
    }

    insert_conv_t1d(&mut owned, "dec_up1", &codec.dec_up1);
    insert_conv1d(&mut owned, "dec_res1", &codec.dec_res1);
    insert_conv_t1d(&mut owned, "dec_up2", &codec.dec_up2);
    insert_conv1d(&mut owned, "dec_res2", &codec.dec_res2);
    insert_conv_t1d(&mut owned, "dec_up3", &codec.dec_up3);
    insert_conv1d(&mut owned, "dec_res3", &codec.dec_res3);
    insert_conv_t1d(&mut owned, "dec_up4", &codec.dec_up4);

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
        .map_err(|e| CoreError::Io(format!("codec config json failed: {e}")))?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"consider::codec-safetensors-v1");
    hasher.update(cfg_json.as_bytes());
    hasher.update(&st_bytes);
    let digest_hex = hasher.finalize().to_hex().to_string();

    fs::write(dir.join("codec.safetensors"), &st_bytes)
        .map_err(|e| CoreError::Io(format!("write codec.safetensors failed: {e}")))?;
    fs::write(dir.join("codec_config.json"), &cfg_json)
        .map_err(|e| CoreError::Io(format!("write codec_config.json failed: {e}")))?;
    fs::write(dir.join("codec.blake3"), &digest_hex)
        .map_err(|e| CoreError::Io(format!("write codec.blake3 failed: {e}")))?;

    Ok(())
}

/// Loads and verifies `RfsqAudioCodec` from `codec.safetensors` + `codec_config.json` + `codec.blake3`.
pub fn load_codec_safetensors<B: Backend>(
    dir: impl AsRef<Path>,
    device: &B::Device,
) -> Result<(RfsqAudioCodec<B>, AudioCodecConfig), CoreError> {
    let dir = dir.as_ref();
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
    let computed_hex = hasher.finalize().to_hex().to_string();
    if computed_hex != stored_hex.trim() {
        return Err(CoreError::ChecksumMismatch(
            "codec.safetensors BLAKE3 integrity verification failed".into(),
        ));
    }

    let cfg: AudioCodecConfig = serde_json::from_str(&cfg_json)
        .map_err(|e| CoreError::InvalidData(format!("invalid codec_config.json: {e}")))?;
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| CoreError::InvalidData(format!("invalid safetensors file: {e}")))?;

    let mut codec = RfsqAudioCodec::new(&cfg, device);
    load_conv1d(&st, "enc_down1", &mut codec.enc_down1, device)?;
    load_conv1d(&st, "enc_res1", &mut codec.enc_res1, device)?;
    load_conv1d(&st, "enc_down2", &mut codec.enc_down2, device)?;
    load_conv1d(&st, "enc_res2", &mut codec.enc_res2, device)?;
    load_conv1d(&st, "enc_down3", &mut codec.enc_down3, device)?;
    load_conv1d(&st, "enc_res3", &mut codec.enc_res3, device)?;
    load_conv1d(&st, "enc_down4", &mut codec.enc_down4, device)?;

    for (idx, stage) in codec.quantizer.stages.iter_mut().enumerate() {
        load_linear(&st, &format!("rfsq.s{idx}.in_proj"), &mut stage.in_proj, device)?;
        load_linear(&st, &format!("rfsq.s{idx}.out_proj"), &mut stage.out_proj, device)?;
        stage.scale = Param::from_tensor(read_tensor_1d(&st, &format!("rfsq.s{idx}.scale"), device)?);
    }

    load_conv_t1d(&st, "dec_up1", &mut codec.dec_up1, device)?;
    load_conv1d(&st, "dec_res1", &mut codec.dec_res1, device)?;
    load_conv_t1d(&st, "dec_up2", &mut codec.dec_up2, device)?;
    load_conv1d(&st, "dec_res2", &mut codec.dec_res2, device)?;
    load_conv_t1d(&st, "dec_up3", &mut codec.dec_up3, device)?;
    load_conv1d(&st, "dec_res3", &mut codec.dec_res3, device)?;
    load_conv_t1d(&st, "dec_up4", &mut codec.dec_up4, device)?;

    Ok((codec, cfg))
}

fn tensor_to_le_bytes<B: Backend, const D: usize>(t: Tensor<B, D>) -> (Vec<usize>, Vec<u8>) {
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

fn insert_tensor_1d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    t: Tensor<B, 1>,
) {
    map.insert(name.to_string(), tensor_to_le_bytes(t));
}

fn insert_linear<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    layer: &Linear<B>,
) {
    map.insert(
        format!("{prefix}.weight"),
        tensor_to_le_bytes(layer.weight.val()),
    );
    if let Some(ref b) = layer.bias {
        map.insert(format!("{prefix}.bias"), tensor_to_le_bytes(b.val()));
    }
}

fn insert_conv1d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    layer: &Conv1d<B>,
) {
    map.insert(
        format!("{prefix}.weight"),
        tensor_to_le_bytes(layer.weight.val()),
    );
    if let Some(ref b) = layer.bias {
        map.insert(format!("{prefix}.bias"), tensor_to_le_bytes(b.val()));
    }
}

fn insert_conv_t1d<B: Backend>(
    map: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    layer: &ConvTranspose1d<B>,
) {
    map.insert(
        format!("{prefix}.weight"),
        tensor_to_le_bytes(layer.weight.val()),
    );
    if let Some(ref b) = layer.bias {
        map.insert(format!("{prefix}.bias"), tensor_to_le_bytes(b.val()));
    }
}

fn read_f32_vec(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let view = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing tensor `{name}`: {e}")))?;
    if view.dtype() != Dtype::F32 {
        return Err(CoreError::InvalidData(format!(
            "tensor `{name}` expected F32, got {:?}",
            view.dtype()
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

fn read_tensor_1d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 1>, CoreError> {
    let (shape, floats) = read_f32_vec(st, name)?;
    if shape.len() != 1 {
        return Err(CoreError::InvalidData(format!("expected 1D tensor `{name}`")));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device))
}

fn read_tensor_2d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 2>, CoreError> {
    let (shape, floats) = read_f32_vec(st, name)?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!("expected 2D tensor `{name}`")));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device).reshape([shape[0], shape[1]]))
}

fn read_tensor_3d<B: Backend>(
    st: &SafeTensors<'_>,
    name: &str,
    device: &B::Device,
) -> Result<Tensor<B, 3>, CoreError> {
    let (shape, floats) = read_f32_vec(st, name)?;
    if shape.len() != 3 {
        return Err(CoreError::InvalidData(format!("expected 3D tensor `{name}`")));
    }
    Ok(Tensor::<B, 1>::from_floats(floats.as_slice(), device)
        .reshape([shape[0], shape[1], shape[2]]))
}

fn load_linear<B: Backend>(
    st: &SafeTensors<'_>,
    prefix: &str,
    layer: &mut Linear<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    layer.weight = Param::from_tensor(read_tensor_2d(st, &format!("{prefix}.weight"), device)?);
    if layer.bias.is_some() {
        layer.bias = Some(Param::from_tensor(read_tensor_1d(
            st,
            &format!("{prefix}.bias"),
            device,
        )?));
    }
    Ok(())
}

fn load_conv1d<B: Backend>(
    st: &SafeTensors<'_>,
    prefix: &str,
    layer: &mut Conv1d<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    layer.weight = Param::from_tensor(read_tensor_3d(st, &format!("{prefix}.weight"), device)?);
    if layer.bias.is_some() {
        layer.bias = Some(Param::from_tensor(read_tensor_1d(
            st,
            &format!("{prefix}.bias"),
            device,
        )?));
    }
    Ok(())
}

fn load_conv_t1d<B: Backend>(
    st: &SafeTensors<'_>,
    prefix: &str,
    layer: &mut ConvTranspose1d<B>,
    device: &B::Device,
) -> Result<(), CoreError> {
    layer.weight = Param::from_tensor(read_tensor_3d(st, &format!("{prefix}.weight"), device)?);
    if layer.bias.is_some() {
        layer.bias = Some(Param::from_tensor(read_tensor_1d(
            st,
            &format!("{prefix}.bias"),
            device,
        )?));
    }
    Ok(())
}
