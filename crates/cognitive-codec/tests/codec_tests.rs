#![recursion_limit = "256"]

use std::collections::HashSet;
use std::f32::consts::PI;

use burn::backend::{Autodiff, NdArray};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;

use cognitive_codec::{
    AudioCodecConfig, FSQ_VOCAB_SIZE, RfsqAudioCodec, load_codec_safetensors, reconstruction_loss,
    save_codec_safetensors,
};

fn synth_speech_like_batch<B: Backend>(
    batch: usize,
    frames: usize,
    device: &B::Device,
) -> Tensor<B, 3> {
    let samples = frames * 1280;
    let sr = 16_000.0_f32;
    let mut flat = Vec::with_capacity(batch * samples);
    for b in 0..batch {
        let f0 = 180.0 + (b as f32) * 55.0;
        for i in 0..samples {
            let t = i as f32 / sr;
            let env = 0.5 + 0.5 * (2.0 * PI * 3.5 * t).sin();
            let s = env
                * (0.45 * (2.0 * PI * f0 * t).sin()
                    + 0.25 * (2.0 * PI * (2.0 * f0) * t).sin()
                    + 0.12 * (2.0 * PI * (3.0 * f0) * t).sin());
            flat.push(s.clamp(-0.95, 0.95));
        }
    }
    Tensor::<B, 1>::from_floats(flat.as_slice(), device).reshape([batch, 1, samples])
}

#[test]
fn rfsq_80ms_codec_trains_converges_and_roundtrips_safetensors_on_cpu() {
    type TrainB = Autodiff<NdArray<f32>>;
    let device = Default::default();

    let cfg = AudioCodecConfig {
        sample_rate_hz: 16_000,
        frame_samples: 1280,
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 8,
    };

    let mut codec = RfsqAudioCodec::<TrainB>::new(&cfg, &device);
    let mut optim = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let wav = synth_speech_like_batch::<TrainB>(2, 2, &device); // 2 x 160 ms (2 frames @ 12.5 Hz)

    let out0 = codec.forward(wav.clone());
    assert_eq!(out0.reconstructed.dims(), [2, 1, 2560]);
    assert_eq!(out0.rfsq.codes.len(), 8);
    assert_eq!(out0.rfsq.codes[0].len(), 2);
    assert_eq!(out0.rfsq.codes[0][0].len(), 2);
    for stage in &out0.rfsq.codes {
        for row in stage {
            for &code in row {
                assert!((code as usize) < FSQ_VOCAB_SIZE);
            }
        }
    }

    let init_loss = reconstruction_loss(wav.clone(), out0.reconstructed, out0.rfsq.residual_loss)
        .into_scalar();

    let mut final_loss = init_loss;
    let mut unique_codes = HashSet::new();
    for step in 0..80 {
        let out = codec.forward(wav.clone());
        if step == 79 {
            for stage in &out.rfsq.codes {
                for row in stage {
                    for &c in row {
                        unique_codes.insert(c);
                    }
                }
            }
        }
        let loss = reconstruction_loss(wav.clone(), out.reconstructed, out.rfsq.residual_loss);
        final_loss = loss.clone().into_scalar();
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &codec);
        codec = optim.step(5e-3, codec, grads);
    }

    assert!(final_loss.is_finite());
    assert!(
        final_loss < init_loss * 0.70,
        "RFSQ codec failed to reduce loss: init={init_loss:.4}, final={final_loss:.4}"
    );
    assert!(
        unique_codes.len() >= 2,
        "RFSQ should exhibit active non-collapsed discrete codes, got {unique_codes:?}"
    );
    eprintln!(
        "[CPU RFSQ 80ms Codec] 80 AdamW steps: loss {init_loss:.4} -> {final_loss:.4}, active_codes={}",
        unique_codes.len()
    );

    // Hardware-agnostic SafeTensors export + reload + bit-exact inference parity
    let dir = tempfile::tempdir().expect("tempdir");
    let infer_codec = codec.valid();
    save_codec_safetensors(&infer_codec, &cfg, dir.path()).expect("save safetensors");

    let (reloaded, reloaded_cfg) =
        load_codec_safetensors::<NdArray<f32>>(dir.path(), &device).expect("load safetensors");
    assert_eq!(reloaded_cfg, cfg);

    let infer_wav = synth_speech_like_batch::<NdArray<f32>>(1, 2, &device);
    let y1 = infer_codec.forward(infer_wav.clone());
    let y2 = reloaded.forward(infer_wav);
    let v1: Vec<f32> = y1.reconstructed.into_data().convert::<f32>().into_vec().unwrap();
    let v2: Vec<f32> = y2.reconstructed.into_data().convert::<f32>().into_vec().unwrap();
    for (a, b) in v1.iter().zip(v2.iter()) {
        assert!((a - b).abs() < 1e-6, "SafeTensors reload mismatch: {a} vs {b}");
    }

    // Native TTS token decode produces exact [1, 1, 2560] waveform
    let tts_wav = reloaded.decode_tokens(&y2.rfsq.codes, &device);
    assert_eq!(tts_wav.dims(), [1, 1, 2560]);

    // 1-byte tamper in codec.safetensors -> BLAKE3 check MUST reject
    let st_path = dir.path().join("codec.safetensors");
    let mut raw = std::fs::read(&st_path).expect("read");
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    std::fs::write(&st_path, raw).expect("write corrupt");
    assert!(load_codec_safetensors::<NdArray<f32>>(dir.path(), &device).is_err());
}

#[cfg(feature = "gpu")]
#[test]
fn rfsq_80ms_codec_trains_natively_on_vulkan_gpu() {
    use burn::backend::Wgpu;
    use std::time::Instant;

    type GpuTrainB = Autodiff<Wgpu<f32, i32>>;
    let device = Default::default();

    let cfg = AudioCodecConfig {
        sample_rate_hz: 16_000,
        frame_samples: 1280,
        base_channels: 24,
        latent_dim: 48,
        num_rfsq_stages: 8,
    };

    let mut codec = RfsqAudioCodec::<GpuTrainB>::new(&cfg, &device);
    let mut optim = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let wav = synth_speech_like_batch::<GpuTrainB>(4, 4, &device); // 4 x 320 ms audio batch

    let out0 = codec.forward(wav.clone());
    let init_loss = reconstruction_loss(wav.clone(), out0.reconstructed, out0.rfsq.residual_loss)
        .into_scalar();

    let started = Instant::now();
    let mut final_loss = init_loss;
    for _ in 0..100 {
        let out = codec.forward(wav.clone());
        let loss = reconstruction_loss(wav.clone(), out.reconstructed, out.rfsq.residual_loss);
        final_loss = loss.clone().into_scalar();
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &codec);
        codec = optim.step(5e-3, codec, grads);
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    assert!(final_loss.is_finite());
    assert!(
        final_loss < init_loss * 0.55,
        "GPU RFSQ codec failed to converge on Vulkan: init={init_loss:.4}, final={final_loss:.4}"
    );
    eprintln!(
        "[RX 7900 XTX VULKAN RFSQ 80ms Codec] 100 AdamW steps (batch=4x320ms): loss {init_loss:.4} -> {final_loss:.4} in {elapsed_ms:.1} ms"
    );
}
