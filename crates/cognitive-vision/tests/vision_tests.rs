//! Unit and integration tests for `cognitive-vision`:
//! - Fovea automatic motion-centroid locking onto active screen regions
//! - `TemporalDeltaPatchCache` >90% background patch reuse with exact feature parity
//! - `ConsiderVisionEncoder` training convergence + `SafeTensors`/`BLAKE3` roundtrip & tamper rejection
//! - Optional AMD RX 7900 XTX (`--features gpu`) Vulkan training test

use std::fs;

use burn::backend::{Autodiff, NdArray};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use tempfile::TempDir;

use cognitive_vision::{
    ConsiderVisionEncoder, FoveaConfig, FoveatedDualStreamPreprocessor, TemporalDeltaPatchCache,
    VisionEncoderConfig, extract_chw_patches, load_vision_safetensors, save_vision_safetensors,
    vision_training_loss,
};

type CpuBackend = NdArray<f32>;

/// Proves Fovea automatically locks onto the bottom-right quadrant when only that screen
/// region changes, while keeping `global_chw` and `fovea_chw` strictly static-shape.
#[test]
fn foveated_preprocessor_locks_onto_moving_screen_region() {
    let mut pre = FoveatedDualStreamPreprocessor::new(FoveaConfig {
        stream_size: 32,
        fovea_crop_ratio: 0.35,
        motion_pixel_threshold: 0.05,
    })
    .unwrap();

    let (w, h) = (160, 120);
    let bg: Vec<u8> = vec![30; w * h * 3];
    let f1 = pre.process_rgb(w, h, &bg, None).unwrap();
    assert_eq!(f1.global_chw.len(), 3 * 32 * 32);
    assert_eq!(f1.fovea_chw.len(), 3 * 32 * 32);

    // Paint a bright red alert box in the bottom-right quadrant (x in 110..150, y in 85..115)
    let mut alert = bg.clone();
    for y in 85..115 {
        for x in 110..150 {
            let off = (y * w + x) * 3;
            alert[off] = 250;
            alert[off + 1] = 20;
            alert[off + 2] = 20;
        }
    }
    let f2 = pre.process_rgb(w, h, &alert, None).unwrap();
    assert!(f2.motion_delta > 0.01, "expected nonzero motion delta");
    assert!(
        f2.fovea_center[0] > 0.65 && f2.fovea_center[1] > 0.65,
        "fovea should lock onto bottom-right change centroid, got {:?}",
        f2.fovea_center
    );
}

/// Proves `TemporalDeltaPatchCache` (STC-Cacher / StreamingTOM) reuses >90% of static
/// background patches on consecutive frames while matching full recomputation bit-for-bit.
#[test]
fn temporal_delta_patch_cache_reuses_static_background_patches() {
    let stream_size = 32;
    let patch_size = 8;
    let num_patches = (stream_size / patch_size) * (stream_size / patch_size); // 16
    let patch_dim = 3 * patch_size * patch_size;
    let embed_dim = 24;

    let mut cache = TemporalDeltaPatchCache::new(num_patches, patch_dim, embed_dim, 0.02).unwrap();
    let frame1 = vec![0.1_f32; 3 * stream_size * stream_size];
    let p1 = extract_chw_patches(&frame1, stream_size, patch_size).unwrap();

    let (e1, s1) = cache
        .encode_with_cache(&p1, |_, raw, dst| {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = raw[i % raw.len()] * 2.0 + 0.5;
            }
        })
        .unwrap();
    assert_eq!(s1.recomputed_patches, num_patches);
    assert_eq!(s1.reused_patches, 0);

    // Mutate only patch 0 (1 of 16 patches -> 15/16 = 93.75% cache hit!)
    let mut p2 = p1.clone();
    for v in &mut p2[0..patch_dim] {
        *v = 0.9;
    }
    let (e2, s2) = cache
        .encode_with_cache(&p2, |_, raw, dst| {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = raw[i % raw.len()] * 2.0 + 0.5;
            }
        })
        .unwrap();
    assert_eq!(s2.recomputed_patches, 1);
    assert_eq!(s2.reused_patches, num_patches - 1);
    assert!(s2.hit_rate() > 0.90);
    // Unchanged patches must match frame 1 identically
    assert_eq!(&e1[embed_dim..], &e2[embed_dim..]);
    assert_ne!(&e1[..embed_dim], &e2[..embed_dim]);
}

/// Proves `ConsiderVisionEncoder` converges on self-supervised patch reconstruction + salience
/// and roundtrips bit-for-bit via `SafeTensors` + `BLAKE3` (with tamper rejection).
#[test]
fn vision_encoder_trains_converges_and_roundtrips_safetensors_on_cpu() {
    type TrainCpu = Autodiff<CpuBackend>;
    let device = Default::default();
    let cfg = VisionEncoderConfig::tiny_test(64);
    let mut model = ConsiderVisionEncoder::<TrainCpu>::new(&cfg, &device);
    let mut optim = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let n = cfg.num_patches_per_stream();
    let p_dim = cfg.patch_raw_dim();
    let g_vals: Vec<f32> = (0..(2 * n * p_dim))
        .map(|i| ((i % 19) as f32 / 19.0) * 2.0 - 1.0)
        .collect();
    let f_vals: Vec<f32> = (0..(2 * n * p_dim))
        .map(|i| ((i % 13) as f32 / 13.0) * 2.0 - 1.0)
        .collect();
    let g_t = Tensor::<TrainCpu, 1>::from_floats(g_vals.as_slice(), &device).reshape([2, n, p_dim]);
    let f_t = Tensor::<TrainCpu, 1>::from_floats(f_vals.as_slice(), &device).reshape([2, n, p_dim]);
    let sal_t = Tensor::<TrainCpu, 1>::from_floats([0.1_f32, 0.9_f32], &device).reshape([2, 1]);

    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    for step in 0..30 {
        let out = model.forward(g_t.clone(), f_t.clone());
        let loss = vision_training_loss(&out, g_t.clone(), sal_t.clone());
        let val: f32 = loss.clone().into_scalar();
        if step == 0 {
            first_loss = val;
        }
        last_loss = val;
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(5e-3, model, grads);
    }
    println!("[CPU VisionEncoder] 30 AdamW steps: loss {first_loss:.4} -> {last_loss:.4}");
    assert!(
        last_loss < first_loss * 0.45,
        "expected strong vision convergence: {first_loss:.4} -> {last_loss:.4}"
    );

    let tmp = TempDir::new().unwrap();
    let valid_model = model.valid();
    save_vision_safetensors(&valid_model, &cfg, tmp.path()).unwrap();

    let (reloaded, reloaded_cfg) =
        load_vision_safetensors::<CpuBackend>(tmp.path(), &device).unwrap();
    assert_eq!(reloaded_cfg, cfg);

    let g_eval =
        Tensor::<CpuBackend, 1>::from_floats(g_vals.as_slice(), &device).reshape([2, n, p_dim]);
    let f_eval =
        Tensor::<CpuBackend, 1>::from_floats(f_vals.as_slice(), &device).reshape([2, n, p_dim]);
    let out1 = valid_model.forward(g_eval.clone(), f_eval.clone());
    let out2 = reloaded.forward(g_eval, f_eval);

    let v1: Vec<f32> = out1.pooled_embed.into_data().convert::<f32>().into_vec().unwrap();
    let v2: Vec<f32> = out2.pooled_embed.into_data().convert::<f32>().into_vec().unwrap();
    let max_diff = v1
        .iter()
        .zip(v2.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(max_diff < 1e-6, "SafeTensors roundtrip drift: {max_diff}");

    // Tamper 1 byte -> MUST fail BLAKE3 verification
    let st_path = tmp.path().join("vision.safetensors");
    let mut bytes = fs::read(&st_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&st_path, bytes).unwrap();
    assert!(load_vision_safetensors::<CpuBackend>(tmp.path(), &device).is_err());
}

/// Verifies `ConsiderVisionEncoder` trains cleanly with zero NaN on real GPU (`burn/wgpu` Vulkan).
#[cfg(feature = "gpu")]
#[test]
fn vision_encoder_trains_on_wgpu_gpu() {
    type GpuBackend = burn::backend::Wgpu<f32, i32>;
    type TrainGpu = Autodiff<GpuBackend>;

    let device = Default::default();
    let cfg = VisionEncoderConfig::consider_vision_nano(128);
    let mut model = ConsiderVisionEncoder::<TrainGpu>::new(&cfg, &device);
    let mut optim = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let n = cfg.num_patches_per_stream();
    let p_dim = cfg.patch_raw_dim();
    let g_vals: Vec<f32> = (0..(2 * n * p_dim))
        .map(|i| ((i % 23) as f32 / 23.0) * 2.0 - 1.0)
        .collect();
    let f_vals: Vec<f32> = (0..(2 * n * p_dim))
        .map(|i| ((i % 17) as f32 / 17.0) * 2.0 - 1.0)
        .collect();
    let g_t = Tensor::<TrainGpu, 1>::from_floats(g_vals.as_slice(), &device).reshape([2, n, p_dim]);
    let f_t = Tensor::<TrainGpu, 1>::from_floats(f_vals.as_slice(), &device).reshape([2, n, p_dim]);
    let sal_t = Tensor::<TrainGpu, 1>::from_floats([0.1_f32, 0.9_f32], &device).reshape([2, 1]);

    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    for step in 0..25 {
        let out = model.forward(g_t.clone(), f_t.clone());
        let loss = vision_training_loss(&out, g_t.clone(), sal_t.clone());
        let val: f32 = loss.clone().into_scalar();
        assert!(val.is_finite(), "non-finite GPU vision loss at step {step}");
        if step == 0 {
            first_loss = val;
        }
        last_loss = val;
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(3e-3, model, grads);
    }
    println!("[GPU RX 7900 XTX VisionEncoder] 25 AdamW steps: loss {first_loss:.4} -> {last_loss:.4}");
    assert!(
        last_loss < first_loss * 0.5,
        "GPU vision encoder did not converge: {first_loss:.4} -> {last_loss:.4}"
    );
}
