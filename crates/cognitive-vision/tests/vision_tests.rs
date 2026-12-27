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
    VisionEncoderConfig, compute_laplacian_sharpness, compute_psnr_db, extract_chw_patches,
    extract_native_crop_chw, load_vision_safetensors, resample_chw_to_wh, save_vision_safetensors,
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
        ..FoveaConfig::default()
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
        let loss = vision_training_loss(&out, g_t.clone(), f_t.clone(), sal_t.clone());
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

/// Renders a realistic `1920x1080` dark-theme IDE/terminal screen with:
/// - 1 px crisp vertical & horizontal UI divider lines across the whole screen
/// - 14 px high-contrast code glyph strokes (1–2 px stroke width) in the central editor pane
///
/// Benchmarks Legacy `128x128` bilinear ratio-crop vs `128/256/384` true `1:1` Fovea +
/// Area-Average (Box) Global + Unsharp Mask.
#[test]
fn sharpness_benchmark_1080p_legacy_bilinear_vs_hd_uhd_1to1() {
    use std::time::Instant;

    let (w, h) = (1920_usize, 1080_usize);
    let mut rgb = vec![0_u8; w * h * 3];

    // 1) Dark IDE background (#0D1117)
    for px in rgb.as_chunks_mut::<3>().0 {
        px[0] = 13;
        px[1] = 17;
        px[2] = 23;
    }

    // 2) Crisp 1 px vertical & horizontal UI divider gridlines (every 120 px X, every 90 px Y)
    let v_lines: Vec<usize> = (120..w).step_by(120).collect();
    let h_lines: Vec<usize> = (90..h).step_by(90).collect();
    for &vx in &v_lines {
        for y in 0..h {
            let p = (y * w + vx) * 3;
            rgb[p] = 220;
            rgb[p + 1] = 228;
            rgb[p + 2] = 236;
        }
    }
    for &hy in &h_lines {
        for x in 0..w {
            let p = (hy * w + x) * 3;
            rgb[p] = 220;
            rgb[p + 1] = 228;
            rgb[p + 2] = 236;
        }
    }

    // 3) Crisp 14 px high-contrast code glyph strokes (1–2 px stems/bars) in center editor pane
    //    (covers both 256x256 and 384x384 crops around [0.5, 0.5] = (960, 540))
    let glyph_patterns: [[u8; 7]; 4] = [
        [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111], // 'E'
        [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001], // 'N'
        [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110], // 'C'
        [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001], // 'R'
    ];
    let palette: [[u8; 3]; 4] = [
        [235, 240, 245], // light code fg
        [121, 192, 255], // syntax blue
        [255, 123, 114], // syntax coral
        [210, 168, 255], // syntax purple
    ];
    for row in 0..22 {
        let base_y = 330 + row * 19;
        for col in 0..38 {
            let base_x = 730 + col * 12;
            let pat = &glyph_patterns[(row + col) % glyph_patterns.len()];
            let color = palette[(row * 3 + col) % palette.len()];
            for (gy, &bits) in pat.iter().enumerate() {
                for gx in 0..5 {
                    if (bits >> (4 - gx)) & 1 == 1 {
                        // 1 px horizontal x 2 px vertical crisp 14 px IDE font stroke
                        for dy in 0..2 {
                            let px = base_x + gx * 2;
                            let py = base_y + gy * 2 + dy;
                            if px < w && py < h {
                                let off = (py * w + px) * 3;
                                rgb[off] = color[0];
                                rgb[off + 1] = color[1];
                                rgb[off + 2] = color[2];
                            }
                        }
                    }
                }
            }
        }
    }

    let measure_line_survival = |global_chw: &[f32], s: usize| -> f32 {
        let plane = s * s;
        // Count how many vertical 1 px lines remain visible as local luminance peaks in Global
        let bg_luma = (0.299 * 13.0 + 0.587 * 17.0 + 0.114 * 23.0) / 127.5 - 1.0;
        let mut survived = 0_usize;
        for &vx in &v_lines {
            let gx = ((vx as f32 / w as f32) * (s as f32)).floor() as usize;
            let gx = gx.min(s - 1);
            // Sample top margin row y=10..80 (pure gridlines, no text clutter)
            let gy = ((30.0_f32 / h as f32) * (s as f32)).floor() as usize;
            let mut max_delta = 0.0_f32;
            for dx in gx.saturating_sub(1)..=(gx + 1).min(s - 1) {
                let idx = gy * s + dx;
                let luma = 0.299 * global_chw[idx]
                    + 0.587 * global_chw[plane + idx]
                    + 0.114 * global_chw[2 * plane + idx];
                max_delta = max_delta.max(luma - bg_luma);
            }
            if max_delta > 0.05 {
                survived += 1;
            }
        }
        100.0 * (survived as f32) / (v_lines.len().max(1) as f32)
    };

    let cases: [(&str, FoveaConfig); 4] = [
        (
            "Legacy 128 (ratio=0.35, bilinear)",
            FoveaConfig {
                stream_size: 128,
                fovea_crop_ratio: 0.35,
                motion_pixel_threshold: 0.06,
                native_1to1: false,
                area_downsample_global: false,
                unsharp_amount: 0.0,
            },
        ),
        (
            "New 128 (1:1 Fovea + AreaBox)",
            FoveaConfig {
                stream_size: 128,
                ..FoveaConfig::default()
            },
        ),
        (
            "HD 256 (1:1 Fovea + AreaBox)",
            FoveaConfig {
                stream_size: 256,
                ..FoveaConfig::default()
            },
        ),
        (
            "UHD 384 (1:1 Fovea + AreaBox)",
            FoveaConfig {
                stream_size: 384,
                ..FoveaConfig::default()
            },
        ),
    ];

    println!("\n=== 1920x1080 IDE/Code Sharpness & Anti-Aliasing Benchmark ===");
    println!(
        "{:<34} | {:>11} | {:>10} | {:>9} | {:>10} | {:>8}",
        "Config", "Fovea Box", "Fovea PSNR", "Fovea Lap", "1px Line%", "Prep(ms)"
    );

    let mut legacy_fovea_psnr = 0.0_f32;
    let mut legacy_fovea_lap = 0.0_f32;
    let mut legacy_line_pct = 0.0_f32;
    let mut hd_fovea_psnr = 0.0_f32;
    let mut hd_fovea_lap = 0.0_f32;
    let mut hd_line_pct = 0.0_f32;
    let mut uhd_fovea_psnr = 0.0_f32;
    let mut uhd_line_pct = 0.0_f32;

    for (idx, (label, cfg)) in cases.into_iter().enumerate() {
        let mut pre = FoveatedDualStreamPreprocessor::new(cfg.clone()).unwrap();
        let t0 = Instant::now();
        let out = pre.process_rgb(w, h, &rgb, Some([0.5, 0.5])).unwrap();
        let prep_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let [x0, y0, cw, ch] = out.fovea_box;
        let gt_crop = extract_native_crop_chw(
            &rgb,
            w,
            3,
            false,
            x0 as usize,
            y0 as usize,
            cw as usize,
            ch as usize,
        );
        let recon_crop = resample_chw_to_wh(&out.fovea_chw, cfg.stream_size, cw as usize, ch as usize);
        let fov_psnr = compute_psnr_db(&gt_crop, &recon_crop);
        let fov_lap = compute_laplacian_sharpness(&out.fovea_chw, cfg.stream_size);
        let line_pct = measure_line_survival(&out.global_chw, cfg.stream_size);

        let psnr_str = if fov_psnr.is_infinite() {
            "INF (1:1)".to_string()
        } else {
            format!("{fov_psnr:6.2} dB")
        };
        println!(
            "{label:<34} | {:>4}x{:<4}   | {:>10} | {:>9.4} | {:>9.1}% | {:>7.2}",
            cw, ch, psnr_str, fov_lap, line_pct, prep_ms
        );

        match idx {
            0 => {
                legacy_fovea_psnr = fov_psnr;
                legacy_fovea_lap = fov_lap;
                legacy_line_pct = line_pct;
            }
            2 => {
                hd_fovea_psnr = fov_psnr;
                hd_fovea_lap = fov_lap;
                hd_line_pct = line_pct;
            }
            3 => {
                uhd_fovea_psnr = fov_psnr;
                uhd_line_pct = line_pct;
            }
            _ => {}
        }
    }

    assert!(
        legacy_fovea_psnr < 18.0,
        "expected legacy 378x378->128x128 downsampled text to lose severe fidelity, got {legacy_fovea_psnr:.2} dB"
    );
    assert!(
        hd_fovea_psnr.is_infinite() && uhd_fovea_psnr.is_infinite(),
        "1:1 Fovea HD & UHD MUST achieve exact INF dB pixel fidelity!"
    );
    assert!(
        hd_fovea_lap > legacy_fovea_lap * 1.15,
        "1:1 HD Fovea Laplacian sharpness ({hd_fovea_lap:.4}) should clearly exceed legacy ({legacy_fovea_lap:.4})"
    );
    assert!(
        hd_line_pct >= 99.0 && uhd_line_pct >= 99.0 && legacy_line_pct < 25.0,
        "Area-Box Global must preserve ~100% of 1px UI lines while bilinear aliases them away (HD={hd_line_pct:.1}%, UHD={uhd_line_pct:.1}%, legacy={legacy_line_pct:.1}%)"
    );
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
        let loss = vision_training_loss(&out, g_t.clone(), f_t.clone(), sal_t.clone());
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
