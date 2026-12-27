//! Foveated Dual-Stream Visual Preprocessor (inspired by UI-TARS, ShowUI, SigLIP 2 NaFlex).
//!
//! Splits any arbitrary-resolution RGB or BGRA screen/webcam frame into two **static-shape**
//! `[3, S, S]` streams so NPUs, TPUs, Vulkan GPUs, and ONNX Opset 18 never face dynamic shapes:
//! 1. **Global Stream (`[3, S, S]`):** Whole-frame downsampled scene context.
//! 2. **Fovea Stream (`[3, S, S]`):** High-resolution 1:1 crop automatically locked onto the
//!    highest frame-difference motion/change centroid (or an explicit cursor/ROI focus point),
//!    preserving sharp text, code, and icons on 1080p/4K screens within the 80 ms budget.

use serde::{Deserialize, Serialize};

use cognitive_core::CoreError;

/// Configuration for Foveated Dual-Stream preprocessing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FoveaConfig {
    /// Static square resolution `S` for both Global and Fovea streams (default `64`, or `128`).
    pub stream_size: usize,
    /// Fraction of the source frame's smaller side covered by the high-res Fovea crop (default `0.35`).
    pub fovea_crop_ratio: f32,
    /// Minimum per-pixel L1 change (`[0, 1]`) counted as active motion for centroid locking.
    pub motion_pixel_threshold: f32,
}

impl Default for FoveaConfig {
    fn default() -> Self {
        Self {
            stream_size: 64,
            fovea_crop_ratio: 0.35,
            motion_pixel_threshold: 0.06,
        }
    }
}

/// Output of Foveated Dual-Stream preprocessing for one incoming screen/camera frame.
#[derive(Debug, Clone)]
pub struct FoveatedFrame {
    /// Global whole-frame CHW tensor `[3 * S * S]` normalized in `[-1, 1]`.
    pub global_chw: Vec<f32>,
    /// High-res Fovea crop CHW tensor `[3 * S * S]` normalized in `[-1, 1]`.
    pub fovea_chw: Vec<f32>,
    /// Static stream spatial size `S`.
    pub stream_size: usize,
    /// Mean normalized L1 motion delta vs previous frame (`[0, 1]`, Anokhin visual surprise).
    pub motion_delta: f32,
    /// Pixel bounding box `[x, y, w, h]` of the Fovea crop in source frame coordinates.
    pub fovea_box: [u32; 4],
    /// Normalized Fovea center `(cx, cy)` in `[0, 1] x [0, 1]`.
    pub fovea_center: [f32; 2],
}

/// Stateful Foveated Dual-Stream preprocessor tracking inter-frame motion centroids.
#[derive(Debug, Clone)]
pub struct FoveatedDualStreamPreprocessor {
    cfg: FoveaConfig,
    prev_global_chw: Option<Vec<f32>>,
    last_center: [f32; 2],
}

impl FoveatedDualStreamPreprocessor {
    pub fn new(cfg: FoveaConfig) -> Result<Self, CoreError> {
        if cfg.stream_size < 8 || !cfg.stream_size.is_multiple_of(8) {
            return Err(CoreError::InvalidConfig(
                "FoveaConfig::stream_size must be >= 8 and divisible by 8".into(),
            ));
        }
        Ok(Self {
            cfg,
            prev_global_chw: None,
            last_center: [0.5, 0.5],
        })
    }

    #[must_use]
    pub fn config(&self) -> &FoveaConfig {
        &self.cfg
    }

    pub fn reset(&mut self) {
        self.prev_global_chw = None;
        self.last_center = [0.5, 0.5];
    }

    /// Processes an arbitrary `width x height` packed RGB24 (`3` bytes/pixel) frame.
    ///
    /// If `explicit_focus` (`Some([cx, cy])` in `[0, 1]`) is provided (e.g., mouse cursor),
    /// Fovea locks directly onto that coordinate; otherwise it locks automatically onto the
    /// live inter-frame change centroid.
    pub fn process_rgb(
        &mut self,
        width: usize,
        height: usize,
        rgb: &[u8],
        explicit_focus: Option<[f32; 2]>,
    ) -> Result<FoveatedFrame, CoreError> {
        let expected = width.saturating_mul(height).saturating_mul(3);
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: rgb.len(),
                context: "FoveatedDualStreamPreprocessor::process_rgb",
            });
        }

        let s = self.cfg.stream_size;
        let global_chw = resize_crop_chw(rgb, width, height, 3, false, 0, 0, width, height, s);

        // Compute motion delta & change centroid on the compact S x S global grid (ultra-fast!).
        let (motion_delta, detected_center) = if let Some(ref prev) = self.prev_global_chw {
            compute_motion_centroid(prev, &global_chw, s, self.cfg.motion_pixel_threshold)
        } else {
            (1.0_f32, None)
        };

        let center = if let Some([fx, fy]) = explicit_focus {
            [fx.clamp(0.0, 1.0), fy.clamp(0.0, 1.0)]
        } else if let Some(c) = detected_center {
            // Smooth EMA lock onto moving region to avoid single-frame jitter
            [
                0.25 * self.last_center[0] + 0.75 * c[0],
                0.25 * self.last_center[1] + 0.75 * c[1],
            ]
        } else {
            self.last_center
        };

        self.last_center = center;
        self.prev_global_chw = Some(global_chw.clone());

        let (cx0, cy0, cw, ch) =
            compute_crop_box(width, height, center, self.cfg.fovea_crop_ratio, s);
        let fovea_chw = resize_crop_chw(rgb, width, height, 3, false, cx0, cy0, cw, ch, s);

        Ok(FoveatedFrame {
            global_chw,
            fovea_chw,
            stream_size: s,
            motion_delta,
            fovea_box: [cx0 as u32, cy0 as u32, cw as u32, ch as u32],
            fovea_center: center,
        })
    }

    /// Processes an OS-native RGBA/BGRA (`4` bytes/pixel, e.g., DXGI / `xcap` screen buffer) frame
    /// without allocating an intermediate full-resolution RGB copy.
    pub fn process_rgba_or_bgra(
        &mut self,
        width: usize,
        height: usize,
        buf: &[u8],
        is_bgra: bool,
        explicit_focus: Option<[f32; 2]>,
    ) -> Result<FoveatedFrame, CoreError> {
        let expected = width.saturating_mul(height).saturating_mul(4);
        if width == 0 || height == 0 || buf.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: buf.len(),
                context: "FoveatedDualStreamPreprocessor::process_rgba_or_bgra",
            });
        }

        let s = self.cfg.stream_size;
        let global_chw = resize_crop_chw(buf, width, height, 4, is_bgra, 0, 0, width, height, s);

        let (motion_delta, detected_center) = if let Some(ref prev) = self.prev_global_chw {
            compute_motion_centroid(prev, &global_chw, s, self.cfg.motion_pixel_threshold)
        } else {
            (1.0_f32, None)
        };

        let center = if let Some([fx, fy]) = explicit_focus {
            [fx.clamp(0.0, 1.0), fy.clamp(0.0, 1.0)]
        } else if let Some(c) = detected_center {
            [
                0.25 * self.last_center[0] + 0.75 * c[0],
                0.25 * self.last_center[1] + 0.75 * c[1],
            ]
        } else {
            self.last_center
        };

        self.last_center = center;
        self.prev_global_chw = Some(global_chw.clone());

        let (cx0, cy0, cw, ch) =
            compute_crop_box(width, height, center, self.cfg.fovea_crop_ratio, s);
        let fovea_chw = resize_crop_chw(buf, width, height, 4, is_bgra, cx0, cy0, cw, ch, s);

        Ok(FoveatedFrame {
            global_chw,
            fovea_chw,
            stream_size: s,
            motion_delta,
            fovea_box: [cx0 as u32, cy0 as u32, cw as u32, ch as u32],
            fovea_center: center,
        })
    }
}

fn compute_crop_box(
    width: usize,
    height: usize,
    center: [f32; 2],
    ratio: f32,
    min_side: usize,
) -> (usize, usize, usize, usize) {
    let base_side = ((width.min(height) as f32) * ratio.clamp(0.1, 1.0)).round() as usize;
    let side = base_side.max(min_side.min(width.min(height))).max(1);
    let cw = side.min(width);
    let ch = side.min(height);
    let cx = (center[0] * (width as f32)).round() as isize;
    let cy = (center[1] * (height as f32)).round() as isize;
    let x0 = (cx - (cw as isize) / 2).clamp(0, (width - cw) as isize) as usize;
    let y0 = (cy - (ch as isize) / 2).clamp(0, (height - ch) as isize) as usize;
    (x0, y0, cw, ch)
}

fn compute_motion_centroid(
    prev_chw: &[f32],
    curr_chw: &[f32],
    s: usize,
    threshold: f32,
) -> (f32, Option<[f32; 2]>) {
    let plane = s * s;
    let mut total_diff = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    let mut wx_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    let thr = threshold * 2.0; // values are in [-1, 1], range = 2.0

    for y in 0..s {
        for x in 0..s {
            let idx = y * s + x;
            let dr = (curr_chw[idx] - prev_chw[idx]).abs();
            let dg = (curr_chw[plane + idx] - prev_chw[plane + idx]).abs();
            let db = (curr_chw[2 * plane + idx] - prev_chw[2 * plane + idx]).abs();
            let diff = (dr + dg + db) / 3.0;
            total_diff += f64::from(diff);
            if diff > thr {
                let w = f64::from(diff - thr);
                weight_sum += w;
                wx_sum += w * ((x as f64 + 0.5) / (s as f64));
                wy_sum += w * ((y as f64 + 0.5) / (s as f64));
            }
        }
    }

    let mean_delta = ((total_diff / (plane.max(1) as f64)) * 0.5).clamp(0.0, 1.0) as f32;
    let centroid = if weight_sum > 1e-6 {
        Some([
            (wx_sum / weight_sum).clamp(0.0, 1.0) as f32,
            (wy_sum / weight_sum).clamp(0.0, 1.0) as f32,
        ])
    } else {
        None
    };
    (mean_delta, centroid)
}

/// Bilinearly resamples crop `(x0, y0, cw, ch)` into CHW `[3, dst_s, dst_s]` normalized to `[-1, 1]`.
#[allow(clippy::too_many_arguments)]
fn resize_crop_chw(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    stride_bytes: usize,
    is_bgra: bool,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    dst_s: usize,
) -> Vec<f32> {
    let plane = dst_s * dst_s;
    let mut out = vec![0.0_f32; 3 * plane];
    let scale_x = (cw as f32) / (dst_s as f32);
    let scale_y = (ch as f32) / (dst_s as f32);

    for dy in 0..dst_s {
        let sy_f = (y0 as f32) + (dy as f32 + 0.5) * scale_y - 0.5;
        let sy0 = (sy_f.floor().max(0.0) as usize).min(src_h - 1);
        let sy1 = (sy0 + 1).min(src_h - 1);
        let wy = (sy_f - (sy0 as f32)).clamp(0.0, 1.0);

        for dx in 0..dst_s {
            let sx_f = (x0 as f32) + (dx as f32 + 0.5) * scale_x - 0.5;
            let sx0 = (sx_f.floor().max(0.0) as usize).min(src_w - 1);
            let sx1 = (sx0 + 1).min(src_w - 1);
            let wx = (sx_f - (sx0 as f32)).clamp(0.0, 1.0);

            let p00 = (sy0 * src_w + sx0) * stride_bytes;
            let p10 = (sy0 * src_w + sx1) * stride_bytes;
            let p01 = (sy1 * src_w + sx0) * stride_bytes;
            let p11 = (sy1 * src_w + sx1) * stride_bytes;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
            let r = w00 * f32::from(src[p00 + r_off])
                + w10 * f32::from(src[p10 + r_off])
                + w01 * f32::from(src[p01 + r_off])
                + w11 * f32::from(src[p11 + r_off]);
            let g = w00 * f32::from(src[p00 + g_off])
                + w10 * f32::from(src[p10 + g_off])
                + w01 * f32::from(src[p01 + g_off])
                + w11 * f32::from(src[p11 + g_off]);
            let b = w00 * f32::from(src[p00 + b_off])
                + w10 * f32::from(src[p10 + b_off])
                + w01 * f32::from(src[p01 + b_off])
                + w11 * f32::from(src[p11 + b_off]);

            let dst_idx = dy * dst_s + dx;
            out[dst_idx] = (r / 127.5) - 1.0;
            out[plane + dst_idx] = (g / 127.5) - 1.0;
            out[2 * plane + dst_idx] = (b / 127.5) - 1.0;
        }
    }
    out
}
