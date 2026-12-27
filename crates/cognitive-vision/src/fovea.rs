//! Foveated Dual-Stream Visual Preprocessor (inspired by UI-TARS, ShowUI, SigLIP 2 NaFlex).
//!
//! Splits any arbitrary-resolution RGB or BGRA screen/webcam frame (1080p, 1440p, 4K+) into two
//! **static-shape** `[3, S, S]` streams so NPUs, TPUs, Vulkan GPUs, and ONNX Opset 18 never face
//! dynamic shapes:
//! 1. **Global Stream (`[3, S, S]`):** Whole-frame scene context downsampled with exact
//!    **Area-Average (Box) Anti-Aliased Downsampling** + optional lightweight 3×3 Unsharp Mask
//!    so thin 1–2 px UI borders and text strokes never alias away on 1080p/1440p/4K monitors.
//! 2. **Fovea Stream (`[3, S, S]`):** True **`1:1` pixel-exact** crop (`S x S` source pixels,
//!    zero downsampling, zero blur) automatically locked onto the highest frame-difference
//!    motion/change centroid (or an explicit cursor/ROI focus point).

use serde::{Deserialize, Serialize};

use cognitive_core::CoreError;

fn default_true() -> bool {
    true
}

fn default_unsharp_amount() -> f32 {
    0.25
}

/// Configuration for Foveated Dual-Stream preprocessing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FoveaConfig {
    /// Static square resolution `S` for both Global and Fovea streams (`64`, `128`, `256`, `384`).
    pub stream_size: usize,
    /// Fraction of the source frame's smaller side covered by Fovea when `native_1to1 == false`
    /// (default `0.35`). Ignored when `native_1to1 == true`.
    pub fovea_crop_ratio: f32,
    /// Minimum per-pixel L1 change (`[0, 1]`) counted as active motion for centroid locking.
    pub motion_pixel_threshold: f32,
    /// When `true` (default), Fovea crops exact `stream_size x stream_size` pixels directly from
    /// the source frame (true `1:1` pixel-exact reading, zero downsampling, zero blur) whenever
    /// the source frame is at least `stream_size x stream_size`.
    #[serde(default = "default_true")]
    pub native_1to1: bool,
    /// When `true` (default), uses exact Area-Average (Box) anti-aliased downsampling whenever
    /// `crop_w > stream_size || crop_h > stream_size`, preserving thin 1–2 px UI lines & text.
    #[serde(default = "default_true")]
    pub area_downsample_global: bool,
    /// Lightweight 3×3 unsharp mask strength applied ONLY to downsampled Global frames (`0.0`
    /// disables; default `0.25`). Never applied to `1:1` pixel-exact Fovea crops.
    #[serde(default = "default_unsharp_amount")]
    pub unsharp_amount: f32,
}

impl Default for FoveaConfig {
    fn default() -> Self {
        Self {
            stream_size: 64,
            fovea_crop_ratio: 0.35,
            motion_pixel_threshold: 0.06,
            native_1to1: true,
            area_downsample_global: true,
            unsharp_amount: 0.25,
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
        Ok(self.process_packed(width, height, rgb, 3, false, explicit_focus))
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
        Ok(self.process_packed(width, height, buf, 4, is_bgra, explicit_focus))
    }

    fn process_packed(
        &mut self,
        width: usize,
        height: usize,
        buf: &[u8],
        stride_bytes: usize,
        is_bgra: bool,
        explicit_focus: Option<[f32; 2]>,
    ) -> FoveatedFrame {
        let s = self.cfg.stream_size;
        let global_raw = resample_crop_chw(
            buf,
            width,
            height,
            stride_bytes,
            is_bgra,
            0,
            0,
            width,
            height,
            s,
            self.cfg.area_downsample_global,
        );

        // Compute motion delta & change centroid on the pre-sharpened S x S global grid so
        // unsharp edge enhancement never amplifies camera/display noise in motion tracking.
        let (motion_delta, detected_center) = if let Some(ref prev) = self.prev_global_chw {
            compute_motion_centroid(prev, &global_raw, s, self.cfg.motion_pixel_threshold)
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
        let global_chw = if self.cfg.unsharp_amount > 0.0 && (width > s || height > s) {
            let sharp = apply_unsharp_mask_chw(&global_raw, s, self.cfg.unsharp_amount);
            self.prev_global_chw = Some(global_raw);
            sharp
        } else {
            self.prev_global_chw = Some(global_raw.clone());
            global_raw
        };

        let (cx0, cy0, cw, ch) = compute_crop_box(
            width,
            height,
            center,
            self.cfg.fovea_crop_ratio,
            s,
            self.cfg.native_1to1,
        );
        let fovea_chw = resample_crop_chw(
            buf,
            width,
            height,
            stride_bytes,
            is_bgra,
            cx0,
            cy0,
            cw,
            ch,
            s,
            self.cfg.area_downsample_global,
        );

        FoveatedFrame {
            global_chw,
            fovea_chw,
            stream_size: s,
            motion_delta,
            fovea_box: [cx0 as u32, cy0 as u32, cw as u32, ch as u32],
            fovea_center: center,
        }
    }
}

fn compute_crop_box(
    width: usize,
    height: usize,
    center: [f32; 2],
    ratio: f32,
    stream_size: usize,
    native_1to1: bool,
) -> (usize, usize, usize, usize) {
    let side = if native_1to1 {
        // True 1:1 pixel-exact Fovea crop: exact stream_size x stream_size source pixels!
        stream_size.min(width.min(height)).max(1)
    } else {
        let base_side = ((width.min(height) as f32) * ratio.clamp(0.1, 1.0)).round() as usize;
        base_side.max(stream_size.min(width.min(height))).max(1)
    };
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

/// Dispatches crop `(x0, y0, cw, ch)` into CHW `[3, dst_s, dst_s]` normalized to `[-1, 1]`:
/// - `cw == dst_s && ch == dst_s`: exact `1:1` direct pixel copy (zero interpolation, zero blur!)
/// - `use_area_box && (cw > dst_s || ch > dst_s)`: exact Area-Average (Box) anti-aliased downsample
/// - otherwise: bilinear resampling
#[allow(clippy::too_many_arguments)]
fn resample_crop_chw(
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
    use_area_box: bool,
) -> Vec<f32> {
    if cw == dst_s && ch == dst_s {
        return copy_exact_1to1_chw(src, src_w, stride_bytes, is_bgra, x0, y0, dst_s);
    }
    if use_area_box && (cw > dst_s || ch > dst_s) {
        return resize_crop_area_box_chw(
            src,
            src_w,
            src_h,
            stride_bytes,
            is_bgra,
            x0,
            y0,
            cw,
            ch,
            dst_s,
        );
    }
    resize_crop_bilinear_chw(
        src,
        src_w,
        src_h,
        stride_bytes,
        is_bgra,
        x0,
        y0,
        cw,
        ch,
        dst_s,
    )
}

/// Zero-blur exact `1:1` pixel copy for `dst_s x dst_s` Fovea crops.
fn copy_exact_1to1_chw(
    src: &[u8],
    src_w: usize,
    stride_bytes: usize,
    is_bgra: bool,
    x0: usize,
    y0: usize,
    dst_s: usize,
) -> Vec<f32> {
    let plane = dst_s * dst_s;
    let mut out = vec![0.0_f32; 3 * plane];
    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
    let inv = 1.0_f32 / 127.5_f32;

    for dy in 0..dst_s {
        let src_row_off = ((y0 + dy) * src_w + x0) * stride_bytes;
        let dst_row_off = dy * dst_s;
        for dx in 0..dst_s {
            let p = src_row_off + dx * stride_bytes;
            let dst_idx = dst_row_off + dx;
            out[dst_idx] = f32::from(src[p + r_off]) * inv - 1.0;
            out[plane + dst_idx] = f32::from(src[p + g_off]) * inv - 1.0;
            out[2 * plane + dst_idx] = f32::from(src[p + b_off]) * inv - 1.0;
        }
    }
    out
}

/// Exact fractional-coverage Area-Average (Box) anti-aliased downsampler (`INTER_AREA`).
///
/// Integrates every source pixel inside each destination cell `[fx0..fx1] x [fy0..fy1]` in
/// sequential cache-friendly row order with integer interior accumulation, preventing thin
/// 1–2 px UI gridlines and text strokes from vanishing under 10x–20x downscaling.
#[allow(clippy::too_many_arguments)]
fn resize_crop_area_box_chw(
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
    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
    let scale_x = (cw as f32) / (dst_s as f32);
    let scale_y = (ch as f32) / (dst_s as f32);
    let inv_127_5 = 1.0_f32 / 127.5_f32;
    let x_max = src_w.saturating_sub(1);
    let y_max = src_h.saturating_sub(1);

    // Precompute exact horizontal span intervals once for all rows (tiny `dst_s` buffer in L1!)
    struct XSpan {
        ix0: usize,
        ix1: usize,
        w_left: f32,
        w_right: f32,
        total_wx: f32,
    }
    let mut x_spans = Vec::with_capacity(dst_s);
    for dx in 0..dst_s {
        let fx0 = (x0 as f32) + (dx as f32) * scale_x;
        let fx1 = ((x0 as f32) + ((dx + 1) as f32) * scale_x).min(src_w as f32);
        let ix0 = (fx0.floor().max(0.0) as usize).min(x_max);
        let ix1 = ((fx1.ceil().max(1.0) as usize).saturating_sub(1))
            .min(x_max)
            .max(ix0);
        let (w_left, w_right) = if ix0 == ix1 {
            ((fx1 - fx0).max(1e-6), 0.0_f32)
        } else {
            (
                ((ix0 as f32 + 1.0) - fx0).clamp(0.0, 1.0),
                (fx1 - (ix1 as f32)).clamp(0.0, 1.0),
            )
        };
        let interior_cnt = ix1.saturating_sub(ix0 + 1) as f32;
        let total_wx = (w_left + interior_cnt + w_right).max(1e-6);
        x_spans.push(XSpan {
            ix0,
            ix1,
            w_left,
            w_right,
            total_wx,
        });
    }

    let mut acc_r = vec![0.0_f32; dst_s];
    let mut acc_g = vec![0.0_f32; dst_s];
    let mut acc_b = vec![0.0_f32; dst_s];

    for dy in 0..dst_s {
        let fy0 = (y0 as f32) + (dy as f32) * scale_y;
        let fy1 = ((y0 as f32) + ((dy + 1) as f32) * scale_y).min(src_h as f32);
        let iy0 = (fy0.floor().max(0.0) as usize).min(y_max);
        let iy1 = ((fy1.ceil().max(1.0) as usize).saturating_sub(1))
            .min(y_max)
            .max(iy0);

        acc_r.fill(0.0);
        acc_g.fill(0.0);
        acc_b.fill(0.0);
        let mut total_wy = 0.0_f32;

        for sy in iy0..=iy1 {
            let wy = if iy0 == iy1 {
                (fy1 - fy0).max(1e-6)
            } else if sy == iy0 {
                ((iy0 as f32 + 1.0) - fy0).clamp(0.0, 1.0)
            } else if sy == iy1 {
                (fy1 - (iy1 as f32)).clamp(0.0, 1.0)
            } else {
                1.0_f32
            };
            total_wy += wy;
            let row_base = sy * src_w * stride_bytes;

            for (dx, sp) in x_spans.iter().enumerate() {
                if sp.ix0 == sp.ix1 {
                    let p = row_base + sp.ix0 * stride_bytes;
                    let w = wy * sp.w_left;
                    acc_r[dx] += w * f32::from(src[p + r_off]);
                    acc_g[dx] += w * f32::from(src[p + g_off]);
                    acc_b[dx] += w * f32::from(src[p + b_off]);
                } else {
                    let p_l = row_base + sp.ix0 * stride_bytes;
                    let mut sr = sp.w_left * f32::from(src[p_l + r_off]);
                    let mut sg = sp.w_left * f32::from(src[p_l + g_off]);
                    let mut sb = sp.w_left * f32::from(src[p_l + b_off]);

                    if sp.ix1 > sp.ix0 + 1 {
                        let mut ir = 0_u32;
                        let mut ig = 0_u32;
                        let mut ib = 0_u32;
                        let mut p = row_base + (sp.ix0 + 1) * stride_bytes;
                        for _ in (sp.ix0 + 1)..sp.ix1 {
                            ir += u32::from(src[p + r_off]);
                            ig += u32::from(src[p + g_off]);
                            ib += u32::from(src[p + b_off]);
                            p += stride_bytes;
                        }
                        sr += ir as f32;
                        sg += ig as f32;
                        sb += ib as f32;
                    }

                    let p_r = row_base + sp.ix1 * stride_bytes;
                    sr += sp.w_right * f32::from(src[p_r + r_off]);
                    sg += sp.w_right * f32::from(src[p_r + g_off]);
                    sb += sp.w_right * f32::from(src[p_r + b_off]);

                    acc_r[dx] += wy * sr;
                    acc_g[dx] += wy * sg;
                    acc_b[dx] += wy * sb;
                }
            }
        }

        let dst_row = dy * dst_s;
        for (dx, sp) in x_spans.iter().enumerate() {
            let inv_area = 1.0_f32 / (total_wy * sp.total_wx).max(1e-6);
            let dst_idx = dst_row + dx;
            out[dst_idx] = (acc_r[dx] * inv_area) * inv_127_5 - 1.0;
            out[plane + dst_idx] = (acc_g[dx] * inv_area) * inv_127_5 - 1.0;
            out[2 * plane + dst_idx] = (acc_b[dx] * inv_area) * inv_127_5 - 1.0;
        }
    }
    out
}

/// Bilinearly resamples crop `(x0, y0, cw, ch)` into CHW `[3, dst_s, dst_s]` normalized to `[-1, 1]`.
#[allow(clippy::too_many_arguments)]
fn resize_crop_bilinear_chw(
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
    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };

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

/// Lightweight 3×3 unsharp mask (`[1 2 1; 2 4 2; 1 2 1] / 16` blur kernel) applied to downsampled
/// CHW tensors in `[-1, 1]` to restore crisp UI border & text stroke contrast.
#[must_use]
pub fn apply_unsharp_mask_chw(chw: &[f32], s: usize, amount: f32) -> Vec<f32> {
    let plane = s * s;
    if s < 3 || amount <= 0.0 || chw.len() != 3 * plane {
        return chw.to_vec();
    }
    let mut out = vec![0.0_f32; 3 * plane];
    let inv16 = 1.0_f32 / 16.0_f32;

    for c in 0..3 {
        let base = c * plane;
        for y in 0..s {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(s - 1);
            for x in 0..s {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(s - 1);
                let center = chw[base + y * s + x];
                let blur = (chw[base + ym * s + xm]
                    + 2.0 * chw[base + ym * s + x]
                    + chw[base + ym * s + xp]
                    + 2.0 * chw[base + y * s + xm]
                    + 4.0 * center
                    + 2.0 * chw[base + y * s + xp]
                    + chw[base + yp * s + xm]
                    + 2.0 * chw[base + yp * s + x]
                    + chw[base + yp * s + xp])
                    * inv16;
                out[base + y * s + x] = (center + amount * (center - blur)).clamp(-1.0, 1.0);
            }
        }
    }
    out
}

/// Computes Peak Signal-to-Noise Ratio (dB) between two CHW tensors normalized in `[-1, 1]`.
///
/// Peak-to-peak signal range is `2.0`. Returns `f32::INFINITY` when `MSE < 1e-12` (exact match).
#[must_use]
pub fn compute_psnr_db(a_chw: &[f32], b_chw: &[f32]) -> f32 {
    if a_chw.is_empty() || a_chw.len() != b_chw.len() {
        return 0.0;
    }
    let mse: f64 = a_chw
        .iter()
        .zip(b_chw.iter())
        .map(|(&a, &b)| {
            let d = f64::from(a - b);
            d * d
        })
        .sum::<f64>()
        / (a_chw.len() as f64);
    if mse < 1e-12 {
        return f32::INFINITY;
    }
    (20.0 * (2.0_f64 / mse.sqrt()).log10()) as f32
}

/// Computes discrete 4-neighbor Laplacian RMS edge energy over luminance of a square `s x s` CHW
/// image in `[-1, 1]`. Higher values correspond to sharper text strokes and UI borders.
#[must_use]
pub fn compute_laplacian_sharpness(chw: &[f32], s: usize) -> f32 {
    let plane = s * s;
    if s < 3 || chw.len() != 3 * plane {
        return 0.0;
    }
    let mut luma = Vec::with_capacity(plane);
    for i in 0..plane {
        luma.push(0.299 * chw[i] + 0.587 * chw[plane + i] + 0.114 * chw[2 * plane + i]);
    }
    let mut sq_sum = 0.0_f64;
    let mut count = 0_usize;
    for y in 1..(s - 1) {
        for x in 1..(s - 1) {
            let idx = y * s + x;
            let lap = 4.0 * luma[idx]
                - luma[idx - 1]
                - luma[idx + 1]
                - luma[idx - s]
                - luma[idx + s];
            sq_sum += f64::from(lap) * f64::from(lap);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    (sq_sum / (count as f64)).sqrt() as f32
}

/// Bilinearly reconstructs a square `src_s x src_s` CHW tensor back to arbitrary `(dst_w, dst_h)`
/// so Fovea/Global downsampled streams can be evaluated directly against native ground-truth crops.
#[must_use]
pub fn resample_chw_to_wh(chw: &[f32], src_s: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let src_plane = src_s * src_s;
    let dst_plane = dst_w * dst_h;
    if src_s == dst_w && src_s == dst_h && chw.len() == 3 * src_plane {
        return chw.to_vec();
    }
    let mut out = vec![0.0_f32; 3 * dst_plane];
    let sx_scale = (src_s as f32) / (dst_w.max(1) as f32);
    let sy_scale = (src_s as f32) / (dst_h.max(1) as f32);
    for c in 0..3 {
        let s_base = c * src_plane;
        let d_base = c * dst_plane;
        for dy in 0..dst_h {
            let sy_f = (dy as f32 + 0.5) * sy_scale - 0.5;
            let sy0 = (sy_f.floor().max(0.0) as usize).min(src_s - 1);
            let sy1 = (sy0 + 1).min(src_s - 1);
            let wy = (sy_f - sy0 as f32).clamp(0.0, 1.0);
            for dx in 0..dst_w {
                let sx_f = (dx as f32 + 0.5) * sx_scale - 0.5;
                let sx0 = (sx_f.floor().max(0.0) as usize).min(src_s - 1);
                let sx1 = (sx0 + 1).min(src_s - 1);
                let wx = (sx_f - sx0 as f32).clamp(0.0, 1.0);
                let v = (1.0 - wx) * (1.0 - wy) * chw[s_base + sy0 * src_s + sx0]
                    + wx * (1.0 - wy) * chw[s_base + sy0 * src_s + sx1]
                    + (1.0 - wx) * wy * chw[s_base + sy1 * src_s + sx0]
                    + wx * wy * chw[s_base + sy1 * src_s + sx1];
                out[d_base + dy * dst_w + dx] = v;
            }
        }
    }
    out
}

/// Extracts an exact native `[-1, 1]` CHW crop `[3, cw, ch]` directly from packed RGB24/RGBA8/BGRA8
/// pixels for ground-truth PSNR / sharpness evaluation.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn extract_native_crop_chw(
    src: &[u8],
    src_w: usize,
    stride_bytes: usize,
    is_bgra: bool,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
) -> Vec<f32> {
    let plane = cw * ch;
    let mut out = vec![0.0_f32; 3 * plane];
    let (r_off, g_off, b_off) = if is_bgra { (2, 1, 0) } else { (0, 1, 2) };
    let inv = 1.0_f32 / 127.5_f32;
    for dy in 0..ch {
        let src_row = ((y0 + dy) * src_w + x0) * stride_bytes;
        let dst_row = dy * cw;
        for dx in 0..cw {
            let p = src_row + dx * stride_bytes;
            let idx = dst_row + dx;
            out[idx] = f32::from(src[p + r_off]) * inv - 1.0;
            out[plane + idx] = f32::from(src[p + g_off]) * inv - 1.0;
            out[2 * plane + idx] = f32::from(src[p + b_off]) * inv - 1.0;
        }
    }
    out
}
