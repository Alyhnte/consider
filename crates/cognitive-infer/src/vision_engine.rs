//! Real-time pure-Rust `StreamingVisionEngine` (`FP32` / `INT8`) with Foveated Dual-Stream
//! preprocessing and **STC-Cacher / StreamingTOM** `TemporalDeltaPatchCache`.
//!
//! Matches Burn's `ConsiderVisionEncoder` numerically to `< 1e-4` on exact patch inputs while
//! skipping 80–95% of patch stem matmuls on static desktop/camera regions!

use std::fs;
use std::path::Path;
use std::time::Instant;

use safetensors::tensor::{Dtype, SafeTensors};
use serde::Serialize;

use cognitive_core::CoreError;
use cognitive_vision::{
    FoveaConfig, FoveatedDualStreamPreprocessor, TemporalDeltaPatchCache, VISION_BLAKE3_DOMAIN,
    VisionEncoderConfig, extract_chw_patches,
};

use crate::quant::{LinearLayer, QuantMode, QuantStats, WeightMatrix};

/// Output of encoding one screen/camera frame through `StreamingVisionEngine`.
#[derive(Debug, Clone, Serialize)]
pub struct VisionTickOutput {
    /// Pooled visual embedding `[out_dim]` ready for `CognitiveLm` / `CognitiveCell`.
    pub pooled_embed: Vec<f32>,
    /// Learned proactive visual salience / urgency probability in `(0, 1)`.
    pub salience_prob: f32,
    /// Inter-frame motion delta (`[0, 1]`, Anokhin visual surprise).
    pub motion_delta: f32,
    /// Combined STC-Cacher / StreamingTOM patch reuse ratio (`[0, 1]`).
    pub cache_hit_rate: f32,
    /// Source pixel bounding box `[x, y, w, h]` locked by the high-res Fovea crop.
    pub fovea_box: [u32; 4],
    /// Normalized Fovea center `[cx, cy]` in `[0, 1] x [0, 1]`.
    pub fovea_center: [f32; 2],
    /// Wall-clock encode latency in microseconds.
    pub latency_us: u64,
}

#[derive(Debug, Clone)]
struct InferVisionBlock {
    norm1_gamma: Vec<f32>,
    w_q: LinearLayer,
    w_k: LinearLayer,
    w_v: LinearLayer,
    w_o: LinearLayer,
    norm2_gamma: Vec<f32>,
    ffn_gate: LinearLayer,
    ffn_up: LinearLayer,
    ffn_down: LinearLayer,
}

/// Real-time stateful Foveated + Temporal-Delta-Cached Vision Engine (`FP32` or `INT8`).
pub struct StreamingVisionEngine {
    cfg: VisionEncoderConfig,
    quant_mode: QuantMode,
    quant_stats: QuantStats,
    patch_proj: LinearLayer,
    patch_refine: LinearLayer,
    stream_embed: Vec<f32>,
    merge_proj: LinearLayer,
    blocks: Vec<InferVisionBlock>,
    final_norm_gamma: Vec<f32>,
    out_proj: LinearLayer,
    salience_head: LinearLayer,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    head_dim: usize,
    preprocessor: FoveatedDualStreamPreprocessor,
    global_cache: TemporalDeltaPatchCache,
    fovea_cache: TemporalDeltaPatchCache,
}

impl StreamingVisionEngine {
    /// Loads and `BLAKE3`-verifies `vision.safetensors`, `vision_config.json`, `vision.blake3`.
    pub fn load(dir: impl AsRef<Path>, quant_mode: QuantMode) -> Result<Self, CoreError> {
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
        if hasher.finalize().to_hex().as_str() != stored_hex.trim() {
            return Err(CoreError::ChecksumMismatch(
                "vision.safetensors BLAKE3 integrity verification failed".into(),
            ));
        }

        let cfg: VisionEncoderConfig = serde_json::from_str(&cfg_json)
            .map_err(|e| CoreError::InvalidData(format!("invalid vision_config.json: {e}")))?;
        if cfg.num_heads == 0 || !cfg.embed_dim.is_multiple_of(cfg.num_heads) {
            return Err(CoreError::InvalidConfig(
                "embed_dim must be divisible by num_heads".into(),
            ));
        }
        let head_dim = cfg.embed_dim / cfg.num_heads;
        if !head_dim.is_multiple_of(4) {
            return Err(CoreError::InvalidConfig(
                "vision head_dim must be divisible by 4 for 2D-RoPE".into(),
            ));
        }

        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| CoreError::InvalidData(format!("invalid vision safetensors: {e}")))?;
        let mut stats = QuantStats::default();

        let patch_proj = read_linear(&st, "patch_proj", quant_mode, &mut stats)?;
        let patch_refine = read_linear(&st, "patch_refine", quant_mode, &mut stats)?;
        let (_, stream_embed) = read_f32(&st, "stream_embed")?;
        let merge_proj = read_linear(&st, "merge_proj", quant_mode, &mut stats)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("blocks.{l}");
            blocks.push(InferVisionBlock {
                norm1_gamma: read_1d(&st, &format!("{p}.norm1.gamma"))?,
                w_q: read_linear(&st, &format!("{p}.w_q"), quant_mode, &mut stats)?,
                w_k: read_linear(&st, &format!("{p}.w_k"), quant_mode, &mut stats)?,
                w_v: read_linear(&st, &format!("{p}.w_v"), quant_mode, &mut stats)?,
                w_o: read_linear(&st, &format!("{p}.w_o"), quant_mode, &mut stats)?,
                norm2_gamma: read_1d(&st, &format!("{p}.norm2.gamma"))?,
                ffn_gate: read_linear(&st, &format!("{p}.ffn_gate"), quant_mode, &mut stats)?,
                ffn_up: read_linear(&st, &format!("{p}.ffn_up"), quant_mode, &mut stats)?,
                ffn_down: read_linear(&st, &format!("{p}.ffn_down"), quant_mode, &mut stats)?,
            });
        }

        let final_norm_gamma = read_1d(&st, "final_norm.gamma")?;
        let out_proj = read_linear(&st, "out_proj", quant_mode, &mut stats)?;
        let salience_head = read_linear(&st, "salience_head", quant_mode, &mut stats)?;

        let mg = cfg.merged_grid_side();
        let n_tok = 2 * mg * mg;
        let half = head_dim / 2;
        let quarter = head_dim / 4;
        let mut rope_cos = Vec::with_capacity(n_tok * half);
        let mut rope_sin = Vec::with_capacity(n_tok * half);
        let m_per = mg * mg;
        for idx in 0..n_tok {
            let local = idx % m_per.max(1);
            let gy = (local / mg.max(1)) as f32;
            let gx = (local % mg.max(1)) as f32;
            for i in 0..quarter {
                let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half.max(1) as f32));
                let th = gy * freq;
                rope_cos.push(th.cos());
                rope_sin.push(th.sin());
            }
            for i in 0..(half - quarter) {
                let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half.max(1) as f32));
                let th = gx * freq;
                rope_cos.push(th.cos());
                rope_sin.push(th.sin());
            }
        }

        let preprocessor = FoveatedDualStreamPreprocessor::new(FoveaConfig {
            stream_size: cfg.stream_size,
            ..FoveaConfig::default()
        })?;
        let n_patches = cfg.num_patches_per_stream();
        let p_dim = cfg.patch_raw_dim();
        let global_cache = TemporalDeltaPatchCache::new(n_patches, p_dim, cfg.embed_dim, 0.025)?;
        let fovea_cache = TemporalDeltaPatchCache::new(n_patches, p_dim, cfg.embed_dim, 0.025)?;

        Ok(Self {
            cfg,
            quant_mode,
            quant_stats: stats,
            patch_proj,
            patch_refine,
            stream_embed,
            merge_proj,
            blocks,
            final_norm_gamma,
            out_proj,
            salience_head,
            rope_cos,
            rope_sin,
            head_dim,
            preprocessor,
            global_cache,
            fovea_cache,
        })
    }

    /// Constructs a deterministic randomly-initialized `StreamingVisionEngine` directly from
    /// a `VisionEncoderConfig` (without requiring a pre-saved disk checkpoint) for live video,
    /// camera, and latency benchmarking across `nano` / `hd` / `uhd` presets.
    pub fn new_deterministic(
        cfg: VisionEncoderConfig,
        quant_mode: QuantMode,
    ) -> Result<Self, CoreError> {
        cfg.validate()?;
        let d = cfg.embed_dim;
        let head_dim = d / cfg.num_heads;
        let p_dim = cfg.patch_raw_dim();
        let mut stats = QuantStats::default();
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;

        let make_lin = |in_d: usize,
                        out_d: usize,
                        with_bias: bool,
                        seed_ref: &mut u64,
                        st: &mut QuantStats|
         -> LinearLayer {
            let scale = 1.0_f32 / (in_d.max(1) as f32).sqrt();
            let mut row_major = Vec::with_capacity(out_d * in_d);
            for _ in 0..(out_d * in_d) {
                *seed_ref = seed_ref
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*seed_ref >> 40) as f32) / ((1_u32 << 24) as f32);
                row_major.push((u * 2.0 - 1.0) * scale);
            }
            let weight = WeightMatrix::from_row_major(row_major, out_d, in_d, quant_mode);
            st.fp32_bytes += weight.fp32_bytes();
            st.active_bytes += weight.active_bytes();
            st.num_matrices += 1;
            let bias = if with_bias {
                Some(vec![0.0_f32; out_d])
            } else {
                None
            };
            LinearLayer { weight, bias }
        };

        let patch_proj = make_lin(p_dim, d, true, &mut seed, &mut stats);
        let patch_refine = make_lin(d, d, true, &mut seed, &mut stats);
        let stream_embed = vec![0.0_f32; 2 * d];
        let merge_proj = make_lin(4 * d, d, true, &mut seed, &mut stats);

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            blocks.push(InferVisionBlock {
                norm1_gamma: vec![1.0_f32; d],
                w_q: make_lin(d, d, false, &mut seed, &mut stats),
                w_k: make_lin(d, d, false, &mut seed, &mut stats),
                w_v: make_lin(d, d, false, &mut seed, &mut stats),
                w_o: make_lin(d, d, false, &mut seed, &mut stats),
                norm2_gamma: vec![1.0_f32; d],
                ffn_gate: make_lin(d, cfg.ffn_dim, false, &mut seed, &mut stats),
                ffn_up: make_lin(d, cfg.ffn_dim, false, &mut seed, &mut stats),
                ffn_down: make_lin(cfg.ffn_dim, d, false, &mut seed, &mut stats),
            });
        }

        let final_norm_gamma = vec![1.0_f32; d];
        let out_proj = make_lin(d, cfg.out_dim, true, &mut seed, &mut stats);
        let salience_head = make_lin(cfg.out_dim, 1, true, &mut seed, &mut stats);

        let mg = cfg.merged_grid_side();
        let n_tok = 2 * mg * mg;
        let half = head_dim / 2;
        let quarter = head_dim / 4;
        let mut rope_cos = Vec::with_capacity(n_tok * half);
        let mut rope_sin = Vec::with_capacity(n_tok * half);
        let m_per = mg * mg;
        for idx in 0..n_tok {
            let local = idx % m_per.max(1);
            let gy = (local / mg.max(1)) as f32;
            let gx = (local % mg.max(1)) as f32;
            for i in 0..quarter {
                let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half.max(1) as f32));
                let th = gy * freq;
                rope_cos.push(th.cos());
                rope_sin.push(th.sin());
            }
            for i in 0..(half - quarter) {
                let freq = 1.0_f32 / 1000.0_f32.powf((2 * i) as f32 / (half.max(1) as f32));
                let th = gx * freq;
                rope_cos.push(th.cos());
                rope_sin.push(th.sin());
            }
        }

        let preprocessor = FoveatedDualStreamPreprocessor::new(FoveaConfig {
            stream_size: cfg.stream_size,
            ..FoveaConfig::default()
        })?;
        let n_patches = cfg.num_patches_per_stream();
        let global_cache = TemporalDeltaPatchCache::new(n_patches, p_dim, d, 0.025)?;
        let fovea_cache = TemporalDeltaPatchCache::new(n_patches, p_dim, d, 0.025)?;

        Ok(Self {
            cfg,
            quant_mode,
            quant_stats: stats,
            patch_proj,
            patch_refine,
            stream_embed,
            merge_proj,
            blocks,
            final_norm_gamma,
            out_proj,
            salience_head,
            rope_cos,
            rope_sin,
            head_dim,
            preprocessor,
            global_cache,
            fovea_cache,
        })
    }

    #[must_use]
    pub fn config(&self) -> &VisionEncoderConfig {
        &self.cfg
    }

    #[must_use]
    pub fn quant_mode(&self) -> QuantMode {
        self.quant_mode
    }

    #[must_use]
    pub fn quant_stats(&self) -> QuantStats {
        self.quant_stats
    }

    #[must_use]
    pub fn fovea_config(&self) -> &FoveaConfig {
        self.preprocessor.config()
    }

    /// Replaces the Foveated preprocessor configuration (e.g. toggling `native_1to1`,
    /// `area_downsample_global`, or `unsharp_amount`) and resets temporal caches.
    pub fn set_fovea_config(&mut self, cfg: FoveaConfig) -> Result<(), CoreError> {
        if cfg.stream_size != self.cfg.stream_size {
            return Err(CoreError::DimensionMismatch {
                expected: self.cfg.stream_size,
                actual: cfg.stream_size,
                context: "StreamingVisionEngine::set_fovea_config",
            });
        }
        self.preprocessor = FoveatedDualStreamPreprocessor::new(cfg)?;
        self.global_cache.reset();
        self.fovea_cache.reset();
        Ok(())
    }

    pub fn reset_temporal_state(&mut self) {
        self.preprocessor.reset();
        self.global_cache.reset();
        self.fovea_cache.reset();
    }

    /// Processes an OS RGBA8 (`xcap` / camera) frame with Fovea locking & STC-Cacher reuse.
    pub fn encode_rgba_frame(
        &mut self,
        width: usize,
        height: usize,
        rgba: &[u8],
        explicit_focus: Option<[f32; 2]>,
    ) -> Result<VisionTickOutput, CoreError> {
        let t0 = Instant::now();
        let fov = self
            .preprocessor
            .process_rgba_or_bgra(width, height, rgba, false, explicit_focus)?;
        let g_patches = extract_chw_patches(&fov.global_chw, self.cfg.stream_size, self.cfg.patch_size)?;
        let f_patches = extract_chw_patches(&fov.fovea_chw, self.cfg.stream_size, self.cfg.patch_size)?;

        let (pooled_embed, salience_prob, cache_hit_rate) =
            self.encode_patch_streams(&g_patches, &f_patches, true)?;

        Ok(VisionTickOutput {
            pooled_embed,
            salience_prob,
            motion_delta: fov.motion_delta,
            cache_hit_rate,
            fovea_box: fov.fovea_box,
            fovea_center: fov.fovea_center,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    /// Processes an RGB24 frame with Fovea locking & STC-Cacher reuse.
    pub fn encode_rgb_frame(
        &mut self,
        width: usize,
        height: usize,
        rgb: &[u8],
        explicit_focus: Option<[f32; 2]>,
    ) -> Result<VisionTickOutput, CoreError> {
        let t0 = Instant::now();
        let fov = self
            .preprocessor
            .process_rgb(width, height, rgb, explicit_focus)?;
        let g_patches = extract_chw_patches(&fov.global_chw, self.cfg.stream_size, self.cfg.patch_size)?;
        let f_patches = extract_chw_patches(&fov.fovea_chw, self.cfg.stream_size, self.cfg.patch_size)?;

        let (pooled_embed, salience_prob, cache_hit_rate) =
            self.encode_patch_streams(&g_patches, &f_patches, true)?;

        Ok(VisionTickOutput {
            pooled_embed,
            salience_prob,
            motion_delta: fov.motion_delta,
            cache_hit_rate,
            fovea_box: fov.fovea_box,
            fovea_center: fov.fovea_center,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    /// Exact raw-patch forward pass (used to verify `< 1e-4` numerical parity vs Burn & ONNX).
    pub fn encode_patches_exact(
        &mut self,
        global_patches: &[f32],
        fovea_patches: &[f32],
    ) -> Result<(Vec<f32>, f32), CoreError> {
        let (pooled, sal, _) = self.encode_patch_streams(global_patches, fovea_patches, false)?;
        Ok((pooled, sal))
    }

    fn encode_patch_streams(
        &mut self,
        global_patches: &[f32],
        fovea_patches: &[f32],
        use_cache: bool,
    ) -> Result<(Vec<f32>, f32, f32), CoreError> {
        let d = self.cfg.embed_dim;
        let g = self.cfg.grid_side();
        let mg = g / 2;
        let m_tok = mg * mg;
        let n_patches = g * g;
        let p_dim = self.cfg.patch_raw_dim();

        let (g_emb, f_emb, hit_rate) = if use_cache {
            let patch_proj = &self.patch_proj;
            let patch_refine = &self.patch_refine;
            let (ge, gs) = self
                .global_cache
                .encode_with_cache(global_patches, |_, raw, dst| {
                    run_patch_stem(patch_proj, patch_refine, raw, dst);
                })?;
            let (fe, fs) = self
                .fovea_cache
                .encode_with_cache(fovea_patches, |_, raw, dst| {
                    run_patch_stem(patch_proj, patch_refine, raw, dst);
                })?;
            let total_reused = gs.reused_patches + fs.reused_patches;
            let total_p = (gs.total_patches + fs.total_patches).max(1);
            (ge, fe, (total_reused as f32) / (total_p as f32))
        } else {
            let mut ge = vec![0.0_f32; n_patches * d];
            let mut fe = vec![0.0_f32; n_patches * d];
            for p in 0..n_patches {
                run_patch_stem(
                    &self.patch_proj,
                    &self.patch_refine,
                    &global_patches[p * p_dim..(p + 1) * p_dim],
                    &mut ge[p * d..(p + 1) * d],
                );
                run_patch_stem(
                    &self.patch_proj,
                    &self.patch_refine,
                    &fovea_patches[p * p_dim..(p + 1) * p_dim],
                    &mut fe[p * d..(p + 1) * d],
                );
            }
            (ge, fe, 0.0_f32)
        };

        // 2×2 PixelUnshuffle spatial merging for Global and Fovea + stream type embedding
        let mut x = Vec::with_capacity(2 * m_tok * d);
        let g_merged = self.pixel_unshuffle_merge(&g_emb, g);
        let f_merged = self.pixel_unshuffle_merge(&f_emb, g);
        for t in 0..m_tok {
            for j in 0..d {
                x.push(g_merged[t * d + j] + self.stream_embed[j]);
            }
        }
        for t in 0..m_tok {
            for j in 0..d {
                x.push(f_merged[t * d + j] + self.stream_embed[d + j]);
            }
        }

        let n_tok = 2 * m_tok;
        for blk in &self.blocks {
            x = self.run_vision_block(blk, &x, n_tok);
        }

        // Final RMSNorm + out_proj + mean pool across 2*m_tok tokens
        let out_dim = self.cfg.out_dim;
        let mut pooled = vec![0.0_f32; out_dim];
        let mut norm_buf = vec![0.0_f32; d];
        let mut proj_buf = vec![0.0_f32; out_dim];
        let inv_n = 1.0_f32 / (n_tok as f32);

        for t in 0..n_tok {
            rms_norm(&x[t * d..(t + 1) * d], &self.final_norm_gamma, &mut norm_buf);
            self.out_proj.forward_into(&norm_buf, &mut proj_buf);
            for j in 0..out_dim {
                pooled[j] += proj_buf[j] * inv_n;
            }
        }

        let sal_raw = self.salience_head.forward(&pooled);
        let salience_prob = sigmoid_scalar(sal_raw[0]);
        Ok((pooled, salience_prob, hit_rate))
    }

    fn pixel_unshuffle_merge(&self, patches: &[f32], g: usize) -> Vec<f32> {
        let d = self.cfg.embed_dim;
        let mg = g / 2;
        let m_tok = mg * mg;
        let mut out = vec![0.0_f32; m_tok * d];
        let workers = parallel_worker_count(m_tok);

        if workers <= 1 {
            let mut cat = vec![0.0_f32; 4 * d];
            for my in 0..mg {
                for mx in 0..mg {
                    let p00 = (2 * my) * g + (2 * mx);
                    let p01 = (2 * my) * g + (2 * mx + 1);
                    let p10 = (2 * my + 1) * g + (2 * mx);
                    let p11 = (2 * my + 1) * g + (2 * mx + 1);
                    cat[0..d].copy_from_slice(&patches[p00 * d..(p00 + 1) * d]);
                    cat[d..2 * d].copy_from_slice(&patches[p01 * d..(p01 + 1) * d]);
                    cat[2 * d..3 * d].copy_from_slice(&patches[p10 * d..(p10 + 1) * d]);
                    cat[3 * d..4 * d].copy_from_slice(&patches[p11 * d..(p11 + 1) * d]);

                    let dst_off = (my * mg + mx) * d;
                    let dst = &mut out[dst_off..dst_off + d];
                    self.merge_proj.forward_into(&cat, dst);
                    for v in dst.iter_mut() {
                        *v = silu_scalar(*v);
                    }
                }
            }
            return out;
        }

        let chunk_toks = m_tok.div_ceil(workers);
        let merge_proj = &self.merge_proj;
        std::thread::scope(|scope| {
            for (ci, out_chunk) in out.chunks_mut(chunk_toks * d).enumerate() {
                let start_t = ci * chunk_toks;
                let count = out_chunk.len() / d;
                scope.spawn(move || {
                    let mut cat = vec![0.0_f32; 4 * d];
                    for local_t in 0..count {
                        let t = start_t + local_t;
                        let my = t / mg;
                        let mx = t % mg;
                        let p00 = (2 * my) * g + (2 * mx);
                        let p01 = (2 * my) * g + (2 * mx + 1);
                        let p10 = (2 * my + 1) * g + (2 * mx);
                        let p11 = (2 * my + 1) * g + (2 * mx + 1);
                        cat[0..d].copy_from_slice(&patches[p00 * d..(p00 + 1) * d]);
                        cat[d..2 * d].copy_from_slice(&patches[p01 * d..(p01 + 1) * d]);
                        cat[2 * d..3 * d].copy_from_slice(&patches[p10 * d..(p10 + 1) * d]);
                        cat[3 * d..4 * d].copy_from_slice(&patches[p11 * d..(p11 + 1) * d]);

                        let dst = &mut out_chunk[local_t * d..(local_t + 1) * d];
                        merge_proj.forward_into(&cat, dst);
                        for v in dst.iter_mut() {
                            *v = silu_scalar(*v);
                        }
                    }
                });
            }
        });
        out
    }

    fn run_vision_block(&self, blk: &InferVisionBlock, x: &[f32], n_tok: usize) -> Vec<f32> {
        let d = self.cfg.embed_dim;
        let h_cnt = self.cfg.num_heads;
        let hd = self.head_dim;
        let half = hd / 2;
        let workers = parallel_worker_count(n_tok);

        let mut q_all = vec![0.0_f32; n_tok * d];
        let mut k_all = vec![0.0_f32; n_tok * d];
        let mut v_all = vec![0.0_f32; n_tok * d];

        // 1) Token-parallel RMSNorm + QKV projections + 2D-RoPE
        if workers <= 1 {
            let mut h_norm = vec![0.0_f32; d];
            for t in 0..n_tok {
                rms_norm(&x[t * d..(t + 1) * d], &blk.norm1_gamma, &mut h_norm);
                let q_t = &mut q_all[t * d..(t + 1) * d];
                let k_t = &mut k_all[t * d..(t + 1) * d];
                let v_t = &mut v_all[t * d..(t + 1) * d];
                blk.w_q.forward_into(&h_norm, q_t);
                blk.w_k.forward_into(&h_norm, k_t);
                blk.w_v.forward_into(&h_norm, v_t);
                apply_2d_rope_token(
                    q_t,
                    k_t,
                    &self.rope_cos[t * half..(t + 1) * half],
                    &self.rope_sin[t * half..(t + 1) * half],
                    h_cnt,
                    hd,
                );
            }
        } else {
            let chunk_toks = n_tok.div_ceil(workers);
            let rope_cos = &self.rope_cos;
            let rope_sin = &self.rope_sin;
            std::thread::scope(|scope| {
                for (ci, ((q_ch, k_ch), v_ch)) in q_all
                    .chunks_mut(chunk_toks * d)
                    .zip(k_all.chunks_mut(chunk_toks * d))
                    .zip(v_all.chunks_mut(chunk_toks * d))
                    .enumerate()
                {
                    let start_t = ci * chunk_toks;
                    let count = q_ch.len() / d;
                    scope.spawn(move || {
                        let mut h_norm = vec![0.0_f32; d];
                        for local_t in 0..count {
                            let t = start_t + local_t;
                            rms_norm(&x[t * d..(t + 1) * d], &blk.norm1_gamma, &mut h_norm);
                            let q_t = &mut q_ch[local_t * d..(local_t + 1) * d];
                            let k_t = &mut k_ch[local_t * d..(local_t + 1) * d];
                            let v_t = &mut v_ch[local_t * d..(local_t + 1) * d];
                            blk.w_q.forward_into(&h_norm, q_t);
                            blk.w_k.forward_into(&h_norm, k_t);
                            blk.w_v.forward_into(&h_norm, v_t);
                            apply_2d_rope_token(
                                q_t,
                                k_t,
                                &rope_cos[t * half..(t + 1) * half],
                                &rope_sin[t * half..(t + 1) * half],
                                h_cnt,
                                hd,
                            );
                        }
                    });
                }
            });
        }

        // 2) Token-parallel Bidirectional Spatial Attention + W_o + SwiGLU FFN fused per token!
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let mut x_out = vec![0.0_f32; n_tok * d];
        let q_ref: &[f32] = &q_all;
        let k_ref: &[f32] = &k_all;
        let v_ref: &[f32] = &v_all;

        let run_token_range = |start_t: usize, out_slice: &mut [f32]| {
            let count = out_slice.len() / d;
            let mut ctx_t = vec![0.0_f32; d];
            let mut o_buf = vec![0.0_f32; d];
            let mut x_mid = vec![0.0_f32; d];
            let mut f_in = vec![0.0_f32; d];
            let mut scores = vec![0.0_f32; n_tok];

            for local_t in 0..count {
                let t = start_t + local_t;
                ctx_t.fill(0.0);
                for h in 0..h_cnt {
                    let q_h = &q_ref[t * d + h * hd..t * d + (h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for (s_pos, s_dst) in scores.iter_mut().enumerate().take(n_tok) {
                        let k_h = &k_ref[s_pos * d + h * hd..s_pos * d + (h + 1) * hd];
                        let mut dot = 0.0_f32;
                        for j in 0..hd {
                            dot += q_h[j] * k_h[j];
                        }
                        let sc = dot * scale;
                        *s_dst = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0_f32;
                    for s in &mut scores {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum_exp += e;
                    }
                    let inv = 1.0_f32 / sum_exp.max(1e-12);
                    let dst_h = &mut ctx_t[h * hd..(h + 1) * hd];
                    for (s_pos, &w_raw) in scores.iter().enumerate() {
                        let w = w_raw * inv;
                        let v_h = &v_ref[s_pos * d + h * hd..s_pos * d + (h + 1) * hd];
                        for j in 0..hd {
                            dst_h[j] += w * v_h[j];
                        }
                    }
                }
                blk.w_o.forward_into(&ctx_t, &mut o_buf);
                let x_src = &x[t * d..(t + 1) * d];
                for j in 0..d {
                    x_mid[j] = x_src[j] + o_buf[j];
                }

                // SwiGLU FFN per token
                rms_norm(&x_mid, &blk.norm2_gamma, &mut f_in);
                let mut gate = blk.ffn_gate.forward(&f_in);
                let up = blk.ffn_up.forward(&f_in);
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = silu_scalar(*g) * u;
                }
                let down = blk.ffn_down.forward(&gate);
                let dst = &mut out_slice[local_t * d..(local_t + 1) * d];
                for j in 0..d {
                    dst[j] = x_mid[j] + down[j];
                }
            }
        };

        if workers <= 1 {
            run_token_range(0, &mut x_out);
        } else {
            let chunk_toks = n_tok.div_ceil(workers);
            std::thread::scope(|scope| {
                for (ci, out_ch) in x_out.chunks_mut(chunk_toks * d).enumerate() {
                    let start_t = ci * chunk_toks;
                    scope.spawn(move || {
                        run_token_range(start_t, out_ch);
                    });
                }
            });
        }
        x_out
    }
}

fn parallel_worker_count(n_items: usize) -> usize {
    if n_items < 32 {
        return 1;
    }
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    hw.clamp(1, 16).min(n_items / 8).max(1)
}

fn apply_2d_rope_token(
    q_t: &mut [f32],
    k_t: &mut [f32],
    cos_row: &[f32],
    sin_row: &[f32],
    h_cnt: usize,
    hd: usize,
) {
    let half = hd / 2;
    for h in 0..h_cnt {
        let base = h * hd;
        for i in 0..half {
            let qe = q_t[base + i];
            let qo = q_t[base + half + i];
            q_t[base + i] = qe * cos_row[i] - qo * sin_row[i];
            q_t[base + half + i] = qe * sin_row[i] + qo * cos_row[i];

            let ke = k_t[base + i];
            let ko = k_t[base + half + i];
            k_t[base + i] = ke * cos_row[i] - ko * sin_row[i];
            k_t[base + half + i] = ke * sin_row[i] + ko * cos_row[i];
        }
    }
}

fn run_patch_stem(
    patch_proj: &LinearLayer,
    patch_refine: &LinearLayer,
    raw: &[f32],
    dst: &mut [f32],
) {
    patch_proj.forward_into(raw, dst);
    for v in dst.iter_mut() {
        *v = silu_scalar(*v);
    }
    let mut ref_buf = patch_refine.forward(dst);
    for (d, r) in dst.iter_mut().zip(ref_buf.iter_mut()) {
        *d += silu_scalar(*r);
    }
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x * sigmoid_scalar(x)
}

fn rms_norm(x: &[f32], gamma: &[f32], out: &mut [f32]) {
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv_rms = 1.0_f32 / (mean_sq + 1e-5_f32).sqrt();
    for ((dst, &xv), &gv) in out.iter_mut().zip(x.iter()).zip(gamma.iter()) {
        *dst = xv * inv_rms * gv;
    }
}

fn read_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let view = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing vision tensor `{name}`: {e}")))?;
    if view.dtype() != Dtype::F32 {
        return Err(CoreError::InvalidData(format!(
            "vision tensor `{name}` expected F32"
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

fn read_1d(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, CoreError> {
    let (shape, floats) = read_f32(st, name)?;
    if shape.len() != 1 {
        return Err(CoreError::InvalidData(format!(
            "expected 1D vision tensor `{name}`, got {shape:?}"
        )));
    }
    Ok(floats)
}

fn read_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    mode: QuantMode,
    stats: &mut QuantStats,
) -> Result<LinearLayer, CoreError> {
    let (shape, floats) = read_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!(
            "expected 2D vision linear `{prefix}.weight`, got {shape:?}"
        )));
    }
    let weight = WeightMatrix::from_burn_linear(&floats, shape[0], shape[1], mode)?;
    stats.fp32_bytes += weight.fp32_bytes();
    stats.active_bytes += weight.active_bytes();
    stats.num_matrices += 1;

    let bias_name = format!("{prefix}.bias");
    let bias = if st.tensor(&bias_name).is_ok() {
        Some(read_1d(st, &bias_name)?)
    } else {
        None
    };
    Ok(LinearLayer { weight, bias })
}
