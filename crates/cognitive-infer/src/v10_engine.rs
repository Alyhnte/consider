//! Zero-Python, Pure-Rust stateful KV-cache + Lossless MTP Self-Speculative inference engine
//! (`ConsiderV10Engine`) for `ConsiderV10Lm` (`v10-final` and `v10-si1`).
//!
//! Directly loads `model.safetensors` + `config.json` + `model.blake3` produced by EITHER
//! Pure Rust (`cognitive-train`) OR PyTorch (`train_slm_v2.py`), achieving `< 1e-4` FP32 parity.

use std::fs;
use std::path::Path;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype, SafeTensors};

use cognitive_core::CoreError;
use cognitive_lm::ConsiderV10Config;

/// Row-major transposed linear matrix `[out_dim, in_dim]` for SIMD-friendly `y = W_T @ x + b`.
#[derive(Debug, Clone)]
struct FastLinear {
    in_dim: usize,
    out_dim: usize,
    /// Stored as `[out_dim, in_dim]` (transposed from Burn/PyTorch `[in_dim, out_dim]` at load).
    w_t: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl FastLinear {
    fn from_in_out(in_dim: usize, out_dim: usize, w_in_out: &[f32], bias: Option<Vec<f32>>) -> Self {
        let mut w_t = vec![0.0_f32; out_dim * in_dim];
        for i in 0..in_dim {
            let row = &w_in_out[i * out_dim..(i + 1) * out_dim];
            for o in 0..out_dim {
                w_t[o * in_dim + i] = row[o];
            }
        }
        Self {
            in_dim,
            out_dim,
            w_t,
            bias,
        }
    }

    #[inline]
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.w_t[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0.0_f32;
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
        if let Some(b) = &self.bias {
            for o in 0..self.out_dim {
                out[o] += b[o];
            }
        }
    }
}

#[derive(Debug, Clone)]
struct V10InferBlock {
    norm1_gamma: Vec<f32>,
    w_q: FastLinear,
    w_k: FastLinear,
    w_v: FastLinear,
    w_o: FastLinear,
    q_norm_gamma: Vec<f32>,
    k_norm_gamma: Vec<f32>,
    attn_gate: Option<FastLinear>,
    attn_sink: Option<Vec<f32>>,
    ssmax_beta: Option<Vec<f32>>,
    v_res_lam: Option<f32>,
    post_norm1_gamma: Option<Vec<f32>>,
    reslorb_down: Option<FastLinear>,
    reslorb_up: Option<FastLinear>,
    norm2_gamma: Vec<f32>,
    ffn_gate: FastLinear,
    ffn_up: FastLinear,
    ffn_down: FastLinear,
    post_norm2_gamma: Option<Vec<f32>>,
    is_nope: bool,
    sliding_window: usize,
    rope_theta: f32,
}

#[derive(Debug, Clone)]
struct V10MtpInferHead {
    h_norm: Vec<f32>,
    e_norm: Vec<f32>,
    proj: FastLinear,
    gate: FastLinear,
    up: FastLinear,
    down: FastLinear,
    out_norm: Vec<f32>,
}

/// Per-layer KV cache storing `[kv_heads][seq_len][head_dim]` flat contiguous buffers.
#[derive(Debug, Clone)]
pub struct V10KvCache {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Per-layer key buffers: `k[l]` holds `len * num_kv_heads * head_dim` floats (`[pos, h_kv, hd]`).
    pub k: Vec<Vec<f32>>,
    /// Per-layer value buffers: `v[l]` holds `len * num_kv_heads * head_dim` floats.
    pub v: Vec<Vec<f32>>,
    /// Total tokens processed so far (monotonic absolute position for RoPE / SSMax).
    pub total_pos: usize,
}

impl V10KvCache {
    #[must_use]
    pub fn new(num_layers: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            k: vec![Vec::new(); num_layers],
            v: vec![Vec::new(); num_layers],
            total_pos: 0,
        }
    }

    pub fn clear(&mut self) {
        for l in 0..self.num_layers {
            self.k[l].clear();
            self.v[l].clear();
        }
        self.total_pos = 0;
    }

    /// Truncates the last `n` tokens (used for exact KV rollback on rejected MTP drafts).
    pub fn rollback_tokens(&mut self, n: usize) {
        let stride = self.num_kv_heads * self.head_dim;
        let drop = n * stride;
        for l in 0..self.num_layers {
            let new_len = self.k[l].len().saturating_sub(drop);
            self.k[l].truncate(new_len);
            self.v[l].truncate(new_len);
        }
        self.total_pos = self.total_pos.saturating_sub(n);
    }
}

/// Result of a single `ConsiderV10Engine::step_token` call.
#[derive(Debug, Clone)]
pub struct V10StepOutput {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
}

/// Pure-Rust stateful KV-cache & Lossless MTP Self-Speculative engine for `consider v10-final`.
#[derive(Debug, Clone)]
pub struct ConsiderV10Engine {
    pub cfg: ConsiderV10Config,
    /// `[vocab_size, d_model]` row-major (tied input embedding AND output `lm_head`).
    text_embed: Vec<f32>,
    blocks: Vec<V10InferBlock>,
    attn_res_boundaries: Vec<usize>,
    attn_res_queries: Vec<Vec<f32>>,
    loop_scales_pass0: Vec<f32>,
    final_norm_gamma: Vec<f32>,
    mtp_head: Option<V10MtpInferHead>,
}

impl ConsiderV10Engine {
    /// Loads and verifies a `v10-final` / `v10-si1` checkpoint directory (`model.safetensors` + `config.json`).
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, CoreError> {
        let dir = dir.as_ref();
        let st_bytes = fs::read(dir.join("model.safetensors"))
            .map_err(|e| CoreError::Io(format!("read model.safetensors failed: {e}")))?;
        let cfg_json = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| CoreError::Io(format!("read config.json failed: {e}")))?;

        let b3_path = dir.join("model.blake3");
        if b3_path.is_file() {
            let stored = fs::read_to_string(&b3_path)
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
            if c_raw != stored.trim() && c_lf != stored.trim() {
                return Err(CoreError::ChecksumMismatch(
                    "v10 safetensors BLAKE3 integrity verification failed".into(),
                ));
            }
        }

        let cfg: ConsiderV10Config = serde_json::from_str(&cfg_json)
            .map_err(|e| CoreError::InvalidData(format!("invalid v10 config.json: {e}")))?;
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| CoreError::InvalidData(format!("invalid safetensors: {e}")))?;

        let d = cfg.d_model;
        let head_dim = d / cfg.num_heads;
        let kv_dim = cfg.num_kv_heads * head_dim;
        let (_, text_embed) = read_f32(&st, "text_embed.weight")?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("blocks.{l}");
            let (_, norm1_gamma) = read_f32(&st, &format!("{p}.norm1.gamma"))?;
            let w_q = load_lin(&st, &format!("{p}.w_q"), d, d, false)?;
            let w_k = load_lin(&st, &format!("{p}.w_k"), d, kv_dim, false)?;
            let w_v = load_lin(&st, &format!("{p}.w_v"), d, kv_dim, false)?;
            let w_o = load_lin(&st, &format!("{p}.w_o"), d, d, false)?;
            let (_, q_norm_gamma) = read_f32(&st, &format!("{p}.q_norm.gamma"))?;
            let (_, k_norm_gamma) = read_f32(&st, &format!("{p}.k_norm.gamma"))?;

            let attn_gate = if cfg.use_gated_attn {
                Some(load_lin(&st, &format!("{p}.attn_gate"), d, d, true)?)
            } else {
                None
            };
            let attn_sink = if cfg.use_attn_sink {
                Some(read_f32(&st, &format!("{p}.attn_sink"))?.1)
            } else {
                None
            };
            let is_nope = cfg.is_global_layer(l);
            let ssmax_beta = if cfg.use_ssmax && is_nope {
                let raw = read_f32(&st, &format!("{p}.ssmax_raw"))?.1;
                Some(raw.into_iter().map(softplus_f32).collect())
            } else {
                None
            };
            let v_res_lam = if cfg.use_value_residual && l > 0 {
                let raw = read_f32(&st, &format!("{p}.v_res_logit"))?.1;
                Some(sigmoid_f32(raw[0]))
            } else {
                None
            };
            let post_norm1_gamma = if cfg.use_peri_ln {
                Some(read_f32(&st, &format!("{p}.post_norm1.gamma"))?.1)
            } else {
                None
            };
            let (reslorb_down, reslorb_up) = if cfg.reslorb_rank > 0 {
                let r = cfg.reslorb_rank;
                (
                    Some(load_lin(&st, &format!("{p}.reslorb_down"), d, r, false)?),
                    Some(load_lin(&st, &format!("{p}.reslorb_up"), r, d, false)?),
                )
            } else {
                (None, None)
            };
            let (_, norm2_gamma) = read_f32(&st, &format!("{p}.norm2.gamma"))?;
            let ffn_gate = load_lin(&st, &format!("{p}.ffn_gate"), d, cfg.ffn_dim, false)?;
            let ffn_up = load_lin(&st, &format!("{p}.ffn_up"), d, cfg.ffn_dim, false)?;
            let ffn_down = load_lin(&st, &format!("{p}.ffn_down"), cfg.ffn_dim, d, false)?;
            let post_norm2_gamma = if cfg.use_peri_ln {
                Some(read_f32(&st, &format!("{p}.post_norm2.gamma"))?.1)
            } else {
                None
            };

            blocks.push(V10InferBlock {
                norm1_gamma,
                w_q,
                w_k,
                w_v,
                w_o,
                q_norm_gamma,
                k_norm_gamma,
                attn_gate,
                attn_sink,
                ssmax_beta,
                v_res_lam,
                post_norm1_gamma,
                reslorb_down,
                reslorb_up,
                norm2_gamma,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_norm2_gamma,
                is_nope,
                sliding_window: cfg.layer_sliding_window(l),
                rope_theta: cfg.layer_rope_theta(l),
            });
        }

        let attn_res_boundaries = cfg.attn_res_boundaries();
        let mut attn_res_queries = Vec::with_capacity(attn_res_boundaries.len() + 1);
        for i in 0..=attn_res_boundaries.len() {
            attn_res_queries.push(read_f32(&st, &format!("attn_res.{i}.query"))?.1);
        }

        let loop_scales_pass0 = if st.tensor("loop_scales").is_ok() {
            let (_, vals) = read_f32(&st, "loop_scales")?;
            vals[..cfg.num_layers].to_vec()
        } else {
            vec![1.0_f32; cfg.num_layers]
        };

        let (_, final_norm_gamma) = read_f32(&st, "final_norm.gamma")?;

        let mtp_head = if cfg.use_mtp && st.tensor("mtp_proj.weight").is_ok() {
            Some(V10MtpInferHead {
                h_norm: read_f32(&st, "mtp_h_norm.gamma")?.1,
                e_norm: read_f32(&st, "mtp_e_norm.gamma")?.1,
                proj: load_lin(&st, "mtp_proj", d * 2, d, false)?,
                gate: load_lin(&st, "mtp_gate", d, d, false)?,
                up: load_lin(&st, "mtp_up", d, d, false)?,
                down: load_lin(&st, "mtp_down", d, d, false)?,
                out_norm: read_f32(&st, "mtp_norm.gamma")?.1,
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            text_embed,
            blocks,
            attn_res_boundaries,
            attn_res_queries,
            loop_scales_pass0,
            final_norm_gamma,
            mtp_head,
        })
    }

    #[must_use]
    pub fn new_cache(&self) -> V10KvCache {
        let head_dim = self.cfg.d_model / self.cfg.num_heads;
        V10KvCache::new(self.cfg.num_layers, self.cfg.num_kv_heads, head_dim)
    }

    /// Runs a single autoregressive token step with O(T) KV-cache, returning `(logits, hidden)`.
    pub fn step_token(&self, token_id: u32, cache: &mut V10KvCache) -> V10StepOutput {
        let d = self.cfg.d_model;
        let h_cnt = self.cfg.num_heads;
        let kv_cnt = self.cfg.num_kv_heads;
        let hd = d / h_cnt;
        let kv_groups = h_cnt / kv_cnt;
        let pos = cache.total_pos;
        let tok = (token_id as usize).min(self.cfg.vocab_size - 1);

        let mut x = self.text_embed[tok * d..(tok + 1) * d].to_vec();
        let mut deltas: Vec<Vec<f32>> = vec![x.clone()];
        let mut block_start = x.clone();
        let mut v0: Vec<f32> = Vec::new();

        let mut h_norm = vec![0.0_f32; d];
        let mut q = vec![0.0_f32; d];
        let mut k = vec![0.0_f32; kv_cnt * hd];
        let mut v = vec![0.0_f32; kv_cnt * hd];
        let mut ctx = vec![0.0_f32; d];
        let mut delta1 = vec![0.0_f32; d];
        let mut f_in = vec![0.0_f32; d];
        let mut f_gate = vec![0.0_f32; self.cfg.ffn_dim];
        let mut f_up = vec![0.0_f32; self.cfg.ffn_dim];
        let mut f_out = vec![0.0_f32; d];

        for (l, blk) in self.blocks.iter().enumerate() {
            if let Some(m_idx) = self.attn_res_boundaries.iter().position(|&b| b == l) {
                let d_cur: Vec<f32> = x.iter().zip(block_start.iter()).map(|(a, b)| a - b).collect();
                deltas.push(d_cur);
                x = apply_delta_attn_res(&deltas, &self.attn_res_queries[m_idx]);
                block_start.clone_from(&x);
            }

            // 1. ResLorB parallel low-rank residual bypass
            if let (Some(rd), Some(ru)) = (&blk.reslorb_down, &blk.reslorb_up) {
                let mut x_rms = vec![0.0_f32; d];
                rms_norm_weightless(&x, 1e-6, &mut x_rms);
                let mut r_mid = vec![0.0_f32; rd.out_dim];
                rd.matvec(&x_rms, &mut r_mid);
                for val in &mut r_mid {
                    *val = silu_f32(*val);
                }
                let mut r_out = vec![0.0_f32; d];
                ru.matvec(&r_mid, &mut r_out);
                for i in 0..d {
                    x[i] += r_out[i];
                }
            }

            rms_norm(&x, &blk.norm1_gamma, 1e-5, &mut h_norm);
            blk.w_q.matvec(&h_norm, &mut q);
            blk.w_k.matvec(&h_norm, &mut k);
            blk.w_v.matvec(&h_norm, &mut v);

            if l == 0 {
                v0 = v.clone();
            } else if let Some(lam) = blk.v_res_lam {
                let om = 1.0 - lam;
                for i in 0..v.len() {
                    v[i] = om * v[i] + lam * v0[i];
                }
            }

            // Per-head QK-Norm
            for hi in 0..h_cnt {
                rms_norm_inplace(&mut q[hi * hd..(hi + 1) * hd], &blk.q_norm_gamma, 1e-5);
            }
            for kvi in 0..kv_cnt {
                rms_norm_inplace(&mut k[kvi * hd..(kvi + 1) * hd], &blk.k_norm_gamma, 1e-5);
            }

            // Local RoPE(theta_local=10K) vs Global NoPE
            if !blk.is_nope {
                for hi in 0..h_cnt {
                    apply_rope_head(&mut q[hi * hd..(hi + 1) * hd], pos, blk.rope_theta);
                }
                for kvi in 0..kv_cnt {
                    apply_rope_head(&mut k[kvi * hd..(kvi + 1) * hd], pos, blk.rope_theta);
                }
            }

            // Global SSMax log-temperature scaling
            if let Some(betas) = &blk.ssmax_beta {
                let log_p = ((pos as f32) / 64.0_f32).ln_1p();
                for hi in 0..h_cnt {
                    let s = 1.0 + betas[hi] * log_p;
                    for j in 0..hd {
                        q[hi * hd + j] *= s;
                    }
                }
            }

            // Append to KV cache
            cache.k[l].extend_from_slice(&k);
            cache.v[l].extend_from_slice(&v);
            let stride = kv_cnt * hd;
            let total_cached = cache.k[l].len() / stride;
            let start_t = if blk.sliding_window > 0 && total_cached > blk.sliding_window {
                total_cached - blk.sliding_window
            } else {
                0
            };
            let span = total_cached - start_t;

            // Exact attention over [start_t .. total_cached] + optional virtual AttnSink
            let scale = 1.0_f32 / (hd as f32).sqrt();
            let mut scores = vec![0.0_f32; span + 1];
            for hi in 0..h_cnt {
                let kvi = hi / kv_groups;
                let qh = &q[hi * hd..(hi + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for s_idx in 0..span {
                    let t_abs = start_t + s_idx;
                    let kh = &cache.k[l][t_abs * stride + kvi * hd..t_abs * stride + (kvi + 1) * hd];
                    let mut dot = 0.0_f32;
                    for j in 0..hd {
                        dot += qh[j] * kh[j];
                    }
                    let sc = dot * scale;
                    scores[s_idx] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let has_sink = blk.attn_sink.is_some();
                if let Some(sinks) = &blk.attn_sink {
                    scores[span] = sinks[hi];
                    if sinks[hi] > max_s {
                        max_s = sinks[hi];
                    }
                }
                let total_cols = if has_sink { span + 1 } else { span };
                let mut denom = 0.0_f32;
                for j in 0..total_cols {
                    scores[j] = (scores[j] - max_s).exp();
                    denom += scores[j];
                }
                let inv_d = 1.0_f32 / denom.max(1e-12);
                let out_h = &mut ctx[hi * hd..(hi + 1) * hd];
                out_h.fill(0.0);
                for s_idx in 0..span {
                    let w = scores[s_idx] * inv_d;
                    let t_abs = start_t + s_idx;
                    let vh = &cache.v[l][t_abs * stride + kvi * hd..t_abs * stride + (kvi + 1) * hd];
                    for j in 0..hd {
                        out_h[j] += w * vh[j];
                    }
                }
            }

            // Pre-W_O G1 Elementwise Gated Attention
            if let Some(gate) = &blk.attn_gate {
                let mut g = vec![0.0_f32; d];
                gate.matvec(&h_norm, &mut g);
                for i in 0..d {
                    ctx[i] *= sigmoid_f32(g[i]);
                }
            }

            blk.w_o.matvec(&ctx, &mut delta1);
            if let Some(pn1) = &blk.post_norm1_gamma {
                rms_norm_inplace(&mut delta1, pn1, 1e-5);
            }

            let rs = self.loop_scales_pass0[l];
            for i in 0..d {
                x[i] += rs * delta1[i];
            }

            rms_norm(&x, &blk.norm2_gamma, 1e-5, &mut f_in);
            blk.ffn_gate.matvec(&f_in, &mut f_gate);
            blk.ffn_up.matvec(&f_in, &mut f_up);
            for i in 0..self.cfg.ffn_dim {
                f_gate[i] = silu_f32(f_gate[i]) * f_up[i];
            }
            blk.ffn_down.matvec(&f_gate, &mut f_out);
            if let Some(pn2) = &blk.post_norm2_gamma {
                rms_norm_inplace(&mut f_out, pn2, 1e-5);
            }
            for i in 0..d {
                x[i] += rs * f_out[i];
            }
        }

        if let Some(last_q) = self.attn_res_queries.last() {
            let d_cur: Vec<f32> = x.iter().zip(block_start.iter()).map(|(a, b)| a - b).collect();
            deltas.push(d_cur);
            x = apply_delta_attn_res(&deltas, last_q);
        }

        cache.total_pos += 1;

        let mut hidden = vec![0.0_f32; d];
        rms_norm(&x, &self.final_norm_gamma, 1e-5, &mut hidden);
        let logits = self.project_tied_logits(&hidden);
        V10StepOutput { logits, hidden }
    }

    fn project_tied_logits(&self, hidden: &[f32]) -> Vec<f32> {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let cap = self.cfg.logit_softcap;
        let mut logits = vec![0.0_f32; v];
        for tok in 0..v {
            let row = &self.text_embed[tok * d..(tok + 1) * d];
            let mut acc = 0.0_f32;
            for j in 0..d {
                acc += row[j] * hidden[j];
            }
            logits[tok] = if cap > 0.0 {
                (acc / cap).tanh() * cap
            } else {
                acc
            };
        }
        logits
    }

    /// Drafts the `t+2` token greedily using the native SwiGLU MTP head.
    #[must_use]
    pub fn draft_mtp_token(&self, last_hidden: &[f32], t1_id: u32) -> Option<u32> {
        let mh = self.mtp_head.as_ref()?;
        let d = self.cfg.d_model;
        let tok = (t1_id as usize).min(self.cfg.vocab_size - 1);
        let mut hn = vec![0.0_f32; d];
        let mut en = vec![0.0_f32; d];
        rms_norm(last_hidden, &mh.h_norm, 1e-5, &mut hn);
        rms_norm(&self.text_embed[tok * d..(tok + 1) * d], &mh.e_norm, 1e-5, &mut en);
        let mut joined = Vec::with_capacity(d * 2);
        joined.extend_from_slice(&hn);
        joined.extend_from_slice(&en);

        let mut f = vec![0.0_f32; d];
        mh.proj.matvec(&joined, &mut f);
        let mut g = vec![0.0_f32; d];
        let mut u = vec![0.0_f32; d];
        mh.gate.matvec(&f, &mut g);
        mh.up.matvec(&f, &mut u);
        for i in 0..d {
            g[i] = silu_f32(g[i]) * u[i];
        }
        let mut down = vec![0.0_f32; d];
        mh.down.matvec(&g, &mut down);
        for i in 0..d {
            f[i] += down[i];
        }
        let mut mtp_h = vec![0.0_f32; d];
        rms_norm(&f, &mh.out_norm, 1e-5, &mut mtp_h);
        let logits = self.project_tied_logits(&mtp_h);
        Some(argmax(&logits))
    }

    /// Exact greedy generation (baseline KV-cache) for parity checks & deterministic decoding.
    pub fn generate_greedy(&self, prompt: &[u32], max_new: usize, eos_id: u32) -> Vec<u32> {
        let mut cache = self.new_cache();
        let mut out = self.step_token(prompt[0], &mut cache);
        for &tok in &prompt[1..] {
            out = self.step_token(tok, &mut cache);
        }
        let mut generated = Vec::with_capacity(max_new);
        let mut nxt = argmax(&out.logits);
        generated.push(nxt);
        while generated.len() < max_new && nxt != eos_id {
            out = self.step_token(nxt, &mut cache);
            nxt = argmax(&out.logits);
            generated.push(nxt);
        }
        generated
    }

    /// 100%-lossless greedy MTP Self-Speculative decoding (`t+1` + `t+2` verification + exact KV rollback).
    /// Returns `(generated_ids, accepted_drafts, total_drafts)`.
    pub fn generate_greedy_mtp(
        &self,
        prompt: &[u32],
        max_new: usize,
        eos_id: u32,
    ) -> (Vec<u32>, usize, usize) {
        let mut cache = self.new_cache();
        let mut out = self.step_token(prompt[0], &mut cache);
        for &tok in &prompt[1..] {
            out = self.step_token(tok, &mut cache);
        }
        let mut generated = Vec::with_capacity(max_new);
        let mut t1 = argmax(&out.logits);
        let mut last_h = out.hidden;
        generated.push(t1);
        let mut accepted = 0_usize;
        let mut total_drafts = 0_usize;

        while generated.len() < max_new && t1 != eos_id {
            if let Some(d2) = self.draft_mtp_token(&last_h, t1) {
                total_drafts += 1;
                let s1 = self.step_token(t1, &mut cache);
                let v_t2 = argmax(&s1.logits);
                if v_t2 == d2 {
                    accepted += 1;
                    generated.push(d2);
                    if d2 == eos_id || generated.len() >= max_new {
                        break;
                    }
                    let s2 = self.step_token(d2, &mut cache);
                    let v_t3 = argmax(&s2.logits);
                    generated.push(v_t3);
                    last_h = s2.hidden;
                    t1 = v_t3;
                } else {
                    // Reject d2: s1 already advanced cache by ONLY t1 — zero wasted compute!
                    generated.push(v_t2);
                    last_h = s1.hidden;
                    t1 = v_t2;
                }
            } else {
                let s1 = self.step_token(t1, &mut cache);
                t1 = argmax(&s1.logits);
                last_h = s1.hidden;
                generated.push(t1);
            }
        }
        (generated, accepted, total_drafts)
    }

    /// Samples a completion for RLVR (`SAPO` / `Dr. GRPO`) rollouts using KV-cache, returning
    /// `(completion_token_ids, per_token_logprobs)`.
    pub fn sample_rollout(
        &self,
        prompt: &[u32],
        max_new: usize,
        eos_id: u32,
        temperature: f32,
        seed: u64,
    ) -> (Vec<u32>, Vec<f32>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut cache = self.new_cache();
        let mut out = self.step_token(prompt[0], &mut cache);
        for &tok in &prompt[1..] {
            out = self.step_token(tok, &mut cache);
        }
        let mut comp = Vec::with_capacity(max_new);
        let mut logps = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let (tok, lp) = sample_from_logits(&out.logits, temperature, &mut rng);
            comp.push(tok);
            logps.push(lp);
            if tok == eos_id {
                break;
            }
            out = self.step_token(tok, &mut cache);
        }
        (comp, logps)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

fn rms_norm(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0_f32 / ((sum_sq / (x.len() as f32)) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * gamma[i];
    }
}

fn rms_norm_inplace(x: &mut [f32], gamma: &[f32], eps: f32) {
    let mut sum_sq = 0.0_f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv = 1.0_f32 / ((sum_sq / (x.len() as f32)) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * gamma[i];
    }
}

fn rms_norm_weightless(x: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0_f32 / ((sum_sq / (x.len() as f32)) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv;
    }
}

fn apply_rope_head(head: &mut [f32], pos: usize, theta: f32) {
    let hd = head.len();
    let half = hd / 2;
    let p = pos as f32;
    for i in 0..half {
        let freq = 1.0_f32 / theta.powf((2 * i) as f32 / (hd as f32));
        let angle = p * freq;
        let (s, c) = angle.sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

fn apply_delta_attn_res(deltas: &[Vec<f32>], query: &[f32]) -> Vec<f32> {
    let n = deltas.len();
    let d = query.len();
    let scale = 1.0_f32 / (d as f32).sqrt();
    let mut logits = vec![0.0_f32; n];
    let mut key = vec![0.0_f32; d];
    let mut max_l = f32::NEG_INFINITY;
    for (i, delta) in deltas.iter().enumerate() {
        rms_norm_weightless(delta, 1e-5, &mut key);
        let mut dot = 0.0_f32;
        for j in 0..d {
            dot += key[j] * query[j];
        }
        logits[i] = dot * scale;
        if logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut denom = 0.0_f32;
    for v in &mut logits {
        *v = (*v - max_l).exp();
        denom += *v;
    }
    let mult = (n as f32) / denom.max(1e-12);
    let mut out = vec![0.0_f32; d];
    for (i, delta) in deltas.iter().enumerate() {
        let w = logits[i] * mult;
        for j in 0..d {
            out[j] += w * delta[j];
        }
    }
    out
}

fn argmax(v: &[f32]) -> u32 {
    let mut best_i = 0_usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i as u32
}

fn sample_from_logits(logits: &[f32], temperature: f32, rng: &mut ChaCha8Rng) -> (u32, f32) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // Exact unscaled log-prob (needed by SAPO/GRPO policy ratio)
    let log_z = logits.iter().map(|&x| (x - max_l).exp()).sum::<f32>().ln() + max_l;
    if temperature <= 0.0 {
        let tok = argmax(logits);
        return (tok, logits[tok as usize] - log_z);
    }
    let inv_t = 1.0_f32 / temperature;
    let max_s = max_l * inv_t;
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f32;
    for &x in logits {
        let p = (x * inv_t - max_s).exp();
        probs.push(p);
        sum += p;
    }
    let mut u = rng.r#gen::<f32>() * sum;
    let mut picked = logits.len() - 1;
    for (i, &p) in probs.iter().enumerate() {
        if u <= p {
            picked = i;
            break;
        }
        u -= p;
    }
    (picked as u32, logits[picked] - log_z)
}

fn read_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let tv = st
        .tensor(name)
        .map_err(|e| CoreError::InvalidData(format!("missing tensor `{name}`: {e}")))?;
    if tv.dtype() != Dtype::F32 {
        return Err(CoreError::InvalidData(format!(
            "tensor `{name}` expected F32, got {:?}",
            tv.dtype()
        )));
    }
    let bytes = tv.data();
    let vals: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((tv.shape().to_vec(), vals))
}

fn load_lin(
    st: &SafeTensors<'_>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<FastLinear, CoreError> {
    let (shape, w) = read_f32(st, &format!("{prefix}.weight"))?;
    if shape != vec![in_dim, out_dim] {
        return Err(CoreError::InvalidData(format!(
            "`{prefix}.weight` expected [{in_dim}, {out_dim}], got {shape:?}"
        )));
    }
    let bias = if has_bias {
        Some(read_f32(st, &format!("{prefix}.bias"))?.1)
    } else {
        None
    };
    Ok(FastLinear::from_in_out(in_dim, out_dim, &w, bias))
}
