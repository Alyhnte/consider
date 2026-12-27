//! Real-time stateful 80 ms KV-cache inference engine (`OmniLmEngine`) for `CognitiveLm`.
//!
//! Loads `model.safetensors` + `config.json` + `model.blake3`, bakes doubly stochastic
//! Sinkhorn-Knopp `H_res`/`h_pre`/`h_post` weights and `TMRoPE` tables at load time,
//! supports both exact `FP32` and per-channel symmetric `INT8` weights, and executes a
//! single 80 ms step in O(T) attention time with zero Burn/Python runtime overhead.

use std::fs;
use std::path::Path;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype, SafeTensors};

use cognitive_core::CoreError;
use cognitive_lm::CognitiveLmConfig;

use crate::kv_cache::{LayerKvCache, OmniKvCache};
use crate::quant::{EmbeddingTable, LinearLayer, QuantMode, QuantStats, WeightMatrix};

/// Sampling parameters for Inner Monologue text and Acoustic Depth RFSQ tokens.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// `0.0` = exact greedy argmax (deterministic, matches `CognitiveLm::infer_step`).
    pub temperature: f32,
    /// Top-K truncation (`0` disables truncation).
    pub top_k: usize,
    /// Nucleus Top-P cumulative probability cutoff in `(0, 1]`.
    pub top_p: f32,
    /// Multiplicative repetition penalty applied to recently emitted text tokens (`1.0` = off).
    pub repetition_penalty: f32,
    /// Deterministic PRNG seed used when `temperature > 0.0`.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

/// Output produced by a single 80 ms (`12.5 Hz`) `OmniLmEngine::step_tick` call.
#[derive(Debug, Clone)]
pub struct LmTickOutput {
    /// Predicted Inner Monologue / Text MorphBPE token ID.
    pub text_id: u32,
    /// Full Inner Monologue text logits `[vocab_size]` (for exact verification or downstream reranking).
    pub text_logits: Vec<f32>,
    /// Predicted `K` discrete RFSQ audio codebook IDs (each in `0..audio_vocab_size`).
    pub audio_codes: Vec<u32>,
    /// Learned multilingual `MM-When2Speak` probabilities: `[psi_end, psi_cue, emergency]`.
    pub duplex_probs: [f32; 3],
    /// Final normalized temporal hidden state `[d_model]` for bridging into `CognitiveCell`.
    pub hidden_state: Vec<f32>,
    /// Wall-clock step execution time in microseconds.
    pub latency_us: u64,
}

#[derive(Debug, Clone)]
struct BakedMhc {
    m: usize,
    /// Pre-baked doubly stochastic `[M, M]` matrix (`Sinkhorn-Knopp(exp(clamp(logits)))`).
    h_res: Vec<f32>,
    /// Pre-baked `softmax(h_pre)` of length `M`.
    h_pre: Vec<f32>,
    /// Pre-baked `softmax(h_post)` of length `M`.
    h_post: Vec<f32>,
}

impl BakedMhc {
    fn from_logits(h_res_logits: &[f32], h_pre_logits: &[f32], h_post_logits: &[f32]) -> Self {
        let m = h_pre_logits.len();
        let mut p: Vec<f32> = h_res_logits
            .iter()
            .map(|&v| v.clamp(-10.0, 10.0).exp())
            .collect();
        for _ in 0..6 {
            // Row normalization
            for r in 0..m {
                let mut sum = 1e-6_f32;
                for c in 0..m {
                    sum += p[r * m + c];
                }
                for c in 0..m {
                    p[r * m + c] /= sum;
                }
            }
            // Column normalization
            for c in 0..m {
                let mut sum = 1e-6_f32;
                for r in 0..m {
                    sum += p[r * m + c];
                }
                for r in 0..m {
                    p[r * m + c] /= sum;
                }
            }
        }
        Self {
            m,
            h_res: p,
            h_pre: softmax_vec(h_pre_logits),
            h_post: softmax_vec(h_post_logits),
        }
    }

    fn read_stream(&self, streams: &[f32], d: usize, out: &mut [f32]) {
        out.fill(0.0);
        for s in 0..self.m {
            let w = self.h_pre[s];
            let src = &streams[s * d..(s + 1) * d];
            for (dst, &v) in out.iter_mut().zip(src.iter()) {
                *dst += w * v;
            }
        }
    }

    fn mix_and_inject(&self, streams: &[f32], delta: &[f32], d: usize, out: &mut [f32]) {
        for r in 0..self.m {
            let dst = &mut out[r * d..(r + 1) * d];
            let post_r = self.h_post[r];
            for (j, dv) in delta.iter().enumerate() {
                dst[j] = post_r * *dv;
            }
            for c in 0..self.m {
                let h_rc = self.h_res[r * self.m + c];
                let src = &streams[c * d..(c + 1) * d];
                for j in 0..d {
                    dst[j] += h_rc * src[j];
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct InferBlock {
    norm1_gamma: Vec<f32>,
    w_q: LinearLayer,
    w_k: LinearLayer,
    w_v: LinearLayer,
    w_o: LinearLayer,
    cms_proj: LinearLayer,
    cms_gate: LinearLayer,
    mhc1: BakedMhc,
    norm2_gamma: Vec<f32>,
    ffn_gate: LinearLayer,
    ffn_up: LinearLayer,
    ffn_down: LinearLayer,
    mhc2: BakedMhc,
}

#[derive(Debug, Clone)]
struct InferDepthHead {
    in_proj: LinearLayer,
    stage_embeds: Vec<EmbeddingTable>,
    stage_ffns: Vec<LinearLayer>,
    stage_heads: Vec<LinearLayer>,
}

/// Real-time 80 ms stateful streaming inference engine for `CognitiveLm`.
pub struct OmniLmEngine {
    cfg: CognitiveLmConfig,
    quant_mode: QuantMode,
    quant_stats: QuantStats,
    text_embed: EmbeddingTable,
    user_audio_embeds: Vec<EmbeddingTable>,
    agent_audio_embeds: Vec<EmbeddingTable>,
    blocks: Vec<InferBlock>,
    final_norm_gamma: Vec<f32>,
    lm_head: LinearLayer,
    depth_head: InferDepthHead,
    duplex_head: LinearLayer,
    /// Precomputed `TMRoPE` cosine table `[max_seq_len * (head_dim / 2)]`.
    rope_cos: Vec<f32>,
    /// Precomputed `TMRoPE` sine table `[max_seq_len * (head_dim / 2)]`.
    rope_sin: Vec<f32>,
    head_dim: usize,
    rng: ChaCha8Rng,
}

impl OmniLmEngine {
    /// Loads and BLAKE3-verifies `CognitiveLm` from `dir` (`model.safetensors`, `config.json`, `model.blake3`).
    pub fn load(dir: impl AsRef<Path>, quant_mode: QuantMode) -> Result<Self, CoreError> {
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
        if cfg.num_heads == 0 || !cfg.d_model.is_multiple_of(cfg.num_heads) {
            return Err(CoreError::InvalidConfig(
                "d_model must be divisible by num_heads".into(),
            ));
        }
        let head_dim = cfg.d_model / cfg.num_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(CoreError::InvalidConfig(
                "head_dim must be even for TMRoPE".into(),
            ));
        }

        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| CoreError::InvalidData(format!("invalid safetensors: {e}")))?;
        let mut stats = QuantStats::default();

        let text_embed = read_embedding(&st, "text_embed")?;
        let mut user_audio_embeds = Vec::with_capacity(cfg.num_audio_codebooks);
        let mut agent_audio_embeds = Vec::with_capacity(cfg.num_audio_codebooks);
        for k in 0..cfg.num_audio_codebooks {
            user_audio_embeds.push(read_embedding(&st, &format!("user_audio_embed.{k}"))?);
            agent_audio_embeds.push(read_embedding(&st, &format!("agent_audio_embed.{k}"))?);
        }

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("blocks.{l}");
            let norm1_gamma = read_1d(&st, &format!("{p}.norm1.gamma"))?;
            let w_q = read_linear(&st, &format!("{p}.w_q"), quant_mode, &mut stats)?;
            let w_k = read_linear(&st, &format!("{p}.w_k"), quant_mode, &mut stats)?;
            let w_v = read_linear(&st, &format!("{p}.w_v"), quant_mode, &mut stats)?;
            let w_o = read_linear(&st, &format!("{p}.w_o"), quant_mode, &mut stats)?;
            let cms_proj = read_linear(&st, &format!("{p}.cms_proj"), quant_mode, &mut stats)?;
            let cms_gate = read_linear(&st, &format!("{p}.cms_gate"), quant_mode, &mut stats)?;
            let mhc1 = BakedMhc::from_logits(
                &read_f32(&st, &format!("{p}.mhc1.h_res"))?.1,
                &read_1d(&st, &format!("{p}.mhc1.h_pre"))?,
                &read_1d(&st, &format!("{p}.mhc1.h_post"))?,
            );
            let norm2_gamma = read_1d(&st, &format!("{p}.norm2.gamma"))?;
            let ffn_gate = read_linear(&st, &format!("{p}.ffn_gate"), quant_mode, &mut stats)?;
            let ffn_up = read_linear(&st, &format!("{p}.ffn_up"), quant_mode, &mut stats)?;
            let ffn_down = read_linear(&st, &format!("{p}.ffn_down"), quant_mode, &mut stats)?;
            let mhc2 = BakedMhc::from_logits(
                &read_f32(&st, &format!("{p}.mhc2.h_res"))?.1,
                &read_1d(&st, &format!("{p}.mhc2.h_pre"))?,
                &read_1d(&st, &format!("{p}.mhc2.h_post"))?,
            );
            blocks.push(InferBlock {
                norm1_gamma,
                w_q,
                w_k,
                w_v,
                w_o,
                cms_proj,
                cms_gate,
                mhc1,
                norm2_gamma,
                ffn_gate,
                ffn_up,
                ffn_down,
                mhc2,
            });
        }

        let final_norm_gamma = read_1d(&st, "final_norm.gamma")?;
        let lm_head = read_linear(&st, "lm_head", quant_mode, &mut stats)?;

        let in_proj = read_linear(&st, "depth.in_proj", quant_mode, &mut stats)?;
        let mut stage_embeds = Vec::with_capacity(cfg.num_audio_codebooks);
        let mut stage_ffns = Vec::with_capacity(cfg.num_audio_codebooks);
        let mut stage_heads = Vec::with_capacity(cfg.num_audio_codebooks);
        for k in 0..cfg.num_audio_codebooks {
            stage_embeds.push(read_embedding(&st, &format!("depth.embed.{k}"))?);
            stage_ffns.push(read_linear(&st, &format!("depth.ffn.{k}"), quant_mode, &mut stats)?);
            stage_heads.push(read_linear(
                &st,
                &format!("depth.head.{k}"),
                quant_mode,
                &mut stats,
            )?);
        }
        let depth_head = InferDepthHead {
            in_proj,
            stage_embeds,
            stage_ffns,
            stage_heads,
        };
        let duplex_head = read_linear(&st, "duplex_head", quant_mode, &mut stats)?;

        let half = head_dim / 2;
        let max_pos = cfg.max_seq_len.max(1);
        let mut rope_cos = Vec::with_capacity(max_pos * half);
        let mut rope_sin = Vec::with_capacity(max_pos * half);
        for pos in 0..max_pos {
            let p = pos as f32;
            for i in 0..half {
                let freq = 1.0_f32 / 10_000.0_f32.powf((2 * i) as f32 / (head_dim as f32));
                let theta = p * freq;
                rope_cos.push(theta.cos());
                rope_sin.push(theta.sin());
            }
        }

        Ok(Self {
            cfg,
            quant_mode,
            quant_stats: stats,
            text_embed,
            user_audio_embeds,
            agent_audio_embeds,
            blocks,
            final_norm_gamma,
            lm_head,
            depth_head,
            duplex_head,
            rope_cos,
            rope_sin,
            head_dim,
            rng: ChaCha8Rng::seed_from_u64(42),
        })
    }

    #[must_use]
    pub fn config(&self) -> &CognitiveLmConfig {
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

    /// Allocates a fresh stateful KV-cache matching this engine's dimensions.
    #[must_use]
    pub fn create_cache(&self) -> OmniKvCache {
        OmniKvCache::new(
            self.cfg.num_layers,
            self.cfg.num_heads,
            self.head_dim,
            self.cfg.max_seq_len,
        )
    }

    /// Resets the internal sampling PRNG seed for reproducible stochastic runs.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    /// Runs a single 80 ms stateful KV-cache streaming step.
    pub fn step_tick(
        &mut self,
        cache: &mut OmniKvCache,
        text_id: u32,
        user_audio_codes: &[u32],
        agent_audio_codes: &[u32],
        extra_rule_steps: usize,
        sampling: &SamplingConfig,
    ) -> Result<LmTickOutput, CoreError> {
        self.step_tick_with_vision(
            cache,
            text_id,
            user_audio_codes,
            agent_audio_codes,
            None,
            extra_rule_steps,
            sampling,
        )
    }

    /// Runs a single 80 ms stateful KV-cache streaming step with optional 3-modality
    /// `ConsiderVisionEncoder` pooled visual embedding `[d_model]` fused directly into the Thinker.
    #[allow(clippy::too_many_arguments)]
    pub fn step_tick_with_vision(
        &mut self,
        cache: &mut OmniKvCache,
        text_id: u32,
        user_audio_codes: &[u32],
        agent_audio_codes: &[u32],
        vision_embed: Option<&[f32]>,
        extra_rule_steps: usize,
        sampling: &SamplingConfig,
    ) -> Result<LmTickOutput, CoreError> {
        let t0 = Instant::now();
        let d = self.cfg.d_model;
        let m = self.cfg.mhc_streams;

        if extra_rule_steps > 0 {
            cache.ensure_rule_layers(extra_rule_steps);
        }

        // 1. Fuse parallel Text + User RFSQ (native STT) + Agent RFSQ (z_{t-1}^{self}) + Vision embeddings.
        let mut fused = self.text_embed.lookup(text_id).to_vec();
        for (emb, &code) in self.user_audio_embeds.iter().zip(user_audio_codes.iter()) {
            emb.add_into(code, &mut fused);
        }
        for (emb, &code) in self.agent_audio_embeds.iter().zip(agent_audio_codes.iter()) {
            emb.add_into(code, &mut fused);
        }
        if let Some(vis) = vision_embed {
            if vis.len() != d {
                return Err(CoreError::DimensionMismatch {
                    expected: d,
                    actual: vis.len(),
                    context: "OmniLmEngine::step_tick_with_vision",
                });
            }
            for (dst, &v) in fused.iter_mut().zip(vis.iter()) {
                *dst += v;
            }
        }

        // Initialize M parallel mHC residual streams.
        let mut streams = vec![0.0_f32; m * d];
        for s in 0..m {
            streams[s * d..(s + 1) * d].copy_from_slice(&fused);
        }
        let mut next_streams = vec![0.0_f32; m * d];

        let rope_pos = cache.total_ticks % self.cfg.max_seq_len.max(1);

        // 2. Execute stacked CognitiveBlocks with per-layer KV-cache.
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            self.run_block_step(
                block,
                &mut cache.layers[layer_idx],
                rope_pos,
                &streams,
                &mut next_streams,
            );
            std::mem::swap(&mut streams, &mut next_streams);
        }

        // Optional iterative RuleLoop recurrence on the top CognitiveBlock.
        if extra_rule_steps > 0
            && let Some(last_block) = self.blocks.last()
        {
            for r_step in 0..extra_rule_steps {
                self.run_block_step(
                    last_block,
                    &mut cache.rule_layers[r_step],
                    rope_pos,
                    &streams,
                    &mut next_streams,
                );
                std::mem::swap(&mut streams, &mut next_streams);
            }
        }

        // 3. Mean across M streams + final RMSNorm.
        let mut mean_stream = vec![0.0_f32; d];
        let inv_m = 1.0_f32 / (m as f32);
        for s in 0..m {
            let src = &streams[s * d..(s + 1) * d];
            for j in 0..d {
                mean_stream[j] += src[j] * inv_m;
            }
        }
        let mut hidden_state = vec![0.0_f32; d];
        rms_norm(&mean_stream, &self.final_norm_gamma, &mut hidden_state);

        // 4. Inner Monologue / Text Head + optional repetition penalty + sampling.
        let text_logits = self.lm_head.forward(&hidden_state);
        let mut sample_logits = text_logits.clone();
        if sampling.repetition_penalty > 1.0 {
            for &prev_id in &cache.recent_text_tokens {
                let idx = prev_id as usize;
                if idx < sample_logits.len() {
                    if sample_logits[idx] > 0.0 {
                        sample_logits[idx] /= sampling.repetition_penalty;
                    } else {
                        sample_logits[idx] *= sampling.repetition_penalty;
                    }
                }
            }
        }
        let pred_text_id = sample_from_logits(&sample_logits, sampling, &mut self.rng);

        // 5. Acoustic Depth Head conditioned on `hidden_state` and predicted text embedding.
        let pred_text_emb = self.text_embed.lookup(pred_text_id);
        let mut joined = Vec::with_capacity(d * 2);
        joined.extend_from_slice(&hidden_state);
        joined.extend_from_slice(pred_text_emb);

        let mut depth_state = self.depth_head.in_proj.forward(&joined);
        apply_silu_in_place(&mut depth_state);

        let k_stages = self.depth_head.stage_heads.len();
        let mut audio_codes = Vec::with_capacity(k_stages);
        let mut ffn_buf = vec![0.0_f32; self.cfg.depth_dim];
        let mut stage_logits = vec![0.0_f32; self.cfg.audio_vocab_size];

        for k in 0..k_stages {
            self.depth_head.stage_ffns[k].forward_into(&depth_state, &mut ffn_buf);
            apply_silu_in_place(&mut ffn_buf);
            for (s, &f) in depth_state.iter_mut().zip(ffn_buf.iter()) {
                *s += f;
            }
            self.depth_head.stage_heads[k].forward_into(&depth_state, &mut stage_logits);
            let code_k = sample_from_logits(&stage_logits, sampling, &mut self.rng);
            audio_codes.push(code_k);
            if k + 1 < k_stages {
                self.depth_head.stage_embeds[k].add_into(code_k, &mut depth_state);
            }
        }

        // 6. Learned Multilingual MM-When2Speak Duplex Head.
        let duplex_raw = self.duplex_head.forward(&hidden_state);
        let duplex_probs = [
            sigmoid_scalar(duplex_raw[0]),
            sigmoid_scalar(duplex_raw[1]),
            sigmoid_scalar(duplex_raw[2]),
        ];

        cache.total_ticks += 1;
        cache.recent_text_tokens.push(pred_text_id);
        if cache.recent_text_tokens.len() > 64 {
            cache.recent_text_tokens.remove(0);
        }

        Ok(LmTickOutput {
            text_id: pred_text_id,
            text_logits,
            audio_codes,
            duplex_probs,
            hidden_state,
            latency_us: t0.elapsed().as_micros() as u64,
        })
    }

    fn run_block_step(
        &self,
        block: &InferBlock,
        layer_cache: &mut LayerKvCache,
        rope_pos: usize,
        streams: &[f32],
        out_streams: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let h_cnt = self.cfg.num_heads;
        let hd = self.head_dim;

        // 1. Pre-readout + RMSNorm1
        let mut h_in = vec![0.0_f32; d];
        block.mhc1.read_stream(streams, d, &mut h_in);
        let mut h_norm = vec![0.0_f32; d];
        rms_norm(&h_in, &block.norm1_gamma, &mut h_norm);

        // 2. Q, K, V projections + TMRoPE on Q and K
        let mut q = block.w_q.forward(&h_norm);
        let mut k = block.w_k.forward(&h_norm);
        let v = block.w_v.forward(&h_norm);
        self.apply_tmrope_step(&mut q, rope_pos);
        self.apply_tmrope_step(&mut k, rope_pos);

        // Append rotated K and V to this layer's KV-cache
        layer_cache.push(&k, &v);
        let seq_len = layer_cache.len;

        // 3. Causal multi-head attention against cached K/V (`0..seq_len`)
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let mut ctx = vec![0.0_f32; d];
        let mut scores = vec![0.0_f32; seq_len];

        for head in 0..h_cnt {
            let q_h = &q[head * hd..(head + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for (pos, score_dst) in scores.iter_mut().enumerate().take(seq_len) {
                let k_h = layer_cache.head_k(head, pos);
                let mut dot = 0.0_f32;
                for j in 0..hd {
                    dot += q_h[j] * k_h[j];
                }
                let s = dot * scale;
                *score_dst = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0_f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0_f32 / sum_exp.max(1e-12);
            let ctx_h = &mut ctx[head * hd..(head + 1) * hd];
            for (pos, &w_raw) in scores.iter().enumerate() {
                let w = w_raw * inv_sum;
                let v_h = layer_cache.head_v(head, pos);
                for j in 0..hd {
                    ctx_h[j] += w * v_h[j];
                }
            }
        }

        let attn_out = block.w_o.forward(&ctx);

        // 4. Bounded CMS Intuition Branch (`sigmoid(gate) * tanh(proj)`)
        let cms_p = block.cms_proj.forward(&h_norm);
        let cms_g = block.cms_gate.forward(&h_norm);
        let mut delta1 = vec![0.0_f32; d];
        for j in 0..d {
            delta1[j] = attn_out[j] + sigmoid_scalar(cms_g[j]) * cms_p[j].tanh();
        }

        // 5. Sinkhorn mHC residual mix 1
        let mut x_mid = vec![0.0_f32; streams.len()];
        block.mhc1.mix_and_inject(streams, &delta1, d, &mut x_mid);

        // 6. SwiGLU FFN + Sinkhorn mHC residual mix 2
        let mut f_in_raw = vec![0.0_f32; d];
        block.mhc2.read_stream(&x_mid, d, &mut f_in_raw);
        let mut f_in = vec![0.0_f32; d];
        rms_norm(&f_in_raw, &block.norm2_gamma, &mut f_in);

        let mut f_gate = block.ffn_gate.forward(&f_in);
        let f_up = block.ffn_up.forward(&f_in);
        for (g, &u) in f_gate.iter_mut().zip(f_up.iter()) {
            *g = silu_scalar(*g) * u;
        }
        let f_out = block.ffn_down.forward(&f_gate);
        block.mhc2.mix_and_inject(&x_mid, &f_out, d, out_streams);
    }

    fn apply_tmrope_step(&self, x: &mut [f32], pos: usize) {
        let half = self.head_dim / 2;
        let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
        for h in 0..self.cfg.num_heads {
            let base = h * self.head_dim;
            for i in 0..half {
                let even = x[base + i];
                let odd = x[base + half + i];
                let c = cos_row[i];
                let s = sin_row[i];
                x[base + i] = even * c - odd * s;
                x[base + half + i] = even * s + odd * c;
            }
        }
    }
}

fn sample_from_logits(logits: &[f32], cfg: &SamplingConfig, rng: &mut ChaCha8Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if cfg.temperature <= 1e-6 {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let inv_t = 1.0_f32 / cfg.temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    if cfg.top_k > 0 && cfg.top_k < pairs.len() {
        pairs.truncate(cfg.top_k);
    }

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f32;
    for (idx, v) in pairs {
        let p = (v - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }
    let inv_sum = 1.0_f32 / sum.max(1e-12);
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    let top_p = cfg.top_p.clamp(1e-4, 1.0);
    let mut cum = 0.0_f32;
    let mut cut = probs.len();
    for (i, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            cut = i + 1;
            break;
        }
    }
    probs.truncate(cut.max(1));

    let norm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let draw = rng.gen_range(0.0_f32..norm.max(1e-12));
    let mut acc = 0.0_f32;
    for &(idx, p) in &probs {
        acc += p;
        if draw <= acc {
            return idx as u32;
        }
    }
    probs.last().map_or(0, |&(idx, _)| idx as u32)
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x * sigmoid_scalar(x)
}

fn apply_silu_in_place(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = silu_scalar(*x);
    }
}

fn rms_norm(x: &[f32], gamma: &[f32], out: &mut [f32]) {
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv_rms = 1.0_f32 / (mean_sq + 1e-5_f32).sqrt();
    for ((dst, &xv), &gv) in out.iter_mut().zip(x.iter()).zip(gamma.iter()) {
        *dst = xv * inv_rms * gv;
    }
}

fn softmax_vec(x: &[f32]) -> Vec<f32> {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = x.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    for e in &mut exps {
        *e /= sum;
    }
    exps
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

fn read_1d(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, CoreError> {
    let (shape, floats) = read_f32(st, name)?;
    if shape.len() != 1 {
        return Err(CoreError::InvalidData(format!(
            "expected 1D tensor `{name}`, got shape {shape:?}"
        )));
    }
    Ok(floats)
}

fn read_embedding(st: &SafeTensors<'_>, prefix: &str) -> Result<EmbeddingTable, CoreError> {
    let (shape, floats) = read_f32(st, &format!("{prefix}.weight"))?;
    if shape.len() != 2 {
        return Err(CoreError::InvalidData(format!(
            "expected 2D embedding `{prefix}.weight`, got {shape:?}"
        )));
    }
    EmbeddingTable::new(shape[0], shape[1], floats)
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
            "expected 2D linear `{prefix}.weight`, got {shape:?}"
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
