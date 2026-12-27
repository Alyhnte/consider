//! Unified Multilingual Full-Duplex Omni-LLM (`CognitiveLm`) with:
//! - Parallel Text (MorphBPE) + User RFSQ Audio (STT input) + Agent RFSQ Self-Voice inputs
//! - Stacked `CognitiveBlock` layers with optional iterative `RuleLoop` recurrence (`extra_rule_steps`)
//! - Native Inner Monologue / Text head (`vocab_size`)
//! - Native Acoustic Depth Head predicting `K` RFSQ stages sequentially within the 80 ms tick (TTS)
//! - Learned Multilingual `MM-When2Speak` Turn-Taking & Emergency Head (`psi_end, psi_cue, emergency`)

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, sigmoid, silu};

use crate::config::CognitiveLmConfig;
use crate::layers::{CognitiveBlock, RmsNorm};

/// Moshi-style Acoustic Depth Head predicting `K` sequential RFSQ codebook logits
/// conditioned on the Temporal Thinker hidden state `h_t` and the Inner Monologue text embedding.
#[derive(Module, Debug)]
pub struct AcousticDepthHead<B: Backend> {
    pub in_proj: Linear<B>,
    pub stage_embeds: Vec<Embedding<B>>,
    pub stage_ffns: Vec<Linear<B>>,
    pub stage_heads: Vec<Linear<B>>,
}

impl<B: Backend> AcousticDepthHead<B> {
    pub fn new(cfg: &CognitiveLmConfig, device: &B::Device) -> Self {
        let k = cfg.num_audio_codebooks;
        let in_proj = LinearConfig::new(cfg.d_model * 2, cfg.depth_dim).init(device);
        let stage_embeds = (0..k)
            .map(|_| EmbeddingConfig::new(cfg.audio_vocab_size, cfg.depth_dim).init(device))
            .collect();
        let stage_ffns = (0..k)
            .map(|_| LinearConfig::new(cfg.depth_dim, cfg.depth_dim).init(device))
            .collect();
        let stage_heads = (0..k)
            .map(|_| LinearConfig::new(cfg.depth_dim, cfg.audio_vocab_size).init(device))
            .collect();
        Self {
            in_proj,
            stage_embeds,
            stage_ffns,
            stage_heads,
        }
    }

    /// Teacher-forced depth forward pass during training:
    /// predicts `K` tensors of shape `[B, T, audio_vocab_size]`.
    pub fn forward_teacher_forced(
        &self,
        temporal_h: Tensor<B, 3>,
        text_cond_emb: Tensor<B, 3>,
        target_audio_codes: &[Tensor<B, 2, Int>],
    ) -> Vec<Tensor<B, 3>> {
        let joined = Tensor::cat(vec![temporal_h, text_cond_emb], 2);
        let mut state = silu(self.in_proj.forward(joined));
        let mut all_logits = Vec::with_capacity(self.stage_heads.len());

        for k in 0..self.stage_heads.len() {
            let h_k = state.clone() + silu(self.stage_ffns[k].forward(state.clone()));
            let logits_k = self.stage_heads[k].forward(h_k.clone());
            all_logits.push(logits_k);

            if k + 1 < self.stage_heads.len() && k < target_audio_codes.len() {
                let prev_emb = self.stage_embeds[k].forward(target_audio_codes[k].clone());
                state = h_k + prev_emb;
            }
        }
        all_logits
    }

    /// Autoregressive greedy inference producing `K` discrete RFSQ token IDs `[K][B][T]`
    /// ready for `RfsqAudioCodec::decode_tokens` (native zero-wrapper 80 ms TTS!).
    pub fn predict_greedy_tokens(
        &self,
        temporal_h: Tensor<B, 3>,
        text_cond_emb: Tensor<B, 3>,
    ) -> Vec<Vec<Vec<u32>>> {
        let [b, t, _] = temporal_h.dims();
        let joined = Tensor::cat(vec![temporal_h, text_cond_emb], 2);
        let mut state = silu(self.in_proj.forward(joined));
        let mut codes_out = Vec::with_capacity(self.stage_heads.len());

        for k in 0..self.stage_heads.len() {
            let h_k = state.clone() + silu(self.stage_ffns[k].forward(state.clone()));
            let logits_k = self.stage_heads[k].forward(h_k.clone()); // [B, T, V_a]
            let argmax_k = logits_k.argmax(2).reshape([b, t]); // [B, T] Int

            let flat: Vec<i64> = argmax_k
                .clone()
                .into_data()
                .convert::<i64>()
                .into_vec()
                .unwrap_or_default();
            let mut stage_grid = vec![vec![0_u32; t]; b];
            for (bi, row) in stage_grid.iter_mut().enumerate() {
                for (ti, cell) in row.iter_mut().enumerate() {
                    *cell = flat[bi * t + ti].max(0) as u32;
                }
            }
            codes_out.push(stage_grid);

            if k + 1 < self.stage_heads.len() {
                let emb = self.stage_embeds[k].forward(argmax_k);
                state = h_k + emb;
            }
        }
        codes_out
    }
}

/// Complete forward output of `CognitiveLm`.
pub struct OmniForwardOutput<B: Backend> {
    /// Inner Monologue / Text / Native STT logits `[B, T, vocab_size]`.
    pub text_logits: Tensor<B, 3>,
    /// `K` Acoustic RFSQ codebook logits, each `[B, T, audio_vocab_size]`.
    pub audio_logits: Vec<Tensor<B, 3>>,
    /// Learned multilingual turn-taking & emergency predictions `[B, T, 3]` in `(0, 1)`:
    /// `[clause_completion (psi_end), backchannel_cue (psi_cue), emergency_prob]`.
    pub duplex_probs: Tensor<B, 3>,
    /// Final temporal hidden states `[B, T, d_model]`.
    pub hidden_states: Tensor<B, 3>,
}

/// Output of autoregressive single-step / chunk Omni inference.
pub struct OmniInferenceOutput<B: Backend> {
    pub text_ids: Tensor<B, 2, Int>,
    pub audio_codes: Vec<Vec<Vec<u32>>>,
    pub duplex_probs: Tensor<B, 3>,
}

/// Full Multilingual Full-Duplex Omni-LLM Backbone (`consider-nano` / `consider-small`).
#[derive(Module, Debug)]
pub struct CognitiveLm<B: Backend> {
    pub text_embed: Embedding<B>,
    pub user_audio_embeds: Vec<Embedding<B>>,
    pub agent_audio_embeds: Vec<Embedding<B>>,
    pub blocks: Vec<CognitiveBlock<B>>,
    pub final_norm: RmsNorm<B>,
    pub lm_head: Linear<B>,
    pub depth_head: AcousticDepthHead<B>,
    pub duplex_head: Linear<B>,
    pub mhc_streams: usize,
    pub d_model: usize,
}

impl<B: Backend> CognitiveLm<B> {
    pub fn new(cfg: &CognitiveLmConfig, device: &B::Device) -> Self {
        let text_embed = EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device);
        let user_audio_embeds = (0..cfg.num_audio_codebooks)
            .map(|_| EmbeddingConfig::new(cfg.audio_vocab_size, cfg.d_model).init(device))
            .collect();
        let agent_audio_embeds = (0..cfg.num_audio_codebooks)
            .map(|_| EmbeddingConfig::new(cfg.audio_vocab_size, cfg.d_model).init(device))
            .collect();
        let blocks = (0..cfg.num_layers)
            .map(|_| CognitiveBlock::new(cfg, device))
            .collect();
        let final_norm = RmsNorm::new(cfg.d_model, device);
        let lm_head = LinearConfig::new(cfg.d_model, cfg.vocab_size)
            .with_bias(false)
            .init(device);
        let depth_head = AcousticDepthHead::new(cfg, device);
        let duplex_head = LinearConfig::new(cfg.d_model, 3).init(device);

        Self {
            text_embed,
            user_audio_embeds,
            agent_audio_embeds,
            blocks,
            final_norm,
            lm_head,
            depth_head,
            duplex_head,
            mhc_streams: cfg.mhc_streams,
            d_model: cfg.d_model,
        }
    }

    /// Runs the unified 80 ms Thinker backbone over fused text + user RFSQ + agent RFSQ inputs.
    ///
    /// Setting `extra_rule_steps > 0` loops the final `CognitiveBlock` iteratively (latent-space
    /// `RuleLoop` reasoning) while keeping the compiled tensor graph 100% static-shape!
    pub fn forward_thinker(
        &self,
        text_ids: Tensor<B, 2, Int>,
        user_audio_ids: &[Tensor<B, 2, Int>],
        agent_audio_ids: &[Tensor<B, 2, Int>],
        tick_offset: usize,
        extra_rule_steps: usize,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        self.forward_thinker_with_vision(
            text_ids,
            user_audio_ids,
            agent_audio_ids,
            None,
            tick_offset,
            extra_rule_steps,
        )
    }

    /// Runs the unified 80 ms 3-modality Thinker backbone over fused text + user RFSQ +
    /// agent RFSQ + optional `ConsiderVisionEncoder` pooled visual embeddings `[B, T, d_model]`.
    pub fn forward_thinker_with_vision(
        &self,
        text_ids: Tensor<B, 2, Int>,
        user_audio_ids: &[Tensor<B, 2, Int>],
        agent_audio_ids: &[Tensor<B, 2, Int>],
        vision_embeds: Option<Tensor<B, 3>>,
        tick_offset: usize,
        extra_rule_steps: usize,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let text_e = self.text_embed.forward(text_ids);
        let mut fused = text_e.clone();

        for (emb, ids) in self.user_audio_embeds.iter().zip(user_audio_ids.iter()) {
            fused = fused + emb.forward(ids.clone());
        }
        for (emb, ids) in self.agent_audio_embeds.iter().zip(agent_audio_ids.iter()) {
            fused = fused + emb.forward(ids.clone());
        }
        if let Some(v_emb) = vision_embeds {
            fused = fused + v_emb;
        }

        let [b, t, d] = fused.dims();
        let mut x_streams = fused.reshape([b, 1, t, d]).repeat_dim(1, self.mhc_streams);

        for block in &self.blocks {
            x_streams = block.forward(x_streams, tick_offset);
        }

        // Optional latent-space RuleLoop recurrence on the top CognitiveBlock
        if extra_rule_steps > 0
            && let Some(last_block) = self.blocks.last()
        {
            for _ in 0..extra_rule_steps {
                x_streams = last_block.forward(x_streams, tick_offset);
            }
        }

        let mean_stream = x_streams.mean_dim(1).reshape([b, t, d]);
        let hidden = self.final_norm.forward(mean_stream);
        (hidden, text_e)
    }

    /// Full multi-stream teacher-forced forward pass for joint STT + Text + TTS + Duplex training.
    pub fn forward_train(
        &self,
        text_ids: Tensor<B, 2, Int>,
        user_audio_ids: &[Tensor<B, 2, Int>],
        agent_audio_ids: &[Tensor<B, 2, Int>],
        target_audio_ids: &[Tensor<B, 2, Int>],
        tick_offset: usize,
        extra_rule_steps: usize,
    ) -> OmniForwardOutput<B> {
        self.forward_train_with_vision(
            text_ids,
            user_audio_ids,
            agent_audio_ids,
            target_audio_ids,
            None,
            tick_offset,
            extra_rule_steps,
        )
    }

    /// Full 3-modality (See + Hear + Speak) teacher-forced forward pass fusing optional
    /// `[B, T, d_model]` visual embeddings from `ConsiderVisionEncoder` directly into the Thinker.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_with_vision(
        &self,
        text_ids: Tensor<B, 2, Int>,
        user_audio_ids: &[Tensor<B, 2, Int>],
        agent_audio_ids: &[Tensor<B, 2, Int>],
        target_audio_ids: &[Tensor<B, 2, Int>],
        vision_embeds: Option<Tensor<B, 3>>,
        tick_offset: usize,
        extra_rule_steps: usize,
    ) -> OmniForwardOutput<B> {
        let (hidden, text_e) = self.forward_thinker_with_vision(
            text_ids,
            user_audio_ids,
            agent_audio_ids,
            vision_embeds,
            tick_offset,
            extra_rule_steps,
        );
        let text_logits = self.lm_head.forward(hidden.clone());
        let audio_logits =
            self.depth_head
                .forward_teacher_forced(hidden.clone(), text_e, target_audio_ids);
        let duplex_probs = sigmoid(self.duplex_head.forward(hidden.clone()));

        OmniForwardOutput {
            text_logits,
            audio_logits,
            duplex_probs,
            hidden_states: hidden,
        }
    }

    /// Autoregressive single-step / chunk inference returning predicted text token IDs,
    /// predicted RFSQ audio tokens `[K][B][T]` (ready for `RfsqAudioCodec::decode_tokens`),
    /// and multilingual duplex probabilities `[B, T, 3]`.
    pub fn infer_step(
        &self,
        text_ids: Tensor<B, 2, Int>,
        user_audio_ids: &[Tensor<B, 2, Int>],
        agent_audio_ids: &[Tensor<B, 2, Int>],
        tick_offset: usize,
        extra_rule_steps: usize,
    ) -> OmniInferenceOutput<B> {
        let (hidden, _) = self.forward_thinker(
            text_ids,
            user_audio_ids,
            agent_audio_ids,
            tick_offset,
            extra_rule_steps,
        );
        let text_logits = self.lm_head.forward(hidden.clone());
        let [b, t, _] = text_logits.dims();
        let pred_text_ids = text_logits.argmax(2).reshape([b, t]);
        let pred_text_emb = self.text_embed.forward(pred_text_ids.clone());
        let pred_audio_codes = self
            .depth_head
            .predict_greedy_tokens(hidden.clone(), pred_text_emb);
        let duplex_probs = sigmoid(self.duplex_head.forward(hidden));
        OmniInferenceOutput {
            text_ids: pred_text_ids,
            audio_codes: pred_audio_codes,
            duplex_probs,
        }
    }
}

/// Breakdown of the multi-stream Omni-LLM training loss.
pub struct OmniLossOutput<B: Backend> {
    pub total: Tensor<B, 1>,
    pub text_ce: Tensor<B, 1>,
    pub audio_ce: Tensor<B, 1>,
    pub duplex_mse: Tensor<B, 1>,
}

/// Computes joint cross-entropy over Text/Inner-Monologue + all `K` RFSQ audio stages
/// + multilingual turn-taking MSE loss. Pure static tensor ops (Vulkan/CUDA/ROCm/Metal/CPU).
pub fn omni_training_loss<B: Backend>(
    out: &OmniForwardOutput<B>,
    target_text_ids: Tensor<B, 2, Int>,
    target_audio_ids: &[Tensor<B, 2, Int>],
    target_duplex: Tensor<B, 3>,
) -> OmniLossOutput<B> {
    let text_ce = cross_entropy_3d(out.text_logits.clone(), target_text_ids);

    let k = out.audio_logits.len().max(1);
    let mut audio_sum: Option<Tensor<B, 1>> = None;
    for (logits_k, targets_k) in out.audio_logits.iter().zip(target_audio_ids.iter()) {
        let ce_k = cross_entropy_3d(logits_k.clone(), targets_k.clone());
        audio_sum = Some(match audio_sum {
            Some(prev) => prev + ce_k,
            None => ce_k,
        });
    }
    let audio_ce = audio_sum
        .map(|s| s / (k as f32))
        .unwrap_or_else(|| Tensor::zeros([1], &text_ce.device()));

    let dup_diff = out.duplex_probs.clone() - target_duplex;
    let duplex_mse = (dup_diff.clone() * dup_diff).mean();

    let total = text_ce.clone() + audio_ce.clone() + duplex_mse.clone() * 0.5;
    OmniLossOutput {
        total,
        text_ce,
        audio_ce,
        duplex_mse,
    }
}

fn cross_entropy_3d<B: Backend>(logits: Tensor<B, 3>, targets: Tensor<B, 2, Int>) -> Tensor<B, 1> {
    let [b, t, v] = logits.dims();
    let log_probs = log_softmax(logits.reshape([b * t, v]), 1);
    let idx = targets.reshape([b * t, 1]);
    let nll = log_probs.gather(1, idx).neg();
    nll.mean()
}
