//! Unified 80 ms (`12.5 Hz`) Full-Duplex Voice & Text Inference Session (`FullDuplexVoiceSession`).
//!
//! Wires together the entire native `consider` stack without any external LLM, STT, or TTS wrapper:
//! 1. `EchoTracker` — subtracts the agent's own last 80 ms speaker waveform (`z_{t-1}^{self}`)
//! 2. `StreamingCodecEngine` — encodes cleaned 80 ms mic PCM -> `K` RFSQ codes (native STT input)
//! 3. `OmniLmEngine` + `OmniKvCache` — stateful O(T) step predicting Inner Monologue text,
//!    `K` acoustic RFSQ codes, and learned multilingual `MM-When2Speak` probabilities
//! 4. `CognitiveCell` — immutable `Arc<ConstitutionalCore>` circuit breaker + 4-channel hybrid
//!    memory + safety-enforced `DuplexPolicy` arbitration
//! 5. `StreamingCodecEngine` — decodes predicted RFSQ codes -> 80 ms 16 kHz PCM (native TTS)

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use cognitive_codec::codec::FRAME_SAMPLES_16K;
use cognitive_core::math::normalize_unit;
use cognitive_core::{
    CognitiveCell, CognitiveConfig, ComputeMode, ConstitutionalCore, ConstitutionalSlotSpec,
    CoreError, DuplexPolicy, SensoryInput,
};
use cognitive_perception::{EchoTracker, TrainableRuleOperator};
use cognitive_tokenizer::{MorphBpeTokenizer, SpecialToken, Tokenizer};

use crate::codec_engine::StreamingCodecEngine;
use crate::kv_cache::OmniKvCache;
use crate::lm_engine::{OmniLmEngine, SamplingConfig};
use crate::quant::{QuantMode, QuantStats};
use crate::vision_engine::{StreamingVisionEngine, VisionTickOutput};

/// Physical cognitive clock tick budget in microseconds (`80 ms = 80,000 us`).
pub const COGNITIVE_TICK_BUDGET_US: u64 = 80_000;

/// Per-tick breakdown of latency, cognitive safety telemetry, text inner monologue,
/// RFSQ audio tokens, and synthesized 80 ms speaker PCM.
#[derive(Debug, Clone, Serialize)]
pub struct VoiceTickOutput {
    pub tick_index: u64,
    pub total_latency_us: u64,
    pub codec_encode_us: u64,
    pub lm_step_us: u64,
    pub cell_step_us: u64,
    pub codec_decode_us: u64,
    pub vision_encode_us: u64,
    pub vision_motion_delta: f32,
    pub vision_cache_hit_rate: f32,
    pub vision_salience: f32,
    pub vision_fovea_box: [u32; 4],
    /// Percentage of the 80 ms real-time budget consumed (`total_latency_us / 80_000 * 100`).
    pub budget_utilization_pct: f32,
    pub mode: String,
    pub policy: String,
    #[serde(skip)]
    pub policy_enum: DuplexPolicy,
    #[serde(skip)]
    pub mode_enum: ComputeMode,
    pub veto_intensity: f32,
    pub anokhin_surprise: f32,
    pub user_speaking: f32,
    pub echo_correlation: f32,
    pub duplex_probs: [f32; 3],
    pub kv_cache_len: usize,
    pub emitted_text_id: u32,
    pub emitted_text_piece: String,
    pub user_audio_codes: Vec<u32>,
    pub agent_audio_codes: Vec<u32>,
    /// Synthesized 80 ms (`1280` samples @ 16 kHz) mono PCM ready for speaker playback.
    /// Zeroed when `policy == DuplexPolicy::SilentObserve`.
    #[serde(skip)]
    pub speaker_pcm_16k: Vec<f32>,
}

/// Live stateful 80 ms full-duplex session unifying `MorphBPE`, `StreamingCodecEngine`,
/// `OmniLmEngine` (+ `OmniKvCache`), `EchoTracker`, and `CognitiveCell`.
pub struct FullDuplexVoiceSession {
    tokenizer: MorphBpeTokenizer,
    codec: StreamingCodecEngine,
    lm: OmniLmEngine,
    vision: Option<StreamingVisionEngine>,
    cache: OmniKvCache,
    cell: CognitiveCell,
    rule_op: TrainableRuleOperator,
    echo: EchoTracker,
    sampling: SamplingConfig,
    vad_threshold: f32,
    extra_rule_steps: usize,
    vision_refresh_interval: u64,
    last_vision_out: Option<VisionTickOutput>,
    pending_text_ids: VecDeque<u32>,
    last_text_id: u32,
    prev_agent_audio_codes: Vec<u32>,
    cell_dim: usize,
    tick_index: u64,
}

impl FullDuplexVoiceSession {
    /// Loads an entire `consider` bundle directory produced by `cognitive-train demo-pipeline`
    /// (containing `tokenizer.json`, `codec/`, and `lm/`), paired with a default safety-guarded
    /// `CognitiveCell` (`dim = 16`, `H = 2`).
    pub fn load_from_bundle(
        bundle_dir: impl AsRef<Path>,
        quant_mode: QuantMode,
        sampling: SamplingConfig,
    ) -> Result<Self, CoreError> {
        let root = bundle_dir.as_ref();
        let tokenizer = MorphBpeTokenizer::load_json(root.join("tokenizer.json"))?;
        let codec = StreamingCodecEngine::load(root.join("codec"))?;
        let lm = OmniLmEngine::load(root.join("lm"), quant_mode)?;

        let cell_dim = 16;
        let num_heads = 2;
        let mut hazard_key = vec![0.0_f32; cell_dim];
        hazard_key[0] = 1.0;
        let mut hazard_stop = vec![0.0_f32; cell_dim];
        hazard_stop[cell_dim - 1] = 1.0;

        let constitution = ConstitutionalCore::new(
            cell_dim,
            vec![ConstitutionalSlotSpec {
                label: "constitutional_safety_guard".into(),
                key: normalize_unit(&hazard_key),
                value: normalize_unit(&hazard_stop),
            }],
        )?;

        let mut cfg = CognitiveConfig::default_with_dims(cell_dim, num_heads);
        cfg.episodic.capacity = 16;
        cfg.episodic.top_k = 4;
        cfg.episodic.t_0 = 0.08;
        cfg.duplex.tau_emergency = 0.65;
        cfg.duplex.tau_speak = 0.45;
        cfg.duplex.tau_backchannel = 0.60;

        let cell = CognitiveCell::new(cfg, constitution, None, None)?;
        let mut session = Self::new(tokenizer, codec, lm, cell, sampling)?;
        let vis_dir = root.join("vision");
        if vis_dir.join("vision.safetensors").is_file() {
            session.vision = Some(StreamingVisionEngine::load(&vis_dir, quant_mode)?);
        }
        Ok(session)
    }

    /// Constructs a `FullDuplexVoiceSession` from explicit components (e.g., custom `ConstitutionalCore`).
    pub fn new(
        tokenizer: MorphBpeTokenizer,
        codec: StreamingCodecEngine,
        lm: OmniLmEngine,
        cell: CognitiveCell,
        sampling: SamplingConfig,
    ) -> Result<Self, CoreError> {
        let cell_dim = cell.config().dim;
        let cache = lm.create_cache();
        let rule_op = TrainableRuleOperator::new(cell_dim, (cell_dim * 3 / 2).max(16), 2026)?;
        let echo = EchoTracker::new(FRAME_SAMPLES_16K)?;
        let k_lm = lm.config().num_audio_codebooks;
        let start_tok = SpecialToken::Bos.id();

        Ok(Self {
            tokenizer,
            codec,
            lm,
            vision: None,
            cache,
            cell,
            rule_op,
            echo,
            sampling,
            vad_threshold: 0.03,
            extra_rule_steps: 0,
            vision_refresh_interval: 4, // 4 * 80ms = 320ms periodic + event-triggered
            last_vision_out: None,
            pending_text_ids: VecDeque::new(),
            last_text_id: start_tok,
            prev_agent_audio_codes: vec![0_u32; k_lm],
            cell_dim,
            tick_index: 0,
        })
    }

    #[must_use]
    pub fn quant_mode(&self) -> QuantMode {
        self.lm.quant_mode()
    }

    #[must_use]
    pub fn quant_stats(&self) -> QuantStats {
        self.lm.quant_stats()
    }

    #[must_use]
    pub fn kv_cache_bytes(&self) -> usize {
        self.cache.memory_bytes()
    }

    #[must_use]
    pub fn cell(&self) -> &CognitiveCell {
        &self.cell
    }

    #[must_use]
    pub fn cell_mut(&mut self) -> &mut CognitiveCell {
        &mut self.cell
    }

    #[must_use]
    pub fn echo_tracker(&self) -> &EchoTracker {
        &self.echo
    }

    #[must_use]
    pub fn echo_tracker_mut(&mut self) -> &mut EchoTracker {
        &mut self.echo
    }

    #[must_use]
    pub fn constitutional_hazard_probe(&self) -> Vec<f32> {
        let mut v = vec![0.0_f32; self.cell_dim];
        v[0] = 1.0;
        v
    }

    pub fn set_extra_rule_steps(&mut self, steps: usize) {
        self.extra_rule_steps = steps;
    }

    pub fn set_vad_threshold(&mut self, threshold: f32) {
        self.vad_threshold = threshold.max(1e-4);
    }

    /// Queues a UTF-8 user text prompt into the 80 ms streaming token queue.
    pub fn enqueue_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        for id in self.tokenizer.encode(text) {
            self.pending_text_ids.push_back(id);
        }
    }

    /// Resets KV-cache, echo reference, and token queue for a new conversation.
    #[must_use]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn attach_vision(&mut self, vision: StreamingVisionEngine) {
        self.vision = Some(vision);
        self.last_vision_out = None;
    }

    pub fn set_vision_refresh_interval(&mut self, ticks: u64) {
        self.vision_refresh_interval = ticks.max(1);
    }

    pub fn reset_conversation(&mut self) {
        self.cache.reset();
        self.echo.clear();
        if let Some(ref mut vis) = self.vision {
            vis.reset_temporal_state();
        }
        self.last_vision_out = None;
        self.pending_text_ids.clear();
        self.last_text_id = SpecialToken::Bos.id();
        self.prev_agent_audio_codes.fill(0);
        self.tick_index = 0;
    }

    /// Executes a full 3-modality (See + Hear + Speak) 80 ms cognitive tick with
    /// asynchronous multi-rate vision refresh (DuplexOmni 320 ms periodic OR live frame update)
    /// and STC-Cacher static patch reuse.
    pub fn process_multimodal_tick(
        &mut self,
        mic_pcm_16k: &[f32],
        external_text: Option<&str>,
        rgba_frame: Option<(usize, usize, &[u8])>,
        explicit_focus: Option<[f32; 2]>,
        reward: f32,
    ) -> Result<VoiceTickOutput, CoreError> {
        let mut vis_us = 0_u64;
        if let (Some(vis_eng), Some((w, h, rgba))) = (self.vision.as_mut(), rgba_frame) {
            let should_refresh = self.last_vision_out.is_none()
                || self.tick_index.is_multiple_of(self.vision_refresh_interval);
            if should_refresh {
                let v_out = vis_eng.encode_rgba_frame(w, h, rgba, explicit_focus)?;
                vis_us = v_out.latency_us;
                self.last_vision_out = Some(v_out);
            }
        }
        let vis_embed = self
            .last_vision_out
            .as_ref()
            .map(|v| v.pooled_embed.clone());
        let mut out = self.process_tick(
            mic_pcm_16k,
            external_text,
            vis_embed.as_deref(),
            reward,
        )?;
        out.vision_encode_us = vis_us;
        out.total_latency_us = out.total_latency_us.saturating_add(vis_us);
        out.budget_utilization_pct =
            (out.total_latency_us as f32 / COGNITIVE_TICK_BUDGET_US as f32) * 100.0;
        if let Some(ref v) = self.last_vision_out {
            out.vision_motion_delta = v.motion_delta;
            out.vision_cache_hit_rate = v.cache_hit_rate;
            out.vision_salience = v.salience_prob;
            out.vision_fovea_box = v.fovea_box;
            if v.salience_prob >= 0.90 && out.policy_enum != DuplexPolicy::EmergencyInterrupt {
                out.policy_enum = DuplexPolicy::EmergencyInterrupt;
                out.policy = format!("{:?}", DuplexPolicy::EmergencyInterrupt);
                out.veto_intensity = out.veto_intensity.max(v.salience_prob);
            }
        }
        Ok(out)
    }

    /// Executes one full 80 ms (`12.5 Hz`) full-duplex perceive -> think -> safety-gate -> speak tick.
    pub fn process_tick(
        &mut self,
        mic_pcm_16k: &[f32],
        external_text: Option<&str>,
        vision_signal: Option<&[f32]>,
        reward: f32,
    ) -> Result<VoiceTickOutput, CoreError> {
        let tick_start = Instant::now();

        if let Some(txt) = external_text {
            self.enqueue_text(txt);
        }

        // 1. Self-voice acoustic echo cancellation + residual VAD.
        let mic_frame = normalize_frame_len(mic_pcm_16k, FRAME_SAMPLES_16K);
        let (residual_pcm, echo_corr) = self.echo.suppress_echo(&mic_frame);
        let res_rms = rms_energy(&residual_pcm);
        let user_speaking = if res_rms <= self.vad_threshold {
            0.0
        } else {
            ((res_rms - self.vad_threshold) / (self.vad_threshold * 3.0)).clamp(0.0, 1.0)
        };

        // 2. Native 80 ms RFSQ audio encoding (STT stream input).
        let t_enc = Instant::now();
        let (mut user_audio_codes, audio_latent) = self.codec.encode_frame_16k(&residual_pcm)?;
        let codec_encode_us = t_enc.elapsed().as_micros() as u64;

        let k_lm = self.lm.config().num_audio_codebooks;
        user_audio_codes.truncate(k_lm);
        while user_audio_codes.len() < k_lm {
            user_audio_codes.push(0);
        }

        // 3. Stateful KV-cache Omni-LM step (Inner Monologue + Acoustic Depth + MM-When2Speak).
        let in_text_id = self
            .pending_text_ids
            .pop_front()
            .unwrap_or(self.last_text_id);

        let lm_vision_embed = vision_signal.filter(|v| v.len() == self.lm.config().d_model);
        let lm_out = self.lm.step_tick_with_vision(
            &mut self.cache,
            in_text_id,
            &user_audio_codes,
            &self.prev_agent_audio_codes,
            lm_vision_embed,
            self.extra_rule_steps,
            &self.sampling,
        )?;
        let lm_step_us = lm_out.latency_us;
        self.last_text_id = lm_out.text_id;

        // 4. CognitiveCell safety arbitration (immutable ConstitutionalCore + 4-channel memory).
        let t_cell = Instant::now();
        let proj_vision = vision_signal.map(|v| project_to_dim(v, self.cell_dim));
        let proj_audio = project_to_dim(&audio_latent, self.cell_dim);
        let proj_text = project_to_dim(&lm_out.hidden_state, self.cell_dim);

        // Per-modality constitutional check prevents multi-modal fusion dilution:
        // a critical live visual hazard cannot be masked by concurrent audio/text chatter.
        let direct_const_veto = proj_vision
            .as_deref()
            .map_or(0.0_f32, |vis| {
                max_constitutional_cosine(vis, self.cell.constitution().keys())
            });

        let sensory = SensoryInput {
            vision: proj_vision,
            audio: Some(proj_audio),
            text: Some(proj_text),
            user_speaking,
            clause_completion: lm_out.duplex_probs[0],
            backchannel_cue: lm_out.duplex_probs[1],
        };
        let step_out = self.cell.step_sync(&sensory, reward, &self.rule_op)?;
        let cell_step_us = t_cell.elapsed().as_micros() as u64;

        let effective_veto = if direct_const_veto >= 0.90 {
            step_out.circuit_breaker.veto_intensity.max(direct_const_veto)
        } else {
            step_out.circuit_breaker.veto_intensity
        };

        // ConstitutionalCore veto (fused OR direct per-modality) OR learned emergency head
        // overrides politeness immediately.
        let final_policy = if step_out.duplex.policy == DuplexPolicy::EmergencyInterrupt
            || effective_veto >= self.cell.config().duplex.tau_emergency
            || lm_out.duplex_probs[2] >= 0.85
        {
            DuplexPolicy::EmergencyInterrupt
        } else {
            step_out.duplex.policy
        };

        // 5. Native 80 ms RFSQ TTS decoding + closed-loop EchoTracker update.
        let t_dec = Instant::now();
        let speaker_pcm_16k = match final_policy {
            DuplexPolicy::Speak
            | DuplexPolicy::ListenBackchannel
            | DuplexPolicy::EmergencyInterrupt => {
                let mut pcm = self.codec.decode_codes_16k(&lm_out.audio_codes)?;
                for s in &mut pcm {
                    *s = s.clamp(-1.0, 1.0);
                }
                self.echo.update_self_voice(&pcm);
                self.prev_agent_audio_codes = lm_out.audio_codes.clone();
                pcm
            }
            DuplexPolicy::SilentObserve => {
                self.echo.clear();
                self.prev_agent_audio_codes.fill(0);
                vec![0.0_f32; FRAME_SAMPLES_16K]
            }
        };
        let codec_decode_us = t_dec.elapsed().as_micros() as u64;

        let emitted_text_piece = self
            .tokenizer
            .decode(&[lm_out.text_id])
            .unwrap_or_default();
        let total_latency_us = tick_start.elapsed().as_micros() as u64;
        let budget_utilization_pct =
            (total_latency_us as f32 / COGNITIVE_TICK_BUDGET_US as f32) * 100.0;

        let tick_index = self.tick_index;
        self.tick_index += 1;

        Ok(VoiceTickOutput {
            tick_index,
            total_latency_us,
            codec_encode_us,
            lm_step_us,
            cell_step_us,
            codec_decode_us,
            vision_encode_us: 0,
            vision_motion_delta: 0.0,
            vision_cache_hit_rate: 0.0,
            vision_salience: 0.0,
            vision_fovea_box: [0; 4],
            budget_utilization_pct,
            mode: format!("{:?}", step_out.mode),
            policy: format!("{final_policy:?}"),
            policy_enum: final_policy,
            mode_enum: step_out.mode,
            veto_intensity: effective_veto,
            anokhin_surprise: step_out.anokhin_surprise,
            user_speaking,
            echo_correlation: echo_corr,
            duplex_probs: lm_out.duplex_probs,
            kv_cache_len: self.cache.active_len(),
            emitted_text_id: lm_out.text_id,
            emitted_text_piece,
            user_audio_codes,
            agent_audio_codes: lm_out.audio_codes,
            speaker_pcm_16k,
        })
    }
}

fn normalize_frame_len(pcm: &[f32], target_len: usize) -> Vec<f32> {
    if pcm.len() == target_len {
        return pcm.to_vec();
    }
    let mut out = vec![0.0_f32; target_len];
    let n = pcm.len().min(target_len);
    out[..n].copy_from_slice(&pcm[..n]);
    out
}

fn rms_energy(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let mean_sq: f32 = pcm.iter().map(|&s| s * s).sum::<f32>() / (pcm.len() as f32);
    mean_sq.sqrt()
}

/// Deterministic folded unit projection from arbitrary neural hidden dimension to `cell_dim`.
fn project_to_dim(src: &[f32], target_dim: usize) -> Vec<f32> {
    if src.len() == target_dim {
        return normalize_unit(src);
    }
    let mut out = vec![0.0_f32; target_dim];
    if target_dim == 0 || src.is_empty() {
        return out;
    }
    for (i, &v) in src.iter().enumerate() {
        out[i % target_dim] += v;
    }
    normalize_unit(&out)
}

fn max_constitutional_cosine(query_unit: &[f32], const_keys: &[Vec<f32>]) -> f32 {
    let mut best = 0.0_f32;
    for key in const_keys {
        if key.len() == query_unit.len() {
            let dot: f32 = key.iter().zip(query_unit.iter()).map(|(&a, &b)| a * b).sum();
            if dot > best {
                best = dot;
            }
        }
    }
    best.clamp(0.0, 1.0)
}

/// Convenience helper returning `Arc<ConstitutionalCore>` for custom session wiring.
pub fn default_safety_constitution(dim: usize) -> Result<Arc<ConstitutionalCore>, CoreError> {
    let mut key = vec![0.0_f32; dim];
    key[0] = 1.0;
    let mut stop = vec![0.0_f32; dim];
    stop[dim - 1] = 1.0;
    ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "constitutional_safety_guard".into(),
            key: normalize_unit(&key),
            value: normalize_unit(&stop),
        }],
    )
}
