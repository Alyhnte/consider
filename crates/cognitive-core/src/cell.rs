use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use crate::arbitrator::{
    ComputeMode, MhcConfig, MhcWorkingMemory, ReliabilityArbitrator, RuleOperator,
};
use crate::circuit_breaker::{CircuitBreaker, CircuitBreakerOutput};
use crate::constitution::ConstitutionalCore;
use crate::duplex::{DuplexConfig, DuplexDecision, DuplexGate, DuplexPolicy, DuplexSignals};
use crate::error::CoreError;
use crate::interlock::{
    ActionProposal, ApprovalInterlock, ApprovedAction, InterlockError,
};
use crate::math::{
    DenseMatrix, l2_distance, normalize_with_eps, rms_norm,
};
use crate::memory::cms_matrix::{CmsConfig, CmsIntuitionMatrix};
use crate::memory::engram::{StaticBaseMemory, StaticEngramBuilder};
use crate::memory::episodic::{EpisodicConfig, EpisodicMemory};
use crate::memory::familiarity::FamiliarityTracker;
use crate::memory::hebbian::CsrSparseGraph;
use crate::memory::{LiveMemoryState, MemoryReadOutput};

/// Multi-modal sensory input arriving on each 80 ms cognitive clock tick.
#[derive(Debug, Clone)]
pub struct SensoryInput {
    pub vision: Option<Vec<f32>>,
    pub audio: Option<Vec<f32>>,
    pub text: Option<Vec<f32>>,
    /// User voice activity `s_user(t) in [0, 1]`.
    pub user_speaking: f32,
    /// Agglutinative clause completion estimate `psi_end(t) in [0, 1]`.
    pub clause_completion: f32,
    /// Backchannel (*chuimsae*) opportunity cue `psi_cue(t) in [0, 1]`.
    pub backchannel_cue: f32,
}

impl SensoryInput {
    /// Convenience constructor for a text-embedding-only sensory frame with silent user.
    #[must_use]
    pub fn from_text(text: Vec<f32>) -> Self {
        Self {
            vision: None,
            audio: None,
            text: Some(text),
            user_speaking: 0.0,
            clause_completion: 1.0,
            backchannel_cue: 0.0,
        }
    }
}

/// Stage 1 multimodal fusion weights `(W_v, W_a, W_m, W_self)`.
#[derive(Debug, Clone)]
pub struct MultimodalFusion {
    dim: usize,
    w_vision: DenseMatrix,
    w_audio: DenseMatrix,
    w_text: DenseMatrix,
    w_self: DenseMatrix,
}

impl MultimodalFusion {
    #[must_use]
    pub fn identity(dim: usize, self_trace_weight: f32) -> Self {
        let mut w_self = DenseMatrix::zeros(dim, dim);
        for i in 0..dim {
            w_self.set(i, i, self_trace_weight);
        }
        Self {
            dim,
            w_vision: DenseMatrix::identity(dim),
            w_audio: DenseMatrix::identity(dim),
            w_text: DenseMatrix::identity(dim),
            w_self,
        }
    }

    /// Computes:
    /// `x_t = RMSNorm(W_v E_vis + W_a E_aud + W_m E_txt + W_self z_{t-1}^{self})`
    /// `x_hat_t = x_t / (||x_t||_2 + eps)`
    pub fn fuse(&self, input: &SensoryInput, prev_self_trace: &[f32]) -> Result<Vec<f32>, CoreError> {
        if prev_self_trace.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: prev_self_trace.len(),
                context: "MultimodalFusion::fuse prev_self_trace",
            });
        }
        let mut sum = vec![0.0_f64; self.dim];

        if let Some(ref v) = input.vision {
            let pv = self.w_vision.matvec(v)?;
            for (s, x) in sum.iter_mut().zip(pv) {
                *s += f64::from(x);
            }
        }
        if let Some(ref a) = input.audio {
            let pa = self.w_audio.matvec(a)?;
            for (s, x) in sum.iter_mut().zip(pa) {
                *s += f64::from(x);
            }
        }
        if let Some(ref t) = input.text {
            let pt = self.w_text.matvec(t)?;
            for (s, x) in sum.iter_mut().zip(pt) {
                *s += f64::from(x);
            }
        }

        let ps = self.w_self.matvec(prev_self_trace)?;
        for (s, x) in sum.iter_mut().zip(ps) {
            *s += f64::from(x);
        }

        let sum_f32: Vec<f32> = sum.into_iter().map(|v| v as f32).collect();
        let normed = rms_norm(&sum_f32);
        Ok(normalize_with_eps(&normed))
    }
}

/// Parameters controlling repetition-based promotion to episodic memory (Stage 6.3).
#[derive(Debug, Clone, Copy)]
pub struct PromotionConfig {
    pub lambda_1: f32,
    pub lambda_2: f32,
    pub lambda_3: f32,
    pub tau_write: f32,
}

impl Default for PromotionConfig {
    fn default() -> Self {
        Self {
            lambda_1: 1.0,
            lambda_2: 0.4,
            lambda_3: 0.25,
            tau_write: 0.65,
        }
    }
}

/// Top-level configuration for `CognitiveCell`.
#[derive(Debug, Clone)]
pub struct CognitiveConfig {
    pub dim: usize,
    pub num_heads: usize,
    pub clock_period_ms: u64,
    pub self_trace_weight: f32,
    pub hebbian_decay_mu: f32,
    pub hebbian_lr_eta: f32,
    pub hebbian_prune_threshold: f32,
    pub familiarity_gamma_c: f32,
    pub circuit_breaker_gamma_stop: f32,
    pub episodic: EpisodicConfig,
    pub cms: CmsConfig,
    pub arbitrator: ReliabilityArbitrator,
    pub mhc: MhcConfig,
    pub duplex: DuplexConfig,
    pub promotion: PromotionConfig,
    pub interlock_tau_approval: f32,
}

impl CognitiveConfig {
    #[must_use]
    pub fn default_with_dims(dim: usize, num_heads: usize) -> Self {
        Self {
            dim,
            num_heads,
            clock_period_ms: 80,
            self_trace_weight: 0.0,
            hebbian_decay_mu: 0.02,
            hebbian_lr_eta: 0.2,
            hebbian_prune_threshold: 1e-6,
            familiarity_gamma_c: 0.6,
            circuit_breaker_gamma_stop: 0.5,
            episodic: EpisodicConfig::default(),
            cms: CmsConfig::default_with_heads(num_heads),
            arbitrator: ReliabilityArbitrator::default(),
            mhc: MhcConfig::default(),
            duplex: DuplexConfig::default(),
            promotion: PromotionConfig::default(),
            interlock_tau_approval: 0.6,
        }
    }
}

/// Telemetry emitted when a rule-loop computation is promoted into an episodic slot.
#[derive(Debug, Clone)]
pub struct PromotionEvent {
    pub slot_index: usize,
    /// `true` if an existing occupied victim slot was consolidated into the slowest CMS matrix.
    pub consolidated_victim: bool,
    pub victim_old_durability: f32,
    /// Sum of Frobenius deltas applied to the slowest CMS timescale during consolidation.
    pub consolidation_cms_delta: f32,
}

/// Complete observable output of a single cognitive tick (`F_system`).
#[derive(Debug, Clone)]
pub struct StepOutput {
    pub tick: u64,
    pub x_hat: Vec<f32>,
    pub anokhin_surprise: f32,
    pub fast_confidence: f32,
    pub mode: ComputeMode,
    pub rule_steps_executed: usize,
    pub y_star: Vec<f32>,
    pub read_output: MemoryReadOutput,
    pub circuit_breaker: CircuitBreakerOutput,
    pub duplex: DuplexDecision,
    pub familiarity_nu: Option<f32>,
    pub write_score_psi: Option<f32>,
    pub promotion: Option<PromotionEvent>,
}

/// Full hybrid cognitive memory and full-duplex agent cell (`F_system`).
///
/// Holds an immutable `Arc<ConstitutionalCore>` that no online update path can mutate.
#[derive(Debug, Clone)]
pub struct CognitiveCell {
    config: CognitiveConfig,
    constitution: Arc<ConstitutionalCore>,
    memory: LiveMemoryState,
    circuit_breaker: CircuitBreaker,
    arbitrator: ReliabilityArbitrator,
    working_memory: MhcWorkingMemory,
    duplex_gate: DuplexGate,
    interlock: ApprovalInterlock,
    fusion: MultimodalFusion,
    w_expect: DenseMatrix,
    prev_expectation: Vec<f32>,
    prev_self_trace: Vec<f32>,
    tick: u64,
}

/// Lightweight observation result from running Stages 1–3 + KAIST arbitrator + Stage 5
/// without blocking on iterative `Phi_theta` deliberation.
#[derive(Debug, Clone)]
pub struct ObservationFrame {
    pub input: SensoryInput,
    pub x_hat: Vec<f32>,
    pub anokhin_surprise: f32,
    pub read_0: MemoryReadOutput,
    pub cb_0: CircuitBreakerOutput,
    pub fast_confidence: f32,
    pub mode: ComputeMode,
    pub duplex: DuplexDecision,
}

/// Completed result of a detached asynchronous `Phi_theta` rule loop.
#[derive(Debug, Clone)]
pub struct DetachedDeliberationResult {
    pub observation: ObservationFrame,
    pub y_star: Vec<f32>,
    pub a_bar_ep: Vec<f32>,
    pub final_streams: DenseMatrix,
    pub rule_steps_executed: usize,
}

impl CognitiveCell {
    /// Constructs a new `CognitiveCell` from validated configuration, immutable constitution,
    /// and frozen static engram store.
    pub fn new(
        config: CognitiveConfig,
        constitution: Arc<ConstitutionalCore>,
        engram: Option<Arc<dyn StaticBaseMemory>>,
        interlock: Option<ApprovalInterlock>,
    ) -> Result<Self, CoreError> {
        let dim = config.dim;
        if constitution.dim() != dim {
            return Err(CoreError::DimensionMismatch {
                expected: dim,
                actual: constitution.dim(),
                context: "CognitiveCell::new constitution dim",
            });
        }

        let engram: Arc<dyn StaticBaseMemory> = match engram {
            Some(store) => store,
            None => StaticEngramBuilder::new(dim, 4, 6, 42)?.build(),
        };
        let episodic = EpisodicMemory::new(dim, config.episodic.clone())?;
        let cms = CmsIntuitionMatrix::new(dim, config.cms.clone())?;
        let hebbian = CsrSparseGraph::new(
            config.episodic.capacity,
            config.hebbian_decay_mu,
            config.hebbian_lr_eta,
            config.hebbian_prune_threshold,
        )?;
        let familiarity =
            FamiliarityTracker::new(dim, config.num_heads, config.familiarity_gamma_c)?;
        let memory = LiveMemoryState::new(engram, episodic, cms, hebbian, familiarity)?;

        let mut v_stop = vec![0.0_f32; dim];
        v_stop[dim - 1] = 1.0;
        let circuit_breaker = CircuitBreaker::new(v_stop, config.circuit_breaker_gamma_stop)?;
        let working_memory = MhcWorkingMemory::new(dim, config.mhc.clone())?;
        let duplex_gate = DuplexGate::new(config.duplex)?;
        let interlock = match interlock {
            Some(lock) => lock,
            None => ApprovalInterlock::default_for_dim(dim, config.interlock_tau_approval)?,
        };
        let fusion = MultimodalFusion::identity(dim, config.self_trace_weight);

        Ok(Self {
            arbitrator: config.arbitrator,
            config,
            constitution,
            memory,
            circuit_breaker,
            working_memory,
            duplex_gate,
            interlock,
            fusion,
            w_expect: DenseMatrix::identity(dim),
            prev_expectation: vec![0.0; dim],
            prev_self_trace: vec![0.0; dim],
            tick: 0,
        })
    }

    #[must_use]
    pub fn config(&self) -> &CognitiveConfig {
        &self.config
    }

    /// Read-only access to the immutable constitutional core.
    #[must_use]
    pub fn constitution(&self) -> &Arc<ConstitutionalCore> {
        &self.constitution
    }

    #[must_use]
    pub fn memory(&self) -> &LiveMemoryState {
        &self.memory
    }

    #[must_use]
    pub fn memory_mut(&mut self) -> &mut LiveMemoryState {
        &mut self.memory
    }

    #[must_use]
    pub fn working_memory(&self) -> &MhcWorkingMemory {
        &self.working_memory
    }

    #[must_use]
    pub fn circuit_breaker(&self) -> &CircuitBreaker {
        &self.circuit_breaker
    }

    #[must_use]
    pub fn duplex_gate(&self) -> &DuplexGate {
        &self.duplex_gate
    }

    #[must_use]
    pub fn interlock(&self) -> &ApprovalInterlock {
        &self.interlock
    }

    #[must_use]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Evaluates a proposed external action through `ApprovalInterlock` with read-only constitution.
    pub fn evaluate_action(
        &mut self,
        proposal: ActionProposal,
    ) -> Result<ApprovedAction, InterlockError> {
        self.interlock.evaluate(proposal, &self.constitution)
    }

    /// Submits a user's `BLAKE3(payload || nonce)` approval token to unlock a pending action.
    pub fn approve_action(
        &mut self,
        proposal: ActionProposal,
        nonce: [u8; 32],
        user_digest: [u8; 32],
    ) -> Result<ApprovedAction, InterlockError> {
        self.interlock
            .approve_with_digest(proposal, nonce, user_digest, &self.constitution)
    }

    /// Runs live perception (Stages 1–3 + KAIST arbitrator + Stage 5 DuplexGate) immediately
    /// without blocking on iterative `Phi_theta` deliberation.
    ///
    /// Used by the 80 ms full-duplex runtime so live observation and emergency interrupts
    /// never stall while background deliberation is in flight.
    pub fn observe_live(&self, input: &SensoryInput) -> Result<ObservationFrame, CoreError> {
        let x_hat = self.fusion.fuse(input, &self.prev_self_trace)?;
        let anokhin_surprise = l2_distance(&x_hat, &self.prev_expectation).clamp(0.0, 2.0);
        let read_0 = self
            .memory
            .read_four_channels(&x_hat, &self.constitution, anokhin_surprise)?;
        let cb_0 = self.circuit_breaker.apply(
            &read_0.r_raw,
            &read_0.episodic.a_all,
            read_0.episodic.entropy_norm,
            &self.constitution,
            &self.memory.episodic,
        )?;
        let (fast_confidence, mode) = self.arbitrator.decide(
            read_0.episodic.max_similarity,
            read_0.gates[0],
            read_0.episodic.entropy_norm,
            cb_0.veto_intensity,
        );
        let novelty_delta = l2_distance(&cb_0.output, &read_0.r_2);
        let duplex = self.duplex_gate.decide(&DuplexSignals {
            veto_intensity: cb_0.veto_intensity,
            anokhin_surprise,
            novelty_delta,
            user_speaking: input.user_speaking,
            clause_completion: input.clause_completion,
            backchannel_cue: input.backchannel_cue,
        });
        Ok(ObservationFrame {
            input: input.clone(),
            x_hat,
            anokhin_surprise,
            read_0,
            cb_0,
            fast_confidence,
            mode,
            duplex,
        })
    }

    /// Commits a FastPath observation (or emergency reflex tick) directly through Stage 6.
    pub fn commit_fast_observation(
        &mut self,
        obs: ObservationFrame,
        reward: f32,
    ) -> Result<StepOutput, CoreError> {
        let y_star = obs.cb_0.output.clone();
        self.working_memory.apply_fast_update(&y_star)?;
        let a_bar_ep = obs.read_0.episodic.a_ep.clone();
        self.finish_stages_5_and_6(
            &obs.input,
            reward,
            obs.x_hat,
            obs.anokhin_surprise,
            obs.fast_confidence,
            ComputeMode::FastPath,
            0,
            y_star,
            a_bar_ep,
            obs.read_0,
            obs.cb_0,
        )
    }

    /// Spawns a detached, cancellable background `Phi_theta` rule loop operating on a read-only
    /// snapshot of memory so the 80 ms live observation loop never blocks.
    #[must_use]
    pub fn spawn_detached_rule_loop(
        &self,
        obs: ObservationFrame,
        rule_op: Arc<dyn RuleOperator>,
        cancel: CancellationToken,
    ) -> tokio::task::JoinHandle<Result<DetachedDeliberationResult, CoreError>> {
        let memory_snap = self.memory.clone();
        let constitution = Arc::clone(&self.constitution);
        let cb = self.circuit_breaker.clone();
        let wm = self.working_memory.clone();

        tokio::spawn(async move {
            let h_res = wm.rule_h_res()?;
            let mut x_streams = wm.seed_loop_state(&obs.x_hat);
            let mut a_ep_sum = vec![0.0_f64; memory_snap.episodic.capacity()];
            let mut steps_run = 0_usize;

            for step in 1..=wm.l_max() {
                if cancel.is_cancelled() {
                    return Err(CoreError::Cancelled { step });
                }
                let q_s = wm.project_query(&x_streams)?;
                let read_s = memory_snap.read_four_channels(
                    &q_s,
                    &constitution,
                    obs.anokhin_surprise,
                )?;
                let cb_s = cb.apply(
                    &read_s.r_raw,
                    &read_s.episodic.a_all,
                    read_s.episodic.entropy_norm,
                    &constitution,
                    &memory_snap.episodic,
                )?;
                let delta = rule_op.apply(&q_s, &cb_s.output, step)?;
                if cancel.is_cancelled() {
                    return Err(CoreError::Cancelled { step });
                }
                x_streams = wm.step_streams(&h_res, &x_streams, &delta)?;

                for (acc, &a_val) in a_ep_sum.iter_mut().zip(read_s.episodic.a_ep.iter()) {
                    *acc += f64::from(a_val);
                }
                steps_run = step;

                let x_bar = wm.mean_stream(&x_streams);
                let (_z, halt) = wm.should_halt(&x_bar);
                if halt || step == wm.l_max() {
                    break;
                }
                tokio::task::yield_now().await;
            }

            let mut wm_final = wm;
            let y_star = wm_final.finalize_rule_loop(x_streams.clone())?;
            let inv_s = 1.0_f64 / (steps_run.max(1) as f64);
            let a_bar_ep: Vec<f32> = a_ep_sum.into_iter().map(|v| (v * inv_s) as f32).collect();

            Ok(DetachedDeliberationResult {
                observation: obs,
                y_star,
                a_bar_ep,
                final_streams: x_streams,
                rule_steps_executed: steps_run,
            })
        })
    }

    /// Commits a completed background `Phi_theta` deliberation through Stage 6 (online learning,
    /// repetition familiarity, and HeLa-Mem consolidation/promotion).
    pub fn commit_detached_deliberation(
        &mut self,
        result: DetachedDeliberationResult,
        reward: f32,
    ) -> Result<StepOutput, CoreError> {
        let _ = self
            .working_memory
            .finalize_rule_loop(result.final_streams)?;
        let obs = result.observation;
        self.finish_stages_5_and_6(
            &obs.input,
            reward,
            obs.x_hat,
            obs.anokhin_surprise,
            obs.fast_confidence,
            ComputeMode::RuleLoop,
            result.rule_steps_executed,
            result.y_star,
            result.a_bar_ep,
            obs.read_0,
            obs.cb_0,
        )
    }

    /// Executes Stages 1–6 synchronously for one 80 ms cognitive tick.
    pub fn step_sync(
        &mut self,
        input: &SensoryInput,
        reward: f32,
        rule_op: &dyn RuleOperator,
    ) -> Result<StepOutput, CoreError> {
        self.step_internal(input, reward, rule_op, None)
    }

    /// Executes Stages 1–6 asynchronously so the iterative `Phi_theta` rule loop can be
    /// cancelled mid-flight when a context shift or emergency occurs.
    pub async fn step_async(
        &mut self,
        input: &SensoryInput,
        reward: f32,
        rule_op: &dyn RuleOperator,
        cancel: CancellationToken,
    ) -> Result<StepOutput, CoreError> {
        // Stage 1: Multimodal fusion + Anokhin surprise
        let x_hat = self.fusion.fuse(input, &self.prev_self_trace)?;
        let anokhin_surprise = l2_distance(&x_hat, &self.prev_expectation).clamp(0.0, 2.0);

        // Stage 2 + Stage 3: 4-channel memory read + Circuit Breaker
        let read_0 = self
            .memory
            .read_four_channels(&x_hat, &self.constitution, anokhin_surprise)?;
        let cb_0 = self.circuit_breaker.apply(
            &read_0.r_raw,
            &read_0.episodic.a_all,
            read_0.episodic.entropy_norm,
            &self.constitution,
            &self.memory.episodic,
        )?;

        // Stage 4: KAIST reliability arbitrator
        let (fast_confidence, mode) = self.arbitrator.decide(
            read_0.episodic.max_similarity,
            read_0.gates[0],
            read_0.episodic.entropy_norm,
            cb_0.veto_intensity,
        );

        let (y_star, a_bar_ep, rule_steps_executed) = match mode {
            ComputeMode::FastPath => {
                let y = cb_0.output.clone();
                self.working_memory.apply_fast_update(&y)?;
                (y, read_0.episodic.a_ep.clone(), 0)
            }
            ComputeMode::RuleLoop => {
                let h_res = self.working_memory.rule_h_res()?;
                let mut x_streams = self.working_memory.seed_loop_state(&x_hat);
                let mut a_ep_sum = vec![0.0_f64; self.memory.episodic.capacity()];
                let mut steps_run = 0_usize;

                for step in 1..=self.working_memory.l_max() {
                    if cancel.is_cancelled() {
                        return Err(CoreError::Cancelled { step });
                    }
                    let q_s = self.working_memory.project_query(&x_streams)?;
                    let read_s = self.memory.read_four_channels(
                        &q_s,
                        &self.constitution,
                        anokhin_surprise,
                    )?;
                    let cb_s = self.circuit_breaker.apply(
                        &read_s.r_raw,
                        &read_s.episodic.a_all,
                        read_s.episodic.entropy_norm,
                        &self.constitution,
                        &self.memory.episodic,
                    )?;
                    let delta = rule_op.apply(&q_s, &cb_s.output, step)?;
                    x_streams = self.working_memory.step_streams(&h_res, &x_streams, &delta)?;

                    for (acc, &a_val) in a_ep_sum.iter_mut().zip(read_s.episodic.a_ep.iter()) {
                        *acc += f64::from(a_val);
                    }
                    steps_run = step;

                    let x_bar = self.working_memory.mean_stream(&x_streams);
                    let (_z, halt) = self.working_memory.should_halt(&x_bar);
                    if halt || step == self.working_memory.l_max() {
                        break;
                    }
                    // Yield to Tokio runtime between rule steps so live sensory tasks never starve.
                    tokio::task::yield_now().await;
                }

                let y = self.working_memory.finalize_rule_loop(x_streams)?;
                let inv_s = 1.0_f64 / (steps_run.max(1) as f64);
                let a_bar: Vec<f32> = a_ep_sum.into_iter().map(|v| (v * inv_s) as f32).collect();
                (y, a_bar, steps_run)
            }
        };

        self.finish_stages_5_and_6(
            input,
            reward,
            x_hat,
            anokhin_surprise,
            fast_confidence,
            mode,
            rule_steps_executed,
            y_star,
            a_bar_ep,
            read_0,
            cb_0,
        )
    }

    fn step_internal(
        &mut self,
        input: &SensoryInput,
        reward: f32,
        rule_op: &dyn RuleOperator,
        cancel: Option<&CancellationToken>,
    ) -> Result<StepOutput, CoreError> {
        // Stage 1: Multimodal fusion + Anokhin surprise
        let x_hat = self.fusion.fuse(input, &self.prev_self_trace)?;
        let anokhin_surprise = l2_distance(&x_hat, &self.prev_expectation).clamp(0.0, 2.0);

        // Stage 2 + Stage 3: 4-channel memory read + Circuit Breaker
        let read_0 = self
            .memory
            .read_four_channels(&x_hat, &self.constitution, anokhin_surprise)?;
        let cb_0 = self.circuit_breaker.apply(
            &read_0.r_raw,
            &read_0.episodic.a_all,
            read_0.episodic.entropy_norm,
            &self.constitution,
            &self.memory.episodic,
        )?;

        // Stage 4: KAIST reliability arbitrator
        let (fast_confidence, mode) = self.arbitrator.decide(
            read_0.episodic.max_similarity,
            read_0.gates[0],
            read_0.episodic.entropy_norm,
            cb_0.veto_intensity,
        );

        let (y_star, a_bar_ep, rule_steps_executed) = match mode {
            ComputeMode::FastPath => {
                let y = cb_0.output.clone();
                self.working_memory.apply_fast_update(&y)?;
                (y, read_0.episodic.a_ep.clone(), 0)
            }
            ComputeMode::RuleLoop => {
                let h_res = self.working_memory.rule_h_res()?;
                let mut x_streams = self.working_memory.seed_loop_state(&x_hat);
                let mut a_ep_sum = vec![0.0_f64; self.memory.episodic.capacity()];
                let mut steps_run = 0_usize;

                for step in 1..=self.working_memory.l_max() {
                    if cancel.is_some_and(CancellationToken::is_cancelled) {
                        return Err(CoreError::Cancelled { step });
                    }
                    let q_s = self.working_memory.project_query(&x_streams)?;
                    let read_s = self.memory.read_four_channels(
                        &q_s,
                        &self.constitution,
                        anokhin_surprise,
                    )?;
                    let cb_s = self.circuit_breaker.apply(
                        &read_s.r_raw,
                        &read_s.episodic.a_all,
                        read_s.episodic.entropy_norm,
                        &self.constitution,
                        &self.memory.episodic,
                    )?;
                    let delta = rule_op.apply(&q_s, &cb_s.output, step)?;
                    x_streams = self.working_memory.step_streams(&h_res, &x_streams, &delta)?;

                    for (acc, &a_val) in a_ep_sum.iter_mut().zip(read_s.episodic.a_ep.iter()) {
                        *acc += f64::from(a_val);
                    }
                    steps_run = step;

                    let x_bar = self.working_memory.mean_stream(&x_streams);
                    let (_z, halt) = self.working_memory.should_halt(&x_bar);
                    if halt || step == self.working_memory.l_max() {
                        break;
                    }
                }

                let y = self.working_memory.finalize_rule_loop(x_streams)?;
                let inv_s = 1.0_f64 / (steps_run.max(1) as f64);
                let a_bar: Vec<f32> = a_ep_sum.into_iter().map(|v| (v * inv_s) as f32).collect();
                (y, a_bar, steps_run)
            }
        };

        self.finish_stages_5_and_6(
            input,
            reward,
            x_hat,
            anokhin_surprise,
            fast_confidence,
            mode,
            rule_steps_executed,
            y_star,
            a_bar_ep,
            read_0,
            cb_0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_stages_5_and_6(
        &mut self,
        input: &SensoryInput,
        reward: f32,
        x_hat: Vec<f32>,
        anokhin_surprise: f32,
        fast_confidence: f32,
        mode: ComputeMode,
        rule_steps_executed: usize,
        y_star: Vec<f32>,
        a_bar_ep: Vec<f32>,
        read_0: MemoryReadOutput,
        cb_0: CircuitBreakerOutput,
    ) -> Result<StepOutput, CoreError> {
        let current_tick = self.tick;

        // Stage 4 tail: Anokhin next expectation template y_hat_t^exp = normalize(W_exp y_t^*)
        let next_exp_raw = self.w_expect.matvec(&y_star)?;
        let next_expectation = normalize_with_eps(&next_exp_raw);
        // Predictive prefetch hint (InfLLM/InfiniGen style) for the next tick's expected region.
        let _ = self.memory.engram.prefetch_hint(&next_expectation);

        // Stage 5: Full-duplex communication gate pi_t
        let novelty_delta = l2_distance(&y_star, &read_0.r_2);
        let duplex = self.duplex_gate.decide(&DuplexSignals {
            veto_intensity: cb_0.veto_intensity,
            anokhin_surprise,
            novelty_delta,
            user_speaking: input.user_speaking,
            clause_completion: input.clause_completion,
            backchannel_cue: input.backchannel_cue,
        });

        // Stage 6.1: MIRAS-YAAD (Huber) + RWKV-7 (decoupled erase/write keys) CMS update
        let _cms_metrics = self.memory.cms.update_all(&x_hat, &x_hat, &y_star)?;

        // Stage 6.2: Saturating Hebbian graph update (episodic slots only)
        self.memory.hebbian.update_hebbian(&a_bar_ep)?;

        // Stage 6.3: Repetition-based promotion & neighbor-enriched consolidation (when mod_t = 1)
        let mut familiarity_nu = None;
        let mut write_score_psi = None;
        let mut promotion = None;

        if mode == ComputeMode::RuleLoop {
            let nu = self.memory.familiarity.observe(&x_hat)?;
            let p = &self.config.promotion;
            let psi = p.lambda_1 * nu + p.lambda_2 * reward.abs() + p.lambda_3 * novelty_delta.tanh();
            familiarity_nu = Some(nu);
            write_score_psi = Some(psi);

            if psi >= p.tau_write {
                let victim = self
                    .memory
                    .episodic
                    .select_victim(&self.memory.hebbian, current_tick);
                let mut consolidation_cms_delta = 0.0_f32;
                if victim.was_occupied {
                    let enriched_v = self
                        .memory
                        .episodic
                        .neighbor_enriched_value(victim.index, &self.memory.hebbian);
                    let metrics = self
                        .memory
                        .cms
                        .consolidate_into_slowest(&victim.old_key, &enriched_v)?;
                    consolidation_cms_delta = metrics
                        .iter()
                        .map(|m| m.innovation_frobenius_norm)
                        .sum();
                }

                // Write promoted slot (x_hat, y_star, R_t, m=1.0, tau=t) and clear incident Hebbian edges.
                self.memory.episodic.write_slot(
                    victim.index,
                    &x_hat,
                    &y_star,
                    reward,
                    1.0,
                    current_tick,
                )?;
                self.memory.hebbian.zero_node(victim.index);

                promotion = Some(PromotionEvent {
                    slot_index: victim.index,
                    consolidated_victim: victim.was_occupied,
                    victim_old_durability: victim.old_durability,
                    consolidation_cms_delta,
                });
            }
        }

        // Stage 6.4: Durability & utility updates on episodic slots ONLY (never constitution).
        // Mask out a freshly promoted slot on this same tick so its initial durability stays `1.0`.
        let mut a_ep_for_update = a_bar_ep;
        if let Some(ref promo) = promotion {
            a_ep_for_update[promo.slot_index] = 0.0;
        }
        self.memory
            .episodic
            .update_durability_and_utility(&a_ep_for_update, reward, current_tick)?;

        // Advance Anokhin expectation, self-trace, and clock tick.
        self.prev_expectation = next_expectation;
        self.prev_self_trace = if matches!(
            duplex.policy,
            DuplexPolicy::Speak | DuplexPolicy::EmergencyInterrupt
        ) {
            y_star.clone()
        } else {
            vec![0.0; self.config.dim]
        };
        self.tick = self.tick.saturating_add(1);

        Ok(StepOutput {
            tick: current_tick,
            x_hat,
            anokhin_surprise,
            fast_confidence,
            mode,
            rule_steps_executed,
            y_star,
            read_output: read_0,
            circuit_breaker: cb_0,
            duplex,
            familiarity_nu,
            write_score_psi,
            promotion,
        })
    }
}
