//! Non-blocking 80 ms full-duplex cognitive clock engine (`DuplexRuntime`).
//!
//! Runs Stages 1–3 + Circuit Breaker + DuplexGate on every tick without waiting for
//! background `Phi_theta` deliberation. When a sudden context shift or constitutional
//! danger arrives mid-thought, the active deliberation `CancellationToken` is cancelled
//! immediately and `EmergencyInterrupt` fires on the exact same tick.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, bounded};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use cognitive_core::{
    CognitiveCell, ComputeMode, CoreError, DetachedDeliberationResult, DuplexPolicy, RuleOperator,
};

use crate::ring::SensoryDrain;

/// Configuration for the 80 ms full-duplex runtime engine.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeConfig {
    /// Cognitive clock period in milliseconds (default: 80 ms).
    pub tick_period_ms: u64,
    /// Anokhin expectation surprise threshold above which an in-flight `Phi_theta` task is cancelled.
    pub context_shift_cancel_threshold: f32,
    /// Bounded `crossbeam` telemetry channel capacity.
    pub telemetry_capacity: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            tick_period_ms: 80,
            context_shift_cancel_threshold: 0.95,
            telemetry_capacity: 256,
        }
    }
}

/// Real-time telemetry emitted after every 80 ms cognitive clock tick.
#[derive(Debug, Clone)]
pub struct TickTelemetry {
    pub tick_index: u64,
    pub policy: DuplexPolicy,
    pub mode: ComputeMode,
    pub veto_intensity: f32,
    pub anokhin_surprise: f32,
    pub tick_latency_us: u64,
    pub dropped_frames: usize,
    pub deliberation_in_flight: bool,
    pub cancelled_deliberation: bool,
    pub completed_deliberation: bool,
    pub promoted_slot: Option<usize>,
}

struct ActiveDeliberation {
    cancel: CancellationToken,
    handle: JoinHandle<Result<DetachedDeliberationResult, CoreError>>,
}

/// Full-duplex 80 ms cognitive runtime driving a `CognitiveCell` from lock-free `rtrb` streams.
pub struct DuplexRuntime {
    config: RuntimeConfig,
    cell: CognitiveCell,
    drain: SensoryDrain,
    rule_op: Arc<dyn RuleOperator>,
    telemetry_tx: Sender<TickTelemetry>,
    active_deliberation: Option<ActiveDeliberation>,
    tick_counter: u64,
}

impl DuplexRuntime {
    /// Creates a new `DuplexRuntime` and returns `(runtime, telemetry_receiver)`.
    #[must_use]
    pub fn new(
        config: RuntimeConfig,
        cell: CognitiveCell,
        drain: SensoryDrain,
        rule_op: Arc<dyn RuleOperator>,
    ) -> (Self, Receiver<TickTelemetry>) {
        let (tx, rx) = bounded(config.telemetry_capacity.max(1));
        let runtime = Self {
            config,
            cell,
            drain,
            rule_op,
            telemetry_tx: tx,
            active_deliberation: None,
            tick_counter: 0,
        };
        (runtime, rx)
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
    pub fn has_deliberation_in_flight(&self) -> bool {
        self.active_deliberation.is_some()
    }

    /// Executes a single non-blocking cognitive clock tick.
    ///
    /// Guarantees:
    /// 1. Drains the latest frames from lock-free `rtrb` ring buffers.
    /// 2. Polls/commits any finished background `Phi_theta` deliberation without blocking.
    /// 3. Runs live perception + Circuit Breaker + DuplexGate immediately.
    /// 4. Preemptively cancels stale background deliberation on emergency danger or context shift.
    pub async fn tick_once(&mut self, reward: f32) -> Result<TickTelemetry, CoreError> {
        let started = Instant::now();
        let mut completed_deliberation = false;
        let mut cancelled_deliberation = false;
        let mut promoted_slot = None;

        // 1. Non-blocking poll of any finished background Phi_theta deliberation.
        let finished = self
            .active_deliberation
            .as_ref()
            .is_some_and(|d| d.handle.is_finished());
        if finished && let Some(active) = self.active_deliberation.take() {
            match active.handle.await {
                Ok(Ok(delib_result)) => {
                    let step_out = self
                        .cell
                        .commit_detached_deliberation(delib_result, reward)?;
                    completed_deliberation = true;
                    promoted_slot = step_out.promotion.map(|p| p.slot_index);
                }
                Ok(Err(CoreError::Cancelled { .. })) => {
                    cancelled_deliberation = true;
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    cancelled_deliberation = true;
                }
            }
        }

        // 2. Drain freshest frames from lock-free rtrb channels.
        let drained = self.drain.drain_latest();
        let dropped_frames =
            drained.dropped_audio + drained.dropped_video + drained.dropped_text;

        // 3. Live non-blocking perception pass (Stages 1–3 + KAIST + DuplexGate).
        let obs = self.cell.observe_live(&drained.input)?;
        let policy = obs.duplex.policy;
        let mode = obs.mode;
        let veto_intensity = obs.cb_0.veto_intensity;
        let anokhin_surprise = obs.anokhin_surprise;

        // 4. Preemptive cancellation if danger or sharp context shift arrives mid-deliberation!
        let urgent_interrupt = policy == DuplexPolicy::EmergencyInterrupt;
        let context_shifted =
            drained.has_fresh_data && anokhin_surprise >= self.config.context_shift_cancel_threshold;

        if (urgent_interrupt || context_shifted)
            && let Some(active) = self.active_deliberation.take()
        {
            active.cancel.cancel();
            cancelled_deliberation = true;
        }

        // 5. Commit FastPath immediately OR launch detached background Phi_theta if idle.
        if urgent_interrupt || mode == ComputeMode::FastPath {
            if drained.has_fresh_data || urgent_interrupt {
                let _ = self.cell.commit_fast_observation(obs, reward)?;
            }
        } else if self.active_deliberation.is_none() && drained.has_fresh_data {
            let cancel = CancellationToken::new();
            let handle =
                self.cell
                    .spawn_detached_rule_loop(obs, Arc::clone(&self.rule_op), cancel.clone());
            self.active_deliberation = Some(ActiveDeliberation { cancel, handle });
        }

        let tick_index = self.tick_counter;
        self.tick_counter = self.tick_counter.saturating_add(1);

        let telemetry = TickTelemetry {
            tick_index,
            policy,
            mode,
            veto_intensity,
            anokhin_surprise,
            tick_latency_us: started.elapsed().as_micros() as u64,
            dropped_frames,
            deliberation_in_flight: self.active_deliberation.is_some(),
            cancelled_deliberation,
            completed_deliberation,
            promoted_slot,
        };

        // Best-effort non-blocking telemetry broadcast.
        let _ = self.telemetry_tx.try_send(telemetry.clone());
        Ok(telemetry)
    }

    /// Runs the 80 ms periodic cognitive loop until `shutdown` is cancelled.
    pub async fn run(&mut self, shutdown: CancellationToken) -> Result<(), CoreError> {
        let mut interval = tokio::time::interval(Duration::from_millis(self.config.tick_period_ms));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.cancelled() => {
                    if let Some(active) = self.active_deliberation.take() {
                        active.cancel.cancel();
                    }
                    return Ok(());
                }
                _ = interval.tick() => {
                    let _ = self.tick_once(0.0).await?;
                }
            }
        }
    }
}
