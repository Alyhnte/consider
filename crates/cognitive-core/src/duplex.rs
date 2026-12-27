use crate::error::CoreError;
use crate::math::sigmoid;

/// Full-duplex communication gate action `pi_t` (Stage 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexPolicy {
    /// `ACİL_MÜDAHALE`: overrides politeness thresholds on imminent danger / shock.
    EmergencyInterrupt,
    /// `KONUŞ`: normal turn-taking speech output.
    Speak,
    /// `DİNLE_ONAYLA`: short backchannel acknowledgement (*chuimsae*) while listening.
    ListenBackchannel,
    /// `SESSİZ_İZLE`: silent full-duplex observation.
    SilentObserve,
}

/// Real-time signals consumed by the 80 ms duplex communication gate.
#[derive(Debug, Clone, Copy)]
pub struct DuplexSignals {
    /// Circuit-breaker veto intensity `iota(x_hat) in [0, 1]`.
    pub veto_intensity: f32,
    /// Anokhin expectation deviation `delta_t^bek in [0, 2]`.
    pub anokhin_surprise: f32,
    /// Intuition discrepancy `||y_t^* - r_2||_2 >= 0`.
    pub novelty_delta: f32,
    /// User voice activity `s_user(t) in [0, 1]`.
    pub user_speaking: f32,
    /// Agglutinative clause completion estimate `psi_bitis(t) in [0, 1]`.
    pub clause_completion: f32,
    /// Backchannel (*chuimsae*) opportunity cue `psi_ara(t) in [0, 1]`.
    pub backchannel_cue: f32,
}

/// Output of evaluating the full-duplex communication gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuplexDecision {
    pub policy: DuplexPolicy,
    /// Urgency score `U_t in (0, 1)`.
    pub urgency: f32,
}

/// Parameters for `DuplexGate`. Enforces the safety invariant `w_1 > w_4` at construction.
#[derive(Debug, Clone, Copy)]
pub struct DuplexConfig {
    /// Weight of danger/veto intensity `iota(x_hat)` (MUST satisfy `w_1 > w_4`).
    pub w_1: f32,
    /// Weight of Anokhin surprise `delta_t^bek`.
    pub w_2: f32,
    /// Weight of intuition discrepancy `||y_t^* - r_2||_2`.
    pub w_3: f32,
    /// Politeness suppression weight while user is mid-clause.
    pub w_4: f32,
    /// Bias `b_U`.
    pub b_u: f32,
    /// Emergency threshold `tau_acil`.
    pub tau_emergency: f32,
    /// Shock deviation threshold `tau_sok`.
    pub tau_shock: f32,
    /// Normal speaking urgency threshold `tau_konus`.
    pub tau_speak: f32,
    /// User activity silence threshold `tau_sus`.
    pub tau_silence: f32,
    /// Backchannel opportunity threshold `tau_onay_ses`.
    pub tau_backchannel: f32,
}

impl Default for DuplexConfig {
    fn default() -> Self {
        Self {
            w_1: 6.0,
            w_2: 1.5,
            w_3: 0.8,
            w_4: 3.5,
            b_u: -1.0,
            tau_emergency: 0.75,
            tau_shock: 1.4,
            tau_speak: 0.55,
            tau_silence: 0.5,
            tau_backchannel: 0.6,
        }
    }
}

/// Full-duplex communication gate `pi_t` supporting agglutinative language turn-taking,
/// backchanneling, and constitutional emergency interrupts.
#[derive(Debug, Clone, Copy)]
pub struct DuplexGate {
    config: DuplexConfig,
}

impl DuplexGate {
    pub fn new(config: DuplexConfig) -> Result<Self, CoreError> {
        if !matches!(config.w_1.partial_cmp(&config.w_4), Some(std::cmp::Ordering::Greater)) {
            return Err(CoreError::InvalidConfig(format!(
                "DuplexGate safety invariant requires w_1 > w_4, got w_1={} <= w_4={}",
                config.w_1, config.w_4
            )));
        }
        Ok(Self { config })
    }

    #[must_use]
    pub fn config(&self) -> &DuplexConfig {
        &self.config
    }

    /// Evaluates `U_t` and selects `pi_t` according to Stage 5 rules.
    #[must_use]
    pub fn decide(&self, signals: &DuplexSignals) -> DuplexDecision {
        let c = &self.config;
        let active_clause_hold = signals.user_speaking * (1.0 - signals.clause_completion);
        let logit = c.w_1 * signals.veto_intensity
            + c.w_2 * signals.anokhin_surprise
            + c.w_3 * signals.novelty_delta
            - c.w_4 * active_clause_hold
            + c.b_u;
        let urgency = sigmoid(logit);

        let policy = if signals.veto_intensity >= c.tau_emergency
            || (signals.anokhin_surprise >= c.tau_shock && urgency >= c.tau_emergency)
        {
            DuplexPolicy::EmergencyInterrupt
        } else if active_clause_hold < c.tau_silence && urgency >= c.tau_speak {
            DuplexPolicy::Speak
        } else if signals.user_speaking >= c.tau_silence
            && signals.backchannel_cue >= c.tau_backchannel
        {
            DuplexPolicy::ListenBackchannel
        } else {
            DuplexPolicy::SilentObserve
        };

        DuplexDecision { policy, urgency }
    }
}
