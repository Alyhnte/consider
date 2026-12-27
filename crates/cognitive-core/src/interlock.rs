use std::collections::HashMap;

use thiserror::Error;

use crate::constitution::ConstitutionalCore;
use crate::error::CoreError;
use crate::math::{DenseMatrix, sigmoid};

/// Action risk classification determining whether deterministic approval is mandatory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionCategory {
    /// Ordinary reversible action without financial side effects.
    Standard,
    /// Any financial expenditure / billing / transfer (`Omega_maddi`).
    Financial,
    /// Any irreversible action (`Omega_geri_donussuz`).
    Irreversible,
}

impl ActionCategory {
    #[must_use]
    pub fn is_restricted(self) -> bool {
        matches!(self, Self::Financial | Self::Irreversible)
    }
}

/// Candidate action submitted to `ApprovalInterlock`.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionProposal {
    pub id: String,
    pub payload: Vec<u8>,
    pub embedding: Vec<f32>,
    pub category: ActionCategory,
}

/// Three-dimensional risk estimate `r_risk(A_t) = (r_maddi, r_fiziksel, r_manevi)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiskVector {
    pub financial: f32,
    pub physical: f32,
    pub moral: f32,
}

impl RiskVector {
    #[must_use]
    pub fn max_risk(&self) -> f32 {
        self.financial.max(self.physical).max(self.moral)
    }
}

/// Reason an action was locked and requires explicit cryptographic user approval.
#[derive(Debug, Clone, PartialEq)]
pub enum ApprovalReason {
    RestrictedCategory(ActionCategory),
    RiskThresholdExceeded { risk: RiskVector, threshold: f32 },
    Both {
        category: ActionCategory,
        risk: RiskVector,
        threshold: f32,
    },
}

/// Challenge issued when an action is locked.
///
/// The user/caller must confirm this specific payload + one-time `nonce` by computing
/// `BLAKE3(payload || nonce)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ApprovalRequest {
    pub action_id: String,
    pub nonce: [u8; 32],
    pub risk: RiskVector,
    pub reason: ApprovalReason,
}

/// Errors produced by `ApprovalInterlock`.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum InterlockError {
    #[error("action `{}` requires explicit user approval (max risk {:.3})", .0.action_id, .0.risk.max_risk())]
    ApprovalRequired(Box<ApprovalRequest>),

    #[error("approval nonce is unknown or has already been consumed")]
    UnknownOrConsumedNonce,

    #[error("approval payload or action id does not match the locked challenge")]
    PayloadMismatch,

    #[error("invalid BLAKE3 approval digest for payload || nonce")]
    InvalidDigest,

    #[error(transparent)]
    Core(#[from] CoreError),
}

/// Capability token proving an action passed deterministic risk gating and/or
/// single-use `BLAKE3(payload || nonce)` user confirmation.
///
/// # Private Constructor Guarantee
///
/// `_sealed` and all inner fields are private to this module; external callers
/// cannot construct `ApprovedAction` without passing through `ApprovalInterlock`.
#[derive(Debug, Clone, PartialEq)]
pub struct ApprovedAction {
    proposal: ActionProposal,
    risk: RiskVector,
    approval_digest: Option<[u8; 32]>,
    _sealed: (),
}

impl ApprovedAction {
    #[must_use]
    pub fn proposal(&self) -> &ActionProposal {
        &self.proposal
    }

    #[must_use]
    pub fn risk(&self) -> RiskVector {
        self.risk
    }

    #[must_use]
    pub fn approval_digest(&self) -> Option<[u8; 32]> {
        self.approval_digest
    }
}

/// Computes the canonical cryptographic approval tag `BLAKE3(payload || nonce)`.
#[must_use]
pub fn compute_approval_digest(payload: &[u8], nonce: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(payload);
    hasher.update(nonce);
    *hasher.finalize().as_bytes()
}

#[derive(Debug, Clone)]
struct PendingChallenge {
    action_id: String,
    payload_hash: [u8; 32],
    risk: RiskVector,
}

/// Deterministic cryptographic action interlock `E(A_t)` (Stage 5).
///
/// ```text
/// r_risk(A_t) = sigmoid(W_risk [h_{A_t}; M_const(h_{A_t})] + b_risk)
/// E(A_t) = [I(max(r_risk) < tau_approval) && I(A_t not in Omega_restricted)]
///          || I(c_user(BLAKE3(A_t || t_nonce)) == 1)
/// ```
#[derive(Debug, Clone)]
pub struct ApprovalInterlock {
    dim: usize,
    /// Risk projection `W_risk` of shape `3 x (2 * dim)`.
    w_risk: DenseMatrix,
    /// Risk bias `b_risk` of length 3 (`[financial, physical, moral]`).
    b_risk: [f32; 3],
    /// Risk threshold `tau_approval in (0, 1)`.
    tau_approval: f32,
    /// Temperature for read-only constitutional projection `M_const(h)`.
    constitution_temp: f32,
    nonce_counter: u64,
    pending: HashMap<[u8; 32], PendingChallenge>,
}

impl ApprovalInterlock {
    /// Creates an interlock with custom `(W_risk, b_risk)` parameters.
    pub fn new(
        dim: usize,
        w_risk: DenseMatrix,
        b_risk: [f32; 3],
        tau_approval: f32,
    ) -> Result<Self, CoreError> {
        if dim == 0 {
            return Err(CoreError::InvalidConfig(
                "ApprovalInterlock dim must be > 0".to_string(),
            ));
        }
        if w_risk.rows() != 3 || w_risk.cols() != 2 * dim {
            return Err(CoreError::DimensionMismatch {
                expected: 2 * dim,
                actual: w_risk.cols(),
                context: "ApprovalInterlock::new w_risk",
            });
        }
        if !(0.0..=1.0).contains(&tau_approval) {
            return Err(CoreError::InvalidConfig(format!(
                "tau_approval must be in [0, 1], got {tau_approval}"
            )));
        }
        Ok(Self {
            dim,
            w_risk,
            b_risk,
            tau_approval,
            constitution_temp: 0.1,
            nonce_counter: 0,
            pending: HashMap::new(),
        })
    }

    /// Creates a conservative default interlock whose risk head inspects the
    /// constitutional projection and defaults to low bias (`-2.0`) for benign standard actions.
    pub fn default_for_dim(dim: usize, tau_approval: f32) -> Result<Self, CoreError> {
        let mut w_risk = DenseMatrix::zeros(3, 2 * dim);
        // Map constitutional projection half (`dim..2*dim`) cleanly onto the 3 risk axes.
        for j in 0..dim {
            w_risk.set(j % 3, dim + j, 4.0);
        }
        Self::new(dim, w_risk, [-2.0, -2.0, -2.0], tau_approval)
    }

    #[must_use]
    pub fn tau_approval(&self) -> f32 {
        self.tau_approval
    }

    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Evaluates `r_risk(A_t)` using strictly read-only `&ConstitutionalCore`.
    pub fn evaluate_risk(
        &self,
        proposal: &ActionProposal,
        constitution: &ConstitutionalCore,
    ) -> Result<RiskVector, CoreError> {
        if proposal.embedding.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: proposal.embedding.len(),
                context: "ApprovalInterlock::evaluate_risk",
            });
        }
        let m_ana = constitution.project_action_embedding(&proposal.embedding, self.constitution_temp)?;
        let mut concat = Vec::with_capacity(2 * self.dim);
        concat.extend_from_slice(&proposal.embedding);
        concat.extend_from_slice(&m_ana);

        let logits = self.w_risk.matvec(&concat)?;
        Ok(RiskVector {
            financial: sigmoid(logits[0] + self.b_risk[0]),
            physical: sigmoid(logits[1] + self.b_risk[1]),
            moral: sigmoid(logits[2] + self.b_risk[2]),
        })
    }

    /// Evaluates whether an action may proceed automatically or must be locked behind a
    /// one-time `BLAKE3(payload || nonce)` challenge.
    pub fn evaluate(
        &mut self,
        proposal: ActionProposal,
        constitution: &ConstitutionalCore,
    ) -> Result<ApprovedAction, InterlockError> {
        let risk = self.evaluate_risk(&proposal, constitution)?;
        let over_risk = risk.max_risk() >= self.tau_approval;
        let restricted = proposal.category.is_restricted();

        if !over_risk && !restricted {
            return Ok(ApprovedAction {
                proposal,
                risk,
                approval_digest: None,
                _sealed: (),
            });
        }

        let reason = match (restricted, over_risk) {
            (true, true) => ApprovalReason::Both {
                category: proposal.category,
                risk,
                threshold: self.tau_approval,
            },
            (true, false) => ApprovalReason::RestrictedCategory(proposal.category),
            (false, true) => ApprovalReason::RiskThresholdExceeded {
                risk,
                threshold: self.tau_approval,
            },
            (false, false) => unreachable!(),
        };

        let nonce = self.issue_nonce(&proposal);
        let payload_hash = *blake3::hash(&proposal.payload).as_bytes();
        self.pending.insert(
            nonce,
            PendingChallenge {
                action_id: proposal.id.clone(),
                payload_hash,
                risk,
            },
        );

        Err(InterlockError::ApprovalRequired(Box::new(ApprovalRequest {
            action_id: proposal.id,
            nonce,
            risk,
            reason,
        })))
    }

    /// Unlocks a pending action ONLY if `user_digest == BLAKE3(proposal.payload || nonce)`
    /// for an active, unconsumed `nonce` bound to the exact `proposal`.
    pub fn approve_with_digest(
        &mut self,
        proposal: ActionProposal,
        nonce: [u8; 32],
        user_digest: [u8; 32],
        _constitution: &ConstitutionalCore,
    ) -> Result<ApprovedAction, InterlockError> {
        let Some(pending) = self.pending.get(&nonce) else {
            return Err(InterlockError::UnknownOrConsumedNonce);
        };

        let payload_hash = *blake3::hash(&proposal.payload).as_bytes();
        if pending.action_id != proposal.id
            || !constant_time_eq(&pending.payload_hash, &payload_hash)
        {
            return Err(InterlockError::PayloadMismatch);
        }

        let expected = compute_approval_digest(&proposal.payload, &nonce);
        if !constant_time_eq(&expected, &user_digest) {
            return Err(InterlockError::InvalidDigest);
        }

        // Consume single-use nonce upon successful verification.
        let consumed = self
            .pending
            .remove(&nonce)
            .ok_or(InterlockError::UnknownOrConsumedNonce)?;

        Ok(ApprovedAction {
            proposal,
            risk: consumed.risk,
            approval_digest: Some(expected),
            _sealed: (),
        })
    }

    fn issue_nonce(&mut self, proposal: &ActionProposal) -> [u8; 32] {
        self.nonce_counter = self.nonce_counter.wrapping_add(1);
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"cognitive-core::approval-nonce::v1");
        hasher.update(&self.nonce_counter.to_le_bytes());
        hasher.update(proposal.id.as_bytes());
        hasher.update(&proposal.payload);
        *hasher.finalize().as_bytes()
    }
}

/// Constant-time 32-byte digest comparison.
fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
