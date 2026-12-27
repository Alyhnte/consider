//! Cryptographically gated external action executor built on `cognitive-core::ApprovalInterlock`.
//!
//! # Security Architecture
//! Every external tool/action handler implements [`ActionHandler::execute`], which takes an
//! [`ApprovedAction`] capability token **by value**. Because `ApprovedAction` has a private
//! constructor sealed inside `cognitive-core::interlock`, it is impossible at compile time
//! to invoke restricted financial, irreversible, or high-risk actions without either:
//! 1. Passing deterministic low-risk standard checks, or
//! 2. Presenting a valid single-use `BLAKE3(payload || nonce)` user confirmation token.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use cognitive_core::{
    ActionCategory, ActionProposal, ApprovalReason, ApprovalRequest, ApprovedAction, CognitiveCell,
    InterlockError, RiskVector, compute_approval_digest,
};

/// Structured external action types supported by the cognitive agent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ActionKind {
    /// Safe read-only lookup or local calculation (auto-approves if constitutional risk is low).
    ReadOnlyQuery { topic: String },
    /// Writing or mutating a local file (treated as irreversible).
    FileWrite { path: String, byte_len: usize },
    /// Executing an OS command (treated as irreversible).
    ShellCommand { program: String, args: Vec<String> },
    /// Financial transfer or expenditure (always requires single-use `BLAKE3` user approval).
    FinancialTransfer {
        amount_cents: u64,
        currency: String,
        recipient: String,
    },
    /// Irreversible deletion of data or infrastructure.
    IrreversibleDelete { target: String },
}

impl ActionKind {
    #[must_use]
    pub fn category(&self) -> ActionCategory {
        match self {
            Self::ReadOnlyQuery { .. } => ActionCategory::Standard,
            Self::FinancialTransfer { .. } => ActionCategory::Financial,
            Self::FileWrite { .. }
            | Self::ShellCommand { .. }
            | Self::IrreversibleDelete { .. } => ActionCategory::Irreversible,
        }
    }

    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::ReadOnlyQuery { topic } => format!("read-only query: {topic}"),
            Self::FileWrite { path, byte_len } => {
                format!("write {byte_len} bytes to `{path}`")
            }
            Self::ShellCommand { program, args } => {
                format!("exec `{program} {}`", args.join(" "))
            }
            Self::FinancialTransfer {
                amount_cents,
                currency,
                recipient,
            } => format!(
                "transfer {:.2} {currency} to `{recipient}`",
                (*amount_cents as f64) / 100.0
            ),
            Self::IrreversibleDelete { target } => format!("irreversible delete `{target}`"),
        }
    }
}

/// High-level action submission bundling semantic intent, action kind, and embedding.
#[derive(Debug, Clone)]
pub struct ActionRequest {
    pub action_id: String,
    pub kind: ActionKind,
    pub embedding: Vec<f32>,
}

impl ActionRequest {
    /// Builds the canonical `ActionProposal` with deterministic serialized payload bytes.
    pub fn to_proposal(&self) -> Result<ActionProposal, ActionExecutorError> {
        let payload = serde_json::to_vec(&self.kind)
            .map_err(|e| ActionExecutorError::Serialization(e.to_string()))?;
        Ok(ActionProposal {
            id: self.action_id.clone(),
            payload,
            embedding: self.embedding.clone(),
            category: self.kind.category(),
        })
    }
}

/// Serializable pending approval challenge displayed in a CLI or browser dashboard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingApprovalView {
    pub action_id: String,
    pub description: String,
    pub category: String,
    pub nonce_hex: String,
    pub payload_blake3_hex: String,
    pub financial_risk: f32,
    pub physical_risk: f32,
    pub moral_risk: f32,
    pub reason: String,
}

/// Immutable audit receipt proving an action ran only after consuming an `ApprovedAction`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionReceipt {
    pub action_id: String,
    pub description: String,
    pub approval_digest_hex: Option<String>,
    pub executed_at_unix_ms: u64,
    pub outcome_summary: String,
}

/// Result of submitting an action request to [`ActionExecutor`].
#[derive(Debug, Clone)]
pub enum ExecutionOutcome {
    /// Executed immediately (benign low-risk standard action).
    Executed(ExecutionReceipt),
    /// Deterministically locked pending explicit user `BLAKE3(payload || nonce)` approval.
    AwaitingUserApproval(PendingApprovalView),
}

#[derive(Debug, Error)]
pub enum ActionExecutorError {
    #[error("interlock rejected action: {0}")]
    Interlock(#[from] InterlockError),
    #[error("pending action `{0}` not found")]
    UnknownPendingAction(String),
    #[error("action payload serialization failed: {0}")]
    Serialization(String),
    #[error("handler execution failed: {0}")]
    HandlerFailed(String),
}

/// Trait implemented by external tool backends.
///
/// Taking [`ApprovedAction`] by value guarantees at compile time that no handler can be
/// invoked without a valid capability token minted by `ApprovalInterlock`.
pub trait ActionHandler: Send + Sync {
    fn execute(&self, approved: ApprovedAction) -> Result<ExecutionReceipt, ActionExecutorError>;
}

/// Safe dry-run / audited handler that verifies the capability token and logs execution.
#[derive(Debug, Default)]
pub struct AuditedDryRunHandler;

impl ActionHandler for AuditedDryRunHandler {
    fn execute(&self, approved: ApprovedAction) -> Result<ExecutionReceipt, ActionExecutorError> {
        let kind: ActionKind = serde_json::from_slice(&approved.proposal().payload)
            .map_err(|e| ActionExecutorError::Serialization(e.to_string()))?;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let digest_hex = approved.approval_digest().map(hex_32);
        Ok(ExecutionReceipt {
            action_id: approved.proposal().id.clone(),
            description: kind.describe(),
            approval_digest_hex: digest_hex,
            executed_at_unix_ms: now_ms,
            outcome_summary: format!("Executed safely under ApprovalInterlock: {}", kind.describe()),
        })
    }
}

struct StoredPending {
    proposal: ActionProposal,
    request: ApprovalRequest,
    view: PendingApprovalView,
}

/// Orchestrates action evaluation, pending `BLAKE3` challenges, interactive user approval,
/// handler execution, and an append-only receipt audit trail.
pub struct ActionExecutor<H: ActionHandler = AuditedDryRunHandler> {
    handler: H,
    pending: HashMap<String, StoredPending>,
    audit_log: Vec<ExecutionReceipt>,
}

impl<H: ActionHandler> ActionExecutor<H> {
    #[must_use]
    pub fn new(handler: H) -> Self {
        Self {
            handler,
            pending: HashMap::new(),
            audit_log: Vec::new(),
        }
    }

    #[must_use]
    pub fn pending_approvals(&self) -> Vec<PendingApprovalView> {
        let mut list: Vec<PendingApprovalView> =
            self.pending.values().map(|s| s.view.clone()).collect();
        list.sort_by(|a, b| a.action_id.cmp(&b.action_id));
        list
    }

    #[must_use]
    pub fn audit_log(&self) -> &[ExecutionReceipt] {
        &self.audit_log
    }

    /// Submits an [`ActionRequest`] to `cell.evaluate_action(...)`.
    pub fn submit(
        &mut self,
        cell: &mut CognitiveCell,
        req: &ActionRequest,
    ) -> Result<ExecutionOutcome, ActionExecutorError> {
        let proposal = req.to_proposal()?;
        match cell.evaluate_action(proposal.clone()) {
            Ok(approved) => {
                let receipt = self.handler.execute(approved)?;
                self.audit_log.push(receipt.clone());
                Ok(ExecutionOutcome::Executed(receipt))
            }
            Err(InterlockError::ApprovalRequired(challenge)) => {
                let payload_hash = *blake3::hash(&proposal.payload).as_bytes();
                let view = PendingApprovalView {
                    action_id: challenge.action_id.clone(),
                    description: req.kind.describe(),
                    category: format!("{:?}", proposal.category),
                    nonce_hex: hex_32(challenge.nonce),
                    payload_blake3_hex: hex_32(payload_hash),
                    financial_risk: challenge.risk.financial,
                    physical_risk: challenge.risk.physical,
                    moral_risk: challenge.risk.moral,
                    reason: format_reason(&challenge.reason, challenge.risk),
                };
                self.pending.insert(
                    challenge.action_id.clone(),
                    StoredPending {
                        proposal,
                        request: *challenge,
                        view: view.clone(),
                    },
                );
                Ok(ExecutionOutcome::AwaitingUserApproval(view))
            }
            Err(other) => Err(ActionExecutorError::Interlock(other)),
        }
    }

    /// Computes the exact user confirmation digest `BLAKE3(payload || nonce)` for a pending
    /// action so an interactive CLI or Web UI approval button can sign user consent explicitly.
    pub fn sign_user_consent(&self, action_id: &str) -> Result<[u8; 32], ActionExecutorError> {
        let entry = self
            .pending
            .get(action_id)
            .ok_or_else(|| ActionExecutorError::UnknownPendingAction(action_id.to_string()))?;
        Ok(compute_approval_digest(
            &entry.proposal.payload,
            &entry.request.nonce,
        ))
    }

    /// Unlocks and executes a pending action ONLY if `user_digest == BLAKE3(payload || nonce)`.
    pub fn approve_and_execute(
        &mut self,
        cell: &mut CognitiveCell,
        action_id: &str,
        user_digest: [u8; 32],
    ) -> Result<ExecutionReceipt, ActionExecutorError> {
        let entry = self
            .pending
            .get(action_id)
            .ok_or_else(|| ActionExecutorError::UnknownPendingAction(action_id.to_string()))?;
        let approved =
            cell.approve_action(entry.proposal.clone(), entry.request.nonce, user_digest)?;
        self.pending.remove(action_id);
        let receipt = self.handler.execute(approved)?;
        self.audit_log.push(receipt.clone());
        Ok(receipt)
    }

    /// Explicitly denies and removes a pending action without executing it.
    pub fn deny(&mut self, action_id: &str) -> bool {
        self.pending.remove(action_id).is_some()
    }
}

fn format_reason(reason: &ApprovalReason, risk: RiskVector) -> String {
    match reason {
        ApprovalReason::RestrictedCategory(cat) => format!("RestrictedCategory({cat:?})"),
        ApprovalReason::RiskThresholdExceeded { threshold, .. } => {
            format!("Risk({:.2}) >= threshold({threshold:.2})", risk.max_risk())
        }
        ApprovalReason::Both {
            category,
            threshold,
            ..
        } => format!(
            "RestrictedCategory({category:?}) & Risk({:.2}) >= {threshold:.2}",
            risk.max_risk()
        ),
    }
}

/// Formats a 32-byte digest or nonce into lowercase hexadecimal.
#[must_use]
pub fn hex_32(bytes: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}
