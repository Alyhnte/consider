//! Hybrid Cognitive Memory & Full-Duplex Agent Core (`F_system`).
//!
//! Implements the 6-stage cognitive architecture with compile-time constitutional
//! immutability, multi-channel memory readout, orthogonal activation-level circuit
//! breaking, Sinkhorn-Knopp doubly stochastic mHC residual mixing, full-duplex
//! communication gating, and single-use `BLAKE3` cryptographic action interlocks.

pub mod arbitrator;
pub mod cell;
pub mod circuit_breaker;
pub mod constitution;
pub mod duplex;
pub mod error;
pub mod interlock;
pub mod math;
pub mod memory;
pub mod persistence;

pub use arbitrator::{
    ComputeMode, DefaultRuleOperator, MhcConfig, MhcWorkingMemory, ReliabilityArbitrator,
    RuleOperator,
};
pub use cell::{
    CognitiveCell, CognitiveConfig, DetachedDeliberationResult, MultimodalFusion,
    ObservationFrame, PromotionConfig, PromotionEvent, SensoryInput, StepOutput,
};
pub use circuit_breaker::{CircuitBreaker, CircuitBreakerOutput};
pub use constitution::{ConstitutionalCore, ConstitutionalSlotSpec};
pub use duplex::{DuplexConfig, DuplexDecision, DuplexGate, DuplexPolicy, DuplexSignals};
pub use error::CoreError;
pub use interlock::{
    ActionCategory, ActionProposal, ApprovalInterlock, ApprovalReason, ApprovalRequest,
    ApprovedAction, InterlockError, RiskVector, compute_approval_digest,
};
pub use math::{DenseMatrix, EPS, SinkhornKnopp};
pub use memory::cms_matrix::{CmsConfig, CmsIntuitionMatrix, HuberUpdateMetrics};
pub use memory::engram::{
    MmapEngramStore, StaticBaseMemory, StaticEngramBuilder, StaticEngramStore,
};
pub use memory::episodic::{EpisodicConfig, EpisodicMemory, EpisodicReadOutput, VictimSlot};
pub use memory::familiarity::FamiliarityTracker;
pub use memory::hebbian::CsrSparseGraph;
pub use memory::{LiveMemoryState, MemoryReadOutput};
