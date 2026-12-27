//! Multimodal perception encoders, self-voice echo suppression, agglutinative turn-taking
//! estimation, and a trainable latent-space `RuleOperator` (`Phi_theta`) for `cognitive-core`.

pub mod encoders;
pub mod syntax;
pub mod trainable_phi;

pub use encoders::{
    AudioFrameAnalysis, AudioFrameEncoder, EchoTracker, TextHashEncoder, VisionFrameEncoder,
};
pub use syntax::{SyntacticEstimator, SyntaxEstimate};
pub use trainable_phi::TrainableRuleOperator;
