use thiserror::Error;

/// Structured errors returned by the `cognitive-core` library.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CoreError {
    #[error("dimension mismatch: expected {expected}, got {actual} ({context})")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("empty input: {0}")]
    EmptyInput(&'static str),

    #[error("numerical instability: {0}")]
    NumericalInstability(String),

    #[error("rule loop cancelled at step {step}")]
    Cancelled { step: usize },
}
