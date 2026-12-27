//! Configuration presets for `CognitiveLm` across proof (`tiny_test`), edge (`consider_nano`),
//! and scaled (`consider_small`) parameter regimes.

use serde::{Deserialize, Serialize};

use cognitive_codec::FSQ_VOCAB_SIZE;

/// Complete hyperparameter configuration for `CognitiveLm`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CognitiveLmConfig {
    /// Text MorphBPE vocabulary size (default `32_768` for multilingual TR+EN primary).
    pub vocab_size: usize,
    /// Discrete vocabulary size per RFSQ audio codebook stage (default `1000`).
    pub audio_vocab_size: usize,
    /// Number of parallel RFSQ audio codebook stages (`K`, default `4`).
    pub num_audio_codebooks: usize,
    /// Hidden model dimensionality (`d_model`).
    pub d_model: usize,
    /// Number of stacked `CognitiveBlock` layers (`L`).
    pub num_layers: usize,
    /// Number of attention heads (`H`, must divide `d_model` with even `head_dim`).
    pub num_heads: usize,
    /// SwiGLU feed-forward intermediate dimensionality.
    pub ffn_dim: usize,
    /// Number of Sinkhorn-Knopp mHC parallel residual streams (`M`, spec default `4`).
    pub mhc_streams: usize,
    /// Depth head hidden dimensionality for sequential RFSQ acoustic prediction.
    pub depth_dim: usize,
    /// Maximum 80 ms sequence length supported by the static TMRoPE cache.
    pub max_seq_len: usize,
}

impl CognitiveLmConfig {
    /// Compact proof-of-concept multilingual Omni-LLM (~25M–35M params) trainable on a single
    /// 24 GB GPU (e.g. RX 7900 XTX) in hours.
    #[must_use]
    pub fn consider_nano() -> Self {
        Self {
            vocab_size: 32_768,
            audio_vocab_size: FSQ_VOCAB_SIZE,
            num_audio_codebooks: 4,
            d_model: 384,
            num_layers: 6,
            num_heads: 6,
            ffn_dim: 1024,
            mhc_streams: 4,
            depth_dim: 256,
            max_seq_len: 1024,
        }
    }

    /// Scaled multilingual Omni-LLM (~150M+ params) for broad general knowledge and fluent speech.
    #[must_use]
    pub fn consider_small() -> Self {
        Self {
            vocab_size: 32_768,
            audio_vocab_size: FSQ_VOCAB_SIZE,
            num_audio_codebooks: 8,
            d_model: 768,
            num_layers: 12,
            num_heads: 12,
            ffn_dim: 2048,
            mhc_streams: 4,
            depth_dim: 384,
            max_seq_len: 2048,
        }
    }

    /// Fast unit/integration test configuration verifying exact architecture & convergence.
    #[must_use]
    pub fn tiny_test(vocab_size: usize) -> Self {
        Self {
            vocab_size: vocab_size.max(32),
            audio_vocab_size: FSQ_VOCAB_SIZE,
            num_audio_codebooks: 4,
            d_model: 64,
            num_layers: 2,
            num_heads: 4,
            ffn_dim: 128,
            mhc_streams: 4,
            depth_dim: 48,
            max_seq_len: 128,
        }
    }
}
