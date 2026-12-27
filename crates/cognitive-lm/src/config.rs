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

    /// Medium-scale multilingual Omni-LLM (~450M params) trainable with gradient accumulation
    /// on a 24 GB workstation GPU (e.g. RX 7900 XTX) or multi-GPU cluster.
    #[must_use]
    pub fn consider_medium() -> Self {
        Self {
            vocab_size: 32_768,
            audio_vocab_size: FSQ_VOCAB_SIZE,
            num_audio_codebooks: 8,
            d_model: 1024,
            num_layers: 20,
            num_heads: 16,
            ffn_dim: 3072,
            mhc_streams: 4,
            depth_dim: 512,
            max_seq_len: 4096,
        }
    }

    /// Production entry-tier Omni-LLM (`~1.00B` params, `d_model=1536`, `L=26`, `H=24`,
    /// `ffn_dim=4096`, `max_seq_len=4096`): the designated `Small (1B)` high-reasoning
    /// English-first baseline trainable on a 24 GB GPU with BF16 + gradient checkpointing.
    #[must_use]
    pub fn consider_1b() -> Self {
        Self {
            vocab_size: 32_768,
            audio_vocab_size: FSQ_VOCAB_SIZE,
            num_audio_codebooks: 8,
            d_model: 1536,
            num_layers: 26,
            num_heads: 24,
            ffn_dim: 4096,
            mhc_streams: 4,
            depth_dim: 512,
            max_seq_len: 4096,
        }
    }

    /// Base-scale multilingual Omni-LLM (~1.2B params) with no architectural ceiling —
    /// any custom `(d_model, num_layers, num_heads, ffn_dim)` scales identically.
    #[must_use]
    pub fn consider_base() -> Self {
        Self {
            vocab_size: 32_768,
            audio_vocab_size: FSQ_VOCAB_SIZE,
            num_audio_codebooks: 8,
            d_model: 1536,
            num_layers: 28,
            num_heads: 24,
            ffn_dim: 4608,
            mhc_streams: 4,
            depth_dim: 512,
            max_seq_len: 4096,
        }
    }

    /// Estimates total trainable parameter count for capacity planning across GPUs/clusters.
    #[must_use]
    pub fn estimate_params(&self) -> usize {
        let d = self.d_model;
        let k = self.num_audio_codebooks;
        let emb = self.vocab_size * d + 2 * k * self.audio_vocab_size * d;
        // Per CognitiveBlock: Q,K,V,O (4*d^2) + CMS proj+gate (2*d^2) + SwiGLU (3*d*ffn)
        let per_layer = 6 * d * d + 3 * d * self.ffn_dim + 2 * d;
        let lm_head = d * self.vocab_size;
        let depth = (2 * d * self.depth_dim)
            + k * (self.audio_vocab_size * self.depth_dim
                + self.depth_dim * self.depth_dim
                + self.depth_dim * self.audio_vocab_size);
        let duplex = d * 3 + 3;
        emb + self.num_layers * per_layer + d + lm_head + depth + duplex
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

#[cfg(test)]
mod tests {
    use super::CognitiveLmConfig;

    #[test]
    fn consider_1b_small_preset_targets_one_billion_params() {
        let cfg = CognitiveLmConfig::consider_1b();
        let params = cfg.estimate_params();
        assert!(
            (950_000_000..=1_050_000_000).contains(&params),
            "consider_1b expected ~1B params, got {params}"
        );
        assert_eq!(cfg.d_model % cfg.num_heads, 0);
        assert_eq!((cfg.d_model / cfg.num_heads) % 2, 0);
    }
}
