//! Multilingual 32K Byte-Level `MorphBPE` tokenizer for the `consider` Omni-LLM core.
//!
//! Implements training-time morphological merge constraints (MorphBPE, ACL Findings 2026)
//! tuned for agglutinative/fusional languages (primary: Turkish & English; extensible to
//! Russian, Korean, Chinese, French, Arabic, and all UTF-8 scripts) with zero runtime
//! morphological overhead and 100% lossless byte-level fallback (zero `<UNK>`).

pub mod bpe;
pub mod morph;

pub use bpe::{
    MorphBpeConfig, MorphBpeTokenizer, MorphMetrics, SpecialToken, SpecialTokens, Tokenizer,
};
pub use morph::split_morpheme_boundaries;
