//! Real-time 80 ms (`12.5 Hz`) stateful KV-cache + `INT8` inference engine and
//! full-duplex voice/text session for `consider`.
//!
//! Bridges trained `SafeTensors` checkpoints (`MorphBPE` + `RfsqAudioCodec` + `CognitiveLm`)
//! directly into live microphone/speaker I/O and `CognitiveCell` constitutional safety gating
//! with zero external LLM, STT, or TTS wrappers.

pub mod agent;
pub mod async_vision;
pub mod codec_engine;
pub mod kv_cache;
pub mod lm_engine;
pub mod quant;
pub mod session;
pub mod v10_engine;
pub mod vision_engine;

pub use agent::{AgentActionView, parse_action_intent};
pub use async_vision::{AsyncVisionStats, AsyncVisionWorker};
pub use codec_engine::StreamingCodecEngine;
pub use kv_cache::{LayerKvCache, OmniKvCache};
pub use lm_engine::{LmTickOutput, OmniLmEngine, SamplingConfig};
pub use quant::{EmbeddingTable, LinearLayer, QuantMode, QuantStats, WeightMatrix};
pub use session::{
    COGNITIVE_TICK_BUDGET_US, FullDuplexVoiceSession, VoiceTickOutput, default_safety_constitution,
};
pub use v10_engine::{ConsiderV10Engine, V10KvCache, V10StepOutput};
pub use vision_engine::{StreamingVisionEngine, VisionTickOutput};
