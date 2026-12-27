//! Native Multilingual Full-Duplex Omni-LLM Backbone (`consider-nano` / `consider-small`).
//!
//! Built directly on top of the `consider` cognitive architecture with zero external LLM,
//! STT, or TTS wrappers:
//! - **Unified 80 ms (12.5 Hz) Multi-Stream Inputs:** Parallel MorphBPE text tokens, user RFSQ
//!   audio tokens (native STT input), and agent RFSQ self-voice trace tokens (`z_{t-1}^{self}`).
//! - **Static-Shape AI-Chip Compatible Backbone:** Stacked `CognitiveBlock` layers with
//!   `RMSNorm`, `TMRoPE` (Time-Aligned Multimodal RoPE), Huber-gated CMS intuition mixing,
//!   differentiable Sinkhorn-Knopp `M`-stream mHC residual mixing, and SwiGLU FFN.
//! - **Native Multi-Stream Output Heads:**
//!   1. Inner Monologue / Text Head (`vocab_size`)
//!   2. Acoustic Depth Head (`K` RFSQ stages -> direct 80 ms PCM via `cognitive-codec`)
//!   3. Learned Multilingual Turn-Taking Head (`MM-When2Speak`: `psi_end`, `psi_cue`, `emergency`)
//! - **Universal Portability:** Generic over `burn::prelude::Backend` (Vulkan/CUDA/ROCm/Metal/CPU)
//!   with framework-agnostic `SafeTensors` + `config.json` + `BLAKE3` checkpoints.

pub mod config;
pub mod layers;
pub mod model;
pub mod safetensors_io;

pub use config::CognitiveLmConfig;
pub use layers::{CognitiveBlock, RmsNorm, SinkhornMhcMixer, apply_tmrope};
pub use model::{
    CognitiveLm, OmniForwardOutput, OmniInferenceOutput, OmniLossOutput, omni_training_loss,
};
pub use safetensors_io::{load_lm_safetensors, save_lm_safetensors};
