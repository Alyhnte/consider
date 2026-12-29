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
pub mod v10;
pub mod v10_io;

pub use config::CognitiveLmConfig;
pub use layers::{CognitiveBlock, RmsNorm, SinkhornMhcMixer, apply_tmrope};
pub use model::{
    CognitiveLm, OmniForwardOutput, OmniInferenceOutput, OmniLossOutput, omni_training_loss,
};
pub use safetensors_io::{load_lm_safetensors, save_lm_safetensors};
pub use v10::{
    ConsiderV10Block, ConsiderV10Config, ConsiderV10Lm, DeltaAttnResMixer, MtpSwiGluHead,
    V10ForwardOutput, V10LossOutput, apply_rope_theta, build_doc_masks, kl_anchored_polish_loss,
    sapo_rlvr_loss, sft_masked_ce_loss, v10_pretrain_loss,
};
pub use v10_io::{load_v10_safetensors, save_v10_safetensors};
