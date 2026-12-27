#![recursion_limit = "256"]
//! Static-shape Foveated Dual-Stream & Temporal-Delta-Cached Vision Patch Encoder
//! (`cognitive-vision`) for the 3-modality `consider` Omni-LLM core.
//!
//! Combines:
//! - `FoveatedDualStreamPreprocessor` (Global whole-frame context + 1:1 high-res motion/cursor Fovea crop)
//! - `TemporalDeltaPatchCache` (STC-Cacher / StreamingTOM static background patch reuse)
//! - `ConsiderVisionEncoder` (2×2 PixelUnshuffle spatial merging + 2D-RoPE dual-stream blocks +
//!   proactive salience head + `SafeTensors`/`BLAKE3` portability across Vulkan/CUDA/ROCm/Metal/CPU/NPU)

pub mod delta_cache;
pub mod encoder;
pub mod fovea;
pub mod safetensors_io;

pub use delta_cache::{DeltaCacheStats, TemporalDeltaPatchCache, extract_chw_patches};
pub use encoder::{
    ConsiderVisionEncoder, VisionBlock, VisionEncoderConfig, VisionForwardOutput, VisionRmsNorm,
    apply_2d_rope, vision_training_loss,
};
pub use fovea::{
    FoveaConfig, FoveatedDualStreamPreprocessor, FoveatedFrame, apply_unsharp_mask_chw,
    compute_laplacian_sharpness, compute_psnr_db, extract_native_crop_chw, resample_chw_to_wh,
};
pub use safetensors_io::{VISION_BLAKE3_DOMAIN, load_vision_safetensors, save_vision_safetensors};
