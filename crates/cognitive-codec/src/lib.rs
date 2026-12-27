//! Language-agnostic 80 ms (12.5 Hz) native neural audio codec (`RfsqAudioCodec`)
//! built on `burn` + `cubecl` (portable across Vulkan/CUDA/ROCm/Metal/CPU) with
//! hardware-agnostic `SafeTensors` + `BLAKE3` checkpoint export/import.
//!
//! Replaces classical codebook-collapse-prone RVQ with **Robust Residual Finite Scalar
//! Quantization (RFSQ)**: pure static-shape `tanh + round + scale` ops that run natively
//! on every GPU, TPU, and NPU with zero codebook collapse.

pub mod codec;
pub mod rfsq;
pub mod safetensors_io;

pub use codec::{
    AudioCodecConfig, CodecForwardOutput, RfsqAudioCodec, multi_scale_stft_loss,
    reconstruction_loss,
};
pub use rfsq::{FSQ_DIM, FSQ_LEVELS, FSQ_VOCAB_SIZE, RfsqOutput, RfsqQuantizer};
pub use safetensors_io::{load_codec_safetensors, save_codec_safetensors};
