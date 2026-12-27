//! Real-time hardware media capture, lock-free 80 ms resampling, and pluggable neural
//! codec adapters (e.g., Mimi / ViT projection layers) feeding `cognitive-runtime`.

pub mod capture;
pub mod codecs;
pub mod resampler;

pub use capture::{AudioDeviceInfo, LiveMicCapture, list_input_devices};
pub use codecs::{
    AudioCodec, DefaultAudioCodec, DefaultVisionCodec, LinearNeuralAdapter, VisionCodec,
};
pub use resampler::LinearMonoResampler;
