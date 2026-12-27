//! Real-time hardware media capture, lock-free 80 ms resampling, and pluggable neural
//! codec adapters (e.g., Mimi / ViT projection layers) feeding `cognitive-runtime`.

pub mod capture;
pub mod codecs;
pub mod playback;
pub mod resampler;
pub mod screen;
pub mod video;

pub use capture::{AudioDeviceInfo, LiveMicCapture, list_input_devices};
pub use codecs::{
    AudioCodec, DefaultAudioCodec, DefaultVisionCodec, LinearNeuralAdapter, VisionCodec,
};
pub use playback::{
    AudioOutputDeviceInfo, CueKind, LiveSpeakerPlayback, list_output_devices, synthesize_cue_16k,
    upsample_mono_from_16k,
};
pub use resampler::LinearMonoResampler;
pub use screen::{
    LiveScreenCapture, MonitorInfo, RawVideoFrame, SyntheticCameraSource,
    capture_primary_screen_once, list_monitors,
};
pub use video::{DecodedVideoFrame, VideoFileStream, VideoProbeInfo, probe_video};
