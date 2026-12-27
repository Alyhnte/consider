//! Real-time 80 ms full-duplex media ring buffers (`rtrb`) and non-blocking async cognitive clock.

pub mod engine;
pub mod ring;

pub use engine::{DuplexRuntime, RuntimeConfig, TickTelemetry};
pub use ring::{
    AudioFrame, DrainedSensory, SensoryDrain, SensoryIngress, TextFrame, VideoFrame,
    create_sensory_channels,
};
