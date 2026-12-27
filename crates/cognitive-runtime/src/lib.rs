//! Real-time 80 ms full-duplex media ring buffers (`rtrb`) and non-blocking async cognitive clock.

pub mod engine;
pub mod ring;
pub mod session;

pub use engine::{DuplexRuntime, RuntimeConfig, TickTelemetry};
pub use ring::{
    AudioFrame, DrainedSensory, SensoryDrain, SensoryIngress, TextFrame, VideoFrame,
    create_sensory_channels,
};
pub use session::{
    SessionCheckpointInfo, SleepConsolidationReport, restore_session, run_sleep_consolidation,
    save_session,
};
