//! Non-blocking background worker (`AsyncVisionWorker`) decoupling `HD 256x256` / `UHD 384x384`
//! `StreamingVisionEngine` inference from the strict 80 ms full-duplex audio/voice clock.
//!
//! # Real-Time Design
//! - Latest-frame-only 1-slot inbox (`Mutex<Option<VisionJob>> + Condvar`): submitting a new
//!   frame overwrites any unstarted stale frame so visual latency never accumulates backlog.
//! - Non-blocking result mailbox (`Mutex<Option<VisionTickOutput>>`): the 80 ms voice loop
//!   polls the freshest completed visual embedding in `< 1 us` with **zero audio stall**.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::vision_engine::{StreamingVisionEngine, VisionTickOutput};

enum PixelFormat {
    Rgba,
    Rgb,
}

struct VisionJob {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
    format: PixelFormat,
    explicit_focus: Option<[f32; 2]>,
}

struct SharedWorkerState {
    inbox: Mutex<Option<VisionJob>>,
    wake: Condvar,
    latest_output: Mutex<Option<VisionTickOutput>>,
    stop: AtomicBool,
    reset_requested: AtomicBool,
    frames_submitted: AtomicU64,
    frames_encoded: AtomicU64,
    frames_dropped_stale: AtomicU64,
}

/// Snapshot of `AsyncVisionWorker` throughput and backpressure telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct AsyncVisionStats {
    pub frames_submitted: u64,
    pub frames_encoded: u64,
    pub frames_dropped_stale: u64,
}

/// Non-blocking background thread running `StreamingVisionEngine` asynchronously at 3–12 FPS
/// so even CPU-bound `HD 256x256` / `UHD 384x384` encoders never stall the 80 ms audio clock.
pub struct AsyncVisionWorker {
    shared: Arc<SharedWorkerState>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncVisionWorker {
    /// Spawns a dedicated OS thread owning `engine` for zero-stall asynchronous visual encoding.
    #[must_use]
    pub fn spawn(mut engine: StreamingVisionEngine) -> Self {
        let shared = Arc::new(SharedWorkerState {
            inbox: Mutex::new(None),
            wake: Condvar::new(),
            latest_output: Mutex::new(None),
            stop: AtomicBool::new(false),
            reset_requested: AtomicBool::new(false),
            frames_submitted: AtomicU64::new(0),
            frames_encoded: AtomicU64::new(0),
            frames_dropped_stale: AtomicU64::new(0),
        });
        let worker_shared = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name("consider-async-vision".into())
            .spawn(move || {
                loop {
                    let job = {
                        let mut guard = match worker_shared.inbox.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        while guard.is_none() && !worker_shared.stop.load(Ordering::Acquire) {
                            guard = match worker_shared.wake.wait(guard) {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                        }
                        if worker_shared.stop.load(Ordering::Acquire) {
                            break;
                        }
                        guard.take()
                    };

                    if worker_shared.reset_requested.swap(false, Ordering::AcqRel) {
                        engine.reset_temporal_state();
                    }

                    let Some(job) = job else {
                        continue;
                    };

                    let res = match job.format {
                        PixelFormat::Rgba => engine.encode_rgba_frame(
                            job.width,
                            job.height,
                            &job.pixels,
                            job.explicit_focus,
                        ),
                        PixelFormat::Rgb => engine.encode_rgb_frame(
                            job.width,
                            job.height,
                            &job.pixels,
                            job.explicit_focus,
                        ),
                    };

                    if let Ok(out) = res {
                        worker_shared.frames_encoded.fetch_add(1, Ordering::Relaxed);
                        if let Ok(mut latest) = worker_shared.latest_output.lock() {
                            *latest = Some(out);
                        }
                    }
                }
            })
            .expect("failed to spawn consider-async-vision worker thread");

        Self {
            shared,
            handle: Some(handle),
        }
    }

    /// Submits an RGBA8 frame without blocking; overwrites any unstarted stale frame.
    pub fn submit_rgba(
        &self,
        width: usize,
        height: usize,
        rgba: &[u8],
        explicit_focus: Option<[f32; 2]>,
    ) {
        self.submit_job(VisionJob {
            width,
            height,
            pixels: rgba.to_vec(),
            format: PixelFormat::Rgba,
            explicit_focus,
        });
    }

    /// Submits an RGB24 frame without blocking; overwrites any unstarted stale frame.
    pub fn submit_rgb(
        &self,
        width: usize,
        height: usize,
        rgb: &[u8],
        explicit_focus: Option<[f32; 2]>,
    ) {
        self.submit_job(VisionJob {
            width,
            height,
            pixels: rgb.to_vec(),
            format: PixelFormat::Rgb,
            explicit_focus,
        });
    }

    fn submit_job(&self, job: VisionJob) {
        self.shared.frames_submitted.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut guard) = self.shared.inbox.lock() {
            if guard.is_some() {
                self.shared
                    .frames_dropped_stale
                    .fetch_add(1, Ordering::Relaxed);
            }
            *guard = Some(job);
            self.shared.wake.notify_one();
        }
    }

    /// Non-blocking poll returning the newest completed `VisionTickOutput` (if any arrived).
    #[must_use]
    pub fn poll_latest(&self) -> Option<VisionTickOutput> {
        self.shared
            .latest_output
            .lock()
            .ok()
            .and_then(|mut g| g.take())
    }

    /// Clears temporal caches and queued stale frames on conversation reset.
    pub fn reset_temporal_state(&self) {
        self.shared.reset_requested.store(true, Ordering::Release);
        if let Ok(mut g) = self.shared.inbox.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.shared.latest_output.lock() {
            *g = None;
        }
    }

    #[must_use]
    pub fn stats(&self) -> AsyncVisionStats {
        AsyncVisionStats {
            frames_submitted: self.shared.frames_submitted.load(Ordering::Relaxed),
            frames_encoded: self.shared.frames_encoded.load(Ordering::Relaxed),
            frames_dropped_stale: self.shared.frames_dropped_stale.load(Ordering::Relaxed),
        }
    }
}

impl Drop for AsyncVisionWorker {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
