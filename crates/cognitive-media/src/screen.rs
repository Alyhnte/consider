//! Non-blocking cross-platform OS screen capture (`LiveScreenCapture` via `xcap`)
//! feeding a lock-free `rtrb` SPSC ring buffer so the 80 ms cognitive audio clock never stalls.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rtrb::{Consumer, RingBuffer};

use cognitive_core::CoreError;

/// Metadata for a discovered OS display monitor.
#[derive(Debug, Clone)]
pub struct MonitorInfo {
    pub id: u32,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

/// Raw captured RGBA8 video frame (`width * height * 4` bytes).
#[derive(Debug, Clone)]
pub struct RawVideoFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub timestamp_us: u64,
}

/// Enumerates all available OS display monitors.
pub fn list_monitors() -> Result<Vec<MonitorInfo>, CoreError> {
    let monitors = xcap::Monitor::all()
        .map_err(|e| CoreError::Io(format!("failed to enumerate OS monitors: {e}")))?;
    let mut out = Vec::with_capacity(monitors.len());
    for m in monitors {
        out.push(MonitorInfo {
            id: m.id().unwrap_or(0),
            name: m.name().unwrap_or_else(|_| "monitor".into()),
            width: m.width().unwrap_or(0),
            height: m.height().unwrap_or(0),
            is_primary: m.is_primary().unwrap_or(false),
        });
    }
    Ok(out)
}

/// Captures a single synchronous RGBA8 snapshot from the primary monitor.
pub fn capture_primary_screen_once() -> Result<RawVideoFrame, CoreError> {
    let monitors = xcap::Monitor::all()
        .map_err(|e| CoreError::Io(format!("failed to enumerate OS monitors: {e}")))?;
    let mon = monitors
        .iter()
        .find(|m| m.is_primary().unwrap_or(false))
        .or_else(|| monitors.first())
        .ok_or_else(|| CoreError::Io("no OS display monitor found".into()))?;
    let img = mon
        .capture_image()
        .map_err(|e| CoreError::Io(format!("OS screen capture failed: {e}")))?;
    let now_us = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0);
    Ok(RawVideoFrame {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
        timestamp_us: now_us,
    })
}

/// Asynchronous non-blocking screen capture worker pushing RGBA8 frames into a lock-free
/// `rtrb` SPSC ring buffer at `target_fps` (default 4–5 FPS = every 200–250 ms).
pub struct LiveScreenCapture {
    monitor_name: String,
    width: u32,
    height: u32,
    frame_rx: Consumer<RawVideoFrame>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LiveScreenCapture {
    /// Starts background capture on the OS primary display at `target_fps` (clamped to `1..=15`).
    pub fn start_primary(target_fps: u32) -> Result<Self, CoreError> {
        let monitors = xcap::Monitor::all()
            .map_err(|e| CoreError::Io(format!("failed to enumerate OS monitors: {e}")))?;
        let mon = monitors
            .into_iter()
            .find(|m| m.is_primary().unwrap_or(false))
            .ok_or_else(|| CoreError::Io("no primary OS display monitor found".into()))?;

        let monitor_name = mon.name().unwrap_or_else(|_| "primary-monitor".into());
        let width = mon.width().unwrap_or(0);
        let height = mon.height().unwrap_or(0);
        let mon_id = mon.id().unwrap_or(0);

        let fps = target_fps.clamp(1, 15);
        let period = Duration::from_millis((1000 / u64::from(fps)).max(40));

        // Small bounded ring (capacity 4) so the 80 ms loop always gets fresh frames with zero backlog.
        let (mut tx, rx) = RingBuffer::<RawVideoFrame>::new(4);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);

        let worker = thread::spawn(move || {
            let Ok(all) = xcap::Monitor::all() else {
                return;
            };
            let Some(m) = all
                .into_iter()
                .find(|x| x.id().unwrap_or(0) == mon_id)
                .or_else(|| xcap::Monitor::all().ok()?.into_iter().next())
            else {
                return;
            };

            while !stop_bg.load(Ordering::Relaxed) {
                let tick_start = std::time::Instant::now();
                if let Ok(img) = m.capture_image() {
                    let now_us = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_micros() as u64)
                        .unwrap_or(0);
                    let frame = RawVideoFrame {
                        width: img.width(),
                        height: img.height(),
                        rgba: img.into_raw(),
                        timestamp_us: now_us,
                    };
                    // Lock-free push; drop stale frame if ring is full so capture never blocks.
                    let _ = tx.push(frame);
                }
                let elapsed = tick_start.elapsed();
                if elapsed < period {
                    thread::sleep(period - elapsed);
                }
            }
        });

        Ok(Self {
            monitor_name,
            width,
            height,
            frame_rx: rx,
            stop_flag,
            worker: Some(worker),
        })
    }

    #[must_use]
    pub fn monitor_name(&self) -> &str {
        &self.monitor_name
    }

    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Non-blocking drain returning only the freshest available RGBA8 screen frame (dropping stale ones).
    pub fn drain_latest(&mut self) -> Option<RawVideoFrame> {
        let mut latest = None;
        while let Ok(f) = self.frame_rx.pop() {
            latest = Some(f);
        }
        latest
    }
}

impl Drop for LiveScreenCapture {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Deterministic synthetic RGB/RGBA camera stream for headless CI tests and demos.
#[derive(Debug, Clone)]
pub struct SyntheticCameraSource {
    pub width: u32,
    pub height: u32,
    tick: u64,
}

impl SyntheticCameraSource {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(32),
            height: height.max(32),
            tick: 0,
        }
    }

    /// Generates the next synthetic RGBA8 frame: calm desktop -> moving cursor/box -> visual alert.
    pub fn next_frame(&mut self, inject_hazard: bool) -> RawVideoFrame {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut rgba = vec![0_u8; w * h * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[0] = 24;
            px[1] = 36;
            px[2] = 64;
            px[3] = 255;
        }
        if inject_hazard {
            // High-contrast red alert banner in bottom-right corner
            for y in (h * 2 / 3)..h {
                for x in (w * 2 / 3)..w {
                    let off = (y * w + x) * 4;
                    rgba[off] = 250;
                    rgba[off + 1] = 16;
                    rgba[off + 2] = 16;
                    rgba[off + 3] = 255;
                }
            }
        } else {
            // Small animated UI card moving smoothly across screen
            let cx = ((self.tick as usize * 7) % (w - 16).max(1)) + 8;
            let cy = h / 2;
            for y in cy.saturating_sub(6)..(cy + 6).min(h) {
                for x in cx.saturating_sub(6)..(cx + 6).min(w) {
                    let off = (y * w + x) * 4;
                    rgba[off] = 60;
                    rgba[off + 1] = 185;
                    rgba[off + 2] = 245;
                    rgba[off + 3] = 255;
                }
            }
        }
        let ts = self.tick * 80_000;
        self.tick += 1;
        RawVideoFrame {
            width: self.width,
            height: self.height,
            rgba,
            timestamp_us: ts,
        }
    }
}
