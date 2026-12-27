//! Real video file frame streaming (`VideoFileStream`) backed by `ffmpeg` / `ffprobe`
//! raw RGB24 pipes — supports `.mp4`, `.mkv`, `.webm`, `.mov`, and `.avi` without C-FFI
//! build dependencies.

use std::io::Read;
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

use cognitive_core::CoreError;

/// Metadata probed from a video file prior to streaming decoded RGB24 frames.
#[derive(Debug, Clone)]
pub struct VideoProbeInfo {
    pub width: usize,
    pub height: usize,
    pub duration_secs: f32,
}

/// One decoded RGB24 video frame emitted by `VideoFileStream`.
#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub frame_index: usize,
    pub timestamp_secs: f32,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Probes `(width, height, duration_secs)` of a video file using `ffprobe`.
pub fn probe_video(path: impl AsRef<Path>) -> Result<VideoProbeInfo, CoreError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            &path_str,
        ])
        .output()
        .map_err(|e| CoreError::Io(format!("failed spawning ffprobe (is ffmpeg installed?): {e}")))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CoreError::Io(format!("ffprobe failed on `{path_str}`: {stderr}")));
    }

    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 2 {
        return Err(CoreError::InvalidData(format!(
            "unexpected ffprobe output for `{path_str}`: `{text}`"
        )));
    }
    let width: usize = lines[0]
        .parse()
        .map_err(|e| CoreError::InvalidData(format!("invalid ffprobe width: {e}")))?;
    let height: usize = lines[1]
        .parse()
        .map_err(|e| CoreError::InvalidData(format!("invalid ffprobe height: {e}")))?;
    let duration_secs: f32 = lines
        .get(2)
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.0);

    Ok(VideoProbeInfo {
        width,
        height,
        duration_secs,
    })
}

/// Streaming frame-by-frame RGB24 video decoder powered by an `ffmpeg` subprocess pipe.
pub struct VideoFileStream {
    child: Child,
    stdout: ChildStdout,
    info: VideoProbeInfo,
    target_fps: f32,
    frame_bytes: usize,
    frame_index: usize,
}

impl VideoFileStream {
    /// Opens a video file and starts streaming decoded RGB24 frames at `target_fps`.
    pub fn open(path: impl AsRef<Path>, target_fps: f32) -> Result<Self, CoreError> {
        let info = probe_video(path.as_ref())?;
        let fps = target_fps.clamp(0.5, 60.0);
        let path_str = path.as_ref().to_string_lossy().to_string();
        let vf = format!("fps={fps}");

        let mut child = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                &path_str,
                "-vf",
                &vf,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| CoreError::Io(format!("failed spawning ffmpeg: {e}")))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| CoreError::Io("ffmpeg stdout pipe unavailable".into()))?;

        let frame_bytes = info.width * info.height * 3;
        Ok(Self {
            child,
            stdout,
            info,
            target_fps: fps,
            frame_bytes,
            frame_index: 0,
        })
    }

    #[must_use]
    pub fn info(&self) -> &VideoProbeInfo {
        &self.info
    }

    /// Reads the next full RGB24 frame from the video stream, returning `None` at EOF.
    pub fn next_frame(&mut self) -> Result<Option<DecodedVideoFrame>, CoreError> {
        let mut buf = vec![0_u8; self.frame_bytes];
        let mut filled = 0_usize;
        while filled < self.frame_bytes {
            match self.stdout.read(&mut buf[filled..]) {
                Ok(0) => {
                    if filled == 0 {
                        return Ok(None);
                    }
                    return Ok(None); // truncated final frame at EOF
                }
                Ok(n) => filled += n,
                Err(e) => return Err(CoreError::Io(format!("read ffmpeg frame failed: {e}"))),
            }
        }
        let idx = self.frame_index;
        self.frame_index += 1;
        Ok(Some(DecodedVideoFrame {
            frame_index: idx,
            timestamp_secs: (idx as f32) / self.target_fps,
            width: self.info.width,
            height: self.info.height,
            rgb: buf,
        }))
    }
}

impl Drop for VideoFileStream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
