//! Lock-free OS hardware speaker playback via `cpal` (WASAPI / CoreAudio / ALSA)
//! coupled directly into `EchoTracker` for closed-loop full-duplex self-voice cancellation.

use std::f32::consts::PI;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use rtrb::{Consumer, Producer, RingBuffer};

use cognitive_core::CoreError;
use cognitive_perception::EchoTracker;

use crate::resampler::{COGNITIVE_FRAME_SAMPLES, COGNITIVE_SAMPLE_RATE_HZ};

/// Metadata for a discovered OS audio output (speaker/headphone) device.
#[derive(Debug, Clone)]
pub struct AudioOutputDeviceInfo {
    pub name: String,
    pub default_sample_rate: u32,
    pub channels: u16,
}

/// Enumerates all available OS audio output (speaker/headphone) devices.
pub fn list_output_devices() -> Result<Vec<AudioOutputDeviceInfo>, CoreError> {
    let host = cpal::default_host();
    let devices = host
        .output_devices()
        .map_err(|e| CoreError::Io(format!("failed to enumerate audio output devices: {e}")))?;

    let mut out = Vec::new();
    for dev in devices {
        let name = dev.name().unwrap_or_else(|_| "unknown-output-device".into());
        if let Ok(cfg) = dev.default_output_config() {
            out.push(AudioOutputDeviceInfo {
                name,
                default_sample_rate: cfg.sample_rate().0,
                channels: cfg.channels(),
            });
        }
    }
    Ok(out)
}

/// Synthesized acoustic cue corresponding to a `DuplexPolicy` output decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CueKind {
    /// Warm, brief non-intrusive backchannel acknowledgement (*chuimsae* chime).
    Backchannel,
    /// Urgent high-contrast double-harmonic alert for `EmergencyInterrupt`.
    EmergencyAlert,
    /// Smooth voiced carrier representing active agent speech (`Speak`).
    SpeakTone,
}

/// Synthesizes an exact 80 ms (`frame_len` samples @ 16 kHz) mono PCM cue with smooth
/// Hann-windowed edges so speaker output never clicks.
#[must_use]
pub fn synthesize_cue_16k(cue: CueKind, frame_len: usize) -> Vec<f32> {
    let sr = COGNITIVE_SAMPLE_RATE_HZ as f32;
    let denom = (frame_len.saturating_sub(1).max(1)) as f32;
    (0..frame_len)
        .map(|i| {
            let t = i as f32 / sr;
            let env = 0.5 * (1.0 - (2.0 * PI * (i as f32) / denom).cos());
            let raw = match cue {
                CueKind::Backchannel => {
                    0.18 * (2.0 * PI * 320.0 * t).sin() + 0.08 * (2.0 * PI * 480.0 * t).sin()
                }
                CueKind::EmergencyAlert => {
                    0.35 * (2.0 * PI * 880.0 * t).sin() + 0.20 * (2.0 * PI * 1320.0 * t).sin()
                }
                CueKind::SpeakTone => {
                    0.24 * (2.0 * PI * 220.0 * t).sin()
                        + 0.14 * (2.0 * PI * 440.0 * t).sin()
                        + 0.06 * (2.0 * PI * 660.0 * t).sin()
                }
            };
            raw * env
        })
        .collect()
}

/// Linearly upsamples a mono 16 kHz PCM slice to an arbitrary OS output rate (e.g., 48 kHz).
#[must_use]
pub fn upsample_mono_from_16k(pcm_16k: &[f32], target_rate_hz: u32) -> Vec<f32> {
    if pcm_16k.is_empty() || target_rate_hz == 0 {
        return Vec::new();
    }
    if target_rate_hz == COGNITIVE_SAMPLE_RATE_HZ {
        return pcm_16k.to_vec();
    }
    let ratio = f64::from(COGNITIVE_SAMPLE_RATE_HZ) / f64::from(target_rate_hz);
    let out_len = ((pcm_16k.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let src_pos = (o as f64) * ratio;
        let idx = (src_pos.floor() as usize).min(pcm_16k.len().saturating_sub(1));
        let next = (idx + 1).min(pcm_16k.len().saturating_sub(1));
        let frac = (src_pos - idx as f64) as f32;
        out.push(pcm_16k[idx] + frac * (pcm_16k[next] - pcm_16k[idx]));
    }
    out
}

/// Active real-time OS speaker playback stream driven by a lock-free `rtrb` ring buffer.
///
/// Couples directly with `EchoTracker` so every played 80 ms frame updates `z_{t-1}^{self}`
/// before microphone VAD runs on the next tick.
pub struct LiveSpeakerPlayback {
    device_name: String,
    sample_rate: u32,
    channels: u16,
    _stream: Stream,
    sample_tx: Producer<f32>,
}

impl LiveSpeakerPlayback {
    /// Opens the OS default output (speaker/headphone) device with a lock-free `rtrb` queue.
    pub fn start_default() -> Result<Self, CoreError> {
        let host = cpal::default_host();
        let device = host.default_output_device().ok_or_else(|| {
            CoreError::Io("no default OS audio output (speaker) device found".into())
        })?;
        let device_name = device
            .name()
            .unwrap_or_else(|_| "default-output-device".into());
        let config = device
            .default_output_config()
            .map_err(|e| CoreError::Io(format!("failed to query speaker config: {e}")))?;

        let sample_rate = config.sample_rate().0;
        let channels = config.channels();
        let ch_usize = usize::from(channels);

        let ring_cap = (sample_rate as usize).max(16_000);
        let (tx, rx) = RingBuffer::<f32>::new(ring_cap);

        let err_fn = |err| {
            eprintln!("[cognitive-media] OS audio output stream error: {err}");
        };

        let stream = match config.sample_format() {
            SampleFormat::F32 => {
                build_f32_out_stream(&device, &config.into(), ch_usize, rx, err_fn)?
            }
            SampleFormat::I16 => {
                build_i16_out_stream(&device, &config.into(), ch_usize, rx, err_fn)?
            }
            SampleFormat::U16 => {
                build_u16_out_stream(&device, &config.into(), ch_usize, rx, err_fn)?
            }
            other => {
                return Err(CoreError::InvalidConfig(format!(
                    "unsupported OS audio output sample format: {other:?}"
                )));
            }
        };

        stream
            .play()
            .map_err(|e| CoreError::Io(format!("failed to start OS audio output stream: {e}")))?;

        Ok(Self {
            device_name,
            sample_rate,
            channels,
            _stream: stream,
            sample_tx: tx,
        })
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Synthesizes an 80 ms cue at 16 kHz, immediately updates `echo` (`z_{t-1}^{self}`),
    /// and pushes the upsampled waveform into the lock-free speaker ring buffer.
    /// Returns the 16 kHz PCM frame that was played.
    pub fn enqueue_cue_with_echo(&mut self, cue: CueKind, echo: &mut EchoTracker) -> Vec<f32> {
        let pcm_16k = synthesize_cue_16k(cue, COGNITIVE_FRAME_SAMPLES);
        self.enqueue_pcm_16k_with_echo(&pcm_16k, echo);
        pcm_16k
    }

    /// Plays an arbitrary 16 kHz mono PCM frame while synchronously updating `EchoTracker`.
    pub fn enqueue_pcm_16k_with_echo(&mut self, pcm_16k: &[f32], echo: &mut EchoTracker) {
        echo.update_self_voice(pcm_16k);
        let upsampled = upsample_mono_from_16k(pcm_16k, self.sample_rate);
        for sample in upsampled {
            let _ = self.sample_tx.push(sample);
        }
    }
}

fn build_f32_out_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut cons: Consumer<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, CoreError> {
    let ch = channels.max(1);
    device
        .build_output_stream(
            config,
            move |data: &mut [f32], _| {
                for frame in data.chunks_exact_mut(ch) {
                    let s = cons.pop().unwrap_or(0.0);
                    frame.fill(s);
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| CoreError::Io(format!("failed to build f32 speaker stream: {e}")))
}

fn build_i16_out_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut cons: Consumer<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, CoreError> {
    let ch = channels.max(1);
    device
        .build_output_stream(
            config,
            move |data: &mut [i16], _| {
                for frame in data.chunks_exact_mut(ch) {
                    let s = cons.pop().unwrap_or(0.0).clamp(-1.0, 1.0);
                    let q = (s * f32::from(i16::MAX)) as i16;
                    frame.fill(q);
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| CoreError::Io(format!("failed to build i16 speaker stream: {e}")))
}

fn build_u16_out_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut cons: Consumer<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, CoreError> {
    let ch = channels.max(1);
    device
        .build_output_stream(
            config,
            move |data: &mut [u16], _| {
                for frame in data.chunks_exact_mut(ch) {
                    let s = cons.pop().unwrap_or(0.0).clamp(-1.0, 1.0);
                    let q = ((s * 0.5 + 0.5) * f32::from(u16::MAX)) as u16;
                    frame.fill(q);
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| CoreError::Io(format!("failed to build u16 speaker stream: {e}")))
}
