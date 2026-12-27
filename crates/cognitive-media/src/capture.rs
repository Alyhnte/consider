//! Lock-free OS hardware microphone capture via `cpal` (WASAPI / CoreAudio / ALSA).
//!
//! The real-time OS audio callback NEVER acquires a mutex or allocates: it pushes mono
//! `f32` samples directly into an `rtrb` SPSC ring buffer consumed by the 80 ms cognitive clock.

use std::time::{SystemTime, UNIX_EPOCH};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use rtrb::{Consumer, Producer, RingBuffer};

use cognitive_core::CoreError;
use cognitive_perception::{EchoTracker, SyntacticEstimator};
use cognitive_runtime::AudioFrame;

use crate::codecs::AudioCodec;
use crate::resampler::{COGNITIVE_FRAME_SAMPLES, COGNITIVE_SAMPLE_RATE_HZ, LinearMonoResampler};

/// Metadata for a discovered OS audio capture device.
#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub default_sample_rate: u32,
    pub channels: u16,
}

/// Enumerates all available OS audio input (microphone) devices.
pub fn list_input_devices() -> Result<Vec<AudioDeviceInfo>, CoreError> {
    let host = cpal::default_host();
    let devices = host
        .input_devices()
        .map_err(|e| CoreError::Io(format!("failed to enumerate audio input devices: {e}")))?;

    let mut out = Vec::new();
    for dev in devices {
        let name = dev.name().unwrap_or_else(|_| "unknown-input-device".into());
        if let Ok(cfg) = dev.default_input_config() {
            out.push(AudioDeviceInfo {
                name,
                default_sample_rate: cfg.sample_rate().0,
                channels: cfg.channels(),
            });
        }
    }
    Ok(out)
}

/// Active real-time OS microphone capture stream feeding lock-free `rtrb` samples
/// into 80 ms 16 kHz cognitive `AudioFrame`s.
pub struct LiveMicCapture {
    device_name: String,
    sample_rate: u32,
    channels: u16,
    _stream: Stream,
    sample_rx: Consumer<f32>,
    resampler: LinearMonoResampler,
    scratch: Vec<f32>,
}

impl LiveMicCapture {
    /// Opens the OS default microphone device and starts streaming into a lock-free `rtrb` ring.
    pub fn start_default() -> Result<Self, CoreError> {
        let host = cpal::default_host();
        let device = host.default_input_device().ok_or_else(|| {
            CoreError::Io("no default OS audio input (microphone) device found".into())
        })?;
        let device_name = device
            .name()
            .unwrap_or_else(|_| "default-input-device".into());
        let config = device
            .default_input_config()
            .map_err(|e| CoreError::Io(format!("failed to query mic config: {e}")))?;

        let sample_rate = config.sample_rate().0;
        let channels = config.channels();
        let ch_usize = usize::from(channels);

        // ~1 second lock-free mono ring buffer so OS jitter never stalls the audio callback.
        let ring_cap = (sample_rate as usize).max(16_000);
        let (tx, rx) = RingBuffer::<f32>::new(ring_cap);

        let err_fn = |err| {
            eprintln!("[cognitive-media] OS audio input stream error: {err}");
        };

        let stream = match config.sample_format() {
            SampleFormat::F32 => build_f32_stream(&device, &config.into(), ch_usize, tx, err_fn)?,
            SampleFormat::I16 => build_i16_stream(&device, &config.into(), ch_usize, tx, err_fn)?,
            SampleFormat::U16 => build_u16_stream(&device, &config.into(), ch_usize, tx, err_fn)?,
            other => {
                return Err(CoreError::InvalidConfig(format!(
                    "unsupported OS audio sample format: {other:?}"
                )));
            }
        };

        stream
            .play()
            .map_err(|e| CoreError::Io(format!("failed to start OS audio input stream: {e}")))?;

        let resampler = LinearMonoResampler::new(
            sample_rate,
            COGNITIVE_SAMPLE_RATE_HZ,
            1,
            COGNITIVE_FRAME_SAMPLES,
        )?;

        Ok(Self {
            device_name,
            sample_rate,
            channels,
            _stream: stream,
            sample_rx: rx,
            resampler,
            scratch: Vec::with_capacity(4096),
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

    /// Drains all newly captured PCM samples and resamples them into raw 80 ms (`1280`-sample)
    /// 16 kHz mono PCM frames ready for native neural audio codecs (`StreamingCodecEngine`).
    pub fn drain_pcm_frames_16k(&mut self) -> Vec<Vec<f32>> {
        self.scratch.clear();
        while let Ok(s) = self.sample_rx.pop() {
            self.scratch.push(s);
        }
        if self.scratch.is_empty() {
            return Vec::new();
        }
        self.resampler.push_interleaved(&self.scratch)
    }

    /// Drains all newly captured PCM samples, resamples them into 80 ms 16 kHz mono frames,
    /// cancels self-voice echo, and encodes them into `cognitive_runtime::AudioFrame`s.
    pub fn drain_audio_frames(
        &mut self,
        echo: Option<&EchoTracker>,
        codec: &dyn AudioCodec,
        syntax: &SyntacticEstimator,
        transcript: &str,
        pause_ms: u64,
    ) -> Vec<AudioFrame> {
        let pcm_frames = self.drain_pcm_frames_16k();
        if pcm_frames.is_empty() {
            return Vec::new();
        }
        let syn = syntax.estimate(transcript, pause_ms);
        let now_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0);

        pcm_frames
            .into_iter()
            .enumerate()
            .map(|(i, pcm)| {
                let analysis = codec.encode_frame(&pcm, echo);
                AudioFrame {
                    timestamp_us: now_us.saturating_add((i as u64) * 80_000),
                    embedding: analysis.embedding,
                    user_speaking: analysis.user_speaking,
                    clause_completion: syn.clause_completion,
                    backchannel_cue: syn.backchannel_cue,
                }
            })
            .collect()
    }
}

fn push_mono_chunk(prod: &mut Producer<f32>, data: &[f32], channels: usize) {
    if channels <= 1 {
        for &s in data {
            let _ = prod.push(s);
        }
    } else {
        let inv = 1.0 / (channels as f32);
        for frame in data.chunks_exact(channels) {
            let mono: f32 = frame.iter().copied().sum::<f32>() * inv;
            let _ = prod.push(mono);
        }
    }
}

fn build_f32_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut prod: Producer<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, CoreError> {
    device
        .build_input_stream(
            config,
            move |data: &[f32], _| push_mono_chunk(&mut prod, data, channels),
            err_fn,
            None,
        )
        .map_err(|e| CoreError::Io(format!("failed to build f32 mic stream: {e}")))
}

fn build_i16_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut prod: Producer<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, CoreError> {
    device
        .build_input_stream(
            config,
            move |data: &[i16], _| {
                let inv_scale = 1.0 / (i16::MAX as f32);
                if channels <= 1 {
                    for &s in data {
                        let _ = prod.push(f32::from(s) * inv_scale);
                    }
                } else {
                    let inv_ch = inv_scale / (channels as f32);
                    for frame in data.chunks_exact(channels) {
                        let sum: f32 = frame.iter().map(|&s| f32::from(s)).sum();
                        let _ = prod.push(sum * inv_ch);
                    }
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| CoreError::Io(format!("failed to build i16 mic stream: {e}")))
}

fn build_u16_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut prod: Producer<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<Stream, CoreError> {
    device
        .build_input_stream(
            config,
            move |data: &[u16], _| {
                let to_f32 = |u: u16| (f32::from(u) - 32768.0) / 32768.0;
                if channels <= 1 {
                    for &s in data {
                        let _ = prod.push(to_f32(s));
                    }
                } else {
                    let inv_ch = 1.0 / (channels as f32);
                    for frame in data.chunks_exact(channels) {
                        let sum: f32 = frame.iter().map(|&s| to_f32(s)).sum();
                        let _ = prod.push(sum * inv_ch);
                    }
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| CoreError::Io(format!("failed to build u16 mic stream: {e}")))
}
