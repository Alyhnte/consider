//! Stateful linear mono resampler converting arbitrary OS audio capture rates
//! (e.g., 44.1 kHz / 48 kHz stereo) into exact 80 ms 16 kHz mono frames (1280 samples).

use cognitive_core::CoreError;

/// Default cognitive audio frame length: 80 ms at 16 kHz = 1280 samples.
pub const COGNITIVE_SAMPLE_RATE_HZ: u32 = 16_000;
pub const COGNITIVE_FRAME_SAMPLES: usize = 1280;

/// Downmixes interleaved multi-channel PCM to mono and resamples cleanly into fixed-size frames.
#[derive(Debug, Clone)]
pub struct LinearMonoResampler {
    in_rate: f64,
    out_rate: f64,
    channels: usize,
    frame_samples: usize,
    step: f64,
    phase: f64,
    mono_buf: Vec<f32>,
    out_accum: Vec<f32>,
}

impl LinearMonoResampler {
    pub fn new(
        in_rate: u32,
        out_rate: u32,
        channels: usize,
        frame_samples: usize,
    ) -> Result<Self, CoreError> {
        if in_rate == 0 || out_rate == 0 || channels == 0 || frame_samples == 0 {
            return Err(CoreError::InvalidConfig(
                "LinearMonoResampler requires positive sample rates, channels, and frame_samples"
                    .into(),
            ));
        }
        Ok(Self {
            in_rate: f64::from(in_rate),
            out_rate: f64::from(out_rate),
            channels,
            frame_samples,
            step: f64::from(in_rate) / f64::from(out_rate),
            phase: 0.0,
            mono_buf: Vec::with_capacity(frame_samples * 4),
            out_accum: Vec::with_capacity(frame_samples * 2),
        })
    }

    #[must_use]
    pub fn input_rate(&self) -> f64 {
        self.in_rate
    }

    #[must_use]
    pub fn output_rate(&self) -> f64 {
        self.out_rate
    }

    /// Pushes interleaved multi-channel `f32` samples and returns all completed fixed-size
    /// resampled mono frames (e.g., 1280 samples = 80 ms @ 16 kHz).
    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> Vec<Vec<f32>> {
        let ch = self.channels;
        if ch == 1 {
            self.mono_buf.extend_from_slice(interleaved);
        } else {
            let inv_ch = 1.0 / (ch as f32);
            for frame in interleaved.chunks_exact(ch) {
                let sum: f32 = frame.iter().copied().sum();
                self.mono_buf.push(sum * inv_ch);
            }
        }

        while (self.phase as usize) + 1 < self.mono_buf.len() {
            let idx = self.phase as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = self.mono_buf[idx];
            let s1 = self.mono_buf[idx + 1];
            self.out_accum.push(s0 + frac * (s1 - s0));
            self.phase += self.step;
        }

        // Discard already-consumed input samples while retaining fractional phase continuity.
        let consumed = (self.phase.floor() as usize).min(self.mono_buf.len().saturating_sub(1));
        if consumed > 0 {
            self.mono_buf.drain(..consumed);
            self.phase -= consumed as f64;
        }

        let mut ready = Vec::new();
        while self.out_accum.len() >= self.frame_samples {
            let frame: Vec<f32> = self.out_accum.drain(..self.frame_samples).collect();
            ready.push(frame);
        }
        ready
    }
}
