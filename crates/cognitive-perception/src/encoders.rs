//! Deterministic, allocation-light streaming multimodal encoders for 80 ms full-duplex frames:
//! - `TextHashEncoder`: character trigram + token signed feature-hashing into unit `R^d`
//! - `EchoTracker` + `AudioFrameEncoder`: 80 ms @ 16 kHz PCM acoustic encoder with self-voice echo cancellation
//! - `VisionFrameEncoder`: spatial RGB luminance/chromaticity/edge encoder into unit `R^d`

use std::f32::consts::PI;

use cognitive_core::math::{EPS, normalize_unit};
use cognitive_core::CoreError;

/// Projects a deterministic feature identifier `(domain, key)` into a sparse signed projection
/// accumulated into `out`.
fn accumulate_hashed_feature(out: &mut [f32], seed: u64, domain: u8, feature: &[u8], weight: f32) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(&[domain]);
    hasher.update(feature);
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let dim = out.len();
    if dim == 0 {
        return;
    }
    // Use 4 independent signed bucket projections per feature for smooth multi-head spread.
    for k in 0..4 {
        let idx_raw = u32::from_le_bytes([
            bytes[k * 4],
            bytes[k * 4 + 1],
            bytes[k * 4 + 2],
            bytes[k * 4 + 3],
        ]) as usize;
        let sign = if (bytes[16 + k] & 1) == 0 { 1.0 } else { -1.0 };
        out[idx_raw % dim] += sign * weight;
    }
}

/// Deterministic streaming text encoder mapping Unicode text into unit vectors in `R^d`
/// via word tokens and character trigrams.
#[derive(Debug, Clone)]
pub struct TextHashEncoder {
    dim: usize,
    seed: u64,
}

impl TextHashEncoder {
    pub fn new(dim: usize, seed: u64) -> Result<Self, CoreError> {
        if dim == 0 {
            return Err(CoreError::InvalidConfig(
                "TextHashEncoder dim must be > 0".into(),
            ));
        }
        Ok(Self { dim, seed })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Encodes a text phrase into a unit-norm `R^d` vector preserving lexical & subword similarity.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<f32> {
        let mut acc = vec![0.0_f32; self.dim];
        let normalized = text.trim().to_lowercase();
        if normalized.is_empty() {
            return acc;
        }

        // 1. Word-level features (higher weight for semantic precision)
        for token in normalized.split(|c: char| !c.is_alphanumeric()) {
            if token.is_empty() {
                continue;
            }
            accumulate_hashed_feature(&mut acc, self.seed, 0x01, token.as_bytes(), 1.5);
        }

        // 2. Character 3-grams (captures Turkish agglutinative stems & morphology)
        let chars: Vec<char> = normalized.chars().collect();
        if chars.len() >= 3 {
            let mut buf = String::with_capacity(16);
            for window in chars.windows(3) {
                buf.clear();
                for &c in window {
                    buf.push(c);
                }
                accumulate_hashed_feature(&mut acc, self.seed, 0x02, buf.as_bytes(), 0.45);
            }
        } else {
            accumulate_hashed_feature(&mut acc, self.seed, 0x02, normalized.as_bytes(), 0.45);
        }

        normalize_unit(&acc)
    }
}

/// Tracks the agent's own last 80 ms output audio frame (`z_{t-1}^{self}`) so microphone
/// acoustic echo is subtracted before Voice Activity Detection (VAD).
#[derive(Debug, Clone)]
pub struct EchoTracker {
    frame_len: usize,
    last_self_pcm: Vec<f32>,
}

impl EchoTracker {
    /// Creates an echo tracker for frames of `frame_len` samples (default 1280 for 80 ms @ 16 kHz).
    pub fn new(frame_len: usize) -> Result<Self, CoreError> {
        if frame_len == 0 {
            return Err(CoreError::InvalidConfig(
                "EchoTracker frame_len must be > 0".into(),
            ));
        }
        Ok(Self {
            frame_len,
            last_self_pcm: vec![0.0_f32; frame_len],
        })
    }

    #[must_use]
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    /// Records the agent's most recently played audio frame.
    pub fn update_self_voice(&mut self, self_pcm: &[f32]) {
        self.last_self_pcm.fill(0.0);
        let n = self.frame_len.min(self_pcm.len());
        self.last_self_pcm[..n].copy_from_slice(&self_pcm[..n]);
    }

    /// Clears self-voice reference (e.g., when agent is silent).
    pub fn clear(&mut self) {
        self.last_self_pcm.fill(0.0);
    }

    /// Cancels correlated self-voice echo from `mic_pcm` using least-squares projection:
    /// `residual = mic - clamp(<mic, ref> / ||ref||^2, 0, 1.5) * ref`.
    /// Returns `(residual_pcm, normalized_echo_correlation)`.
    #[must_use]
    pub fn suppress_echo(&self, mic_pcm: &[f32]) -> (Vec<f32>, f32) {
        let n = mic_pcm.len();
        let ref_n = n.min(self.last_self_pcm.len());
        let mut dot_mr = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let mut mic_sq = 0.0_f64;
        for (&mic_s, &ref_s) in mic_pcm.iter().zip(self.last_self_pcm.iter()).take(ref_n) {
            let m = f64::from(mic_s);
            let r = f64::from(ref_s);
            dot_mr += m * r;
            ref_sq += r * r;
            mic_sq += m * m;
        }
        if ref_sq <= f64::from(EPS) {
            return (mic_pcm.to_vec(), 0.0);
        }

        let gain = (dot_mr / (ref_sq + f64::from(EPS))).clamp(0.0, 1.5);
        let corr = if mic_sq > f64::from(EPS) {
            (dot_mr / (mic_sq.sqrt() * ref_sq.sqrt() + f64::from(EPS))).clamp(-1.0, 1.0) as f32
        } else {
            0.0
        };

        let mut residual = mic_pcm.to_vec();
        for (res, &ref_sample) in residual.iter_mut().zip(self.last_self_pcm.iter()).take(ref_n) {
            *res -= (gain * f64::from(ref_sample)) as f32;
        }
        (residual, corr)
    }
}

/// Output of encoding a single 80 ms PCM audio frame.
#[derive(Debug, Clone)]
pub struct AudioFrameAnalysis {
    pub embedding: Vec<f32>,
    pub rms_energy: f32,
    pub residual_energy: f32,
    pub echo_correlation: f32,
    pub user_speaking: f32,
}

/// Streaming 80 ms PCM acoustic encoder with integrated echo-cancelled VAD.
#[derive(Debug, Clone)]
pub struct AudioFrameEncoder {
    dim: usize,
    sample_rate_hz: f32,
    vad_threshold: f32,
    seed: u64,
}

impl AudioFrameEncoder {
    pub fn new(dim: usize, sample_rate_hz: f32, vad_threshold: f32, seed: u64) -> Result<Self, CoreError> {
        if dim == 0 || sample_rate_hz <= 0.0 || vad_threshold <= 0.0 {
            return Err(CoreError::InvalidConfig(
                "AudioFrameEncoder requires dim > 0, sample_rate_hz > 0, vad_threshold > 0".into(),
            ));
        }
        Ok(Self {
            dim,
            sample_rate_hz,
            vad_threshold,
            seed,
        })
    }

    /// Analyzes an 80 ms mono PCM slice (`[-1, 1]`), subtracting self-voice echo if `echo` is given.
    #[must_use]
    pub fn encode(&self, mic_pcm: &[f32], echo: Option<&EchoTracker>) -> AudioFrameAnalysis {
        if mic_pcm.is_empty() {
            return AudioFrameAnalysis {
                embedding: vec![0.0_f32; self.dim],
                rms_energy: 0.0,
                residual_energy: 0.0,
                echo_correlation: 0.0,
                user_speaking: 0.0,
            };
        }

        let rms_energy = rms(mic_pcm);
        let (residual, echo_correlation) = match echo {
            Some(tracker) => tracker.suppress_echo(mic_pcm),
            None => (mic_pcm.to_vec(), 0.0),
        };
        let residual_energy = rms(&residual);

        // Smooth VAD activation based on echo-cancelled residual energy.
        let ratio = residual_energy / self.vad_threshold;
        let user_speaking = if ratio <= 0.35 {
            0.0
        } else {
            ((ratio - 0.35) / 0.85).clamp(0.0, 1.0)
        };

        // Extract 12 acoustic features: 8 Goertzel log-band energies + ZCR + 3 temporal energy quarters.
        const BAND_FREQS: [f32; 8] = [180.0, 350.0, 650.0, 1100.0, 1800.0, 2800.0, 4200.0, 6200.0];
        let mut features = [0.0_f32; 12];
        for (i, &freq) in BAND_FREQS.iter().enumerate() {
            let power = goertzel_power(&residual, freq, self.sample_rate_hz);
            features[i] = (1.0 + power * 100.0).ln();
        }
        features[8] = zero_crossing_rate(&residual);

        let chunk = (residual.len() / 3).max(1);
        for q in 0..3 {
            let start = (q * chunk).min(residual.len());
            let end = ((q + 1) * chunk).min(residual.len());
            features[9 + q] = if start < end {
                rms(&residual[start..end])
            } else {
                0.0
            };
        }

        let mut acc = vec![0.0_f32; self.dim];
        for (idx, &val) in features.iter().enumerate() {
            if val.abs() > 1e-6 {
                accumulate_hashed_feature(&mut acc, self.seed, 0x10, &[idx as u8], val);
            }
        }
        let embedding = if residual_energy > 1e-5 {
            normalize_unit(&acc)
        } else {
            vec![0.0_f32; self.dim]
        };

        AudioFrameAnalysis {
            embedding,
            rms_energy,
            residual_energy,
            echo_correlation,
            user_speaking,
        }
    }
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0_usize;
    for w in samples.windows(2) {
        if (w[0] >= 0.0 && w[1] < 0.0) || (w[0] < 0.0 && w[1] >= 0.0) {
            crossings += 1;
        }
    }
    crossings as f32 / (samples.len() - 1) as f32
}

fn goertzel_power(samples: &[f32], target_freq: f32, sample_rate: f32) -> f32 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let omega = 2.0 * PI * (target_freq / sample_rate);
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0_f32;
    let mut s_prev2 = 0.0_f32;
    for &x in samples {
        let s = x + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    let power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
    (power.max(0.0)) / (n as f32 * n as f32)
}

/// Deterministic spatial RGB visual frame encoder (4x4 cell luminance, color, red-alert, edge energy).
#[derive(Debug, Clone)]
pub struct VisionFrameEncoder {
    dim: usize,
    seed: u64,
}

impl VisionFrameEncoder {
    pub fn new(dim: usize, seed: u64) -> Result<Self, CoreError> {
        if dim == 0 {
            return Err(CoreError::InvalidConfig(
                "VisionFrameEncoder dim must be > 0".into(),
            ));
        }
        Ok(Self { dim, seed })
    }

    /// Encodes a packed RGB8 (`3 * width * height`) frame into a unit `R^d` embedding.
    pub fn encode_rgb(
        &self,
        width: usize,
        height: usize,
        rgb: &[u8],
    ) -> Result<Vec<f32>, CoreError> {
        let expected = width.saturating_mul(height).saturating_mul(3);
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: rgb.len(),
                context: "VisionFrameEncoder::encode_rgb",
            });
        }

        const GRID: usize = 4;
        let mut acc = vec![0.0_f32; self.dim];

        for gy in 0..GRID {
            let y0 = gy * height / GRID;
            let y1 = ((gy + 1) * height / GRID).max(y0 + 1).min(height);
            for gx in 0..GRID {
                let x0 = gx * width / GRID;
                let x1 = ((gx + 1) * width / GRID).max(x0 + 1).min(width);

                let mut sum_r = 0.0_f64;
                let mut sum_g = 0.0_f64;
                let mut sum_b = 0.0_f64;
                let mut edge = 0.0_f64;
                let mut count = 0_usize;

                for y in y0..y1 {
                    for x in x0..x1 {
                        let off = (y * width + x) * 3;
                        let r = f64::from(rgb[off]) / 255.0;
                        let g = f64::from(rgb[off + 1]) / 255.0;
                        let b = f64::from(rgb[off + 2]) / 255.0;
                        sum_r += r;
                        sum_g += g;
                        sum_b += b;
                        if x + 1 < x1 {
                            let roff = (y * width + (x + 1)) * 3;
                            let dr = (f64::from(rgb[roff]) - f64::from(rgb[off])).abs() / 255.0;
                            let dg =
                                (f64::from(rgb[roff + 1]) - f64::from(rgb[off + 1])).abs() / 255.0;
                            let db =
                                (f64::from(rgb[roff + 2]) - f64::from(rgb[off + 2])).abs() / 255.0;
                            edge += (dr + dg + db) / 3.0;
                        }
                        count += 1;
                    }
                }

                let inv = 1.0 / (count.max(1) as f64);
                let mr = (sum_r * inv) as f32;
                let mg = (sum_g * inv) as f32;
                let mb = (sum_b * inv) as f32;
                let lum = 0.299 * mr + 0.587 * mg + 0.114 * mb;
                let red_dominance = (mr - 0.5 * (mg + mb)).max(0.0);
                let edge_mean = (edge * inv) as f32;

                let cell_id = (gy * GRID + gx) as u8;
                let feats = [lum, mr - mb, mg - mb, red_dominance * 2.0, edge_mean];
                for (ch, &val) in feats.iter().enumerate() {
                    accumulate_hashed_feature(&mut acc, self.seed, 0x20, &[cell_id, ch as u8], val);
                }
            }
        }

        Ok(normalize_unit(&acc))
    }
}
