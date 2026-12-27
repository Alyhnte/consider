//! Pluggable neural codec traits (`AudioCodec`, `VisionCodec`) and `BLAKE3`-verified
//! linear projection adapters (`LinearNeuralAdapter`) for mapping external neural
//! embeddings (e.g., Mimi audio frames or ViT visual tokens) into `cognitive-core` `R^d`.

use std::fs;
use std::path::Path;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cognitive_core::CoreError;
use cognitive_core::math::normalize_unit;
use cognitive_perception::{
    AudioFrameAnalysis, AudioFrameEncoder, EchoTracker, VisionFrameEncoder,
};

const ADAPTER_MAGIC: &[u8; 8] = b"NADP0001";

/// Pluggable 80 ms streaming audio encoder (acoustic DSP or neural codec such as Mimi).
pub trait AudioCodec: Send + Sync {
    fn dim(&self) -> usize;
    fn encode_frame(&self, pcm_16k: &[f32], echo: Option<&EchoTracker>) -> AudioFrameAnalysis;
}

/// Pluggable visual frame encoder (spatial RGB DSP or pretrained ViT/SigLIP backbone).
pub trait VisionCodec: Send + Sync {
    fn dim(&self) -> usize;
    fn encode_rgb(&self, width: usize, height: usize, rgb: &[u8]) -> Result<Vec<f32>, CoreError>;
}

/// Default zero-dependency streaming audio codec backed by `AudioFrameEncoder`.
#[derive(Debug, Clone)]
pub struct DefaultAudioCodec {
    dim: usize,
    inner: AudioFrameEncoder,
}

impl DefaultAudioCodec {
    pub fn new(dim: usize, sample_rate_hz: f32, vad_threshold: f32, seed: u64) -> Result<Self, CoreError> {
        Ok(Self {
            dim,
            inner: AudioFrameEncoder::new(dim, sample_rate_hz, vad_threshold, seed)?,
        })
    }
}

impl AudioCodec for DefaultAudioCodec {
    fn dim(&self) -> usize {
        self.dim
    }

    fn encode_frame(&self, pcm_16k: &[f32], echo: Option<&EchoTracker>) -> AudioFrameAnalysis {
        self.inner.encode(pcm_16k, echo)
    }
}

/// Default zero-dependency visual codec backed by `VisionFrameEncoder`.
#[derive(Debug, Clone)]
pub struct DefaultVisionCodec {
    dim: usize,
    inner: VisionFrameEncoder,
}

impl DefaultVisionCodec {
    pub fn new(dim: usize, seed: u64) -> Result<Self, CoreError> {
        Ok(Self {
            dim,
            inner: VisionFrameEncoder::new(dim, seed)?,
        })
    }
}

impl VisionCodec for DefaultVisionCodec {
    fn dim(&self) -> usize {
        self.dim
    }

    fn encode_rgb(&self, width: usize, height: usize, rgb: &[u8]) -> Result<Vec<f32>, CoreError> {
        self.inner.encode_rgb(width, height, rgb)
    }
}

/// Linear neural projection adapter (`y = Normalize(W * x + b)`) bridging external
/// pretrained neural encoders (e.g., 512-d Mimi or 768-d ViT) into cognitive space `R^d`,
/// with `BLAKE3`-signed `NADP0001` binary weight checkpoints.
#[derive(Debug, Clone)]
pub struct LinearNeuralAdapter {
    input_dim: usize,
    output_dim: usize,
    /// Row-major `(output_dim x input_dim)`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LinearNeuralAdapter {
    pub fn new_random(input_dim: usize, output_dim: usize, seed: u64) -> Result<Self, CoreError> {
        if input_dim == 0 || output_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "LinearNeuralAdapter input_dim and output_dim must be > 0".into(),
            ));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let scale = (1.0 / input_dim as f32).sqrt();
        let weight = (0..(output_dim * input_dim))
            .map(|_| rng.gen_range(-scale..scale))
            .collect();
        let bias = vec![0.0_f32; output_dim];
        Ok(Self {
            input_dim,
            output_dim,
            weight,
            bias,
        })
    }

    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Projects an external neural embedding `x in R^{input_dim}` into unit `R^{output_dim}`.
    pub fn project(&self, input: &[f32]) -> Result<Vec<f32>, CoreError> {
        if input.len() != self.input_dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.input_dim,
                actual: input.len(),
                context: "LinearNeuralAdapter::project",
            });
        }
        let mut out = vec![0.0_f32; self.output_dim];
        for (o, out_o) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.input_dim..(o + 1) * self.input_dim];
            let mut sum = f64::from(self.bias[o]);
            for (&w, &x) in row.iter().zip(input.iter()) {
                sum += f64::from(w) * f64::from(x);
            }
            *out_o = sum as f32;
        }
        Ok(normalize_unit(&out))
    }

    /// Saves adapter weights to a `BLAKE3`-verified `NADP0001` binary checkpoint.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), CoreError> {
        let mut bytes = Vec::with_capacity(8 + 16 + (self.weight.len() + self.bias.len()) * 4 + 32);
        bytes.extend_from_slice(ADAPTER_MAGIC);
        bytes.extend_from_slice(&(self.input_dim as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.output_dim as u64).to_le_bytes());
        for &v in self.weight.iter().chain(self.bias.iter()) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let hash = blake3::hash(&bytes);
        bytes.extend_from_slice(hash.as_bytes());
        fs::write(path, bytes).map_err(|e| CoreError::Io(format!("adapter write failed: {e}")))
    }

    /// Loads and verifies a `NADP0001` neural adapter checkpoint, rejecting any 1-bit tampering.
    pub fn load_checkpoint(path: &Path) -> Result<Self, CoreError> {
        let bytes =
            fs::read(path).map_err(|e| CoreError::Io(format!("adapter read failed: {e}")))?;
        if bytes.len() < 8 + 16 + 32 {
            return Err(CoreError::InvalidConfig("adapter file too short".into()));
        }
        let payload_len = bytes.len() - 32;
        let expected_hash = blake3::hash(&bytes[..payload_len]);
        if expected_hash.as_bytes() != &bytes[payload_len..] {
            return Err(CoreError::InvalidConfig(
                "adapter BLAKE3 integrity check failed".into(),
            ));
        }
        if &bytes[..8] != ADAPTER_MAGIC {
            return Err(CoreError::InvalidConfig(
                "invalid adapter magic header".into(),
            ));
        }
        let input_dim = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .map_err(|_| CoreError::InvalidConfig("corrupt input_dim".into()))?,
        ) as usize;
        let output_dim = u64::from_le_bytes(
            bytes[16..24]
                .try_into()
                .map_err(|_| CoreError::InvalidConfig("corrupt output_dim".into()))?,
        ) as usize;
        if input_dim == 0 || output_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "adapter dimensions must be > 0".into(),
            ));
        }
        let w_len = output_dim * input_dim;
        let expected_floats = w_len + output_dim;
        if 24 + expected_floats * 4 != payload_len {
            return Err(CoreError::InvalidConfig(
                "adapter payload length mismatch".into(),
            ));
        }
        let mut floats = Vec::with_capacity(expected_floats);
        for &chunk in bytes[24..payload_len].as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(CoreError::InvalidConfig(
                    "adapter contains non-finite weight".into(),
                ));
            }
            floats.push(v);
        }
        let weight = floats[..w_len].to_vec();
        let bias = floats[w_len..].to_vec();
        Ok(Self {
            input_dim,
            output_dim,
            weight,
            bias,
        })
    }
}
