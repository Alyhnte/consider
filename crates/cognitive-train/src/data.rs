//! Streaming `.txt` / `.jsonl` text corpus reader and pure-Rust RIFF/WAV (PCM16 & Float32)
//! loader with automatic resampling into 16 kHz 80 ms (`1280`-sample) cognitive audio frames.

use std::fs;
use std::path::{Path, PathBuf};

use image::{ImageFormat, RgbImage};
use serde::Deserialize;

use cognitive_core::CoreError;
use cognitive_media::LinearMonoResampler;

/// One synchronized vision training sample from a `.jsonl` manifest (`vision_manifest.jsonl`).
#[derive(Debug, Clone, Deserialize)]
pub struct VisionManifestEntry {
    /// Path to a PNG/JPEG/BMP/WebP image file (relative to the manifest file's directory or absolute).
    pub image: String,
    /// Optional caption / OCR / UI description aligned with the image for 3-modality LM training.
    #[serde(default)]
    pub caption: Option<String>,
    /// Optional target visual salience/urgency score in `[0, 1]` (default `0.25`).
    #[serde(default)]
    pub salience: Option<f32>,
    /// Optional explicit Fovea focus center `[cx, cy]` in `[0, 1] x [0, 1]`.
    #[serde(default)]
    pub focus: Option<[f32; 2]>,
}

/// Decoded RGB24 image sample ready for `FoveatedDualStreamPreprocessor` + `ConsiderVisionEncoder`.
#[derive(Debug, Clone)]
pub struct LoadedVisionSample {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub caption: Option<String>,
    pub salience: f32,
    pub focus: Option<[f32; 2]>,
}

/// Loads real PNG/JPEG/BMP/WebP images from:
/// 1. A `.jsonl` manifest (`VisionManifestEntry` lines),
/// 2. A directory of images (recursively scanned and sorted), or
/// 3. A single image file.
pub fn load_vision_dataset(
    path: impl AsRef<Path>,
    max_samples: usize,
) -> Result<Vec<LoadedVisionSample>, CoreError> {
    let path = path.as_ref();
    let mut out = Vec::new();

    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
    {
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let content = fs::read_to_string(path)
            .map_err(|e| CoreError::Io(format!("read vision manifest failed: {e}")))?;
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: VisionManifestEntry = serde_json::from_str(trimmed)
                .map_err(|e| CoreError::InvalidData(format!("invalid vision manifest line: {e}")))?;
            let img_path = {
                let p = PathBuf::from(&entry.image);
                if p.is_absolute() { p } else { base_dir.join(p) }
            };
            let (width, height, rgb) = decode_rgb24_image(&img_path)?;
            let salience = entry
                .salience
                .unwrap_or_else(|| estimate_red_alert_salience(&rgb))
                .clamp(0.0, 1.0);
            out.push(LoadedVisionSample {
                width,
                height,
                rgb,
                caption: entry.caption.filter(|c| !c.trim().is_empty()),
                salience,
                focus: entry.focus,
            });
            if max_samples > 0 && out.len() >= max_samples {
                break;
            }
        }
    } else {
        let mut img_paths = Vec::new();
        if path.is_dir() {
            collect_image_paths(path, &mut img_paths)?;
            img_paths.sort();
        } else {
            img_paths.push(path.to_path_buf());
        }
        for p in img_paths {
            let (width, height, rgb) = decode_rgb24_image(&p)?;
            let salience = estimate_red_alert_salience(&rgb);
            out.push(LoadedVisionSample {
                width,
                height,
                rgb,
                caption: None,
                salience,
                focus: None,
            });
            if max_samples > 0 && out.len() >= max_samples {
                break;
            }
        }
    }

    if out.is_empty() {
        return Err(CoreError::InvalidData(
            "vision dataset contained zero readable images".into(),
        ));
    }
    Ok(out)
}

/// Writes an RGB24 buffer to a real PNG file (used by fixtures, tests, and `demo-pipeline`).
pub fn write_png_rgb(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<(), CoreError> {
    let img = RgbImage::from_raw(width, height, rgb.to_vec()).ok_or_else(|| {
        CoreError::DimensionMismatch {
            expected: (width as usize) * (height as usize) * 3,
            actual: rgb.len(),
            context: "write_png_rgb",
        }
    })?;
    img.save_with_format(path.as_ref(), ImageFormat::Png)
        .map_err(|e| CoreError::Io(format!("failed writing PNG {}: {e}", path.as_ref().display())))
}

fn decode_rgb24_image(path: &Path) -> Result<(usize, usize, Vec<u8>), CoreError> {
    let img = image::open(path)
        .map_err(|e| CoreError::Io(format!("failed decoding image {}: {e}", path.display())))?;
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((w as usize, h as usize, rgb.into_raw()))
}

fn collect_image_paths(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CoreError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| CoreError::Io(format!("read image dir failed: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_image_paths(&p, out)?;
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let e = ext.to_ascii_lowercase();
            if matches!(e.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "webp") {
                out.push(p);
            }
        }
    }
    Ok(())
}

/// Heuristic default salience prior when a raw image directory has no explicit labels.
fn estimate_red_alert_salience(rgb: &[u8]) -> f32 {
    if rgb.len() < 3 {
        return 0.2;
    }
    let mut alert_px = 0_usize;
    let total = rgb.len() / 3;
    let step = (total / 4096).max(1);
    let mut sampled = 0_usize;
    for idx in (0..total).step_by(step) {
        let off = idx * 3;
        let r = rgb[off];
        let g = rgb[off + 1];
        let b = rgb[off + 2];
        if r > 180 && g < 80 && b < 80 {
            alert_px += 1;
        }
        sampled += 1;
    }
    let ratio = (alert_px as f32) / (sampled.max(1) as f32);
    (0.15 + ratio * 3.0).clamp(0.1, 0.95)
}

/// One synchronized full-duplex 80 ms training sample from `duplex_manifest.jsonl`.
#[derive(Debug, Clone, Deserialize)]
pub struct DuplexManifestEntry {
    pub text: String,
    pub user_wav: String,
    pub agent_wav: String,
    /// Per-tick `[psi_end, psi_cue, emergency]` ground-truth targets for `MM-When2Speak`.
    pub duplex_targets: Vec<[f32; 3]>,
}

/// Reads `duplex_manifest.jsonl` entries produced by `prepare_dataset.py`.
pub fn load_duplex_manifest(path: impl AsRef<Path>) -> Result<Vec<DuplexManifestEntry>, CoreError> {
    let content = fs::read_to_string(path.as_ref())
        .map_err(|e| CoreError::Io(format!("read duplex manifest failed: {e}")))?;
    let mut entries = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: DuplexManifestEntry = serde_json::from_str(trimmed)
            .map_err(|e| CoreError::InvalidData(format!("invalid duplex manifest line: {e}")))?;
        entries.push(item);
    }
    Ok(entries)
}

/// Loads all 80 ms (`1280`-sample @ 16 kHz) mono frames from either a single `.wav` file
/// or recursively across a directory of `.wav` files, capped at `max_frames` when non-zero.
pub fn load_wav_dir_or_file_80ms_frames(
    path: impl AsRef<Path>,
    max_frames: usize,
) -> Result<Vec<Vec<f32>>, CoreError> {
    let path = path.as_ref();
    let mut wav_paths: Vec<PathBuf> = Vec::new();
    if path.is_dir() {
        collect_wav_paths(path, &mut wav_paths)?;
        wav_paths.sort();
    } else {
        wav_paths.push(path.to_path_buf());
    }

    let mut all_frames = Vec::new();
    for wp in wav_paths {
        if let Ok(frames) = load_wav_80ms_frames(&wp) {
            for f in frames {
                all_frames.push(f);
                if max_frames > 0 && all_frames.len() >= max_frames {
                    return Ok(all_frames);
                }
            }
        }
    }
    Ok(all_frames)
}

fn collect_wav_paths(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CoreError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| CoreError::Io(format!("read wav dir failed: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_wav_paths(&p, out)?;
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            out.push(p);
        }
    }
    Ok(())
}

/// Reads UTF-8 text documents from a `.txt` file, `.jsonl` (`{"text": "..."}`), or directory.
pub fn load_text_corpus(path: impl AsRef<Path>) -> Result<Vec<String>, CoreError> {
    let path = path.as_ref();
    let mut docs = Vec::new();
    if path.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(path)
            .map_err(|e| CoreError::Io(format!("read corpus dir failed: {e}")))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_file() {
                load_single_text_file(&p, &mut docs)?;
            }
        }
    } else {
        load_single_text_file(path, &mut docs)?;
    }
    if docs.is_empty() {
        return Err(CoreError::InvalidData(
            "text corpus contained zero non-empty documents".into(),
        ));
    }
    Ok(docs)
}

fn load_single_text_file(path: &Path, out: &mut Vec<String>) -> Result<(), CoreError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "txt" && ext != "jsonl" && ext != "md" {
        return Ok(());
    }
    let content = fs::read_to_string(path)
        .map_err(|e| CoreError::Io(format!("failed reading {}: {e}", path.display())))?;

    if ext == "jsonl" {
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                && let Some(text) = val.get("text").and_then(|v| v.as_str())
                && !text.trim().is_empty()
            {
                out.push(text.to_string());
            }
        }
    } else {
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    Ok(())
}

/// Pure-Rust RIFF/WAV reader supporting PCM16 (`format=1`) and IEEE Float32 (`format=3`),
/// automatically downmixing & resampling into exact 80 ms (`1280`-sample) 16 kHz mono frames.
pub fn load_wav_80ms_frames(path: impl AsRef<Path>) -> Result<Vec<Vec<f32>>, CoreError> {
    let bytes = fs::read(path.as_ref())
        .map_err(|e| CoreError::Io(format!("failed reading wav file: {e}")))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(CoreError::InvalidData("invalid RIFF/WAVE header".into()));
    }

    let mut pos = 12_usize;
    let mut audio_fmt = 0_u16;
    let mut channels = 0_u16;
    let mut sample_rate = 0_u32;
    let mut bits_per_sample = 0_u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            break;
        }
        let chunk = &bytes[pos..pos + chunk_size];
        if chunk_id == b"fmt " && chunk.len() >= 16 {
            audio_fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }
        pos += chunk_size + (chunk_size & 1); // RIFF word alignment
    }

    let raw_data =
        data_slice.ok_or_else(|| CoreError::InvalidData("WAV file missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(CoreError::InvalidData(
            "WAV file missing valid fmt chunk".into(),
        ));
    }

    let interleaved: Vec<f32> = match (audio_fmt, bits_per_sample) {
        (1, 16) => raw_data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
            .collect(),
        (3, 32) => raw_data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        _ => {
            return Err(CoreError::InvalidData(format!(
                "unsupported WAV format={audio_fmt}, bits={bits_per_sample} (supported: PCM16, Float32)"
            )));
        }
    };

    let mut resampler = LinearMonoResampler::new(sample_rate, 16_000, usize::from(channels), 1280)?;
    Ok(resampler.push_interleaved(&interleaved))
}

/// Writes a mono 16 kHz PCM16 WAV file (handy for synthesizing test fixtures and saving TTS outputs).
pub fn write_wav_pcm16_16k(path: impl AsRef<Path>, samples: &[f32]) -> Result<(), CoreError> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&16_000_u32.to_le_bytes());
    out.extend_from_slice(&32_000_u32.to_le_bytes()); // byte rate
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path.as_ref(), out)
        .map_err(|e| CoreError::Io(format!("failed writing wav file: {e}")))
}
