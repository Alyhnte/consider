#![recursion_limit = "256"]
//! Native Rust training CLI (`cognitive-train`) for the `consider` Multilingual Omni-LLM stack.
//!
//! Runs natively on AMD Radeon RX 7900 XTX / NVIDIA / Apple / Intel GPUs via `--features gpu`
//! (`burn/wgpu`) or CPU (`NdArray`), with no parameter-size ceiling (`tiny`, `nano`, `small`,
//! `medium`, `base`, or arbitrary `--d-model` / `--num-layers` / `--num-heads` / `--ffn-dim`).
//!
//! Subcommands:
//! - `train-tokenizer --data <path> --out <tokenizer.json> [--vocab-size 32768]`
//! - `train-codec     --wav <file_or_dir> --out-dir <dir> [--steps 200] [--batch-size 4] [--resume <dir>]`
//! - `train-lm        --data <path> --tokenizer <tok.json> --out-dir <dir> [--preset tiny|nano|small|medium|base] [--steps 500] [--resume <dir>]`
//! - `export-onnx     [--lm-dir <dir>] [--codec-dir <dir>] --out-dir <dir> [--seq-len 8]`
//! - `demo-pipeline   --out-dir <dir> [--steps 20]`

pub mod data;
pub mod optim_v10;
pub mod post_train_v10;
pub mod reasoning;

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::backend::Autodiff;
#[cfg(any(feature = "gpu", feature = "gpu-rocm"))]
use burn::backend::autodiff::checkpoint::strategy::BalancedCheckpointing;
use burn::grad_clipping::GradientClippingConfig;
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::ElementConversion;

use cognitive_codec::{
    AudioCodecConfig, RfsqAudioCodec, load_codec_safetensors, reconstruction_loss,
    save_codec_safetensors,
};
use cognitive_core::CoreError;
use cognitive_export::{export_codec_to_onnx, export_lm_to_onnx, export_vision_to_onnx};
use cognitive_lm::{
    CognitiveLm, CognitiveLmConfig, load_lm_safetensors, omni_training_loss, save_lm_safetensors,
};
use cognitive_tokenizer::{MorphBpeConfig, MorphBpeTokenizer, SpecialTokens, Tokenizer};
use cognitive_vision::{
    ConsiderVisionEncoder, FoveaConfig, FoveatedDualStreamPreprocessor, VisionEncoderConfig,
    extract_chw_patches, load_vision_safetensors, save_vision_safetensors, vision_training_loss,
};

#[cfg(feature = "gpu-rocm-bf16")]
pub(crate) type ActiveBackend = burn::backend::Rocm<burn::tensor::bf16, i32>;
#[cfg(all(feature = "gpu-rocm", not(feature = "gpu-rocm-bf16")))]
pub(crate) type ActiveBackend = burn::backend::Rocm<f32, i32>;
#[cfg(all(feature = "gpu-bf16", not(feature = "gpu-rocm")))]
pub(crate) type ActiveBackend = burn::backend::Wgpu<burn::tensor::bf16, i32>;
#[cfg(all(feature = "gpu-f16", not(feature = "gpu-bf16"), not(feature = "gpu-rocm")))]
pub(crate) type ActiveBackend = burn::backend::Wgpu<burn::tensor::f16, i32>;
#[cfg(all(feature = "gpu", not(feature = "gpu-f16"), not(feature = "gpu-bf16"), not(feature = "gpu-rocm")))]
pub(crate) type ActiveBackend = burn::backend::Wgpu<f32, i32>;
#[cfg(all(not(feature = "gpu"), not(feature = "gpu-rocm")))]
pub(crate) type ActiveBackend = burn::backend::NdArray<f32>;

#[cfg(any(feature = "gpu", feature = "gpu-rocm"))]
pub(crate) type TrainBackend = Autodiff<ActiveBackend, BalancedCheckpointing>;
#[cfg(all(not(feature = "gpu"), not(feature = "gpu-rocm")))]
pub(crate) type TrainBackend = Autodiff<ActiveBackend>;

pub(crate) fn active_backend_name() -> &'static str {
    #[cfg(feature = "gpu-rocm-bf16")]
    {
        "ROCm/HIP GPU BF16 + 64KB LDS + BalancedCheckpointing (burn/rocm)"
    }
    #[cfg(all(feature = "gpu-rocm", not(feature = "gpu-rocm-bf16")))]
    {
        "ROCm/HIP GPU F32 + 64KB LDS + BalancedCheckpointing (burn/rocm)"
    }
    #[cfg(all(feature = "gpu-bf16", not(feature = "gpu-rocm")))]
    {
        "WGPU/Vulkan GPU BF16 + BalancedCheckpointing (burn/wgpu)"
    }
    #[cfg(all(feature = "gpu-f16", not(feature = "gpu-bf16"), not(feature = "gpu-rocm")))]
    {
        "WGPU/Vulkan GPU F16 + BalancedCheckpointing (burn/wgpu)"
    }
    #[cfg(all(feature = "gpu", not(feature = "gpu-f16"), not(feature = "gpu-bf16"), not(feature = "gpu-rocm")))]
    {
        "WGPU/Vulkan GPU F32 + BalancedCheckpointing (burn/wgpu)"
    }
    #[cfg(all(not(feature = "gpu"), not(feature = "gpu-rocm")))]
    {
        "CPU (NdArray)"
    }
}

fn main() -> Result<(), CoreError> {
    // Deep Burn autodiff/fusion graphs (20+ layers) can exceed Windows' default 1 MB main stack.
    let builder = std::thread::Builder::new()
        .name("cognitive-train-main".into())
        .stack_size(32 * 1024 * 1024);
    let handle = builder
        .spawn(run_cli)
        .map_err(|e| CoreError::Io(format!("spawn main worker failed: {e}")))?;
    match handle.join() {
        Ok(res) => res,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

fn run_cli() -> Result<(), CoreError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "train-tokenizer" => cmd_train_tokenizer(&args[1..]),
        "train-tokenizer-from-tokbin" => cmd_train_tokenizer_from_tokbin(&args[1..]),
        "retokenize-tokbin" => cmd_retokenize_tokbin(&args[1..]),
        "train-codec" => cmd_train_codec(&args[1..]),
        "train-vision" => cmd_train_vision(&args[1..]),
        "train-lm" => cmd_train_lm(&args[1..]),
        "train-v10" => post_train_v10::cmd_train_v10(&args[1..]),
        "train-sft-v10" => post_train_v10::cmd_train_sft_v10(&args[1..]),
        "train-rlvr-v10" => post_train_v10::cmd_train_rlvr_v10(&args[1..]),
        "train-polish-v10" => post_train_v10::cmd_train_polish_v10(&args[1..]),
        "infer-v10" => post_train_v10::cmd_infer_v10(&args[1..]),
        "parity-v10" => post_train_v10::cmd_parity_v10(&args[1..]),
        "export-onnx" => cmd_export_onnx(&args[1..]),
        "demo-pipeline" => cmd_demo_pipeline(&args[1..]),
        other => Err(CoreError::InvalidConfig(format!(
            "unknown subcommand `{other}` (run with --help)"
        ))),
    }
}

fn print_usage() {
    println!(
        "cognitive-train — Native Rust Omni-LLM Trainer & Superintelligence-1 Reasoning Pipeline ({})\n\
         SUBCOMMANDS:\n\
         \x20 train-tokenizer  --data <path> --out <tokenizer.json> [--vocab-size 32768] [--min-freq 2]\n\
         \x20 train-codec      --wav <file_or_dir> --out-dir <dir> [--steps 200] [--batch-size 4]\n\
         \x20 train-vision     --out-dir <dir> [--images <path>] [--preset tiny|nano|small|hd|uhd]\n\
         \x20 train-lm         --data <path> --tokenizer <tok.json> --out-dir <dir> [--preset tiny|nano|small|medium|base]\n\
         \x20 train-v10        --tokenizer <tok.json> (--token-cache <.tokbin> | --data <path>) --out-dir <dir> [--preset v10-final|v10-si1|v10-nano|v10-tiny] [--schedule wsd_linear|wsd|cosine] [--ortho polar_switch|polar_express] [--steps 50]\n\
         \x20 train-sft-v10    --resume <dir> --tokenizer <tok.json> --out-dir <dir> [--data <sft.jsonl>] [--steps 20] [--lr 2e-4]\n\
         \x20 train-rlvr-v10   --resume <dir> --tokenizer <tok.json> --out-dir <dir> [--data <rlvr.jsonl>] [--steps 10] [--group-size 4] [--kl-coef 0.005]\n\
         \x20 train-polish-v10 --resume <dir> --tokenizer <tok.json> --out-dir <dir> [--steps 10] [--kl-coef 0.50]\n\
         \x20 infer-v10        --model <dir> --tokenizer <tok.json> --prompt \"...\" [--effort none|low|medium|high] [--max-tokens 48] [--mtp-speculative]\n\
         \x20 parity-v10       --model <dir> [--ids 1,42,100,256,512,777]\n\
         \x20 export-onnx      [--lm-dir <dir>] [--codec-dir <dir>] [--vision-dir <dir>] --out-dir <dir> [--seq-len 8]\n\
         \x20 demo-pipeline    --out-dir <dir> [--steps 25]",
        active_backend_name()
    );
}

pub(crate) fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, max_lr: f64, min_lr: f64) -> f64 {
    if total_steps <= 1 {
        return max_lr;
    }
    let w = warmup_steps.min(total_steps / 2);
    if w > 0 && step < w {
        return max_lr * ((step + 1) as f64 / w as f64);
    }
    let progress = ((step.saturating_sub(w)) as f64 / (total_steps.saturating_sub(w).max(1)) as f64)
        .clamp(0.0, 1.0);
    let cos_decay = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (max_lr - min_lr) * cos_decay
}

fn cmd_train_tokenizer(args: &[String]) -> Result<(), CoreError> {
    let data_path = flag_val(args, "--data")
        .ok_or_else(|| CoreError::InvalidConfig("missing --data <path>".into()))?;
    let out_path = flag_val(args, "--out")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out <tokenizer.json>".into()))?;
    let vocab_size = flag_val(args, "--vocab-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768_usize);
    let min_frequency = flag_val(args, "--min-freq")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_usize);
    let max_docs = flag_val(args, "--max-docs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0_usize);
    let single_digit = args.iter().any(|a| a == "--single-digit-numbers");

    let t0 = Instant::now();
    let mut docs = data::load_text_corpus(&data_path)?;
    if max_docs > 0 && docs.len() > max_docs {
        // Uniformly stride-sample across the corpus so all domains stay balanced
        let step = (docs.len() / max_docs).max(1);
        docs = docs.into_iter().step_by(step).take(max_docs).collect();
    }
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let tok = MorphBpeTokenizer::train(
        &refs,
        MorphBpeConfig {
            vocab_size,
            min_frequency,
            use_morph_constraints: true,
            single_digit_numbers: single_digit,
        },
    )?;
    if let Some(parent) = Path::new(&out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::Io(format!("create tokenizer dir failed: {e}")))?;
    }
    tok.save_json(&out_path)?;
    println!(
        "[cognitive-train] MorphBPE saved to `{out_path}` (docs={}, vocab_size={}, merges={}, single_digit={}, elapsed={:.2}s)",
        docs.len(),
        tok.vocab_size(),
        tok.num_merges(),
        tok.single_digit_numbers(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Decodes a balanced document sample from one or more comma-separated `.tokbin` caches using
/// `--old-tok` and trains a fresh `MorphBpeTokenizer` (with `--single-digit-numbers` support).
fn cmd_train_tokenizer_from_tokbin(args: &[String]) -> Result<(), CoreError> {
    use std::io::{BufReader, Read};

    let old_tok_path = flag_val(args, "--old-tok")
        .ok_or_else(|| CoreError::InvalidConfig("missing --old-tok <old.json>".into()))?;
    let inputs_str = flag_val(args, "--in")
        .ok_or_else(|| CoreError::InvalidConfig("missing --in <a.tokbin[,b.tokbin]>".into()))?;
    let out_path = flag_val(args, "--out")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out <new.json>".into()))?;
    let vocab_size: usize = flag_val(args, "--vocab-size").and_then(|s| s.parse().ok()).unwrap_or(32_768);
    let min_frequency: usize = flag_val(args, "--min-freq").and_then(|s| s.parse().ok()).unwrap_or(2);
    let max_docs_per_file: usize = flag_val(args, "--max-docs-per-file").and_then(|s| s.parse().ok()).unwrap_or(40_000);
    let stride_docs: usize = flag_val(args, "--stride-docs").and_then(|s| s.parse().ok()).unwrap_or(4).max(1);
    let single_digit = args.iter().any(|a| a == "--single-digit-numbers");

    let t0 = Instant::now();
    let old_tok = MorphBpeTokenizer::load_json(&old_tok_path)?;
    let mut docs: Vec<String> = Vec::new();

    for path in inputs_str.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let f = fs::File::open(path)
            .map_err(|e| CoreError::Io(format!("open `{path}` failed: {e}")))?;
        let mut reader = BufReader::with_capacity(8 * 1024 * 1024, f);
        let mut buf = vec![0_u8; 4 * 1024 * 1024];
        let mut cur_ids: Vec<u32> = Vec::with_capacity(1024);
        let mut seen_docs = 0_usize;
        let mut kept_docs = 0_usize;

        'file_loop: loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| CoreError::Io(format!("read `{path}` failed: {e}")))?;
            if n == 0 {
                break;
            }
            for ch in buf[..n].chunks_exact(4) {
                let id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if id == SpecialTokens::BOS {
                    cur_ids.clear();
                } else if id == SpecialTokens::EOS {
                    if !cur_ids.is_empty() {
                        if seen_docs.is_multiple_of(stride_docs) {
                            let s = old_tok.decode_lossy(&cur_ids);
                            if s.len() >= 16 {
                                // Cap per-doc length for tokenizer training speed & domain balance
                                let capped = if s.len() > 4096 {
                                    let mut end = 4096;
                                    while end > 0 && !s.is_char_boundary(end) {
                                        end -= 1;
                                    }
                                    s[..end].to_string()
                                } else {
                                    s
                                };
                                docs.push(capped);
                                kept_docs += 1;
                            }
                        }
                        seen_docs += 1;
                        cur_ids.clear();
                        if kept_docs >= max_docs_per_file {
                            break 'file_loop;
                        }
                    }
                } else if id >= SpecialTokens::BYTE_OFFSET {
                    cur_ids.push(id);
                }
            }
        }
        println!(
            "[train-tokenizer-from-tokbin] sampled {kept_docs} docs (scanned {seen_docs}) from `{path}`"
        );
    }

    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let new_tok = MorphBpeTokenizer::train(
        &refs,
        MorphBpeConfig {
            vocab_size,
            min_frequency,
            use_morph_constraints: true,
            single_digit_numbers: single_digit,
        },
    )?;
    if let Some(parent) = Path::new(&out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::Io(format!("create tokenizer dir failed: {e}")))?;
    }
    new_tok.save_json(&out_path)?;
    println!(
        "[train-tokenizer-from-tokbin] Saved `{out_path}` (docs={}, vocab_size={}, merges={}, single_digit={}, elapsed={:.2}s)",
        docs.len(),
        new_tok.vocab_size(),
        new_tok.num_merges(),
        new_tok.single_digit_numbers(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Streaming Pure-Rust `.tokbin` retokenizer preserving exact `BOS`/`EOS` document boundaries.
fn cmd_retokenize_tokbin(args: &[String]) -> Result<(), CoreError> {
    use std::collections::HashMap;
    use std::io::{BufReader, BufWriter, Read, Write};

    let old_tok_path = flag_val(args, "--old-tok")
        .ok_or_else(|| CoreError::InvalidConfig("missing --old-tok <old.json>".into()))?;
    let new_tok_path = flag_val(args, "--new-tok")
        .ok_or_else(|| CoreError::InvalidConfig("missing --new-tok <new.json>".into()))?;
    let in_path = flag_val(args, "--in")
        .ok_or_else(|| CoreError::InvalidConfig("missing --in <old.tokbin>".into()))?;
    let out_path = flag_val(args, "--out")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out <new.tokbin>".into()))?;

    let t0 = Instant::now();
    let old_tok = MorphBpeTokenizer::load_json(&old_tok_path)?;
    let new_tok = MorphBpeTokenizer::load_json(&new_tok_path)?;

    let in_file = fs::File::open(&in_path)
        .map_err(|e| CoreError::Io(format!("open `{in_path}` failed: {e}")))?;
    if let Some(parent) = Path::new(&out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::Io(format!("create out dir failed: {e}")))?;
    }
    let out_file = fs::File::create(&out_path)
        .map_err(|e| CoreError::Io(format!("create `{out_path}` failed: {e}")))?;

    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, in_file);
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, out_file);
    let mut buf = vec![0_u8; 4 * 1024 * 1024];
    let mut cur_ids: Vec<u32> = Vec::with_capacity(4096);
    let mut enc_ids: Vec<u32> = Vec::with_capacity(4096);
    let mut out_bytes: Vec<u8> = Vec::with_capacity(16384);
    let mut cache: HashMap<String, Vec<u32>> = HashMap::with_capacity(65_536);

    let mut docs = 0_u64;
    let mut in_tokens = 0_u64;
    let mut out_tokens = 0_u64;

    let flush_doc = |cur_ids: &mut Vec<u32>,
                     enc_ids: &mut Vec<u32>,
                     out_bytes: &mut Vec<u8>,
                     cache: &mut HashMap<String, Vec<u32>>,
                     writer: &mut BufWriter<fs::File>,
                     docs: &mut u64,
                     out_tokens: &mut u64|
     -> Result<(), CoreError> {
        if cur_ids.is_empty() {
            return Ok(());
        }
        let text = old_tok.decode_lossy(cur_ids);
        enc_ids.clear();
        enc_ids.push(SpecialTokens::BOS);
        new_tok.encode_cached_into(&text, cache, enc_ids);
        enc_ids.push(SpecialTokens::EOS);

        out_bytes.clear();
        out_bytes.reserve(enc_ids.len() * 4);
        for &tid in enc_ids.iter() {
            out_bytes.extend_from_slice(&tid.to_le_bytes());
        }
        writer
            .write_all(out_bytes)
            .map_err(|e| CoreError::Io(format!("write `{out_path}` failed: {e}")))?;
        *out_tokens += enc_ids.len() as u64;
        *docs += 1;
        cur_ids.clear();
        Ok(())
    };

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| CoreError::Io(format!("read `{in_path}` failed: {e}")))?;
        if n == 0 {
            break;
        }
        for ch in buf[..n].chunks_exact(4) {
            let id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            in_tokens += 1;
            if id == SpecialTokens::BOS {
                flush_doc(
                    &mut cur_ids,
                    &mut enc_ids,
                    &mut out_bytes,
                    &mut cache,
                    &mut writer,
                    &mut docs,
                    &mut out_tokens,
                )?;
            } else if id == SpecialTokens::EOS {
                flush_doc(
                    &mut cur_ids,
                    &mut enc_ids,
                    &mut out_bytes,
                    &mut cache,
                    &mut writer,
                    &mut docs,
                    &mut out_tokens,
                )?;
            } else if id >= SpecialTokens::BYTE_OFFSET {
                cur_ids.push(id);
            }
        }
    }
    flush_doc(
        &mut cur_ids,
        &mut enc_ids,
        &mut out_bytes,
        &mut cache,
        &mut writer,
        &mut docs,
        &mut out_tokens,
    )?;
    writer
        .flush()
        .map_err(|e| CoreError::Io(format!("flush `{out_path}` failed: {e}")))?;

    let ratio = (out_tokens as f64) / (in_tokens.max(1) as f64);
    println!(
        "[retokenize-tokbin] `{in_path}` -> `{out_path}` | docs={docs} | in_toks={in_tokens} -> out_toks={out_tokens} (ratio={ratio:.4}x) | cache={} | elapsed={:.2}s",
        cache.len(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn cmd_train_codec(args: &[String]) -> Result<(), CoreError> {
    let wav_path = flag_val(args, "--wav")
        .ok_or_else(|| CoreError::InvalidConfig("missing --wav <file_or_dir>".into()))?;
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?;
    let steps: usize = flag_val(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    let batch_size: usize = flag_val(args, "--batch-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2)
        .max(1);
    let frames_per_clip: usize = flag_val(args, "--frames-per-clip")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .max(1);
    let max_frames: usize = flag_val(args, "--max-frames")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let lr: f64 = flag_val(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3e-3);
    let min_lr: f64 = flag_val(args, "--min-lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(lr * 0.1);
    let warmup_steps: usize = flag_val(args, "--warmup-steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or((steps / 10).min(20));
    let save_every: usize = flag_val(args, "--save-every")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let base_channels: usize = flag_val(args, "--base-channels")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let latent_dim: usize = flag_val(args, "--latent-dim")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let num_rfsq_stages: usize = flag_val(args, "--rfsq-stages")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);

    let frames = data::load_wav_dir_or_file_80ms_frames(&wav_path, max_frames)?;
    if frames.is_empty() {
        return Err(CoreError::InvalidData(
            "WAV source must contain at least one 80 ms frame (>= 1280 samples @ 16 kHz)".into(),
        ));
    }

    let clip_frames = frames_per_clip.min(frames.len());
    let eff_batch = batch_size.min((frames.len() / clip_frames).max(1));
    let device: <TrainBackend as Backend>::Device = Default::default();

    let (mut codec, cfg) = if let Some(resume_dir) = flag_val(args, "--resume") {
        let (loaded, loaded_cfg) = load_codec_safetensors::<TrainBackend>(&resume_dir, &device)?;
        println!("[cognitive-train::codec] Resumed SafeTensors checkpoint from `{resume_dir}`");
        (loaded, loaded_cfg)
    } else {
        let cfg = AudioCodecConfig {
            sample_rate_hz: 16_000,
            frame_samples: 1280,
            base_channels,
            latent_dim,
            num_rfsq_stages,
        };
        (RfsqAudioCodec::<TrainBackend>::new(&cfg, &device), cfg)
    };

    println!(
        "[cognitive-train::codec] backend={} | frames={} ({:.1}s) | batch={}x{} ({}ms) | C={} D={} K={} | multi-scale STFT+Mel loss",
        active_backend_name(),
        frames.len(),
        (frames.len() as f32) * 0.08,
        eff_batch,
        clip_frames,
        clip_frames * 80,
        cfg.base_channels,
        cfg.latent_dim,
        cfg.num_rfsq_stages
    );

    let adam_cfg = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)));
    #[cfg(feature = "gpu-f16")]
    let adam_cfg = adam_cfg.with_epsilon(1e-4);
    let mut optim = adam_cfg.init();

    let t0 = Instant::now();
    let mut last_loss = 0.0_f32;
    let total_chunks = (frames.len() / clip_frames).max(1);
    let log_every = (steps / 10).max(1);

    for step in 0..steps {
        let mut flat = Vec::with_capacity(eff_batch * clip_frames * 1280);
        for bi in 0..eff_batch {
            let chunk_idx = (step * eff_batch + bi) % total_chunks;
            let start = chunk_idx * clip_frames;
            for fi in 0..clip_frames {
                let idx = (start + fi) % frames.len();
                flat.extend_from_slice(&frames[idx]);
            }
        }

        let wav = Tensor::<TrainBackend, 1>::from_floats(flat.as_slice(), &device)
            .reshape([eff_batch, 1, clip_frames * 1280]);
        let cur_lr = cosine_lr(step, steps, warmup_steps, lr, min_lr);

        let out = codec.forward(wav.clone());
        let loss = reconstruction_loss(wav, out.reconstructed, out.rfsq.residual_loss);
        last_loss = loss.clone().into_scalar().elem::<f32>();

        if step == 0 || (step + 1) % log_every == 0 || (step + 1) == steps {
            let elapsed = t0.elapsed().as_secs_f32().max(1e-4);
            println!(
                "[cognitive-train::codec] step {}/{steps} loss={last_loss:.4} lr={cur_lr:.2e} ({:.1} step/s)",
                step + 1,
                (step + 1) as f32 / elapsed
            );
        }

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &codec);
        codec = optim.step(cur_lr, codec, grads);

        if save_every > 0 && (step + 1) % save_every == 0 && (step + 1) < steps {
            save_codec_safetensors(&codec.valid(), &cfg, &out_dir)?;
        }
    }

    save_codec_safetensors(&codec.valid(), &cfg, &out_dir)?;
    println!(
        "[cognitive-train] Saved SafeTensors RFSQ codec to `{out_dir}` (final_loss={last_loss:.4}, elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

struct PreparedAudioStream {
    /// Flattened user RFSQ code stream `[K][total_frames]`.
    user_codes: Vec<Vec<i32>>,
    /// Flattened agent RFSQ code stream `[K][total_frames]`.
    agent_codes: Vec<Vec<i32>>,
    /// Flattened duplex `[psi_end, psi_cue, emergency]` targets `[total_frames]`.
    duplex_targets: Vec<[f32; 3]>,
}

fn prepare_audio_streams_from_manifest(
    codec_dir: &str,
    manifest_path: &str,
    k_lm: usize,
    audio_vocab_size: usize,
) -> Result<PreparedAudioStream, CoreError> {
    let entries = data::load_duplex_manifest(manifest_path)?;
    if entries.is_empty() {
        return Err(CoreError::InvalidData("duplex manifest is empty".into()));
    }
    let cpu_dev: <burn::backend::NdArray<f32> as Backend>::Device = Default::default();
    let (codec, _cfg) = load_codec_safetensors::<burn::backend::NdArray<f32>>(codec_dir, &cpu_dev)?;

    let mut user_codes = vec![Vec::<i32>::new(); k_lm];
    let mut agent_codes = vec![Vec::<i32>::new(); k_lm];
    let mut duplex_targets = Vec::<[f32; 3]>::new();

    for entry in entries.iter().take(64) {
        let u_frames = data::load_wav_80ms_frames(&entry.user_wav).unwrap_or_default();
        let a_frames = data::load_wav_80ms_frames(&entry.agent_wav).unwrap_or_default();
        let n = u_frames.len().min(a_frames.len()).min(entry.duplex_targets.len());
        if n == 0 {
            continue;
        }
        let u_flat: Vec<f32> = u_frames[..n].iter().flat_map(|f| f.iter().copied()).collect();
        let a_flat: Vec<f32> = a_frames[..n].iter().flat_map(|f| f.iter().copied()).collect();
        let u_wav = Tensor::<burn::backend::NdArray<f32>, 1>::from_floats(u_flat.as_slice(), &cpu_dev)
            .reshape([1, 1, n * 1280]);
        let a_wav = Tensor::<burn::backend::NdArray<f32>, 1>::from_floats(a_flat.as_slice(), &cpu_dev)
            .reshape([1, 1, n * 1280]);

        let u_rfsq = codec.forward(u_wav).rfsq.codes;
        let a_rfsq = codec.forward(a_wav).rfsq.codes;
        for t in 0..n {
            for k in 0..k_lm {
                let uc = u_rfsq.get(k).map_or(0, |s| s[0][t] as usize % audio_vocab_size) as i32;
                let ac = a_rfsq.get(k).map_or(0, |s| s[0][t] as usize % audio_vocab_size) as i32;
                user_codes[k].push(uc);
                agent_codes[k].push(ac);
            }
            duplex_targets.push(entry.duplex_targets[t]);
        }
    }

    Ok(PreparedAudioStream {
        user_codes,
        agent_codes,
        duplex_targets,
    })
}

struct PreparedVisionStream {
    /// Visual embeddings `[num_samples][d_model]` encoded by `ConsiderVisionEncoder`.
    embeddings: Vec<Vec<f32>>,
    /// Optional captions aligned 1:1 with each visual sample.
    captions: Vec<Option<String>>,
}

fn prepare_vision_stream_from_dataset(
    vision_dir: &str,
    dataset_path: &str,
    expected_d_model: usize,
) -> Result<PreparedVisionStream, CoreError> {
    let samples = data::load_vision_dataset(dataset_path, 256)?;
    let cpu_dev: <burn::backend::NdArray<f32> as Backend>::Device = Default::default();
    let (vis_model, vis_cfg) =
        load_vision_safetensors::<burn::backend::NdArray<f32>>(vision_dir, &cpu_dev)?;
    if vis_cfg.out_dim != expected_d_model {
        return Err(CoreError::DimensionMismatch {
            expected: expected_d_model,
            actual: vis_cfg.out_dim,
            context: "train-lm --vision-dir out_dim must match CognitiveLmConfig::d_model",
        });
    }

    let mut pre = FoveatedDualStreamPreprocessor::new(FoveaConfig {
        stream_size: vis_cfg.stream_size,
        ..FoveaConfig::default()
    })?;
    let n = vis_cfg.num_patches_per_stream();
    let p_dim = vis_cfg.patch_raw_dim();
    let mut embeddings = Vec::with_capacity(samples.len());
    let mut captions = Vec::with_capacity(samples.len());

    for s in samples {
        pre.reset();
        let fov = pre.process_rgb(s.width, s.height, &s.rgb, s.focus)?;
        let g_p = extract_chw_patches(&fov.global_chw, vis_cfg.stream_size, vis_cfg.patch_size)?;
        let f_p = extract_chw_patches(&fov.fovea_chw, vis_cfg.stream_size, vis_cfg.patch_size)?;
        let g_t = Tensor::<burn::backend::NdArray<f32>, 1>::from_floats(g_p.as_slice(), &cpu_dev)
            .reshape([1, n, p_dim]);
        let f_t = Tensor::<burn::backend::NdArray<f32>, 1>::from_floats(f_p.as_slice(), &cpu_dev)
            .reshape([1, n, p_dim]);
        let out = vis_model.forward(g_t, f_t);
        let pooled: Vec<f32> = out
            .pooled_embed
            .into_data()
            .convert::<f32>()
            .into_vec()
            .unwrap_or_default();
        embeddings.push(pooled);
        captions.push(s.caption);
    }

    Ok(PreparedVisionStream {
        embeddings,
        captions,
    })
}

fn cmd_train_lm(args: &[String]) -> Result<(), CoreError> {
    let data_path = flag_val(args, "--data")
        .ok_or_else(|| CoreError::InvalidConfig("missing --data <path>".into()))?;
    let tok_path = flag_val(args, "--tokenizer")
        .ok_or_else(|| CoreError::InvalidConfig("missing --tokenizer <tokenizer.json>".into()))?;
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?;
    let preset = flag_val(args, "--preset").unwrap_or_else(|| "tiny".into());
    let steps: usize = flag_val(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let seq_len: usize = flag_val(args, "--seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8)
        .max(2);
    let batch_size: usize = flag_val(args, "--batch-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .max(1);
    let grad_accum: usize = flag_val(args, "--grad-accum")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let max_docs: usize = flag_val(args, "--max-docs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let token_cache = flag_val(args, "--token-cache");
    let pack_only = args.iter().any(|a| a == "--pack-only");
    let lr: f64 = flag_val(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3e-3);
    let min_lr: f64 = flag_val(args, "--min-lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(lr * 0.1);
    let warmup_steps: usize = flag_val(args, "--warmup-steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or((steps / 10).min(20));
    let save_every: usize = flag_val(args, "--save-every")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let (mut token_stream, doc_count) = if let Some(ref cache_path) = token_cache
        && Path::new(cache_path).is_file()
    {
        let raw = fs::read(cache_path)
            .map_err(|e| CoreError::Io(format!("read token cache failed: {e}")))?;
        let ids: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b))
            .collect();
        println!(
            "[cognitive-train::lm] Loaded {} cached tokens from `{cache_path}`",
            ids.len()
        );
        (ids, 0_usize)
    } else {
        let mut docs = data::load_text_corpus(&data_path)?;
        if max_docs > 0 && docs.len() > max_docs {
            docs.truncate(max_docs);
        }
        let n_docs = docs.len();
        // Pack corpus documents into a continuous BOS..EOS token stream
        let mut stream = Vec::with_capacity(n_docs * 64);
        for doc in &docs {
            stream.push(SpecialTokens::BOS as i32);
            for id in tok.encode(doc) {
                stream.push(id as i32);
            }
            stream.push(SpecialTokens::EOS as i32);
        }
        if let Some(ref cache_path) = token_cache {
            if let Some(parent) = Path::new(cache_path).parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            let mut bytes = Vec::with_capacity(stream.len() * 4);
            for &id in &stream {
                bytes.extend_from_slice(&id.to_le_bytes());
            }
            fs::write(cache_path, bytes)
                .map_err(|e| CoreError::Io(format!("write token cache failed: {e}")))?;
            println!(
                "[cognitive-train::lm] Saved {} packed tokens to `{cache_path}`",
                stream.len()
            );
        }
        (stream, n_docs)
    };
    if pack_only {
        return Ok(());
    }
    while token_stream.len() < (seq_len + 2) * batch_size {
        let existing = token_stream.clone();
        token_stream.extend_from_slice(&existing);
    }

    let device: <TrainBackend as Backend>::Device = Default::default();
    let (mut model, cfg) = if let Some(resume_dir) = flag_val(args, "--resume") {
        let (loaded, loaded_cfg) = load_lm_safetensors::<TrainBackend>(&resume_dir, &device)?;
        println!("[cognitive-train::lm] Resumed SafeTensors checkpoint from `{resume_dir}`");
        (loaded, loaded_cfg)
    } else {
        let mut cfg = match preset.as_str() {
            "nano" => CognitiveLmConfig::consider_nano(),
            "small" => CognitiveLmConfig::consider_small(),
            "medium" => CognitiveLmConfig::consider_medium(),
            "1b" | "small-1b" => CognitiveLmConfig::consider_1b(),
            "base" => CognitiveLmConfig::consider_base(),
            _ => CognitiveLmConfig::tiny_test(tok.vocab_size()),
        };
        cfg.vocab_size = tok.vocab_size();
        // Unrestricted custom sizing overrides (no parameter ceiling!)
        if let Some(v) = flag_val(args, "--d-model").and_then(|s| s.parse().ok()) {
            cfg.d_model = v;
        }
        if let Some(v) = flag_val(args, "--num-layers").and_then(|s| s.parse().ok()) {
            cfg.num_layers = v;
        }
        if let Some(v) = flag_val(args, "--num-heads").and_then(|s| s.parse().ok()) {
            cfg.num_heads = v;
        }
        if let Some(v) = flag_val(args, "--ffn-dim").and_then(|s| s.parse().ok()) {
            cfg.ffn_dim = v;
        }
        if let Some(v) = flag_val(args, "--max-seq-len").and_then(|s| s.parse().ok()) {
            cfg.max_seq_len = v;
        }
        if let Some(v) = flag_val(args, "--audio-codebooks").and_then(|s| s.parse().ok()) {
            cfg.num_audio_codebooks = v;
        }
        if let Some(v) = flag_val(args, "--depth-dim").and_then(|s| s.parse().ok()) {
            cfg.depth_dim = v;
        }
        (CognitiveLm::<TrainBackend>::new(&cfg, &device), cfg)
    };

    let audio_stream = match (flag_val(args, "--codec-dir"), flag_val(args, "--duplex-manifest")) {
        (Some(cdir), Some(mpath)) => {
            let s = prepare_audio_streams_from_manifest(
                &cdir,
                &mpath,
                cfg.num_audio_codebooks,
                cfg.audio_vocab_size,
            )?;
            println!(
                "[cognitive-train::lm] Loaded {} real 80 ms RFSQ full-duplex audio ticks from `{mpath}`",
                s.duplex_targets.len()
            );
            Some(s)
        }
        _ => None,
    };

    let vision_stream = match (
        flag_val(args, "--vision-dir"),
        flag_val(args, "--vision-manifest"),
    ) {
        (Some(vdir), Some(vpath)) => {
            let vs = prepare_vision_stream_from_dataset(&vdir, &vpath, cfg.d_model)?;
            println!(
                "[cognitive-train::lm] Loaded {} real visual embeddings (d_model={}) from `{vpath}`",
                vs.embeddings.len(),
                cfg.d_model
            );
            Some(vs)
        }
        _ => None,
    };

    // Also include any visual captions directly in the text token stream so visual embeddings
    // align with their grounded descriptions during 3-modality joint training.
    if let Some(ref vs) = vision_stream {
        for cap in vs.captions.iter().flatten() {
            token_stream.push(SpecialTokens::BOS as i32);
            for id in tok.encode(cap) {
                token_stream.push(id as i32);
            }
            token_stream.push(SpecialTokens::EOS as i32);
        }
    }

    println!(
        "[cognitive-train::lm] backend={} | preset={preset} | ~{:.2}M params (d={}, L={}, H={}, ffn={}, V={}, K={}) | docs={} tokens={} | batch={}x{} (grad_accum={})",
        active_backend_name(),
        cfg.estimate_params() as f64 / 1_000_000.0,
        cfg.d_model,
        cfg.num_layers,
        cfg.num_heads,
        cfg.ffn_dim,
        cfg.vocab_size,
        cfg.num_audio_codebooks,
        doc_count,
        token_stream.len(),
        batch_size,
        seq_len,
        grad_accum
    );

    let adam_cfg = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)));
    #[cfg(feature = "gpu-f16")]
    let adam_cfg = adam_cfg.with_epsilon(1e-4);
    let mut optim = adam_cfg.init();
    let mut grad_accumulator: GradientsAccumulator<CognitiveLm<TrainBackend>> =
        GradientsAccumulator::new();

    let t0 = Instant::now();
    let mut last_loss = 0.0_f32;
    let stream_usable = token_stream.len() - seq_len - 1;
    let log_every = (steps / 20).clamp(1, 25);
    let scale_inv = 1.0_f32 / (grad_accum as f32);

    for step in 0..steps {
        let cur_lr = cosine_lr(step, steps, warmup_steps, lr, min_lr);
        let mut step_total = 0.0_f32;
        let mut step_txt = 0.0_f32;
        let mut step_aud = 0.0_f32;
        let mut step_dup = 0.0_f32;
        let should_log = step == 0 || (step + 1) % log_every == 0 || (step + 1) == steps;

        for micro in 0..grad_accum {
            let micro_idx = step * grad_accum + micro;
            let mut in_text = Vec::with_capacity(batch_size * seq_len);
            let mut tgt_text = Vec::with_capacity(batch_size * seq_len);
            for bi in 0..batch_size {
                let off = ((micro_idx * batch_size + bi) * seq_len) % stream_usable.max(1);
                in_text.extend_from_slice(&token_stream[off..off + seq_len]);
                tgt_text.extend_from_slice(&token_stream[off + 1..off + 1 + seq_len]);
            }

            let in_txt_t = Tensor::<TrainBackend, 1, Int>::from_ints(in_text.as_slice(), &device)
                .reshape([batch_size, seq_len]);
            let tgt_txt_t = Tensor::<TrainBackend, 1, Int>::from_ints(tgt_text.as_slice(), &device)
                .reshape([batch_size, seq_len]);

            let mut u_aud = Vec::with_capacity(cfg.num_audio_codebooks);
            let mut a_aud = Vec::with_capacity(cfg.num_audio_codebooks);
            let mut t_aud = Vec::with_capacity(cfg.num_audio_codebooks);
            let mut dup_vals = Vec::with_capacity(batch_size * seq_len * 3);

            if let Some(ref astream) = audio_stream
                && astream.duplex_targets.len() > seq_len
            {
                let a_usable = astream.duplex_targets.len() - seq_len - 1;
                for k in 0..cfg.num_audio_codebooks {
                    let mut uv = Vec::with_capacity(batch_size * seq_len);
                    let mut av = Vec::with_capacity(batch_size * seq_len);
                    let mut tv = Vec::with_capacity(batch_size * seq_len);
                    for bi in 0..batch_size {
                        let off = ((micro_idx * batch_size + bi) * seq_len) % a_usable.max(1);
                        uv.extend_from_slice(&astream.user_codes[k][off..off + seq_len]);
                        av.extend_from_slice(&astream.agent_codes[k][off..off + seq_len]);
                        tv.extend_from_slice(&astream.agent_codes[k][off + 1..off + 1 + seq_len]);
                    }
                    u_aud.push(
                        Tensor::<TrainBackend, 1, Int>::from_ints(uv.as_slice(), &device)
                            .reshape([batch_size, seq_len]),
                    );
                    a_aud.push(
                        Tensor::<TrainBackend, 1, Int>::from_ints(av.as_slice(), &device)
                            .reshape([batch_size, seq_len]),
                    );
                    t_aud.push(
                        Tensor::<TrainBackend, 1, Int>::from_ints(tv.as_slice(), &device)
                            .reshape([batch_size, seq_len]),
                    );
                }
                for bi in 0..batch_size {
                    let off = ((micro_idx * batch_size + bi) * seq_len) % a_usable.max(1);
                    for t in 0..seq_len {
                        dup_vals.extend_from_slice(&astream.duplex_targets[off + t]);
                    }
                }
            } else {
                for k in 0..cfg.num_audio_codebooks {
                    let vals: Vec<i32> = (0..(batch_size * seq_len))
                        .map(|idx| ((idx * 7 + k * 23) % cfg.audio_vocab_size) as i32)
                        .collect();
                    let tv = Tensor::<TrainBackend, 1, Int>::from_ints(vals.as_slice(), &device)
                        .reshape([batch_size, seq_len]);
                    u_aud.push(tv.clone());
                    a_aud.push(tv.clone());
                    t_aud.push(tv);
                }
                dup_vals.resize(batch_size * seq_len * 3, 0.25_f32);
            }

            let tgt_dup = Tensor::<TrainBackend, 1>::from_floats(dup_vals.as_slice(), &device)
                .reshape([batch_size, seq_len, 3]);

            let vis_tensor = vision_stream.as_ref().map(|vs| {
                let mut v_flat = Vec::with_capacity(batch_size * seq_len * cfg.d_model);
                for bi in 0..batch_size {
                    let sample_idx = (micro_idx * batch_size + bi) % vs.embeddings.len().max(1);
                    let emb = &vs.embeddings[sample_idx];
                    for _t in 0..seq_len {
                        v_flat.extend_from_slice(emb);
                    }
                }
                Tensor::<TrainBackend, 1>::from_floats(v_flat.as_slice(), &device)
                    .reshape([batch_size, seq_len, cfg.d_model])
            });

            let out =
                model.forward_train_with_vision(in_txt_t, &u_aud, &a_aud, &t_aud, vis_tensor, 0, 0);
            let losses = omni_training_loss(&out, tgt_txt_t, &t_aud, tgt_dup);
            let scaled_loss = if grad_accum > 1 {
                losses.total.clone() * scale_inv
            } else {
                losses.total.clone()
            };

            step_total += losses.total.into_scalar().elem::<f32>() * scale_inv;
            if should_log {
                step_txt += losses.text_ce.into_scalar().elem::<f32>() * scale_inv;
                step_aud += losses.audio_ce.into_scalar().elem::<f32>() * scale_inv;
                step_dup += losses.duplex_mse.into_scalar().elem::<f32>() * scale_inv;
            }

            let grads = scaled_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            if grad_accum > 1 {
                grad_accumulator.accumulate(&model, grads);
            } else {
                model = optim.step(cur_lr, model, grads);
            }
        }

        if grad_accum > 1 {
            let acc_grads = grad_accumulator.grads();
            model = optim.step(cur_lr, model, acc_grads);
        }
        last_loss = step_total;

        if should_log {
            let elapsed = t0.elapsed().as_secs_f32().max(1e-4);
            let tok_s = ((step + 1) * grad_accum * batch_size * seq_len) as f32 / elapsed;
            println!(
                "[cognitive-train::lm] step {}/{steps} total={last_loss:.4} (text={step_txt:.4}, audio={step_aud:.4}, dup={step_dup:.4}) lr={cur_lr:.2e} ({tok_s:.0} tok/s)",
                step + 1
            );
        }

        if save_every > 0 && (step + 1) % save_every == 0 && (step + 1) < steps {
            save_lm_safetensors(&model.valid(), &cfg, &out_dir)?;
            println!("[cognitive-train::lm] Checkpoint saved at step {} -> `{out_dir}`", step + 1);
        }
    }

    save_lm_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!(
        "[cognitive-train] Saved SafeTensors CognitiveLm to `{out_dir}` (final_loss={last_loss:.4}, elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn cmd_train_vision(args: &[String]) -> Result<(), CoreError> {
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?;
    let preset = flag_val(args, "--preset").unwrap_or_else(|| "tiny".into());
    let out_dim: usize = flag_val(args, "--out-dim")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let steps: usize = flag_val(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let batch_size: usize = flag_val(args, "--batch-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2)
        .max(1);
    let max_images: usize = flag_val(args, "--max-images")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let save_every: usize = flag_val(args, "--save-every")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let lr: f64 = flag_val(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4e-3);
    let min_lr = lr * 0.1;
    let warmup_steps = (steps / 10).min(10);

    let device: <TrainBackend as Backend>::Device = Default::default();
    let (mut model, cfg) = if let Some(resume_dir) = flag_val(args, "--resume") {
        let (loaded, loaded_cfg) = load_vision_safetensors::<TrainBackend>(&resume_dir, &device)?;
        println!("[cognitive-train::vision] Resumed checkpoint from `{resume_dir}`");
        (loaded, loaded_cfg)
    } else {
        let mut cfg = match preset.as_str() {
            "nano" => VisionEncoderConfig::consider_vision_nano(out_dim),
            "small" => VisionEncoderConfig::consider_vision_small(out_dim),
            "hd" => VisionEncoderConfig::consider_vision_hd(out_dim),
            "uhd" => VisionEncoderConfig::consider_vision_uhd(out_dim),
            _ => VisionEncoderConfig::tiny_test(out_dim),
        };
        if let Some(v) = flag_val(args, "--stream-size").and_then(|s| s.parse().ok()) {
            cfg.stream_size = v;
        }
        if let Some(v) = flag_val(args, "--patch-size").and_then(|s| s.parse().ok()) {
            cfg.patch_size = v;
        }
        if let Some(v) = flag_val(args, "--embed-dim").and_then(|s| s.parse().ok()) {
            cfg.embed_dim = v;
        }
        if let Some(v) = flag_val(args, "--num-layers").and_then(|s| s.parse().ok()) {
            cfg.num_layers = v;
        }
        if let Some(v) = flag_val(args, "--num-heads").and_then(|s| s.parse().ok()) {
            cfg.num_heads = v;
        }
        if let Some(v) = flag_val(args, "--ffn-dim").and_then(|s| s.parse().ok()) {
            cfg.ffn_dim = v;
        }
        cfg.validate()?;
        (ConsiderVisionEncoder::<TrainBackend>::new(&cfg, &device), cfg)
    };

    println!(
        "[cognitive-train::vision] backend={} | preset={preset} | dual-stream {}x{} patch={} -> {} merged tokens -> out_dim={}",
        active_backend_name(),
        cfg.stream_size,
        cfg.stream_size,
        cfg.patch_size,
        cfg.merged_tokens_per_stream() * 2,
        cfg.out_dim
    );

    let n = cfg.num_patches_per_stream();
    let p_dim = cfg.patch_raw_dim();

    // Prepare real image dataset (1:1 Fovea + Area-Box Global) if `--images` is passed;
    // otherwise use a balanced synthetic calm/alert batch for quick smoke runs.
    let mut dataset_global: Vec<Vec<f32>> = Vec::new();
    let mut dataset_fovea: Vec<Vec<f32>> = Vec::new();
    let mut dataset_salience: Vec<f32> = Vec::new();

    if let Some(images_path) = flag_val(args, "--images") {
        let samples = data::load_vision_dataset(&images_path, max_images)?;
        let mut pre = FoveatedDualStreamPreprocessor::new(FoveaConfig {
            stream_size: cfg.stream_size,
            ..FoveaConfig::default()
        })?;
        for s in &samples {
            pre.reset();
            let fov = pre.process_rgb(s.width, s.height, &s.rgb, s.focus)?;
            dataset_global.push(extract_chw_patches(
                &fov.global_chw,
                cfg.stream_size,
                cfg.patch_size,
            )?);
            dataset_fovea.push(extract_chw_patches(
                &fov.fovea_chw,
                cfg.stream_size,
                cfg.patch_size,
            )?);
            dataset_salience.push(s.salience);
        }
        println!(
            "[cognitive-train::vision] Loaded {} real images from `{images_path}` (1:1 Fovea + Area-Box Global)",
            dataset_global.len()
        );
    } else {
        for sample in 0..2 {
            let mut g_v = Vec::with_capacity(n * p_dim);
            let mut f_v = Vec::with_capacity(n * p_dim);
            for i in 0..(n * p_dim) {
                let phase = (i as f32) * 0.03 + (sample as f32) * 1.7;
                g_v.push(if sample == 0 {
                    0.35 * phase.sin() - 0.2
                } else {
                    0.85 * phase.cos() + 0.15
                });
                f_v.push(if sample == 0 {
                    0.25 * phase.cos()
                } else {
                    0.9 * phase.sin()
                });
            }
            dataset_global.push(g_v);
            dataset_fovea.push(f_v);
            dataset_salience.push(if sample == 0 { 0.1 } else { 0.95 });
        }
    }

    let eff_batch = batch_size.min(dataset_global.len()).max(1);
    let adam_cfg = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)));
    #[cfg(feature = "gpu-f16")]
    let adam_cfg = adam_cfg.with_epsilon(1e-4);
    let mut optim = adam_cfg.init();
    let t0 = Instant::now();
    let mut last_loss = 0.0_f32;
    let log_every = (steps / 5).max(1);

    for step in 0..steps {
        let mut g_batch = Vec::with_capacity(eff_batch * n * p_dim);
        let mut f_batch = Vec::with_capacity(eff_batch * n * p_dim);
        let mut s_batch = Vec::with_capacity(eff_batch);
        for bi in 0..eff_batch {
            let idx = (step * eff_batch + bi) % dataset_global.len();
            g_batch.extend_from_slice(&dataset_global[idx]);
            f_batch.extend_from_slice(&dataset_fovea[idx]);
            s_batch.push(dataset_salience[idx]);
        }
        let g_t = Tensor::<TrainBackend, 1>::from_floats(g_batch.as_slice(), &device)
            .reshape([eff_batch, n, p_dim]);
        let f_t = Tensor::<TrainBackend, 1>::from_floats(f_batch.as_slice(), &device)
            .reshape([eff_batch, n, p_dim]);
        let sal_t = Tensor::<TrainBackend, 1>::from_floats(s_batch.as_slice(), &device)
            .reshape([eff_batch, 1]);

        let cur_lr = cosine_lr(step, steps, warmup_steps, lr, min_lr);
        let out = model.forward(g_t.clone(), f_t.clone());
        let loss = vision_training_loss(&out, g_t, f_t, sal_t);
        last_loss = loss.clone().into_scalar().elem::<f32>();
        if step == 0 || (step + 1) % log_every == 0 || (step + 1) == steps {
            println!(
                "[cognitive-train::vision] step {}/{steps} loss={last_loss:.4} lr={cur_lr:.2e}",
                step + 1
            );
        }
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(cur_lr, model, grads);

        if save_every > 0 && (step + 1) % save_every == 0 && (step + 1) < steps {
            save_vision_safetensors(&model.valid(), &cfg, &out_dir)?;
        }
    }

    save_vision_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!(
        "[cognitive-train] Saved SafeTensors VisionEncoder to `{out_dir}` (final_loss={last_loss:.4}, elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn cmd_export_onnx(args: &[String]) -> Result<(), CoreError> {
    let out_dir = PathBuf::from(
        flag_val(args, "--out-dir")
            .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?,
    );
    let seq_len: usize = flag_val(args, "--seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let rule_steps: usize = flag_val(args, "--rule-steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    if let Some(codec_dir) = flag_val(args, "--codec-dir") {
        let p = out_dir.join("codec.onnx");
        let n = export_codec_to_onnx(&codec_dir, &p)?;
        println!(
            "[cognitive-train] Exported ONNX Opset 18 codec -> `{}` ({n} bytes)",
            p.display()
        );
    }
    if let Some(lm_dir) = flag_val(args, "--lm-dir") {
        let p = out_dir.join("model.onnx");
        let n = export_lm_to_onnx(&lm_dir, &p, seq_len, rule_steps)?;
        println!(
            "[cognitive-train] Exported ONNX Opset 18 LM -> `{}` ({n} bytes)",
            p.display()
        );
    }
    if let Some(vision_dir) = flag_val(args, "--vision-dir") {
        let p = out_dir.join("vision.onnx");
        let n = export_vision_to_onnx(&vision_dir, &p)?;
        println!(
            "[cognitive-train] Exported ONNX Opset 18 VisionEncoder -> `{}` ({n} bytes)",
            p.display()
        );
    }
    Ok(())
}

fn cmd_demo_pipeline(args: &[String]) -> Result<(), CoreError> {
    let out_dir = PathBuf::from(
        flag_val(args, "--out-dir")
            .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?,
    );
    let steps: usize = flag_val(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    fs::create_dir_all(&out_dir)
        .map_err(|e| CoreError::Io(format!("create demo out dir failed: {e}")))?;

    let corpus_path = out_dir.join("corpus.jsonl");
    let jsonl = concat!(
        "{\"text\":\"Merhaba dünya, kırmızı kabloyu kesmeden dur! Evlerimizden geliyorum.\"}\n",
        "{\"text\":\"Hello world, native multilingual full-duplex speech model.\"}\n",
        "{\"text\":\"Токенизация русского языка и программирование кодеков.\"}\n",
        "{\"text\":\"한국어 추임새와 전이중 대화를 자연스럽게 처리합니다.\"}\n"
    );
    fs::write(&corpus_path, jsonl)
        .map_err(|e| CoreError::Io(format!("write corpus.jsonl failed: {e}")))?;

    let wav_path = out_dir.join("speech.wav");
    let pcm: Vec<f32> = (0..(1280 * 2))
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.4 * (2.0 * PI * 220.0 * t).sin() + 0.2 * (2.0 * PI * 440.0 * t).sin()
        })
        .collect();
    data::write_wav_pcm16_16k(&wav_path, &pcm)?;

    // Synthesize 2 real PNG desktop fixtures (calm IDE + red critical alert) + vision_manifest.jsonl
    let calm_png = out_dir.join("desktop_calm.png");
    let alert_png = out_dir.join("desktop_alert.png");
    let mut calm_rgb = vec![24_u8; 128 * 96 * 3];
    for y in 20..76 {
        for x in 20..108 {
            let p = (y * 128 + x) * 3;
            calm_rgb[p] = 48;
            calm_rgb[p + 1] = 110;
            calm_rgb[p + 2] = 175;
        }
    }
    let mut alert_rgb = vec![24_u8; 128 * 96 * 3];
    for y in 24..72 {
        for x in 32..96 {
            let p = (y * 128 + x) * 3;
            alert_rgb[p] = 240;
            alert_rgb[p + 1] = 28;
            alert_rgb[p + 2] = 28;
        }
    }
    data::write_png_rgb(&calm_png, 128, 96, &calm_rgb)?;
    data::write_png_rgb(&alert_png, 128, 96, &alert_rgb)?;
    let vision_manifest = out_dir.join("vision_manifest.jsonl");
    let v_jsonl = concat!(
        "{\"image\":\"desktop_calm.png\",\"caption\":\"Dark IDE window calm code editor\",\"salience\":0.10,\"focus\":[0.5,0.5]}\n",
        "{\"image\":\"desktop_alert.png\",\"caption\":\"Critical red warning popup alert stop\",\"salience\":0.95,\"focus\":[0.5,0.5]}\n"
    );
    fs::write(&vision_manifest, v_jsonl)
        .map_err(|e| CoreError::Io(format!("write vision_manifest.jsonl failed: {e}")))?;

    let tok_path = out_dir.join("tokenizer.json");
    let codec_dir = out_dir.join("codec");
    let vision_dir = out_dir.join("vision");
    let lm_dir = out_dir.join("lm");
    let onnx_dir = out_dir.join("onnx");

    cmd_train_tokenizer(&[
        "--data".into(),
        corpus_path.to_string_lossy().into(),
        "--out".into(),
        tok_path.to_string_lossy().into(),
        "--vocab-size".into(),
        "360".into(),
    ])?;
    cmd_train_codec(&[
        "--wav".into(),
        wav_path.to_string_lossy().into(),
        "--out-dir".into(),
        codec_dir.to_string_lossy().into(),
        "--steps".into(),
        steps.to_string(),
    ])?;
    cmd_train_vision(&[
        "--images".into(),
        vision_manifest.to_string_lossy().into(),
        "--out-dir".into(),
        vision_dir.to_string_lossy().into(),
        "--preset".into(),
        "tiny".into(),
        "--out-dim".into(),
        "64".into(),
        "--steps".into(),
        steps.to_string(),
    ])?;
    cmd_train_lm(&[
        "--data".into(),
        corpus_path.to_string_lossy().into(),
        "--tokenizer".into(),
        tok_path.to_string_lossy().into(),
        "--vision-dir".into(),
        vision_dir.to_string_lossy().into(),
        "--vision-manifest".into(),
        vision_manifest.to_string_lossy().into(),
        "--out-dir".into(),
        lm_dir.to_string_lossy().into(),
        "--preset".into(),
        "tiny".into(),
        "--steps".into(),
        steps.to_string(),
        "--seq-len".into(),
        "8".into(),
    ])?;
    cmd_export_onnx(&[
        "--codec-dir".into(),
        codec_dir.to_string_lossy().into(),
        "--vision-dir".into(),
        vision_dir.to_string_lossy().into(),
        "--lm-dir".into(),
        lm_dir.to_string_lossy().into(),
        "--out-dir".into(),
        onnx_dir.to_string_lossy().into(),
        "--seq-len".into(),
        "8".into(),
    ])?;

    println!(
        "[cognitive-train] Full demo-pipeline completed in `{}`.",
        out_dir.display()
    );
    Ok(())
}
