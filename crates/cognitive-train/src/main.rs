#![recursion_limit = "256"]
//! Native Rust training CLI (`cognitive-train`) for the `consider` Multilingual Omni-LLM stack.
//!
//! Subcommands:
//! - `train-tokenizer --data <path> --out <tokenizer.json> [--vocab-size 32768]`
//! - `train-codec --wav <file.wav> --out-dir <dir> [--steps 80] [--lr 0.004]`
//! - `train-lm --data <path> --tokenizer <tokenizer.json> --out-dir <dir> [--preset tiny|nano|small] [--steps 40]`
//! - `export-onnx --lm-dir <dir> --codec-dir <dir> --out-dir <dir> [--seq-len 8]`
//! - `demo-pipeline --out-dir <dir> [--steps 20]`

pub mod data;

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use burn::backend::Autodiff;
use burn::grad_clipping::GradientClippingConfig;
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;

use cognitive_codec::{
    AudioCodecConfig, RfsqAudioCodec, reconstruction_loss, save_codec_safetensors,
};
use cognitive_core::CoreError;
use cognitive_export::{export_codec_to_onnx, export_lm_to_onnx};
use cognitive_lm::{CognitiveLm, CognitiveLmConfig, omni_training_loss, save_lm_safetensors};
use cognitive_tokenizer::{MorphBpeConfig, MorphBpeTokenizer, Tokenizer};

#[cfg(feature = "gpu")]
type ActiveBackend = burn::backend::Wgpu<f32, i32>;
#[cfg(not(feature = "gpu"))]
type ActiveBackend = burn::backend::NdArray<f32>;

type TrainBackend = Autodiff<ActiveBackend>;

fn main() -> Result<(), CoreError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "train-tokenizer" => cmd_train_tokenizer(&args[1..]),
        "train-codec" => cmd_train_codec(&args[1..]),
        "train-lm" => cmd_train_lm(&args[1..]),
        "export-onnx" => cmd_export_onnx(&args[1..]),
        "demo-pipeline" => cmd_demo_pipeline(&args[1..]),
        other => Err(CoreError::InvalidConfig(format!(
            "unknown subcommand `{other}` (run with --help)"
        ))),
    }
}

fn print_usage() {
    println!(
        "cognitive-train — Native Rust Omni-LLM Trainer & Universal ONNX/SafeTensors Exporter\n\
         SUBCOMMANDS:\n\
         \x20 train-tokenizer --data <path> --out <tokenizer.json> [--vocab-size 32768]\n\
         \x20 train-codec     --wav <file.wav> --out-dir <dir> [--steps 60] [--lr 0.004]\n\
         \x20 train-lm        --data <path> --tokenizer <tok.json> --out-dir <dir> [--preset tiny|nano|small] [--steps 40] [--seq-len 8]\n\
         \x20 export-onnx     [--lm-dir <dir>] [--codec-dir <dir>] --out-dir <dir> [--seq-len 8]\n\
         \x20 demo-pipeline   --out-dir <dir> [--steps 25]"
    );
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn cmd_train_tokenizer(args: &[String]) -> Result<(), CoreError> {
    let data_path = flag_val(args, "--data")
        .ok_or_else(|| CoreError::InvalidConfig("missing --data <path>".into()))?;
    let out_path = flag_val(args, "--out")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out <tokenizer.json>".into()))?;
    let vocab_size = flag_val(args, "--vocab-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768_usize);

    let docs = data::load_text_corpus(&data_path)?;
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let tok = MorphBpeTokenizer::train(
        &refs,
        MorphBpeConfig {
            vocab_size,
            min_frequency: 2,
            use_morph_constraints: true,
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
        "[cognitive-train] MorphBPE saved to `{out_path}` (vocab_size={}, merges={})",
        tok.vocab_size(),
        tok.num_merges()
    );
    Ok(())
}

fn cmd_train_codec(args: &[String]) -> Result<(), CoreError> {
    let wav_path = flag_val(args, "--wav")
        .ok_or_else(|| CoreError::InvalidConfig("missing --wav <file.wav>".into()))?;
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?;
    let steps: usize = flag_val(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    let lr: f64 = flag_val(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4e-3);

    let frames = data::load_wav_80ms_frames(&wav_path)?;
    if frames.is_empty() {
        return Err(CoreError::InvalidData(
            "WAV file must contain at least one 80 ms frame (>= 1280 samples @ 16 kHz)".into(),
        ));
    }
    let n_frames = frames.len().min(8);
    let mut flat = Vec::with_capacity(n_frames * 1280);
    for f in &frames[..n_frames] {
        flat.extend_from_slice(f);
    }

    let device: <TrainBackend as Backend>::Device = Default::default();
    let cfg = AudioCodecConfig {
        sample_rate_hz: 16_000,
        frame_samples: 1280,
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 8,
    };
    let mut codec = RfsqAudioCodec::<TrainBackend>::new(&cfg, &device);
    let mut optim = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let wav = Tensor::<TrainBackend, 1>::from_floats(flat.as_slice(), &device)
        .reshape([1, 1, n_frames * 1280]);

    let mut last_loss = 0.0_f32;
    for step in 0..steps {
        let out = codec.forward(wav.clone());
        let loss = reconstruction_loss(wav.clone(), out.reconstructed, out.rfsq.residual_loss);
        last_loss = loss.clone().into_scalar();
        if step == 0 || (step + 1) == steps {
            println!("[cognitive-train::codec] step {}/{steps} loss={last_loss:.4}", step + 1);
        }
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &codec);
        codec = optim.step(lr, codec, grads);
    }

    save_codec_safetensors(&codec.valid(), &cfg, &out_dir)?;
    println!("[cognitive-train] Saved SafeTensors RFSQ codec to `{out_dir}` (final_loss={last_loss:.4})");
    Ok(())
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
        .unwrap_or(8);

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let docs = data::load_text_corpus(&data_path)?;

    let mut cfg = match preset.as_str() {
        "nano" => CognitiveLmConfig::consider_nano(),
        "small" => CognitiveLmConfig::consider_small(),
        _ => CognitiveLmConfig::tiny_test(tok.vocab_size()),
    };
    cfg.vocab_size = tok.vocab_size();

    let device: <TrainBackend as Backend>::Device = Default::default();
    let mut model = CognitiveLm::<TrainBackend>::new(&cfg, &device);
    let mut optim = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    // Build multilingual text + aligned RFSQ audio + duplex batch
    let batch = docs.len().min(4);
    let mut in_text = Vec::with_capacity(batch * seq_len);
    let mut tgt_text = Vec::with_capacity(batch * seq_len);
    for doc in &docs[..batch] {
        let ids = tok.encode(doc);
        for t in 0..seq_len {
            in_text.push(ids[t % ids.len()] as i32);
            tgt_text.push(ids[(t + 1) % ids.len()] as i32);
        }
    }
    let in_txt_t = Tensor::<TrainBackend, 1, Int>::from_ints(in_text.as_slice(), &device)
        .reshape([batch, seq_len]);
    let tgt_txt_t = Tensor::<TrainBackend, 1, Int>::from_ints(tgt_text.as_slice(), &device)
        .reshape([batch, seq_len]);

    let mut u_aud = Vec::with_capacity(cfg.num_audio_codebooks);
    let mut a_aud = Vec::with_capacity(cfg.num_audio_codebooks);
    let mut t_aud = Vec::with_capacity(cfg.num_audio_codebooks);
    for k in 0..cfg.num_audio_codebooks {
        let vals: Vec<i32> = (0..(batch * seq_len))
            .map(|idx| ((idx * 7 + k * 23) % cfg.audio_vocab_size) as i32)
            .collect();
        let tv = Tensor::<TrainBackend, 1, Int>::from_ints(vals.as_slice(), &device)
            .reshape([batch, seq_len]);
        u_aud.push(tv.clone());
        a_aud.push(tv.clone());
        t_aud.push(tv);
    }
    let dup_vals = vec![0.25_f32; batch * seq_len * 3];
    let tgt_dup = Tensor::<TrainBackend, 1>::from_floats(dup_vals.as_slice(), &device)
        .reshape([batch, seq_len, 3]);

    let mut last_loss = 0.0_f32;
    for step in 0..steps {
        let out = model.forward_train(in_txt_t.clone(), &u_aud, &a_aud, &t_aud, 0, 0);
        let losses = omni_training_loss(&out, tgt_txt_t.clone(), &t_aud, tgt_dup.clone());
        last_loss = losses.total.clone().into_scalar();
        if step == 0 || (step + 1) == steps {
            println!("[cognitive-train::lm] step {}/{steps} loss={last_loss:.4}", step + 1);
        }
        let grads = losses.total.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(8e-3, model, grads);
    }

    save_lm_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!("[cognitive-train] Saved SafeTensors CognitiveLm to `{out_dir}` (final_loss={last_loss:.4})");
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
        println!("[cognitive-train] Exported ONNX Opset 18 codec -> `{}` ({n} bytes)", p.display());
    }
    if let Some(lm_dir) = flag_val(args, "--lm-dir") {
        let p = out_dir.join("model.onnx");
        let n = export_lm_to_onnx(&lm_dir, &p, seq_len, rule_steps)?;
        println!("[cognitive-train] Exported ONNX Opset 18 LM -> `{}` ({n} bytes)", p.display());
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

    // 1. Synthesize multilingual corpus (.jsonl) and 16 kHz audio (.wav)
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

    // 2. Train MorphBPE -> RfsqAudioCodec -> CognitiveLm -> Export ONNX Opset 17
    let tok_path = out_dir.join("tokenizer.json");
    let codec_dir = out_dir.join("codec");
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
    cmd_train_lm(&[
        "--data".into(),
        corpus_path.to_string_lossy().into(),
        "--tokenizer".into(),
        tok_path.to_string_lossy().into(),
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
        "--lm-dir".into(),
        lm_dir.to_string_lossy().into(),
        "--out-dir".into(),
        onnx_dir.to_string_lossy().into(),
        "--seq-len".into(),
        "8".into(),
    ])?;

    println!("[cognitive-train] Full demo-pipeline completed in `{}`.", out_dir.display());
    Ok(())
}
