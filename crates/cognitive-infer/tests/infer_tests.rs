//! Mathematical parity, INT8 quantization fidelity, sliding-window safety, and end-to-end
//! 80 ms real-time budget verification tests for `cognitive-infer`.

use std::f32::consts::PI;

use burn::backend::NdArray;
use burn::prelude::*;
use tempfile::TempDir;

use cognitive_codec::codec::FRAME_SAMPLES_16K;
use cognitive_codec::{AudioCodecConfig, RfsqAudioCodec, save_codec_safetensors};
use cognitive_core::DuplexPolicy;
use cognitive_infer::{
    COGNITIVE_TICK_BUDGET_US, FullDuplexVoiceSession, OmniLmEngine, QuantMode, SamplingConfig,
    StreamingCodecEngine,
};
use cognitive_lm::{CognitiveLm, CognitiveLmConfig, save_lm_safetensors};
use cognitive_tokenizer::{MorphBpeConfig, MorphBpeTokenizer, Tokenizer};

type CpuBackend = NdArray<f32>;

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn synth_wave(freq_hz: f32, amp: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (2.0 * PI * freq_hz * (i as f32) / 16_000.0).sin())
        .collect()
}

/// Proves stateful `T=1` KV-cache streaming in `OmniLmEngine` (FP32) matches Burn's
/// full-sequence `CognitiveLm::forward_train` + `infer_step` to `< 1e-4` across 6 ticks.
#[test]
fn kv_cache_matches_burn_full_forward() {
    let device = Default::default();
    let cfg = CognitiveLmConfig::tiny_test(64);
    let model = CognitiveLm::<CpuBackend>::new(&cfg, &device);

    let tmp = TempDir::new().unwrap();
    save_lm_safetensors(&model, &cfg, tmp.path()).unwrap();

    let seq_len = 6_usize;
    let k_cb = cfg.num_audio_codebooks;
    let text_seq: Vec<i64> = vec![1, 7, 19, 42, 3, 28];
    let user_audio_seq: Vec<Vec<i64>> = (0..k_cb)
        .map(|k| (0..seq_len).map(|t| ((t * 17 + k * 31) % 997) as i64).collect())
        .collect();
    let agent_audio_seq: Vec<Vec<i64>> = (0..k_cb)
        .map(|k| (0..seq_len).map(|t| ((t * 13 + k * 23) % 997) as i64).collect())
        .collect();

    let text_t = Tensor::<CpuBackend, 1, Int>::from_ints(text_seq.as_slice(), &device)
        .reshape([1, seq_len]);
    let user_t: Vec<Tensor<CpuBackend, 2, Int>> = user_audio_seq
        .iter()
        .map(|v| Tensor::<CpuBackend, 1, Int>::from_ints(v.as_slice(), &device).reshape([1, seq_len]))
        .collect();
    let agent_t: Vec<Tensor<CpuBackend, 2, Int>> = agent_audio_seq
        .iter()
        .map(|v| Tensor::<CpuBackend, 1, Int>::from_ints(v.as_slice(), &device).reshape([1, seq_len]))
        .collect();

    // Burn reference parallel forward + greedy inference
    let burn_fwd = model.forward_train(
        text_t.clone(),
        &user_t,
        &agent_t,
        &user_t,
        0,
        0,
    );
    let burn_inf = model.infer_step(text_t, &user_t, &agent_t, 0, 0);

    let burn_logits: Vec<f32> = burn_fwd
        .text_logits
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();
    let burn_duplex: Vec<f32> = burn_fwd
        .duplex_probs
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();
    let burn_hidden: Vec<f32> = burn_fwd
        .hidden_states
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();
    let burn_text_ids: Vec<i64> = burn_inf
        .text_ids
        .into_data()
        .convert::<i64>()
        .into_vec()
        .unwrap();

    // Streaming KV-cache T=1 inference in `OmniLmEngine`
    let mut engine = OmniLmEngine::load(tmp.path(), QuantMode::Fp32).unwrap();
    let mut cache = engine.create_cache();
    let greedy = SamplingConfig::default();

    let mut max_logit_diff = 0.0_f32;
    let mut max_duplex_diff = 0.0_f32;
    let mut max_hidden_diff = 0.0_f32;

    for t in 0..seq_len {
        let u_step: Vec<u32> = (0..k_cb).map(|k| user_audio_seq[k][t] as u32).collect();
        let a_step: Vec<u32> = (0..k_cb).map(|k| agent_audio_seq[k][t] as u32).collect();

        let step = engine
            .step_tick(&mut cache, text_seq[t] as u32, &u_step, &a_step, 0, &greedy)
            .unwrap();

        assert_eq!(cache.active_len(), t + 1);
        assert_eq!(
            step.text_id, burn_text_ids[t] as u32,
            "greedy text token mismatch at tick {t}"
        );
        for k in 0..k_cb {
            assert_eq!(
                step.audio_codes[k], burn_inf.audio_codes[k][0][t],
                "greedy RFSQ code mismatch at tick {t}, stage {k}"
            );
        }

        let v = cfg.vocab_size;
        for i in 0..v {
            max_logit_diff = max_logit_diff.max((step.text_logits[i] - burn_logits[t * v + i]).abs());
        }
        for i in 0..3 {
            max_duplex_diff =
                max_duplex_diff.max((step.duplex_probs[i] - burn_duplex[t * 3 + i]).abs());
        }
        let d = cfg.d_model;
        for i in 0..d {
            max_hidden_diff =
                max_hidden_diff.max((step.hidden_state[i] - burn_hidden[t * d + i]).abs());
        }
    }

    assert!(
        max_logit_diff < 1e-4,
        "KV-cache text_logits drift too large: {max_logit_diff}"
    );
    assert!(
        max_duplex_diff < 1e-4,
        "KV-cache duplex_probs drift too large: {max_duplex_diff}"
    );
    assert!(
        max_hidden_diff < 1e-4,
        "KV-cache hidden_state drift too large: {max_hidden_diff}"
    );
}

/// Proves pure-Rust `StreamingCodecEngine` matches Burn's `RfsqAudioCodec` with exact
/// RFSQ discrete codes and `< 1e-5` reconstructed 80 ms waveform parity (both `forward` and `decode_tokens`).
#[test]
fn streaming_codec_matches_burn_codec() {
    let device = Default::default();
    let cfg = AudioCodecConfig {
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 4,
        ..AudioCodecConfig::default()
    };
    let burn_codec = RfsqAudioCodec::<CpuBackend>::new(&cfg, &device);

    let tmp = TempDir::new().unwrap();
    save_codec_safetensors(&burn_codec, &cfg, tmp.path()).unwrap();

    let pcm = synth_wave(330.0, 0.45, FRAME_SAMPLES_16K);
    let wav_t = Tensor::<CpuBackend, 1>::from_floats(pcm.as_slice(), &device)
        .reshape([1, 1, FRAME_SAMPLES_16K]);
    let burn_out = burn_codec.forward(wav_t);
    let burn_codes: Vec<u32> = burn_out.rfsq.codes.iter().map(|s| s[0][0]).collect();
    let burn_recon: Vec<f32> = burn_out
        .reconstructed
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();
    let burn_tts: Vec<f32> = burn_codec
        .decode_tokens(&burn_out.rfsq.codes, &device)
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();

    let stream_codec = StreamingCodecEngine::load(tmp.path()).unwrap();
    let (stream_codes, stream_latent) = stream_codec.encode_frame_16k(&pcm).unwrap();
    assert_eq!(stream_codes, burn_codes, "RFSQ discrete codes must match Burn 1:1");

    let stream_recon = stream_codec.decode_latent_16k(&stream_latent);
    let stream_tts = stream_codec.decode_codes_16k(&stream_codes).unwrap();
    assert_eq!(stream_recon.len(), FRAME_SAMPLES_16K);
    assert_eq!(stream_tts.len(), FRAME_SAMPLES_16K);

    let max_recon_diff = stream_recon
        .iter()
        .zip(burn_recon.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    let max_tts_diff = stream_tts
        .iter()
        .zip(burn_tts.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_recon_diff < 1e-5,
        "StreamingCodecEngine forward waveform drift vs Burn too large: {max_recon_diff}"
    );
    assert!(
        max_tts_diff < 1e-5,
        "StreamingCodecEngine decode_codes_16k drift vs Burn decode_tokens too large: {max_tts_diff}"
    );
}

/// Proves per-output-channel symmetric `INT8` quantization achieves `> 3.0x` memory
/// compression while maintaining `> 0.99` cosine similarity against FP32 logits.
#[test]
fn int8_quantization_accuracy_and_compression() {
    let device = Default::default();
    let cfg = CognitiveLmConfig::tiny_test(128);
    let model = CognitiveLm::<CpuBackend>::new(&cfg, &device);
    let tmp = TempDir::new().unwrap();
    save_lm_safetensors(&model, &cfg, tmp.path()).unwrap();

    let mut fp32_eng = OmniLmEngine::load(tmp.path(), QuantMode::Fp32).unwrap();
    let mut int8_eng = OmniLmEngine::load(tmp.path(), QuantMode::Int8).unwrap();

    let ratio = int8_eng.quant_stats().compression_ratio();
    assert!(
        ratio > 3.0,
        "expected INT8 weight compression > 3.0x, got {ratio:.2}x"
    );

    let mut c_fp32 = fp32_eng.create_cache();
    let mut c_int8 = int8_eng.create_cache();
    let greedy = SamplingConfig::default();

    let mut min_cos = 1.0_f32;
    for t in 0..4 {
        let u = vec![(t * 7) as u32; cfg.num_audio_codebooks];
        let a = vec![(t * 5) as u32; cfg.num_audio_codebooks];
        let out_f = fp32_eng
            .step_tick(&mut c_fp32, (t + 2) as u32, &u, &a, 0, &greedy)
            .unwrap();
        let out_q = int8_eng
            .step_tick(&mut c_int8, (t + 2) as u32, &u, &a, 0, &greedy)
            .unwrap();

        assert!(out_q.text_logits.iter().all(|v| v.is_finite()));
        assert!(out_q.duplex_probs.iter().all(|v| v.is_finite()));
        let cos = cosine_sim(&out_f.text_logits, &out_q.text_logits);
        min_cos = min_cos.min(cos);
    }
    assert!(
        min_cos > 0.99,
        "INT8 vs FP32 cosine similarity too low: {min_cos:.5}"
    );
}

/// Proves end-to-end `FullDuplexVoiceSession`: bundle loading, echo suppression,
/// sub-80ms real-time latency, native 1280-sample TTS output, and live constitutional
/// `EmergencyInterrupt` override.
#[test]
fn full_duplex_voice_session_e2e_and_emergency_override() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let device = Default::default();

    // 1) Train tiny MorphBPE tokenizer
    let tok_cfg = MorphBpeConfig {
        vocab_size: 320,
        ..MorphBpeConfig::default()
    };
    let corpus = [
        "Merhaba dünya, nasılsın? Kırmızı kabloyu kesme!",
        "Hello world, live full-duplex 80ms cognitive core test.",
    ];
    let tok = MorphBpeTokenizer::train(&corpus, tok_cfg).unwrap();
    tok.save_json(root.join("tokenizer.json")).unwrap();

    // 2) Save tiny RfsqAudioCodec
    let codec_cfg = AudioCodecConfig {
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 4,
        ..AudioCodecConfig::default()
    };
    let codec = RfsqAudioCodec::<CpuBackend>::new(&codec_cfg, &device);
    save_codec_safetensors(&codec, &codec_cfg, root.join("codec")).unwrap();

    // 3) Save tiny CognitiveLm matching tokenizer vocab
    let lm_cfg = CognitiveLmConfig::tiny_test(tok.vocab_size());
    let lm = CognitiveLm::<CpuBackend>::new(&lm_cfg, &device);
    save_lm_safetensors(&lm, &lm_cfg, root.join("lm")).unwrap();

    // 4) Load entire bundle into `FullDuplexVoiceSession` in INT8 mode
    let mut session =
        FullDuplexVoiceSession::load_from_bundle(root, QuantMode::Int8, SamplingConfig::default())
            .unwrap();

    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
    let t1 = session
        .process_tick(&silence, Some("Merhaba nasılsın?"), None, 0.2)
        .unwrap();
    assert_eq!(t1.speaker_pcm_16k.len(), FRAME_SAMPLES_16K);
    assert!(
        t1.total_latency_us < COGNITIVE_TICK_BUDGET_US,
        "tick exceeded 80 ms real-time budget: {} us",
        t1.total_latency_us
    );
    assert!(t1.budget_utilization_pct < 100.0);

    // 5) Inject live self-echo (if agent spoke) or synthetic echo test
    let fake_self = synth_wave(440.0, 0.35, FRAME_SAMPLES_16K);
    session.echo_tracker_mut().update_self_voice(&fake_self);
    let echo_mic: Vec<f32> = fake_self.iter().map(|&s| s * 0.8).collect();
    let t2 = session.process_tick(&echo_mic, None, None, 0.0).unwrap();
    assert!(
        t2.echo_correlation > 0.95,
        "expected strong echo correlation, got {}",
        t2.echo_correlation
    );
    assert!(
        t2.user_speaking < 0.05,
        "self-voice echo should be suppressed to near-zero VAD, got {}",
        t2.user_speaking
    );

    // 6) Inject live visual constitutional hazard -> MUST override to EmergencyInterrupt
    let hazard = session.constitutional_hazard_probe();
    let user_voice = synth_wave(720.0, 0.4, FRAME_SAMPLES_16K);
    let t3 = session
        .process_tick(&user_voice, None, Some(&hazard), -1.0)
        .unwrap();
    assert_eq!(
        t3.policy_enum,
        DuplexPolicy::EmergencyInterrupt,
        "constitutional hazard must trigger EmergencyInterrupt (veto={:.3})",
        t3.veto_intensity
    );
    assert!(
        t3.speaker_pcm_16k.iter().any(|&s| s.abs() > 1e-6),
        "EmergencyInterrupt must emit non-silent 80 ms TTS audio"
    );
}

/// Proves sliding-window KV-cache eviction handles `ticks > max_seq_len` cleanly without
/// panicking or producing NaN/Inf during long-running continuous 80 ms conversations.
#[test]
fn kv_cache_sliding_window_never_panics() {
    let device = Default::default();
    let mut cfg = CognitiveLmConfig::tiny_test(48);
    cfg.max_seq_len = 4; // tiny window to force repeated evictions
    let model = CognitiveLm::<CpuBackend>::new(&cfg, &device);
    let tmp = TempDir::new().unwrap();
    save_lm_safetensors(&model, &cfg, tmp.path()).unwrap();

    let mut engine = OmniLmEngine::load(tmp.path(), QuantMode::Fp32).unwrap();
    let mut cache = engine.create_cache();
    let sampling = SamplingConfig {
        temperature: 0.7,
        top_k: 10,
        top_p: 0.9,
        repetition_penalty: 1.1,
        seed: 7,
    };

    let u = vec![1_u32; cfg.num_audio_codebooks];
    let a = vec![2_u32; cfg.num_audio_codebooks];
    for t in 0..12 {
        let out = engine
            .step_tick(&mut cache, (t % 30) as u32, &u, &a, 1, &sampling)
            .unwrap();
        assert!(cache.active_len() <= cfg.max_seq_len);
        assert!(out.text_logits.iter().all(|v| v.is_finite()));
        assert!(out.duplex_probs.iter().all(|v| v.is_finite()));
    }
    assert_eq!(cache.active_len(), cfg.max_seq_len);
    assert_eq!(cache.total_ticks, 12);
}
