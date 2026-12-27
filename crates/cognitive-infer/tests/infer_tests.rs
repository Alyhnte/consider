//! Mathematical parity, INT8 quantization fidelity, sliding-window safety, and end-to-end
//! 80 ms real-time budget verification tests for `cognitive-infer`.

use std::f32::consts::PI;

use burn::backend::NdArray;
use burn::prelude::*;
use tempfile::TempDir;

use cognitive_actions::{ActionKind, ExecutionOutcome};
use cognitive_codec::codec::FRAME_SAMPLES_16K;
use cognitive_codec::{AudioCodecConfig, RfsqAudioCodec, save_codec_safetensors};
use cognitive_core::DuplexPolicy;
use cognitive_infer::{
    COGNITIVE_TICK_BUDGET_US, FullDuplexVoiceSession, LayerKvCache, OmniLmEngine, QuantMode,
    SamplingConfig, StreamingCodecEngine, StreamingVisionEngine,
};
use cognitive_lm::{CognitiveLm, CognitiveLmConfig, save_lm_safetensors};
use cognitive_tokenizer::{MorphBpeConfig, MorphBpeTokenizer, Tokenizer};
use cognitive_vision::{ConsiderVisionEncoder, VisionEncoderConfig, save_vision_safetensors};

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

/// Proves `StreamingVisionEngine` (FP32) matches Burn `ConsiderVisionEncoder` to `< 1e-4`
/// and achieves high STC-Cacher patch reuse on consecutive frames.
#[test]
fn streaming_vision_engine_matches_burn_and_caches_static_patches() {
    let device = Default::default();
    let cfg = VisionEncoderConfig::tiny_test(64);
    let burn_vis = ConsiderVisionEncoder::<CpuBackend>::new(&cfg, &device);
    let tmp = TempDir::new().unwrap();
    save_vision_safetensors(&burn_vis, &cfg, tmp.path()).unwrap();

    let n = cfg.num_patches_per_stream();
    let p_dim = cfg.patch_raw_dim();
    let g_vals: Vec<f32> = (0..(n * p_dim))
        .map(|i| ((i % 29) as f32 / 29.0) * 2.0 - 1.0)
        .collect();
    let f_vals: Vec<f32> = (0..(n * p_dim))
        .map(|i| ((i % 19) as f32 / 19.0) * 2.0 - 1.0)
        .collect();
    let g_t = Tensor::<CpuBackend, 1>::from_floats(g_vals.as_slice(), &device).reshape([1, n, p_dim]);
    let f_t = Tensor::<CpuBackend, 1>::from_floats(f_vals.as_slice(), &device).reshape([1, n, p_dim]);
    let burn_out = burn_vis.forward(g_t, f_t);
    let burn_pooled: Vec<f32> = burn_out
        .pooled_embed
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();
    let burn_sal: f32 = burn_out.salience_prob.into_scalar();

    let mut eng = StreamingVisionEngine::load(tmp.path(), QuantMode::Fp32).unwrap();
    let (stream_pooled, stream_sal) = eng.encode_patches_exact(&g_vals, &f_vals).unwrap();
    let max_diff = stream_pooled
        .iter()
        .zip(burn_pooled.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(max_diff < 1e-4, "StreamingVisionEngine drift vs Burn: {max_diff}");
    assert!(
        (stream_sal - burn_sal).abs() < 1e-4,
        "salience drift: {} vs {}",
        stream_sal,
        burn_sal
    );

    // Live RGBA stream: identical consecutive frame -> 100% STC-Cacher reuse!
    let rgba = vec![45_u8; 96 * 96 * 4];
    let o1 = eng.encode_rgba_frame(96, 96, &rgba, None).unwrap();
    assert_eq!(o1.cache_hit_rate, 0.0);
    let o2 = eng.encode_rgba_frame(96, 96, &rgba, None).unwrap();
    assert!(
        o2.cache_hit_rate > 0.99,
        "expected ~100% static patch reuse, got {:.2}",
        o2.cache_hit_rate
    );
    assert_eq!(o2.motion_delta, 0.0);
}

/// Proves StreamingVLM Attention-Sink preservation: initial `sink_tokens` anchor slots
/// are NEVER evicted even after many ticks past `max_seq_len`.
#[test]
fn streaming_vlm_attention_sinks_preserved_under_eviction() {
    let mut cache = LayerKvCache::new(2, 4, 8);
    assert_eq!(cache.sink_tokens, 4);

    for t in 0..20 {
        let k = vec![(t + 1) as f32; 8];
        let v = vec![((t + 1) * 10) as f32; 8];
        cache.push(&k, &v);
    }
    assert_eq!(cache.len, 8);
    // Anchor slots 0..4 MUST retain ticks 1, 2, 3, 4 untouched!
    for sink_idx in 0..4 {
        assert_eq!(cache.head_k(0, sink_idx)[0], (sink_idx + 1) as f32);
        assert_eq!(cache.head_v(0, sink_idx)[0], ((sink_idx + 1) * 10) as f32);
    }
    // Tail slots 4..8 MUST hold the 4 most recent ticks (17, 18, 19, 20)!
    for (offset, expected_tick) in [17.0_f32, 18.0, 19.0, 20.0].into_iter().enumerate() {
        assert_eq!(cache.head_k(0, 4 + offset)[0], expected_tick);
    }
}

/// Proves full 3-modality (See + Hear + Speak) `FullDuplexVoiceSession` loads `vision/`
/// automatically from a bundle and runs well under the 80 ms real-time budget.
#[test]
fn three_modality_full_duplex_session_with_live_vision() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let device = Default::default();

    let tok = MorphBpeTokenizer::train(
        &["Ekranda ne görüyorsun?", "What do you see on screen?"],
        MorphBpeConfig {
            vocab_size: 300,
            ..MorphBpeConfig::default()
        },
    )
    .unwrap();
    tok.save_json(root.join("tokenizer.json")).unwrap();

    let codec_cfg = AudioCodecConfig {
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 4,
        ..AudioCodecConfig::default()
    };
    save_codec_safetensors(
        &RfsqAudioCodec::<CpuBackend>::new(&codec_cfg, &device),
        &codec_cfg,
        root.join("codec"),
    )
    .unwrap();

    let lm_cfg = CognitiveLmConfig::tiny_test(tok.vocab_size());
    save_lm_safetensors(
        &CognitiveLm::<CpuBackend>::new(&lm_cfg, &device),
        &lm_cfg,
        root.join("lm"),
    )
    .unwrap();

    let vis_cfg = VisionEncoderConfig::tiny_test(lm_cfg.d_model);
    save_vision_safetensors(
        &ConsiderVisionEncoder::<CpuBackend>::new(&vis_cfg, &device),
        &vis_cfg,
        root.join("vision"),
    )
    .unwrap();

    let mut session =
        FullDuplexVoiceSession::load_from_bundle(root, QuantMode::Int8, SamplingConfig::default())
            .unwrap();
    assert!(session.has_vision());
    session.set_vision_refresh_interval(1);

    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
    let frame1 = vec![40_u8; 96 * 96 * 4];
    let out1 = session
        .process_multimodal_tick(&silence, Some("Ekranda ne var?"), Some((96, 96, &frame1)), None, 0.1)
        .unwrap();
    assert!(out1.total_latency_us < COGNITIVE_TICK_BUDGET_US);

    // Identical second frame -> high STC-Cacher reuse inside the live 80 ms session!
    let out2 = session
        .process_multimodal_tick(&silence, None, Some((96, 96, &frame1)), None, 0.1)
        .unwrap();
    assert!(out2.vision_cache_hit_rate > 0.99);
    assert!(out2.total_latency_us < COGNITIVE_TICK_BUDGET_US);
}

/// Benchmarks HD (`256x256`, `patch=16`, 128 merged tokens) and UHD (`384x384`, `patch=16`,
/// 288 merged tokens) `StreamingVisionEngine` in `INT8` on real `1920x1080` RGBA8 frames,
/// verifying:
/// 1. Exact `< 1e-4` FP32 multi-threaded parity vs Burn `ConsiderVisionEncoder` on HD `256x256`
/// 2. True `1:1` Fovea crop box (`256x256` and `384x384`)
/// 3. Cold vs warm STC-Cacher latency & >90% patch reuse on realistic desktop typing updates
#[test]
fn hd_256_and_uhd_384_streaming_vision_int8_1080p_latency_benchmark() {
    let device = Default::default();
    let (w, h) = (1920_usize, 1080_usize);
    let mut frame1 = vec![24_u8; w * h * 4];
    for i in (0..frame1.len()).step_by(4) {
        frame1[i + 3] = 255;
    }
    // Second frame: user types a small 40x20 edit in the center (99.9% static desktop!)
    let mut frame2 = frame1.clone();
    for y in 530..550 {
        for x in 940..980 {
            let p = (y * w + x) * 4;
            frame2[p] = 240;
            frame2[p + 1] = 240;
            frame2[p + 2] = 240;
        }
    }

    // 1) Verify exact multi-threaded FP32 parity on HD (256x256, 128 merged tokens -> multi-core path!)
    let hd_cfg = VisionEncoderConfig::consider_vision_hd(64);
    hd_cfg.validate().unwrap();
    let hd_burn = ConsiderVisionEncoder::<CpuBackend>::new(&hd_cfg, &device);
    let tmp_hd = TempDir::new().unwrap();
    save_vision_safetensors(&hd_burn, &hd_cfg, tmp_hd.path()).unwrap();

    let n = hd_cfg.num_patches_per_stream();
    let p_dim = hd_cfg.patch_raw_dim();
    let g_vals: Vec<f32> = (0..(n * p_dim))
        .map(|i| ((i % 31) as f32 / 31.0) * 2.0 - 1.0)
        .collect();
    let f_vals: Vec<f32> = (0..(n * p_dim))
        .map(|i| ((i % 23) as f32 / 23.0) * 2.0 - 1.0)
        .collect();
    let g_t = Tensor::<CpuBackend, 1>::from_floats(g_vals.as_slice(), &device).reshape([1, n, p_dim]);
    let f_t = Tensor::<CpuBackend, 1>::from_floats(f_vals.as_slice(), &device).reshape([1, n, p_dim]);
    let burn_out = hd_burn.forward(g_t, f_t);
    let burn_pooled: Vec<f32> = burn_out
        .pooled_embed
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();

    let mut hd_fp32 = StreamingVisionEngine::load(tmp_hd.path(), QuantMode::Fp32).unwrap();
    let (stream_pooled, _) = hd_fp32.encode_patches_exact(&g_vals, &f_vals).unwrap();
    let max_diff = stream_pooled
        .iter()
        .zip(burn_pooled.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_diff < 1e-4,
        "multi-threaded HD 256x256 FP32 parity drift vs Burn: {max_diff}"
    );

    // 2) Benchmark INT8 HD (256x256) and UHD (384x384) on 1920x1080 frames
    let uhd_cfg = VisionEncoderConfig::consider_vision_uhd(64);
    uhd_cfg.validate().unwrap();
    let uhd_burn = ConsiderVisionEncoder::<CpuBackend>::new(&uhd_cfg, &device);
    let tmp_uhd = TempDir::new().unwrap();
    save_vision_safetensors(&uhd_burn, &uhd_cfg, tmp_uhd.path()).unwrap();

    println!("\n=== 1920x1080 StreamingVisionEngine (INT8, Multi-Core CPU) Benchmark ===");
    for (name, dir, expected_side) in [
        ("HD  256x256 (patch=16, 128 tok)", tmp_hd.path(), 256_u32),
        ("UHD 384x384 (patch=16, 288 tok)", tmp_uhd.path(), 384_u32),
    ] {
        let mut eng = StreamingVisionEngine::load(dir, QuantMode::Int8).unwrap();
        assert!(eng.fovea_config().native_1to1);
        let cold = eng
            .encode_rgba_frame(w, h, &frame1, Some([0.5, 0.5]))
            .unwrap();
        let warm = eng
            .encode_rgba_frame(w, h, &frame2, Some([0.5, 0.5]))
            .unwrap();
        assert_eq!(cold.fovea_box[2], expected_side);
        assert_eq!(cold.fovea_box[3], expected_side);
        assert!(
            warm.cache_hit_rate > 0.90,
            "{name}: expected >90% STC-Cacher reuse on localized edit, got {:.1}%",
            warm.cache_hit_rate * 100.0
        );
        println!(
            "{name} | INT8={:.2}x ({:.2} MB) | Fovea={}x{} | cold={:.2} ms | warm={:.2} ms (hit={:.1}%)",
            eng.quant_stats().compression_ratio(),
            eng.quant_stats().active_bytes as f64 / (1024.0 * 1024.0),
            warm.fovea_box[2],
            warm.fovea_box[3],
            cold.latency_us as f64 / 1000.0,
            warm.latency_us as f64 / 1000.0,
            warm.cache_hit_rate * 100.0
        );
    }
}

/// Proves 3-modality visual fusion inside `OmniLmEngine::step_tick_with_vision` matches
/// Burn `CognitiveLm::forward_train_with_vision` to `< 1e-4` and genuinely conditions LM logits.
#[test]
fn omni_lm_vision_conditioning_matches_burn_exact() {
    let device = Default::default();
    let cfg = CognitiveLmConfig::tiny_test(64);
    let burn_lm = CognitiveLm::<CpuBackend>::new(&cfg, &device);
    let tmp = TempDir::new().unwrap();
    save_lm_safetensors(&burn_lm, &cfg, tmp.path()).unwrap();

    let seq_len = 3;
    let text_ids_i32 = [1_i32, 7, 15];
    let u_ids_i32 = [3_i32, 11, 21];
    let a_ids_i32 = [2_i32, 5, 9];
    let vis_vals: Vec<f32> = (0..(seq_len * cfg.d_model))
        .map(|i| ((i % 17) as f32 / 17.0) * 1.4 - 0.7)
        .collect();

    let t_t = Tensor::<CpuBackend, 1, Int>::from_ints(text_ids_i32, &device).reshape([1, seq_len]);
    let u_t: Vec<_> = (0..cfg.num_audio_codebooks)
        .map(|_| Tensor::<CpuBackend, 1, Int>::from_ints(u_ids_i32, &device).reshape([1, seq_len]))
        .collect();
    let a_t: Vec<_> = (0..cfg.num_audio_codebooks)
        .map(|_| Tensor::<CpuBackend, 1, Int>::from_ints(a_ids_i32, &device).reshape([1, seq_len]))
        .collect();
    let v_t = Tensor::<CpuBackend, 1>::from_floats(vis_vals.as_slice(), &device)
        .reshape([1, seq_len, cfg.d_model]);

    let burn_vis_out = burn_lm.forward_train_with_vision(t_t.clone(), &u_t, &a_t, &a_t, Some(v_t), 0, 0);
    let burn_novis_out = burn_lm.forward_train(t_t, &u_t, &a_t, &a_t, 0, 0);
    let burn_vis_logits: Vec<f32> = burn_vis_out
        .text_logits
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();
    let burn_novis_logits: Vec<f32> = burn_novis_out
        .text_logits
        .into_data()
        .convert::<f32>()
        .into_vec()
        .unwrap();

    let mut eng = OmniLmEngine::load(tmp.path(), QuantMode::Fp32).unwrap();
    let mut cache = eng.create_cache();
    let greedy = SamplingConfig::default();

    let mut max_diff = 0.0_f32;
    let mut max_effect = 0.0_f32;
    for t in 0..seq_len {
        let u_step = vec![u_ids_i32[t] as u32; cfg.num_audio_codebooks];
        let a_step = vec![a_ids_i32[t] as u32; cfg.num_audio_codebooks];
        let v_slice = &vis_vals[t * cfg.d_model..(t + 1) * cfg.d_model];
        let out = eng
            .step_tick_with_vision(&mut cache, text_ids_i32[t] as u32, &u_step, &a_step, Some(v_slice), 0, &greedy)
            .unwrap();
        let ref_slice = &burn_vis_logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size];
        let novis_slice = &burn_novis_logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size];
        for ((&a, &b), &nv) in out.text_logits.iter().zip(ref_slice.iter()).zip(novis_slice.iter()) {
            max_diff = max_diff.max((a - b).abs());
            max_effect = max_effect.max((a - nv).abs());
        }
    }
    assert!(
        max_diff < 1e-4,
        "OmniLmEngine vision fusion drift vs Burn: {max_diff}"
    );
    assert!(
        max_effect > 1e-2,
        "vision embedding must meaningfully shift LM logits (got {max_effect})"
    );
}

/// Deterministic 30-frame multi-scene moving video regression test verifying:
/// 1. Scene 1 (frames 0..10): Fovea tracks a bright moving object smoothly from left to right
/// 2. Scene Cut (frame 10): Anokhin visual surprise (`motion_delta`) spikes sharply on abrupt cut
/// 3. Scene 2 (frames 11..20): STC-Cacher recovers rapidly to >95% patch reuse on static hold
/// 4. Scene 3 (frames 21..29): Fovea locks onto a localized alert pulsing in the bottom-right
#[test]
fn multi_frame_moving_video_tracking_scene_cut_and_cacher_behavior() {
    let cfg = VisionEncoderConfig::consider_vision_nano(64);
    let mut eng = StreamingVisionEngine::new_deterministic(cfg, QuantMode::Int8).unwrap();
    let (w, h) = (320_usize, 180_usize);

    let render_frame = |bg: [u8; 3], box_rect: Option<(usize, usize, usize, usize, [u8; 3])>| {
        let mut rgb = vec![0_u8; w * h * 3];
        for px in rgb.as_chunks_mut::<3>().0 {
            px[0] = bg[0];
            px[1] = bg[1];
            px[2] = bg[2];
        }
        if let Some((x0, y0, bw, bh, col)) = box_rect {
            for y in y0..(y0 + bh).min(h) {
                for x in x0..(x0 + bw).min(w) {
                    let p = (y * w + x) * 3;
                    rgb[p] = col[0];
                    rgb[p + 1] = col[1];
                    rgb[p + 2] = col[2];
                }
            }
        }
        rgb
    };

    // Scene 1: object moves left (x=20) -> right (x=240) across frames 0..10
    let mut scene1_centers_x = Vec::new();
    let mut scene1_calm_motion = 0.0_f32;
    for t in 0..10 {
        let x0 = 20 + t * 24;
        let rgb = render_frame([18, 22, 30], Some((x0, 70, 48, 40, [245, 220, 60])));
        let out = eng.encode_rgb_frame(w, h, &rgb, None).unwrap();
        scene1_centers_x.push(out.fovea_center[0]);
        if t > 0 {
            scene1_calm_motion += out.motion_delta / 9.0;
        }
    }
    assert!(
        scene1_centers_x[2] < 0.45 && scene1_centers_x[9] > 0.65,
        "Fovea should track moving object left->right across frames, got {:?}",
        scene1_centers_x
    );

    // Frame 10: Abrupt scene cut to a bright sky scene -> Anokhin surprise spike!
    let scene2_rgb = render_frame([210, 225, 240], Some((130, 50, 60, 60, [40, 120, 200])));
    let cut_out = eng.encode_rgb_frame(w, h, &scene2_rgb, None).unwrap();
    assert!(
        cut_out.motion_delta > scene1_calm_motion * 5.0 && cut_out.motion_delta > 0.35,
        "Scene cut must trigger strong Anokhin visual surprise spike: cut={:.4} vs calm={:.4}",
        cut_out.motion_delta,
        scene1_calm_motion
    );

    // Scene 2 hold (frames 11..20): static scene -> STC-Cacher hits ~100%, motion drops to 0
    let mut hold_hit = 0.0_f32;
    let mut hold_motion = 1.0_f32;
    for _ in 11..20 {
        let out = eng.encode_rgb_frame(w, h, &scene2_rgb, None).unwrap();
        hold_hit = out.cache_hit_rate;
        hold_motion = out.motion_delta;
    }
    assert!(
        hold_hit > 0.95 && hold_motion < 1e-4,
        "Static hold after scene cut must recover STC-Cacher reuse: hit={:.2}, motion={:.4}",
        hold_hit,
        hold_motion
    );

    // Scene 3 (frames 21..29): localized red alert pulsing in bottom-right corner
    let mut last_alert = None;
    for t in 0..9 {
        let col = if t % 2 == 0 {
            [245, 25, 25]
        } else {
            [90, 20, 20]
        };
        let rgb = render_frame([210, 225, 240], Some((240, 125, 64, 48, col)));
        last_alert = Some(eng.encode_rgb_frame(w, h, &rgb, None).unwrap());
    }
    let alert_out = last_alert.unwrap();
    assert!(
        alert_out.fovea_center[0] > 0.65 && alert_out.fovea_center[1] > 0.65,
        "Fovea should lock onto pulsing bottom-right alert, got {:?}",
        alert_out.fovea_center
    );
    // On Global (320x180), ~94% of patches are static; on 1:1 Fovea (64x64) locked directly
    // onto the 64x48 pulsing alert, most Fovea patches change -> combined reuse ~50%+.
    assert!(
        alert_out.cache_hit_rate > 0.45,
        "Localized pulsing corner should reuse static Global background (~50%+ combined), got {:.2}",
        alert_out.cache_hit_rate
    );
}

/// Phase 10A: Proves `AsyncVisionWorker` decouples CPU-heavy `HD 256x256` INT8 encoding
/// on `1920x1080` frames from the strict 80 ms audio clock -> zero audio stalls!
#[test]
fn phase10_async_hd_vision_zero_stall_80ms_budget() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let device = Default::default();

    let tok = MorphBpeTokenizer::train(
        &["Merhaba ekranı izle ve konuş!", "Hello watch screen and talk!"],
        MorphBpeConfig {
            vocab_size: 300,
            ..MorphBpeConfig::default()
        },
    )
    .unwrap();
    tok.save_json(root.join("tokenizer.json")).unwrap();

    let codec_cfg = AudioCodecConfig {
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 4,
        ..AudioCodecConfig::default()
    };
    save_codec_safetensors(
        &RfsqAudioCodec::<CpuBackend>::new(&codec_cfg, &device),
        &codec_cfg,
        root.join("codec"),
    )
    .unwrap();

    let lm_cfg = CognitiveLmConfig::tiny_test(tok.vocab_size());
    save_lm_safetensors(
        &CognitiveLm::<CpuBackend>::new(&lm_cfg, &device),
        &lm_cfg,
        root.join("lm"),
    )
    .unwrap();

    let mut session =
        FullDuplexVoiceSession::load_from_bundle(root, QuantMode::Int8, SamplingConfig::default())
            .unwrap();
    let hd_vis = StreamingVisionEngine::new_deterministic(
        VisionEncoderConfig::consider_vision_hd(lm_cfg.d_model),
        QuantMode::Int8,
    )
    .unwrap();
    session.attach_vision(hd_vis);
    assert!(session.enable_async_vision());
    assert!(session.is_async_vision_enabled());
    session.set_vision_refresh_interval(2);

    let (w, h) = (1920_usize, 1080_usize);
    let mut frame = vec![32_u8; w * h * 4];
    for px in frame.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];

    let mut max_audio_tick_us = 0_u64;
    for i in 0..8 {
        let out = session
            .process_multimodal_tick(
                &silence,
                if i == 0 { Some("Merhaba!") } else { None },
                Some((w, h, &frame)),
                None,
                0.1,
            )
            .unwrap();
        max_audio_tick_us = max_audio_tick_us.max(out.total_latency_us);
        // Simulate 40 ms spacing so background HD worker completes frames concurrently
        std::thread::sleep(std::time::Duration::from_millis(40));
    }

    let stats = session.async_vision_stats().unwrap();
    println!(
        "[Phase 10 Async HD 256x256] max_audio_tick={:.2} ms (budget=80ms) | submitted={} encoded={} dropped={}",
        max_audio_tick_us as f64 / 1000.0,
        stats.frames_submitted,
        stats.frames_encoded,
        stats.frames_dropped_stale
    );
    assert!(
        max_audio_tick_us < 25_000,
        "Async HD vision MUST NOT stall the 80 ms audio loop (got {} us)",
        max_audio_tick_us
    );
    assert!(
        stats.frames_encoded >= 1,
        "Background AsyncVisionWorker should have completed at least 1 HD 256x256 frame"
    );
}

/// Phase 10B: Proves the end-to-end `See -> Think -> BLAKE3 Consent -> Act` agent loop
/// and cross-session `BLAKE3` online memory persistence + offline sleep consolidation.
#[test]
fn phase10_agent_action_loop_blake3_consent_and_online_memory_sleep_persistence() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("bundle");
    let mem_dir = tmp.path().join("memory_state");
    let device = Default::default();

    let tok = MorphBpeTokenizer::train(
        &["Durumu oku, 500 USD para gönder, veritabanını sil!"],
        MorphBpeConfig {
            vocab_size: 300,
            ..MorphBpeConfig::default()
        },
    )
    .unwrap();
    std::fs::create_dir_all(&root).unwrap();
    tok.save_json(root.join("tokenizer.json")).unwrap();

    let codec_cfg = AudioCodecConfig {
        base_channels: 16,
        latent_dim: 32,
        num_rfsq_stages: 4,
        ..AudioCodecConfig::default()
    };
    save_codec_safetensors(
        &RfsqAudioCodec::<CpuBackend>::new(&codec_cfg, &device),
        &codec_cfg,
        root.join("codec"),
    )
    .unwrap();

    let lm_cfg = CognitiveLmConfig::tiny_test(tok.vocab_size());
    save_lm_safetensors(
        &CognitiveLm::<CpuBackend>::new(&lm_cfg, &device),
        &lm_cfg,
        root.join("lm"),
    )
    .unwrap();

    let mut session =
        FullDuplexVoiceSession::load_from_bundle(&root, QuantMode::Int8, SamplingConfig::default())
            .unwrap();

    // 1. Safe read-only query executes immediately with zero user friction
    let read_out = session
        .propose_action_from_text("Lütfen durumu oku")
        .unwrap()
        .expect("should detect read intent");
    assert!(matches!(read_out, ExecutionOutcome::Executed(_)));
    assert_eq!(session.action_audit_log().len(), 1);

    // 2. Financial transfer locks deterministically behind single-use BLAKE3(payload || nonce)
    let pay_out = session
        .propose_action_from_text("500 USD para gönder")
        .unwrap()
        .expect("should detect financial transfer intent");
    let challenge = match pay_out {
        ExecutionOutcome::AwaitingUserApproval(c) => c,
        ExecutionOutcome::Executed(_) => panic!("financial transfer must NEVER auto-execute!"),
    };
    assert_eq!(session.pending_approvals().len(), 1);

    // Forged/wrong digest MUST be rejected!
    assert!(session.approve_action(&challenge.action_id, [0xAA_u8; 32]).is_err());
    assert_eq!(session.action_audit_log().len(), 1);

    // Exact single-use BLAKE3(payload || nonce) unlocks and logs immutable audit receipt
    let valid_digest = session.sign_user_consent(&challenge.action_id).unwrap();
    let receipt = session
        .approve_action(&challenge.action_id, valid_digest)
        .unwrap();
    assert_eq!(receipt.action_id, challenge.action_id);
    assert!(receipt.approval_digest_hex.is_some());
    assert_eq!(session.action_audit_log().len(), 2);
    assert!(session.pending_approvals().is_empty());

    // Replay of consumed action ID MUST fail!
    assert!(session.approve_action(&challenge.action_id, valid_digest).is_err());

    // 3. Irreversible delete locks and can be explicitly denied
    let del_out = session
        .propose_action(ActionKind::IrreversibleDelete {
            target: "prod-db".into(),
        })
        .unwrap();
    let del_id = match del_out {
        ExecutionOutcome::AwaitingUserApproval(c) => c.action_id,
        ExecutionOutcome::Executed(_) => panic!("irreversible delete must NEVER auto-execute!"),
    };
    assert!(session.deny_action(&del_id));
    assert!(session.pending_approvals().is_empty());

    // 4. Populate online episodic memory (1 positive skill + 1 painful hazard), run sleep consolidation
    let d = session.cell().config().dim;
    let mut k_pos = vec![0.0_f32; d];
    k_pos[2] = 1.0;
    let mut v_pos = vec![0.0_f32; d];
    v_pos[3] = 0.8;
    let mut k_pain = vec![0.0_f32; d];
    k_pain[4] = 1.0;
    let mut v_pain = vec![0.0_f32; d];
    v_pain[5] = -0.9;
    session
        .cell_mut()
        .memory_mut()
        .episodic
        .write_slot(0, &k_pos, &v_pos, 0.9, 2.0, 1)
        .unwrap();
    session
        .cell_mut()
        .memory_mut()
        .episodic
        .write_slot(1, &k_pain, &v_pain, -0.9, 2.0, 2)
        .unwrap();

    let sleep = session.run_sleep_consolidation(30, 0.25).unwrap();
    assert_eq!(
        sleep.replayed_slots, 1,
        "sleep consolidation must replay positive slot and skip painful negative-utility slot"
    );
    assert!(sleep.final_phi_loss < sleep.initial_phi_loss);

    // 5. Persist BLAKE3-signed memory state and restore into a brand-new session
    let saved = session.save_memory_state(&mem_dir).unwrap();
    assert_eq!(saved.episodic_occupied, 2);

    let mut restored_session =
        FullDuplexVoiceSession::load_from_bundle(&root, QuantMode::Int8, SamplingConfig::default())
            .unwrap();
    restored_session.restore_memory_state(&mem_dir).unwrap();
    assert!(restored_session.cell().memory().episodic.occupied()[0]);
    assert!(restored_session.cell().memory().episodic.occupied()[1]);
    assert!((restored_session.cell().memory().episodic.utilities()[0] - 0.9).abs() < 1e-5);
    assert!((restored_session.cell().memory().episodic.utilities()[1] + 0.9).abs() < 1e-5);

    // Tampering 1 byte of memory.snap MUST fail BLAKE3 verification!
    let mut snap_bytes = std::fs::read(&saved.memory_path).unwrap();
    let last = snap_bytes.len() - 1;
    snap_bytes[last] ^= 0xFF;
    std::fs::write(&saved.memory_path, snap_bytes).unwrap();
    assert!(restored_session.restore_memory_state(&mem_dir).is_err());
}
