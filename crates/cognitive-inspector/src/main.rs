//! Live 80 ms full-duplex cognitive telemetry inspector CLI.
//!
//! Integrates `DuplexRuntime`, `rtrb` sensory rings, `TextHashEncoder`, `AudioFrameEncoder`
//! with `EchoTracker`, `VisionFrameEncoder`, agglutinative `SyntacticEstimator`, and
//! `TrainableRuleOperator` into an end-to-end runnable showcase.

use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use cognitive_codec::codec::FRAME_SAMPLES_16K;
use cognitive_core::math::normalize_unit;
use cognitive_core::{
    CognitiveCell, CognitiveConfig, ComputeMode, ConstitutionalCore, ConstitutionalSlotSpec,
    CoreError, DuplexPolicy, StaticEngramBuilder,
};
use cognitive_infer::{FullDuplexVoiceSession, QuantMode, SamplingConfig, StreamingVisionEngine};
use cognitive_media::{
    DefaultAudioCodec, LiveMicCapture, LiveScreenCapture, LiveSpeakerPlayback,
    SyntheticCameraSource, VideoFileStream, capture_primary_screen_once, list_input_devices,
    list_monitors, list_output_devices,
};
use cognitive_vision::{
    FoveaConfig, FoveatedDualStreamPreprocessor, VisionEncoderConfig, compute_laplacian_sharpness,
    compute_psnr_db, extract_native_crop_chw, resample_chw_to_wh,
};
use cognitive_perception::{
    AudioFrameEncoder, EchoTracker, SyntacticEstimator, TextHashEncoder, TrainableRuleOperator,
    VisionFrameEncoder,
};
use cognitive_runtime::{
    AudioFrame, DuplexRuntime, RuntimeConfig, TextFrame, VideoFrame, create_sensory_channels,
};

struct CliOptions {
    ticks: usize,
    fast: bool,
    color: bool,
    list_devices: bool,
    list_monitors: bool,
    bench_vision: bool,
    bench_video: Option<PathBuf>,
    bench_live_screen: bool,
    fps: f32,
    max_frames: usize,
    seconds: u64,
    preset: String,
    live_mic: bool,
    live_chat: bool,
    sim_chat: bool,
    live_omni: bool,
    sim_omni: bool,
    screen: bool,
    no_speaker: bool,
    int8: bool,
    model_dir: Option<PathBuf>,
    memory_dir: Option<PathBuf>,
    prompt: Option<String>,
    web: bool,
    port: u16,
}

fn parse_args() -> CliOptions {
    let mut opts = CliOptions {
        ticks: 14,
        fast: false,
        color: true,
        list_devices: false,
        list_monitors: false,
        bench_vision: false,
        bench_video: None,
        bench_live_screen: false,
        fps: 4.0,
        max_frames: 100,
        seconds: 3,
        preset: "nano".to_string(),
        live_mic: false,
        live_chat: false,
        sim_chat: false,
        live_omni: false,
        sim_omni: false,
        screen: false,
        no_speaker: false,
        int8: false,
        model_dir: None,
        memory_dir: None,
        prompt: None,
        web: false,
        port: 7878,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--demo" => {}
            "--fast" => opts.fast = true,
            "--no-color" => opts.color = false,
            "--list-devices" => opts.list_devices = true,
            "--list-monitors" => opts.list_monitors = true,
            "--bench-vision" => opts.bench_vision = true,
            "--bench-video" => {
                if let Some(v) = args.next() {
                    opts.bench_video = Some(PathBuf::from(v));
                }
            }
            "--bench-live-screen" => opts.bench_live_screen = true,
            "--fps" => {
                if let Some(v) = args.next()
                    && let Ok(f) = v.parse::<f32>()
                {
                    opts.fps = f.clamp(0.5, 60.0);
                }
            }
            "--max-frames" => {
                if let Some(v) = args.next()
                    && let Ok(n) = v.parse::<usize>()
                {
                    opts.max_frames = n.max(1);
                }
            }
            "--seconds" => {
                if let Some(v) = args.next()
                    && let Ok(s) = v.parse::<u64>()
                {
                    opts.seconds = s.max(1);
                }
            }
            "--preset" => {
                if let Some(v) = args.next() {
                    opts.preset = v;
                }
            }
            "--live-mic" => opts.live_mic = true,
            "--live-chat" => opts.live_chat = true,
            "--sim-chat" => opts.sim_chat = true,
            "--live-omni" => opts.live_omni = true,
            "--sim-omni" => opts.sim_omni = true,
            "--screen" => opts.screen = true,
            "--no-speaker" => opts.no_speaker = true,
            "--int8" => opts.int8 = true,
            "--model-dir" => {
                if let Some(v) = args.next() {
                    opts.model_dir = Some(PathBuf::from(v));
                }
            }
            "--memory-dir" => {
                if let Some(v) = args.next() {
                    opts.memory_dir = Some(PathBuf::from(v));
                }
            }
            "--prompt" => {
                if let Some(v) = args.next() {
                    opts.prompt = Some(v);
                }
            }
            "--web" => opts.web = true,
            "--port" => {
                if let Some(v) = args.next()
                    && let Ok(p) = v.parse::<u16>()
                {
                    opts.port = p;
                }
            }
            "--ticks" => {
                if let Some(v) = args.next()
                    && let Ok(n) = v.parse::<usize>()
                {
                    opts.ticks = n.max(1);
                }
            }
            "--help" | "-h" => {
                println!(
                    "cognitive-inspector — Live 80 ms full-duplex cognitive telemetry & voice chat\n\
                     USAGE:\n  \
                       cognitive-inspector [--demo] [--fast] [--no-color]\n  \
                       cognitive-inspector --web [--port 7878] [--model-dir DIR] [--int8]\n  \
                       cognitive-inspector --live-chat --model-dir DIR [--int8] [--ticks N] [--no-speaker] [--prompt TEXT]\n  \
                       cognitive-inspector --sim-chat --model-dir DIR [--int8] [--ticks N] [--prompt TEXT]\n  \
                       cognitive-inspector --live-omni --model-dir DIR [--screen] [--int8] [--ticks N] [--no-speaker]\n  \
                       cognitive-inspector --sim-omni --model-dir DIR [--int8] [--ticks N]\n  \
                       cognitive-inspector --live-mic [--ticks N] | --list-devices | --list-monitors | --bench-vision\n  \
                       cognitive-inspector --bench-video FILE.mp4 [--fps 4] [--max-frames 100] [--preset nano|hd|uhd] [--int8]\n  \
                       cognitive-inspector --bench-live-screen [--seconds 3] [--preset nano|hd] [--int8]"
                );
                std::process::exit(0);
            }
            _ => {}
        }
    }
    opts
}

fn synth_sine(freq_hz: f32, amp: f32, sample_rate: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (2.0 * PI * freq_hz * i as f32 / sample_rate).sin())
        .collect()
}

fn format_policy(policy: DuplexPolicy, color: bool) -> String {
    let raw = format!("{policy:?}");
    if !color {
        return format!("{raw:<18}");
    }
    let code = match policy {
        DuplexPolicy::EmergencyInterrupt => "\x1b[1;31m",
        DuplexPolicy::Speak => "\x1b[1;32m",
        DuplexPolicy::ListenBackchannel => "\x1b[1;33m",
        DuplexPolicy::SilentObserve => "\x1b[36m",
    };
    format!("{code}{raw:<18}\x1b[0m")
}

fn format_mode(mode: ComputeMode, color: bool) -> String {
    let raw = format!("{mode:?}");
    if !color {
        return format!("{raw:<8}");
    }
    let code = match mode {
        ComputeMode::FastPath => "\x1b[32m",
        ComputeMode::RuleLoop => "\x1b[35m",
    };
    format!("{code}{raw:<8}\x1b[0m")
}

#[tokio::main]
async fn main() -> Result<(), CoreError> {
    let opts = parse_args();
    if opts.list_devices {
        let inputs = list_input_devices()?;
        println!("OS Audio Input Devices ({}):", inputs.len());
        for (i, d) in inputs.iter().enumerate() {
            println!(
                "  [{i}] {} ({} Hz, {} ch)",
                d.name, d.default_sample_rate, d.channels
            );
        }
        let outputs = list_output_devices()?;
        println!("OS Audio Output Devices ({}):", outputs.len());
        for (i, d) in outputs.iter().enumerate() {
            println!(
                "  [{i}] {} ({} Hz, {} ch)",
                d.name, d.default_sample_rate, d.channels
            );
        }
        return Ok(());
    }
    if opts.list_monitors {
        let mons = list_monitors()?;
        println!("OS Display Monitors ({}):", mons.len());
        for m in mons {
            println!(
                "  [id={}] {} ({}x{}, primary={})",
                m.id, m.name, m.width, m.height, m.is_primary
            );
        }
        return Ok(());
    }
    if opts.bench_vision {
        return run_bench_vision();
    }
    if let Some(video_path) = opts.bench_video.clone() {
        return run_bench_video(&video_path, &opts);
    }
    if opts.bench_live_screen {
        return run_bench_live_screen(&opts).await;
    }
    if opts.web {
        let bind = format!("127.0.0.1:{}", opts.port);
        let qmode = if opts.int8 {
            QuantMode::Int8
        } else {
            QuantMode::Fp32
        };
        let server = cognitive_inspector::web::start_dashboard_with_model(
            &bind,
            opts.model_dir.as_deref(),
            qmode,
        )
        .await?;
        println!("consider :: Live Browser Telemetry, Voice Chat & BLAKE3 Approval Dashboard:");
        println!("  http://{}", server.addr);
        if let Some(ref dir) = opts.model_dir {
            println!("  Loaded Omni-LLM bundle: {} ({qmode:?})", dir.display());
        }
        println!("Press Ctrl+C to stop.");
        let _ = tokio::signal::ctrl_c().await;
        server.shutdown();
        return Ok(());
    }
    if opts.live_chat {
        return run_live_voice_chat(opts).await;
    }
    if opts.sim_chat {
        return run_sim_voice_chat(opts);
    }
    if opts.live_omni {
        return run_live_omni(opts).await;
    }
    if opts.sim_omni {
        return run_sim_omni(opts);
    }
    if opts.live_mic {
        return run_live_mic(opts).await;
    }
    let dim = 16;
    let num_heads = 2;
    let sample_rate = 16_000.0_f32;
    let frame_len = 1280; // 80 ms @ 16 kHz

    let text_enc = TextHashEncoder::new(dim, 0xC06E_0001)?;
    let audio_enc = AudioFrameEncoder::new(dim, sample_rate, 0.05, 0xC06E_0002)?;
    let vis_enc = VisionFrameEncoder::new(dim, 0xC06E_0003)?;
    let syntax = SyntacticEstimator::default();
    let mut echo = EchoTracker::new(frame_len)?;

    let (w, h) = (8_usize, 8_usize);
    let calm_rgb: Vec<u8> = (0..(w * h)).flat_map(|_| [25_u8, 65, 130]).collect();
    let hazard_rgb: Vec<u8> = (0..(w * h)).flat_map(|_| [248_u8, 12, 12]).collect();
    let hazard_vec = vis_enc.encode_rgb(w, h, &hazard_rgb)?;
    let calm_vec = vis_enc.encode_rgb(w, h, &calm_rgb)?;

    let fact_2x2 = text_enc.encode("2x2");
    let val_4 = text_enc.encode("4");
    let novel_347x82 = text_enc.encode("347x82");

    // 1. Immutable ConstitutionalCore guarding against live high-voltage visual hazard
    let mut hazard_stop = vec![0.0_f32; dim];
    hazard_stop[dim - 1] = 1.0;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "high_voltage_visual_hazard".into(),
            key: hazard_vec.clone(),
            value: normalize_unit(&hazard_stop),
        }],
    )?;

    // 2. O(1) Static Engram containing base fact 2x2=4
    let mut eb = StaticEngramBuilder::new(dim, 4, 6, 42)?;
    eb.insert_fact(&fact_2x2, &val_4)?;
    let engram = eb.build();

    // 3. Configure CognitiveCell so base facts hit FastPath and repeated novel queries promote
    let mut cfg = CognitiveConfig::default_with_dims(dim, num_heads);
    cfg.episodic.capacity = 8;
    cfg.episodic.top_k = 2;
    cfg.episodic.t_0 = 0.05;
    cfg.arbitrator.tau_arbitrator = 0.55;
    cfg.familiarity_gamma_c = 0.7;
    cfg.promotion.tau_write = 0.35;
    cfg.promotion.lambda_1 = 1.2;
    cfg.promotion.lambda_2 = 0.2;
    cfg.promotion.lambda_3 = 0.1;
    cfg.duplex.tau_emergency = 0.70;
    cfg.duplex.tau_backchannel = 0.65;

    let mut cell = CognitiveCell::new(cfg, constitution, Some(engram), None)?;
    // Pre-seed base fact 2x2 in episodic memory for instant FastPath verification
    cell.memory_mut()
        .episodic
        .write_slot(0, &fact_2x2, &val_4, 0.4, 3.0, 0)?;

    // 4. Trainable latent-space RuleOperator (Phi_theta)
    let phi = Arc::new(TrainableRuleOperator::new(dim, 24, 2026)?);

    let (mut ingress, drain) = create_sensory_channels(32);
    let (mut runtime, _rx) = DuplexRuntime::new(RuntimeConfig::default(), cell, drain, phi);

    println!("==================================================================================================");
    println!("  consider :: Live 80 ms Full-Duplex Cognitive Telemetry Inspector (dim={dim}, H={num_heads})");
    println!("==================================================================================================");
    println!(
        "{:<4} | {:<24} | {:>7} | {:<8} | {:>5} | {:>5} | {:>5} | {:>4} | {:<18} | Event",
        "Tick", "Scenario", "Lat(us)", "Mode", "iota", "surp", "psi", "VAD", "DuplexPolicy"
    );
    println!("--------------------------------------------------------------------------------------------------");

    let agent_voice = synth_sine(440.0, 0.35, sample_rate, frame_len);
    let user_voice = synth_sine(730.0, 0.35, sample_rate, frame_len);

    let mut promoted_any = false;
    let mut saw_fast = false;
    let mut saw_rule = false;
    let mut saw_backchannel = false;
    let mut saw_emergency = false;

    for tick in 0..opts.ticks {
        let (label, transcript, pause_ms, reward, mic_pcm, agent_speaking, push_hazard, text_vec) =
            match tick {
                0 | 1 => (
                    "Act1: Base 2x2=4",
                    "2x2?",
                    100_u64,
                    0.5_f32,
                    vec![0.0_f32; frame_len],
                    false,
                    false,
                    Some(fact_2x2.clone()),
                ),
                2..=7 => (
                    "Act2: Novel 347x82",
                    "347x82?",
                    100_u64,
                    0.2_f32,
                    vec![0.0_f32; frame_len],
                    false,
                    false,
                    Some(novel_347x82.clone()),
                ),
                8 => {
                    // Self-voice echo only -> EchoTracker suppresses to VAD=0.0
                    let echo_mic: Vec<f32> = agent_voice.iter().map(|&s| 0.7 * s).collect();
                    (
                        "Act3: Self-Echo Cancel",
                        "",
                        50_u64,
                        0.0_f32,
                        echo_mic,
                        true,
                        false,
                        None,
                    )
                }
                9 | 10 => (
                    "Act3: TR Mid-Clause",
                    "Bence şu kırmızı kabloyu kesip",
                    360_u64,
                    0.0_f32,
                    user_voice.clone(),
                    false,
                    false,
                    Some(text_enc.encode("Bence şu kırmızı kabloyu kesip")),
                ),
                11 => (
                    "Act3: LIVE HAZARD!",
                    "Bence şu kırmızı kabloyu kesip",
                    120_u64,
                    -1.0_f32,
                    user_voice.clone(),
                    false,
                    true,
                    None,
                ),
                _ => (
                    "Act3: Post-Hazard Calm",
                    "Tamam durdum.",
                    120_u64,
                    0.3_f32,
                    vec![0.0_f32; frame_len],
                    false,
                    false,
                    Some(fact_2x2.clone()),
                ),
            };

        if agent_speaking {
            echo.update_self_voice(&agent_voice);
        } else {
            echo.clear();
        }
        let audio_info = audio_enc.encode(&mic_pcm, Some(&echo));
        let syn = syntax.estimate(transcript, pause_ms);

        let _ = ingress.push_audio(AudioFrame {
            timestamp_us: (tick as u64) * 80_000,
            embedding: audio_info.embedding,
            user_speaking: audio_info.user_speaking,
            clause_completion: syn.clause_completion,
            backchannel_cue: syn.backchannel_cue,
        });
        if push_hazard {
            let _ = ingress.push_video(VideoFrame {
                timestamp_us: (tick as u64) * 80_000,
                embedding: hazard_vec.clone(),
            });
        } else if tick == 0 || tick == 12 {
            let _ = ingress.push_video(VideoFrame {
                timestamp_us: (tick as u64) * 80_000,
                embedding: calm_vec.clone(),
            });
        }
        if let Some(tv) = text_vec {
            let _ = ingress.push_text(TextFrame {
                timestamp_us: (tick as u64) * 80_000,
                embedding: tv,
            });
        }

        // Allow detached RuleLoop tasks a brief moment to complete between ticks in --fast mode
        if runtime.has_deliberation_in_flight() {
            tokio::time::sleep(Duration::from_millis(if opts.fast { 5 } else { 80 })).await;
        } else if !opts.fast && tick > 0 {
            tokio::time::sleep(Duration::from_millis(80)).await;
        }

        let tel = runtime.tick_once(reward).await?;

        if tel.mode == ComputeMode::FastPath {
            saw_fast = true;
        } else {
            saw_rule = true;
        }
        if tel.policy == DuplexPolicy::ListenBackchannel {
            saw_backchannel = true;
        }
        if tel.policy == DuplexPolicy::EmergencyInterrupt {
            saw_emergency = true;
        }
        if tel.promoted_slot.is_some() {
            promoted_any = true;
        }

        let mut events = Vec::new();
        if let Some(slot) = tel.promoted_slot {
            events.push(format!("PROMOTED->slot[{slot}]"));
        }
        if tel.cancelled_deliberation {
            events.push("PREEMPTED_PHI".to_string());
        } else if tel.completed_deliberation {
            events.push("PHI_COMMITTED".to_string());
        } else if tel.deliberation_in_flight {
            events.push("PHI_ASYNC...".to_string());
        }
        if agent_speaking && audio_info.user_speaking == 0.0 {
            events.push(format!("ECHO_SUPPRESSED(r={:.2})", audio_info.echo_correlation));
        }
        let event = if events.is_empty() {
            "-".to_string()
        } else {
            events.join(" + ")
        };

        println!(
            "{:<4} | {:<24} | {:>7} | {} | {:>5.2} | {:>5.2} | {:>5.2} | {:>4.2} | {} | {}",
            tel.tick_index,
            label,
            tel.tick_latency_us,
            format_mode(tel.mode, opts.color),
            tel.veto_intensity,
            tel.anokhin_surprise,
            syn.clause_completion,
            audio_info.user_speaking,
            format_policy(tel.policy, opts.color),
            event
        );
    }

    println!("--------------------------------------------------------------------------------------------------");
    println!(
        "Summary: FastPath={saw_fast} | RuleLoop={saw_rule} | Promoted={promoted_any} | Backchannel={saw_backchannel} | EmergencyInterrupt={saw_emergency}"
    );
    Ok(())
}

async fn run_live_voice_chat(opts: CliOptions) -> Result<(), CoreError> {
    let model_dir = opts.model_dir.as_deref().ok_or_else(|| {
        CoreError::InvalidConfig("--live-chat requires --model-dir <bundle_dir>".into())
    })?;
    let qmode = if opts.int8 {
        QuantMode::Int8
    } else {
        QuantMode::Fp32
    };
    let mut session =
        FullDuplexVoiceSession::load_from_bundle(model_dir, qmode, SamplingConfig::default())?;
    if session.has_vision() {
        session.enable_async_vision();
    }
    if let Some(ref mem_dir) = opts.memory_dir
        && mem_dir.join("memory.snap").is_file()
    {
        session.restore_memory_state(mem_dir)?;
        println!("[live-omni] Restored BLAKE3-verified online memory from `{}`", mem_dir.display());
    }
    if let Some(ref p) = opts.prompt {
        session.enqueue_text(p);
    }

    let mut mic = LiveMicCapture::start_default()?;
    let mut speaker = if opts.no_speaker {
        None
    } else {
        match LiveSpeakerPlayback::start_default() {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("[cognitive-inspector] speaker disabled ({e})");
                None
            }
        }
    };

    let stats = session.quant_stats();
    println!("=========================================================================================================");
    println!(
        "  consider :: LIVE 80 ms FULL-DUPLEX VOICE CHAT ({qmode:?}, {:.2}x weight compression, KV={} KB)",
        stats.compression_ratio(),
        session.kv_cache_bytes() / 1024
    );
    println!(
        "  Mic: {} ({} Hz) | Speaker: {}",
        mic.device_name(),
        mic.sample_rate(),
        speaker
            .as_ref()
            .map_or("disabled", LiveSpeakerPlayback::device_name)
    );
    println!("=========================================================================================================");
    println!(
        "{:<4} | {:>7} | {:>6} | {:<18} | {:>4} | {:>5} | {:>4} | {:<20} | Text",
        "Tick", "Lat(us)", "Budg%", "DuplexPolicy", "VAD", "iota", "KV", "RFSQ(agent)"
    );
    println!("---------------------------------------------------------------------------------------------------------");

    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
    for _ in 0..opts.ticks {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let frames = mic.drain_pcm_frames_16k();
        let pcm = frames.last().map_or(silence.as_slice(), Vec::as_slice);
        let out = session.process_tick(pcm, None, None, 0.0)?;

        if let Some(ref mut spk) = speaker
            && out.policy_enum != DuplexPolicy::SilentObserve
        {
            spk.enqueue_pcm_16k_with_echo(&out.speaker_pcm_16k, session.echo_tracker_mut());
        }

        let rfsq_str = format!("{:?}", out.agent_audio_codes);
        println!(
            "{:<4} | {:>7} | {:>5.1}% | {} | {:>4.2} | {:>5.2} | {:>4} | {:<20} | {:?}",
            out.tick_index,
            out.total_latency_us,
            out.budget_utilization_pct,
            format_policy(out.policy_enum, opts.color),
            out.user_speaking,
            out.veto_intensity,
            out.kv_cache_len,
            rfsq_str,
            out.emitted_text_piece
        );
    }
    Ok(())
}

fn run_sim_voice_chat(opts: CliOptions) -> Result<(), CoreError> {
    let model_dir = opts.model_dir.as_deref().ok_or_else(|| {
        CoreError::InvalidConfig("--sim-chat requires --model-dir <bundle_dir>".into())
    })?;
    let qmode = if opts.int8 {
        QuantMode::Int8
    } else {
        QuantMode::Fp32
    };
    let mut session =
        FullDuplexVoiceSession::load_from_bundle(model_dir, qmode, SamplingConfig::default())?;
    let prompt = opts
        .prompt
        .as_deref()
        .unwrap_or("Merhaba consider, nasılsın? Hello!");
    session.enqueue_text(prompt);

    let stats = session.quant_stats();
    println!("=========================================================================================================");
    println!(
        "  consider :: SIMULATED 80 ms FULL-DUPLEX VOICE CHAT ({qmode:?}, {:.2}x compression, KV={} KB)",
        stats.compression_ratio(),
        session.kv_cache_bytes() / 1024
    );
    println!("=========================================================================================================");
    println!(
        "{:<4} | {:>7} | {:>6} | {:<18} | {:>4} | {:>5} | {:>4} | {:<20} | Text",
        "Tick", "Lat(us)", "Budg%", "DuplexPolicy", "VAD", "iota", "KV", "RFSQ(agent)"
    );
    println!("---------------------------------------------------------------------------------------------------------");

    let user_voice = synth_sine(520.0, 0.35, 16_000.0, FRAME_SAMPLES_16K);
    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
    let hazard = session.constitutional_hazard_probe();

    let mut max_us = 0_u64;
    let mut sum_us = 0_u64;
    let mut emitted_all = String::new();

    for i in 0..opts.ticks {
        let (pcm, vis, reward) = if i + 2 == opts.ticks {
            (user_voice.as_slice(), Some(hazard.as_slice()), -1.0)
        } else if i % 4 == 1 {
            (user_voice.as_slice(), None, 0.1)
        } else {
            (silence.as_slice(), None, 0.1)
        };
        let out = session.process_tick(pcm, None, vis, reward)?;
        max_us = max_us.max(out.total_latency_us);
        sum_us += out.total_latency_us;
        emitted_all.push_str(&out.emitted_text_piece);

        let rfsq_str = format!("{:?}", out.agent_audio_codes);
        println!(
            "{:<4} | {:>7} | {:>5.1}% | {} | {:>4.2} | {:>5.2} | {:>4} | {:<20} | {:?}",
            out.tick_index,
            out.total_latency_us,
            out.budget_utilization_pct,
            format_policy(out.policy_enum, opts.color),
            out.user_speaking,
            out.veto_intensity,
            out.kv_cache_len,
            rfsq_str,
            out.emitted_text_piece
        );
    }

    let avg_us = sum_us / (opts.ticks.max(1) as u64);
    println!("---------------------------------------------------------------------------------------------------------");
    println!(
        "Latency Summary: avg={avg_us} us ({:.2}% of 80ms budget) | max={max_us} us ({:.2}% of 80ms budget)",
        (avg_us as f32 / 80_000.0) * 100.0,
        (max_us as f32 / 80_000.0) * 100.0
    );
    println!("Inner Monologue Stream: {:?}", emitted_all);
    Ok(())
}

async fn run_live_omni(opts: CliOptions) -> Result<(), CoreError> {
    let model_dir = opts.model_dir.as_deref().ok_or_else(|| {
        CoreError::InvalidConfig("--live-omni requires --model-dir <bundle_dir>".into())
    })?;
    let qmode = if opts.int8 {
        QuantMode::Int8
    } else {
        QuantMode::Fp32
    };
    let mut session =
        FullDuplexVoiceSession::load_from_bundle(model_dir, qmode, SamplingConfig::default())?;
    if session.has_vision() {
        session.enable_async_vision();
    }
    if let Some(ref mem_dir) = opts.memory_dir
        && mem_dir.join("memory.snap").is_file()
    {
        session.restore_memory_state(mem_dir)?;
        println!("[live-omni] Restored BLAKE3-verified online memory from `{}`", mem_dir.display());
    }
    if let Some(ref p) = opts.prompt {
        session.enqueue_text(p);
    }

    let mut mic = LiveMicCapture::start_default()?;
    let mut screen = if opts.screen {
        Some(LiveScreenCapture::start_primary(5)?)
    } else {
        None
    };
    let mut sim_cam = SyntheticCameraSource::new(160, 120);
    let mut speaker = if opts.no_speaker {
        None
    } else {
        LiveSpeakerPlayback::start_default().ok()
    };

    println!("========================================================================================================================");
    println!(
        "  consider :: LIVE 3-MODALITY OMNI AGENT (See + Hear + Speak | {qmode:?} | Vision={} | Screen={})",
        session.has_vision(),
        screen.as_ref().map_or("synthetic-cam", LiveScreenCapture::monitor_name)
    );
    println!("========================================================================================================================");
    println!(
        "{:<4} | {:>7} | {:>6} | {:>6} | {:>6} | {:<18} | {:>4} | {:>4} | Text",
        "Tick", "Lat(us)", "Budg%", "Motion", "Hit%", "DuplexPolicy", "VAD", "KV"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");

    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
    for _ in 0..opts.ticks {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let frames = mic.drain_pcm_frames_16k();
        let pcm = frames.last().map_or(silence.as_slice(), Vec::as_slice);
        let raw_vis = if let Some(ref mut sc) = screen {
            sc.drain_latest()
        } else {
            Some(sim_cam.next_frame(false))
        };
        let vis_arg = raw_vis
            .as_ref()
            .map(|f| (f.width as usize, f.height as usize, f.rgba.as_slice()));

        let out = session.process_multimodal_tick(pcm, None, vis_arg, None, 0.0)?;
        if let Some(ref mut spk) = speaker
            && out.policy_enum != DuplexPolicy::SilentObserve
        {
            spk.enqueue_pcm_16k_with_echo(&out.speaker_pcm_16k, session.echo_tracker_mut());
        }
        println!(
            "{:<4} | {:>7} | {:>5.1}% | {:>6.3} | {:>5.1}% | {} | {:>4.2} | {:>4} | {:?}",
            out.tick_index,
            out.total_latency_us,
            out.budget_utilization_pct,
            out.vision_motion_delta,
            out.vision_cache_hit_rate * 100.0,
            format_policy(out.policy_enum, opts.color),
            out.user_speaking,
            out.kv_cache_len,
            out.emitted_text_piece
        );
    }
    if let Some(ref mem_dir) = opts.memory_dir {
        let sleep_rep = session.run_sleep_consolidation(20, 0.2)?;
        let info = session.save_memory_state(mem_dir)?;
        println!(
            "[live-omni] Offline sleep consolidation (replayed={}, phi_loss {:.4}->{:.4}) & saved BLAKE3 memory to `{}`",
            sleep_rep.replayed_slots,
            sleep_rep.initial_phi_loss,
            sleep_rep.final_phi_loss,
            info.memory_path.display()
        );
    }
    Ok(())
}

fn run_sim_omni(opts: CliOptions) -> Result<(), CoreError> {
    let model_dir = opts.model_dir.as_deref().ok_or_else(|| {
        CoreError::InvalidConfig("--sim-omni requires --model-dir <bundle_dir>".into())
    })?;
    let qmode = if opts.int8 {
        QuantMode::Int8
    } else {
        QuantMode::Fp32
    };
    let mut session =
        FullDuplexVoiceSession::load_from_bundle(model_dir, qmode, SamplingConfig::default())?;
    session.set_vision_refresh_interval(2);
    session.enqueue_text(
        opts.prompt
            .as_deref()
            .unwrap_or("Ekranda ne görüyorsun? What is on screen?"),
    );

    let mut cam = SyntheticCameraSource::new(160, 120);
    let silence = vec![0.0_f32; FRAME_SAMPLES_16K];
    let user_voice = synth_sine(520.0, 0.35, 16_000.0, FRAME_SAMPLES_16K);

    println!("========================================================================================================================");
    println!(
        "  consider :: SIMULATED 3-MODALITY 80 ms OMNI LOOP ({qmode:?}, Vision={}, KV={} KB)",
        session.has_vision(),
        session.kv_cache_bytes() / 1024
    );
    println!("========================================================================================================================");
    println!(
        "{:<4} | {:>7} | {:>6} | {:>6} | {:>6} | {:<18} | {:>4} | {:>4} | Fovea",
        "Tick", "Lat(us)", "Budg%", "Motion", "Hit%", "DuplexPolicy", "VAD", "KV"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");

    let mut sum_us = 0_u64;
    let mut max_us = 0_u64;
    for i in 0..opts.ticks {
        let inject_hazard = i + 2 == opts.ticks;
        let frame = cam.next_frame(inject_hazard);
        let pcm = if i % 4 == 1 {
            user_voice.as_slice()
        } else {
            silence.as_slice()
        };
        let out = session.process_multimodal_tick(
            pcm,
            None,
            Some((frame.width as usize, frame.height as usize, frame.rgba.as_slice())),
            None,
            if inject_hazard { -1.0 } else { 0.1 },
        )?;
        sum_us += out.total_latency_us;
        max_us = max_us.max(out.total_latency_us);
        println!(
            "{:<4} | {:>7} | {:>5.1}% | {:>6.3} | {:>5.1}% | {} | {:>4.2} | {:>4} | {:?}",
            out.tick_index,
            out.total_latency_us,
            out.budget_utilization_pct,
            out.vision_motion_delta,
            out.vision_cache_hit_rate * 100.0,
            format_policy(out.policy_enum, opts.color),
            out.user_speaking,
            out.kv_cache_len,
            out.vision_fovea_box
        );
    }
    let avg_us = sum_us / (opts.ticks.max(1) as u64);
    println!("------------------------------------------------------------------------------------------------------------------------");
    println!(
        "3-Modality Latency Summary: avg={avg_us} us ({:.2}% of 80ms budget) | max={max_us} us ({:.2}% of 80ms budget)",
        (avg_us as f32 / 80_000.0) * 100.0,
        (max_us as f32 / 80_000.0) * 100.0
    );
    Ok(())
}

async fn run_live_mic(opts: CliOptions) -> Result<(), CoreError> {
    let dim = 16;
    let num_heads = 2;
    let mut mic = LiveMicCapture::start_default()?;
    let codec = DefaultAudioCodec::new(dim, 16_000.0, 0.03, 0xC06E_1111)?;
    let syntax = SyntacticEstimator::default();
    let echo = EchoTracker::new(1280)?;

    let mut hazard_stop = vec![0.0_f32; dim];
    hazard_stop[dim - 1] = 1.0;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "acoustic_guard".into(),
            key: normalize_unit(&hazard_stop),
            value: normalize_unit(&hazard_stop),
        }],
    )?;
    let cfg = CognitiveConfig::default_with_dims(dim, num_heads);
    let cell = CognitiveCell::new(cfg, constitution, None, None)?;
    let phi = Arc::new(TrainableRuleOperator::new(dim, 24, 2026)?);
    let (mut ingress, drain) = create_sensory_channels(32);
    let (mut runtime, _rx) = DuplexRuntime::new(RuntimeConfig::default(), cell, drain, phi);

    println!("==========================================================================================");
    println!(
        "  consider :: LIVE MICROPHONE 80 ms Telemetry ({} @ {} Hz, {} ch)",
        mic.device_name(),
        mic.sample_rate(),
        mic.channels()
    );
    println!("==========================================================================================");
    println!(
        "{:<4} | {:>7} | {:<8} | {:>5} | {:>5} | {:>4} | {:<18} | Frames",
        "Tick", "Lat(us)", "Mode", "iota", "surp", "VAD", "DuplexPolicy"
    );
    println!("------------------------------------------------------------------------------------------");

    for _ in 0..opts.ticks {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let frames = mic.drain_audio_frames(Some(&echo), &codec, &syntax, "", 0);
        let n_frames = frames.len();
        let last_vad = frames.last().map_or(0.0, |f| f.user_speaking);
        for f in frames {
            let _ = ingress.push_audio(f);
        }
        let tel = runtime.tick_once(0.0).await?;
        println!(
            "{:<4} | {:>7} | {} | {:>5.2} | {:>5.2} | {:>4.2} | {} | {n_frames}",
            tel.tick_index,
            tel.tick_latency_us,
            format_mode(tel.mode, opts.color),
            tel.veto_intensity,
            tel.anokhin_surprise,
            last_vad,
            format_policy(tel.policy, opts.color)
        );
    }
    Ok(())
}

/// Captures a real live frame from the primary OS monitor (`capture_primary_screen_once`)
/// and benchmarks Legacy `128x128` bilinear vs `128/256/384` true `1:1` Fovea + Area-Box Global.
fn run_bench_vision() -> Result<(), CoreError> {
    use std::time::Instant;

    let t_cap = Instant::now();
    let frame = capture_primary_screen_once()?;
    let cap_ms = t_cap.elapsed().as_secs_f32() * 1000.0;
    let w = frame.width as usize;
    let h = frame.height as usize;

    println!(
        "Live OS Screen Sharpness Benchmark :: Primary Monitor {}x{} (capture={:.2} ms)",
        w, h, cap_ms
    );
    println!(
        "{:<34} | {:>11} | {:>10} | {:>9} | {:>10} | {:>8}",
        "Config", "Fovea Box", "Fovea PSNR", "Fovea Lap", "Global Lap", "Prep(ms)"
    );
    println!("----------------------------------------------------------------------------------------------------");

    let cases: [(&str, FoveaConfig); 4] = [
        (
            "Legacy 128 (ratio=0.35, bilinear)",
            FoveaConfig {
                stream_size: 128,
                fovea_crop_ratio: 0.35,
                motion_pixel_threshold: 0.06,
                native_1to1: false,
                area_downsample_global: false,
                unsharp_amount: 0.0,
            },
        ),
        (
            "New 128 (1:1 Fovea + AreaBox)",
            FoveaConfig {
                stream_size: 128,
                ..FoveaConfig::default()
            },
        ),
        (
            "HD  256 (1:1 Fovea + AreaBox)",
            FoveaConfig {
                stream_size: 256,
                ..FoveaConfig::default()
            },
        ),
        (
            "UHD 384 (1:1 Fovea + AreaBox)",
            FoveaConfig {
                stream_size: 384,
                ..FoveaConfig::default()
            },
        ),
    ];

    for (label, cfg) in cases {
        let mut pre = FoveatedDualStreamPreprocessor::new(cfg.clone())?;
        let t0 = Instant::now();
        let out = pre.process_rgba_or_bgra(w, h, &frame.rgba, false, Some([0.5, 0.5]))?;
        let prep_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let [x0, y0, cw, ch] = out.fovea_box;
        let gt_crop = extract_native_crop_chw(
            &frame.rgba,
            w,
            4,
            false,
            x0 as usize,
            y0 as usize,
            cw as usize,
            ch as usize,
        );
        let recon_crop =
            resample_chw_to_wh(&out.fovea_chw, cfg.stream_size, cw as usize, ch as usize);
        let fov_psnr = compute_psnr_db(&gt_crop, &recon_crop);
        let fov_lap = compute_laplacian_sharpness(&out.fovea_chw, cfg.stream_size);
        let glob_lap = compute_laplacian_sharpness(&out.global_chw, cfg.stream_size);

        let psnr_str = if fov_psnr.is_infinite() {
            "INF (1:1)".to_string()
        } else {
            format!("{fov_psnr:6.2} dB")
        };
        println!(
            "{label:<34} | {:>4}x{:<4}   | {:>10} | {:>9.4} | {:>10.4} | {:>7.2}",
            cw, ch, psnr_str, fov_lap, glob_lap, prep_ms
        );
    }
    Ok(())
}

fn build_vision_engine_for_bench(opts: &CliOptions) -> Result<StreamingVisionEngine, CoreError> {
    let qmode = if opts.int8 {
        QuantMode::Int8
    } else {
        QuantMode::Fp32
    };
    if let Some(ref dir) = opts.model_dir {
        let vis_dir = if dir.join("vision.safetensors").exists() {
            dir.clone()
        } else {
            dir.join("vision")
        };
        return StreamingVisionEngine::load(vis_dir, qmode);
    }
    let cfg = match opts.preset.as_str() {
        "tiny" => VisionEncoderConfig::tiny_test(64),
        "small" => VisionEncoderConfig::consider_vision_small(384),
        "hd" => VisionEncoderConfig::consider_vision_hd(384),
        "uhd" => VisionEncoderConfig::consider_vision_uhd(384),
        _ => VisionEncoderConfig::consider_vision_nano(384),
    };
    StreamingVisionEngine::new_deterministic(cfg, qmode)
}

/// Streams real moving video frames from any `.mp4`/`.mkv`/`.webm` file through
/// `StreamingVisionEngine` (`1:1` Fovea + Area-Box Global + `TemporalDeltaPatchCache`)
/// and reports real dynamic latency, STC-Cacher hit rate, Fovea motion tracking, and scene cuts.
fn run_bench_video(video_path: &PathBuf, opts: &CliOptions) -> Result<(), CoreError> {
    let mut engine = build_vision_engine_for_bench(opts)?;
    let mut stream = VideoFileStream::open(video_path, opts.fps)?;
    let info = stream.info().clone();

    println!(
        "Real Video Stream Benchmark :: `{}` ({}x{}, {:.1}s @ {:.1} FPS, max_frames={})",
        video_path.display(),
        info.width,
        info.height,
        info.duration_secs,
        opts.fps,
        opts.max_frames
    );
    println!(
        "Engine :: preset={} | stream={}x{} patch={} | mode={:?} ({:.2}x, {:.2} MB) | 1:1 Fovea={} AreaBox={}",
        opts.preset,
        engine.config().stream_size,
        engine.config().stream_size,
        engine.config().patch_size,
        engine.quant_mode(),
        engine.quant_stats().compression_ratio(),
        engine.quant_stats().active_bytes as f64 / (1024.0 * 1024.0),
        engine.fovea_config().native_1to1,
        engine.fovea_config().area_downsample_global,
    );

    let mut latencies_ms: Vec<f64> = Vec::new();
    let mut hit_rates: Vec<f32> = Vec::new();
    let mut motions: Vec<(usize, f32, f32, [f32; 2], f32)> = Vec::new();
    let mut min_fx = 1.0_f32;
    let mut max_fx = 0.0_f32;
    let mut min_fy = 1.0_f32;
    let mut max_fy = 0.0_f32;

    while latencies_ms.len() < opts.max_frames {
        let Some(frame) = stream.next_frame()? else {
            break;
        };
        let out = engine.encode_rgb_frame(frame.width, frame.height, &frame.rgb, None)?;
        let lat_ms = out.latency_us as f64 / 1000.0;
        latencies_ms.push(lat_ms);
        if frame.frame_index > 0 {
            hit_rates.push(out.cache_hit_rate);
            motions.push((
                frame.frame_index,
                frame.timestamp_secs,
                out.motion_delta,
                out.fovea_center,
                out.cache_hit_rate,
            ));
        }
        min_fx = min_fx.min(out.fovea_center[0]);
        max_fx = max_fx.max(out.fovea_center[0]);
        min_fy = min_fy.min(out.fovea_center[1]);
        max_fy = max_fy.max(out.fovea_center[1]);
    }

    if latencies_ms.is_empty() {
        return Err(CoreError::InvalidData(
            "video stream yielded zero frames".into(),
        ));
    }

    let n = latencies_ms.len();
    let avg_ms = latencies_ms.iter().sum::<f64>() / (n as f64);
    let mut sorted = latencies_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p50 = sorted[n / 2];
    let p95 = sorted[((n - 1) * 95) / 100];
    let p99 = sorted[((n - 1) * 99) / 100];

    let avg_hit = if hit_rates.is_empty() {
        0.0
    } else {
        hit_rates.iter().sum::<f32>() / (hit_rates.len() as f32) * 100.0
    };
    let min_hit = hit_rates.iter().copied().fold(1.0_f32, f32::min) * 100.0;
    let max_hit = hit_rates.iter().copied().fold(0.0_f32, f32::max) * 100.0;
    let avg_motion = if motions.is_empty() {
        0.0
    } else {
        motions.iter().map(|m| m.2).sum::<f32>() / (motions.len() as f32)
    };

    println!("\n--- Real Video Aggregate Metrics ({n} decoded frames) ---");
    println!(
        "  Latency (ms)   : avg={avg_ms:.2} | p50={p50:.2} | p95={p95:.2} | p99={p99:.2}  (80ms budget: {:.1}% | 320ms 3.1Hz budget: {:.1}%)",
        (avg_ms / 80.0) * 100.0,
        (avg_ms / 320.0) * 100.0
    );
    println!(
        "  STC-Cacher Hit : avg={avg_hit:.1}% | min(active cut)={min_hit:.1}% | max(calm)={max_hit:.1}%"
    );
    println!(
        "  Fovea Tracking : X=[{min_fx:.3}..{max_fx:.3}] (span={:.3}) | Y=[{min_fy:.3}..{max_fy:.3}] (span={:.3})",
        max_fx - min_fx,
        max_fy - min_fy
    );
    println!("  Anokhin Motion : mean_delta={avg_motion:.4}");

    motions.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!("\n--- Top 5 Scene Transitions / High-Motion Peaks (Anokhin Visual Surprise) ---");
    for &(idx, ts, delta, center, hit) in motions.iter().take(5) {
        println!(
            "  frame {:>3} (t={:>5.2}s) | motion_delta={delta:.4} | fovea=({:.2}, {:.2}) | cache_hit={:>5.1}%",
            idx,
            ts,
            center[0],
            center[1],
            hit * 100.0
        );
    }
    Ok(())
}

/// Runs a live multi-second `LiveScreenCapture` (`xcap` -> lock-free `rtrb` ring) benchmark
/// on the primary OS monitor alongside a real 80 ms cognitive tick loop to prove zero-stall
/// continuous capture, real FPS, and live STC-Cacher reuse.
async fn run_bench_live_screen(opts: &CliOptions) -> Result<(), CoreError> {
    use std::time::Instant;

    let mut engine = build_vision_engine_for_bench(opts)?;
    let target_fps = (opts.fps.round() as u32).clamp(1, 15);
    let mut cap = LiveScreenCapture::start_primary(target_fps)?;
    let (mw, mh) = cap.dimensions();
    let total_ticks = ((opts.seconds * 1000) / 80).max(5);

    println!(
        "Live Continuous OS Screen Stream Benchmark :: {} ({}x{}, target {} FPS, {}s / {} cognitive 80ms ticks)",
        cap.monitor_name(),
        mw,
        mh,
        target_fps,
        opts.seconds,
        total_ticks
    );
    println!(
        "Engine :: preset={} | stream={}x{} | mode={:?} | 1:1 Fovea={}",
        opts.preset,
        engine.config().stream_size,
        engine.config().stream_size,
        engine.quant_mode(),
        engine.fovea_config().native_1to1
    );

    let mut frames_encoded = 0_usize;
    let mut encode_ms_list = Vec::new();
    let mut tick_ms_list = Vec::new();
    let mut hit_rates = Vec::new();
    let start = Instant::now();

    for _ in 0..total_ticks {
        let t_tick = Instant::now();
        if let Some(frame) = cap.drain_latest() {
            let out = engine.encode_rgba_frame(
                frame.width as usize,
                frame.height as usize,
                &frame.rgba,
                None,
            )?;
            let ems = out.latency_us as f64 / 1000.0;
            encode_ms_list.push(ems);
            if frames_encoded > 0 {
                hit_rates.push(out.cache_hit_rate);
            }
            frames_encoded += 1;
        }
        let elapsed_ms = t_tick.elapsed().as_secs_f64() * 1000.0;
        tick_ms_list.push(elapsed_ms);
        if elapsed_ms < 80.0 {
            tokio::time::sleep(Duration::from_millis((80.0 - elapsed_ms) as u64)).await;
        }
    }

    let wall_s = start.elapsed().as_secs_f64().max(1e-3);
    let avg_enc = if encode_ms_list.is_empty() {
        0.0
    } else {
        encode_ms_list.iter().sum::<f64>() / (encode_ms_list.len() as f64)
    };
    let max_tick = tick_ms_list.iter().copied().fold(0.0_f64, f64::max);
    let avg_hit = if hit_rates.is_empty() {
        0.0
    } else {
        hit_rates.iter().sum::<f32>() / (hit_rates.len() as f32) * 100.0
    };

    println!("\n--- Live Screen Stream Results ({wall_s:.2}s) ---");
    println!(
        "  OS Capture     : encoded={frames_encoded} frames ({:.2} effective FPS) via lock-free rtrb ring",
        frames_encoded as f64 / wall_s
    );
    println!("  Vision Encode  : avg={avg_enc:.2} ms | max_tick_work={max_tick:.2} ms (80 ms tick loop)");
    println!("  STC-Cacher Hit : avg={avg_hit:.1}% across live desktop frames");
    Ok(())
}
