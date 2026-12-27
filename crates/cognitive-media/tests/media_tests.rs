use std::f32::consts::PI;

use cognitive_core::math::l2_norm;
use cognitive_media::{
    AudioCodec, DefaultAudioCodec, LinearMonoResampler, LinearNeuralAdapter, list_input_devices,
};
use cognitive_perception::EchoTracker;

#[test]
fn resampler_48khz_stereo_to_16khz_mono_emits_exact_80ms_frames() {
    // 240 ms of 48 kHz stereo = 11520 stereo frames -> 3 exact 80 ms frames @ 16 kHz (3 x 1280 = 3840 samples)
    let in_rate = 48_000_u32;
    let out_rate = 16_000_u32;
    let channels = 2_usize;
    let frame_samples = 1280_usize;

    let mut resampler =
        LinearMonoResampler::new(in_rate, out_rate, channels, frame_samples).expect("resampler");

    let n_stereo_frames = (in_rate as usize * 250) / 1000; // 250 ms to ensure 3 full 80 ms frames
    let mut interleaved = Vec::with_capacity(n_stereo_frames * channels);
    for i in 0..n_stereo_frames {
        let t = i as f32 / in_rate as f32;
        let sample = 0.5 * (2.0 * PI * 440.0 * t).sin();
        interleaved.push(sample); // L
        interleaved.push(sample); // R
    }

    let frames = resampler.push_interleaved(&interleaved);
    assert_eq!(frames.len(), 3, "expected 3 full 80 ms frames");
    for f in &frames {
        assert_eq!(f.len(), frame_samples);
    }

    // Verify the resampled 16 kHz tone still drives DefaultAudioCodec cleanly
    let codec = DefaultAudioCodec::new(16, out_rate as f32, 0.05, 77).expect("codec");
    let echo = EchoTracker::new(frame_samples).expect("echo");
    let analysis = codec.encode_frame(&frames[0], Some(&echo));
    assert!(
        analysis.user_speaking >= 0.95,
        "resampled 440 Hz tone should trigger active VAD, got {}",
        analysis.user_speaking
    );
    assert!((l2_norm(&analysis.embedding) - 1.0).abs() < 1e-4);
}

#[test]
fn linear_neural_adapter_projects_mimi_vit_embeddings_and_verifies_blake3() {
    // Simulate a 512-d Mimi/ViT external neural embedding projected into 16-d cognitive space
    let adapter = LinearNeuralAdapter::new_random(512, 16, 2026).expect("adapter");
    let ext_emb: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.017).sin()).collect();

    let proj = adapter.project(&ext_emb).expect("project");
    assert_eq!(proj.len(), 16);
    assert!((l2_norm(&proj) - 1.0).abs() < 1e-5);

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("mimi_adapter.nadp");
    adapter.save_checkpoint(&path).expect("save");
    let reloaded = LinearNeuralAdapter::load_checkpoint(&path).expect("load");
    let proj2 = reloaded.project(&ext_emb).expect("project2");
    for (a, b) in proj.iter().zip(proj2.iter()) {
        assert!((a - b).abs() < 1e-7);
    }

    // Corrupt 1 byte -> BLAKE3 tamper check MUST reject
    let mut raw = std::fs::read(&path).expect("read");
    raw[28] ^= 0x80;
    std::fs::write(&path, raw).expect("write");
    assert!(LinearNeuralAdapter::load_checkpoint(&path).is_err());
}

#[test]
fn os_audio_device_enumeration_succeeds_safely() {
    let devices = list_input_devices().expect("audio host enumeration should not fail");
    eprintln!("Discovered {} OS audio input device(s)", devices.len());
    for d in &devices {
        eprintln!(
            "  - {} ({} Hz, {} ch)",
            d.name, d.default_sample_rate, d.channels
        );
    }
}
