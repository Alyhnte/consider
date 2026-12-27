use std::f32::consts::PI;

use cognitive_core::math::dot;
use cognitive_core::RuleOperator;
use cognitive_perception::{
    AudioFrameEncoder, EchoTracker, SyntacticEstimator, TextHashEncoder, TrainableRuleOperator,
    VisionFrameEncoder,
};

#[test]
fn turkish_agglutinative_syntax_estimator_prevents_premature_interrupts() {
    let est = SyntacticEstimator::default();

    // Unfinished Turkish gerund + mid-sentence pause -> low completion, high backchannel cue
    let mid = est.estimate("Bence şu kırmızı kabloyu kesip", 360);
    assert!(
        mid.clause_completion < 0.30,
        "Turkish converb clause must remain unfinished, got {}",
        mid.clause_completion
    );
    assert!(
        mid.backchannel_cue >= 0.75,
        "mid-clause conversational pause should open backchannel cue, got {}",
        mid.backchannel_cue
    );

    // Open conjunction -> very low completion
    let conj = est.estimate("Kabloyu kontrol ettim ama", 120);
    assert!(conj.clause_completion < 0.20);

    // Finite verb + punctuation -> completed turn
    let done = est.estimate("Bence şu kırmızı kabloyu kestim.", 100);
    assert!(done.clause_completion >= 0.90);
}

#[test]
fn echo_tracker_cancels_self_voice_while_detecting_user_barge_in() {
    let sample_rate = 16_000.0_f32;
    let frame_len = 1280; // 80 ms @ 16 kHz
    let encoder = AudioFrameEncoder::new(16, sample_rate, 0.05, 42).expect("audio encoder");
    let mut echo = EchoTracker::new(frame_len).expect("echo tracker");

    // Agent speaks a 440 Hz tone; microphone picks up an attenuated (0.7x) echo of agent's voice.
    let self_voice: Vec<f32> = (0..frame_len)
        .map(|i| 0.4 * (2.0 * PI * 440.0 * i as f32 / sample_rate).sin())
        .collect();
    echo.update_self_voice(&self_voice);

    let mic_echo_only: Vec<f32> = self_voice.iter().map(|&s| 0.7 * s).collect();
    let echo_analysis = encoder.encode(&mic_echo_only, Some(&echo));
    assert!(
        echo_analysis.echo_correlation > 0.95,
        "expected strong echo correlation, got {}",
        echo_analysis.echo_correlation
    );
    assert!(
        echo_analysis.residual_energy < 1e-4,
        "self-voice echo should cancel cleanly, got residual={}",
        echo_analysis.residual_energy
    );
    assert_eq!(
        echo_analysis.user_speaking, 0.0,
        "agent's own speaker echo must never trigger user_speaking VAD"
    );

    // Now the user actually speaks over the agent with an orthogonal 730 Hz voice component.
    let mic_barge_in: Vec<f32> = (0..frame_len)
        .map(|i| {
            let t = i as f32 / sample_rate;
            0.7 * self_voice[i] + 0.35 * (2.0 * PI * 730.0 * t).sin()
        })
        .collect();
    let barge_analysis = encoder.encode(&mic_barge_in, Some(&echo));
    assert!(
        barge_analysis.residual_energy > 0.15,
        "user barge-in voice must survive echo cancellation, got {}",
        barge_analysis.residual_energy
    );
    assert!(
        barge_analysis.user_speaking >= 0.95,
        "real user barge-in must trigger user_speaking VAD, got {}",
        barge_analysis.user_speaking
    );
}

#[test]
fn text_and_vision_encoders_preserve_similarity_and_detect_hazard_shift() {
    let text_enc = TextHashEncoder::new(32, 1337).expect("text encoder");
    let v_cut_red = text_enc.encode("cut the red wire near high voltage");
    let v_cut_red_2 = text_enc.encode("cutting the red wire high voltage");
    let v_weather = text_enc.encode("pleasant sunny morning coffee recipe");

    let sim_close = dot(&v_cut_red, &v_cut_red_2);
    let sim_far = dot(&v_cut_red, &v_weather);
    assert!(
        sim_close > sim_far + 0.30,
        "semantically close phrases must align better than unrelated text: close={sim_close}, far={sim_far}"
    );

    let vis_enc = VisionFrameEncoder::new(32, 2026).expect("vision encoder");
    let (w, h) = (16, 16);
    let calm_blue: Vec<u8> = (0..(w * h)).flat_map(|_| [20_u8, 60, 140]).collect();
    let alert_red: Vec<u8> = (0..(w * h)).flat_map(|_| [245_u8, 15, 15]).collect();

    let e_calm = vis_enc.encode_rgb(w, h, &calm_blue).expect("calm encode");
    let e_alert = vis_enc.encode_rgb(w, h, &alert_red).expect("alert encode");
    let surprise: f32 = e_calm
        .iter()
        .zip(e_alert.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(
        surprise > 0.70,
        "sudden calm->hazard visual shift must create strong Anokhin surprise delta, got {surprise}"
    );
}

#[test]
fn trainable_rule_operator_converges_and_verifies_blake3_checkpoints() {
    let dim = 8;
    let mut phi = TrainableRuleOperator::new(dim, 24, 99).expect("trainable phi");

    // Synthetic compositional rule: cyclic shift + sign flip of (q_hat + memory_out)
    let mut dataset = Vec::new();
    for sample in 0..8 {
        let mut q = vec![0.0_f32; dim];
        let mut m = vec![0.0_f32; dim];
        q[sample % dim] = 1.0;
        m[(sample + 2) % dim] = 0.6;
        let mut target = vec![0.0_f32; dim];
        for i in 0..dim {
            let shifted = (i + 3) % dim;
            target[i] = (0.5 * q[shifted] - 0.4 * m[(i + 1) % dim]).tanh();
        }
        dataset.push((q, m, target));
    }

    let initial_loss: f32 = dataset
        .iter()
        .map(|(q, m, t)| {
            let y = phi.apply(q, m, 1).expect("init forward");
            y.iter()
                .zip(t.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / dim as f32
        })
        .sum::<f32>()
        / dataset.len() as f32;

    for _epoch in 0..250 {
        for (q, m, t) in &dataset {
            let _ = phi.train_step(q, m, t, 1, 0.25, 2.0).expect("train step");
        }
    }

    let final_loss: f32 = dataset
        .iter()
        .map(|(q, m, t)| {
            let y = phi.apply(q, m, 1).expect("final forward");
            y.iter()
                .zip(t.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / dim as f32
        })
        .sum::<f32>()
        / dataset.len() as f32;

    assert!(
        final_loss < initial_loss * 0.05 && final_loss < 0.005,
        "TrainableRuleOperator failed to converge: initial={initial_loss:.5}, final={final_loss:.5}"
    );

    // Save & reload BLAKE3 checkpoint with bit-exact inference parity
    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt = dir.path().join("phi_theta.bin");
    phi.save_checkpoint(&ckpt).expect("save checkpoint");
    let reloaded = TrainableRuleOperator::load_checkpoint(&ckpt).expect("load checkpoint");

    for (q, m, _) in &dataset {
        let y1 = phi.apply(q, m, 1).expect("orig");
        let y2 = reloaded.apply(q, m, 1).expect("reloaded");
        for (a, b) in y1.iter().zip(y2.iter()) {
            assert!((a - b).abs() < 1e-7);
        }
    }

    // Flip 1 byte -> BLAKE3 tamper check must reject load
    let mut raw = std::fs::read(&ckpt).expect("read ckpt");
    raw[32] ^= 0x01;
    std::fs::write(&ckpt, raw).expect("write corrupt");
    assert!(
        TrainableRuleOperator::load_checkpoint(&ckpt).is_err(),
        "corrupted Phi_theta checkpoint must be rejected by BLAKE3"
    );
}
