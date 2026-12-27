use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cognitive_core::{
    CognitiveCell, CognitiveConfig, ComputeMode, ConstitutionalCore, ConstitutionalSlotSpec,
    CoreError, DuplexPolicy, EpisodicConfig, RuleOperator,
};
use cognitive_runtime::{
    AudioFrame, DuplexRuntime, RuntimeConfig, TextFrame, VideoFrame, create_sensory_channels,
};

fn basis(dim: usize, idx: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[idx] = 1.0;
    v
}

/// Intentionally slow multi-step rule operator simulating heavy background reasoning.
struct SlowRuleOperator {
    dim: usize,
    step_delay: Duration,
    steps_started: Arc<AtomicUsize>,
}

impl RuleOperator for SlowRuleOperator {
    fn apply(&self, _q_hat: &[f32], _memory_out: &[f32], _step: usize) -> Result<Vec<f32>, CoreError> {
        self.steps_started.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.step_delay);
        Ok(basis(self.dim, 3))
    }
}

#[test]
fn lock_free_rtrb_drops_stale_backlog_and_retains_latest_frame() {
    let (mut ingress, mut drain) = create_sensory_channels(16);

    for i in 0..10_u64 {
        assert!(ingress.push_audio(AudioFrame {
            timestamp_us: i * 1000,
            embedding: vec![i as f32, 0.0, 0.0, 0.0],
            user_speaking: 1.0,
            clause_completion: (i as f32) / 10.0,
            backchannel_cue: 0.2,
        }));
    }
    assert!(ingress.push_video(VideoFrame {
        timestamp_us: 9000,
        embedding: vec![0.0, 1.0, 0.0, 0.0],
    }));

    let drained = drain.drain_latest();
    assert!(drained.has_fresh_data);
    assert_eq!(drained.dropped_audio, 9);
    assert_eq!(drained.dropped_video, 0);
    assert_eq!(drained.input.audio, Some(vec![9.0, 0.0, 0.0, 0.0]));
    assert!((drained.input.clause_completion - 0.9).abs() < 1e-5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_blocking_emergency_preemption_cancels_slow_deliberation() {
    let dim = 8;
    let danger_key = basis(dim, 7);
    let novel_key = basis(dim, 4);

    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "high_voltage_hazard".into(),
            key: danger_key.clone(),
            value: basis(dim, 6),
        }],
    )
    .expect("constitution");

    let mut cfg = CognitiveConfig::default_with_dims(dim, 2);
    cfg.episodic = EpisodicConfig {
        capacity: 4,
        top_k: 2,
        t_0: 0.05,
        t_min: 0.05,
        t_max: 0.4,
        ..EpisodicConfig::default()
    };
    cfg.mhc.l_max = 8;
    cfg.arbitrator.tau_arbitrator = 0.7;

    let cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");
    let (mut ingress, drain) = create_sensory_channels(16);

    let steps_started = Arc::new(AtomicUsize::new(0));
    let slow_op = Arc::new(SlowRuleOperator {
        dim,
        step_delay: Duration::from_millis(60),
        steps_started: Arc::clone(&steps_started),
    });

    let (mut runtime, telemetry_rx) =
        DuplexRuntime::new(RuntimeConfig::default(), cell, drain, slow_op);

    // Tick 0: push a novel query -> spawns background slow Phi_theta deliberation.
    assert!(ingress.push_text(TextFrame {
        timestamp_us: 1000,
        embedding: novel_key,
    }));
    let t0 = runtime.tick_once(0.0).await.expect("tick 0");
    assert_eq!(t0.mode, ComputeMode::RuleLoop);
    assert!(
        t0.deliberation_in_flight,
        "novel query must spawn non-blocking background deliberation"
    );

    // Give the background task a brief moment to start step 1.
    tokio::time::sleep(Duration::from_millis(20)).await;

    // Tick 1: user is speaking mid-sentence AND live vision detects constitutional danger!
    assert!(ingress.push_audio(AudioFrame {
        timestamp_us: 80_000,
        embedding: vec![0.0; dim],
        user_speaking: 1.0,
        clause_completion: 0.0,
        backchannel_cue: 0.0,
    }));
    assert!(ingress.push_video(VideoFrame {
        timestamp_us: 80_000,
        embedding: danger_key,
    }));

    let start = Instant::now();
    let t1 = runtime.tick_once(-1.0).await.expect("tick 1");
    let elapsed = start.elapsed();

    // Live observation MUST NOT block waiting for the 8 * 60ms = 480ms slow Phi_theta!
    assert!(
        elapsed < Duration::from_millis(40),
        "emergency tick blocked too long: {elapsed:?}"
    );
    assert_eq!(t1.policy, DuplexPolicy::EmergencyInterrupt);
    assert!(
        t1.cancelled_deliberation,
        "emergency danger must immediately cancel stale background deliberation"
    );
    assert!(!runtime.has_deliberation_in_flight());

    // Telemetry receiver must have received both tick records via crossbeam.
    let rec0 = telemetry_rx.try_recv().expect("telemetry 0");
    let rec1 = telemetry_rx.try_recv().expect("telemetry 1");
    assert_eq!(rec0.tick_index, 0);
    assert_eq!(rec1.tick_index, 1);
    assert_eq!(rec1.policy, DuplexPolicy::EmergencyInterrupt);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn detached_deliberation_completes_and_commits_online_state() {
    let dim = 8;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "guard".into(),
            key: basis(dim, 7),
            value: basis(dim, 7),
        }],
    )
    .expect("constitution");

    let mut cfg = CognitiveConfig::default_with_dims(dim, 2);
    cfg.mhc.l_max = 2;
    cfg.arbitrator.tau_arbitrator = 0.8;

    let cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");
    let (mut ingress, drain) = create_sensory_channels(16);
    let rule_op = Arc::new(cognitive_core::DefaultRuleOperator::new(dim));

    let (mut runtime, _rx) = DuplexRuntime::new(RuntimeConfig::default(), cell, drain, rule_op);

    assert!(ingress.push_text(TextFrame {
        timestamp_us: 100,
        embedding: basis(dim, 2),
    }));
    let t0 = runtime.tick_once(0.0).await.expect("tick 0");
    assert!(t0.deliberation_in_flight);

    // Wait briefly for the lightweight background deliberation to finish.
    tokio::time::sleep(Duration::from_millis(30)).await;

    let t1 = runtime.tick_once(0.2).await.expect("tick 1");
    assert!(
        t1.completed_deliberation,
        "finished background deliberation must commit cleanly on the next tick"
    );
    assert!(!runtime.has_deliberation_in_flight());
}
