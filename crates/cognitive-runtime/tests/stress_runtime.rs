//! Heavy full-duplex concurrency stress test for `cognitive-runtime` (`rtrb` + `tokio`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cognitive_core::{
    CognitiveCell, CognitiveConfig, ConstitutionalCore, ConstitutionalSlotSpec, CoreError,
    DuplexPolicy, EpisodicConfig, RuleOperator,
};
use cognitive_runtime::{
    AudioFrame, DuplexRuntime, RuntimeConfig, VideoFrame, create_sensory_channels,
};

fn basis(dim: usize, idx: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[idx] = 1.0;
    v
}

struct VariableRuleOp {
    dim: usize,
    delay_ms: u64,
}

impl RuleOperator for VariableRuleOp {
    fn apply(&self, _q: &[f32], _m: &[f32], _step: usize) -> Result<Vec<f32>, CoreError> {
        if self.delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.delay_ms));
        }
        Ok(basis(self.dim, 3))
    }
}

/// HEAVY CONCURRENT STREAM FLOOD:
/// Real-time OS producer thread floods 50,000 audio/video frames into lock-free `rtrb`
/// rings while `DuplexRuntime` executes 100 ticks with intermittent danger spikes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stress_runtime_heavy_rtrb_flood_and_emergency_latency() {
    let dim = 32;
    let danger_key = basis(dim, 31);
    let safe_key = basis(dim, 0);

    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "critical_hazard".into(),
            key: danger_key.clone(),
            value: basis(dim, 30),
        }],
    )
    .expect("constitution");

    let mut cfg = CognitiveConfig::default_with_dims(dim, 4);
    cfg.episodic = EpisodicConfig {
        capacity: 32,
        top_k: 4,
        t_0: 0.05,
        t_min: 0.05,
        t_max: 0.4,
        ..EpisodicConfig::default()
    };
    cfg.mhc.l_max = 6;

    let cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");
    let (mut ingress, drain) = create_sensory_channels(128);
    let rule_op = Arc::new(VariableRuleOp { dim, delay_ms: 15 });
    let (mut runtime, telemetry_rx) =
        DuplexRuntime::new(RuntimeConfig::default(), cell, drain, rule_op);

    let stop = Arc::new(AtomicBool::new(false));
    let pushed_total = Arc::new(AtomicUsize::new(0));
    let overflow_total = Arc::new(AtomicUsize::new(0));

    let stop_prod = Arc::clone(&stop);
    let pushed_prod = Arc::clone(&pushed_total);
    let overflow_prod = Arc::clone(&overflow_total);
    let danger_prod = danger_key.clone();
    let safe_prod = safe_key.clone();

    let producer = std::thread::spawn(move || {
        let mut seq = 0_u64;
        while !stop_prod.load(Ordering::Relaxed) && seq < 50_000 {
            let ok_a = ingress.push_audio(AudioFrame {
                timestamp_us: seq * 10,
                embedding: safe_prod.clone(),
                user_speaking: 1.0,
                clause_completion: 0.1,
                backchannel_cue: 0.7,
            });
            let vis = if seq.is_multiple_of(500) {
                danger_prod.clone()
            } else {
                safe_prod.clone()
            };
            let ok_v = ingress.push_video(VideoFrame {
                timestamp_us: seq * 10,
                embedding: vis,
            });
            if ok_a && ok_v {
                pushed_prod.fetch_add(1, Ordering::Relaxed);
            } else {
                overflow_prod.fetch_add(1, Ordering::Relaxed);
                std::thread::yield_now();
            }
            seq += 1;
        }
    });

    let mut max_tick_us = 0_u64;
    let mut emergencies = 0_usize;
    let mut cancellations = 0_usize;
    let mut total_dropped = 0_usize;

    let bench_start = Instant::now();
    for _ in 0..100 {
        let tel = runtime.tick_once(0.0).await.expect("runtime flood tick");
        max_tick_us = max_tick_us.max(tel.tick_latency_us);
        total_dropped += tel.dropped_frames;
        if tel.policy == DuplexPolicy::EmergencyInterrupt {
            emergencies += 1;
        }
        if tel.cancelled_deliberation {
            cancellations += 1;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let elapsed_ms = bench_start.elapsed().as_millis();

    stop.store(true, Ordering::Relaxed);
    producer.join().expect("producer thread cleanly exited");

    let received_telemetry = telemetry_rx.len();
    eprintln!(
        "[RUST RUNTIME HEAVY] 100 ticks under 50k flood ({elapsed_ms}ms): max_tick={max_tick_us}us pushed={} overflow={} dropped={total_dropped} emergencies={emergencies} cancels={cancellations} tel={received_telemetry}",
        pushed_total.load(Ordering::Relaxed),
        overflow_total.load(Ordering::Relaxed)
    );
    assert!(
        max_tick_us < 80_000,
        "runtime tick latency {max_tick_us}us exceeded 80ms real-time ceiling"
    );
    assert_eq!(received_telemetry, 100);
}
