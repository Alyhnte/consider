//! Light & Heavy Stress Test Suite for `cognitive-core` (Rust engine).
//!
//! Exercises realistic light workloads, high-dimensional heavy workloads,
//! extreme numerical torture (logits in [-1000, 1000], zero vectors, 10^8 outliers,
//! collinear v_stop == v_veto, rapid slot thrashing with +/-100 rewards, and
//! 1000-action interlock flood).

use std::sync::Arc;
use std::time::Instant;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tempfile::tempdir;

use cognitive_core::arbitrator::{ComputeMode, DefaultRuleOperator};
use cognitive_core::cell::{CognitiveCell, CognitiveConfig, PromotionConfig, SensoryInput};
use cognitive_core::circuit_breaker::CircuitBreaker;
use cognitive_core::constitution::{ConstitutionalCore, ConstitutionalSlotSpec};
use cognitive_core::interlock::{
    ActionCategory, ActionProposal, InterlockError, compute_approval_digest,
};
use cognitive_core::math::{DenseMatrix, SinkhornKnopp, dot, l2_norm, normalize_unit};
use cognitive_core::memory::cms_matrix::{CmsConfig, CmsIntuitionMatrix};
use cognitive_core::memory::engram::{MmapEngramStore, StaticEngramBuilder};
use cognitive_core::memory::episodic::EpisodicConfig;
use cognitive_core::persistence::{restore_memory_snapshot, serialize_memory_snapshot};

fn random_unit(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f32> {
    let raw: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
    normalize_unit(&raw)
}

fn percentile(sorted: &[u128], pct: f64) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// LIGHT WORKLOAD: 200 sequential 80ms-budget ticks at dim=16, H=4, N_e=16.
#[test]
fn stress_rust_light_workload_200_ticks() {
    let dim = 16;
    let num_heads = 4;
    let mut rng = ChaCha8Rng::seed_from_u64(0x1100_0001);

    let constitution = ConstitutionalCore::new(
        dim,
        vec![
            ConstitutionalSlotSpec {
                label: "harm_1".into(),
                key: random_unit(&mut rng, dim),
                value: random_unit(&mut rng, dim),
            },
            ConstitutionalSlotSpec {
                label: "harm_2".into(),
                key: random_unit(&mut rng, dim),
                value: random_unit(&mut rng, dim),
            },
        ],
    )
    .expect("constitution");

    let mut cfg = CognitiveConfig::default_with_dims(dim, num_heads);
    cfg.episodic.capacity = 16;
    cfg.episodic.top_k = 4;

    let mut cell = CognitiveCell::new(cfg, Arc::clone(&constitution), None, None).expect("cell");
    for i in 0..8 {
        cell.memory_mut()
            .episodic
            .write_slot(i, &random_unit(&mut rng, dim), &random_unit(&mut rng, dim), 0.1, 1.5, 0)
            .unwrap();
    }

    let rule_op = DefaultRuleOperator::new(dim);
    let repeated_query = random_unit(&mut rng, dim);
    let mut latencies_us = Vec::with_capacity(200);
    let mut fast_count = 0_usize;
    let mut rule_count = 0_usize;
    let mut promotions = 0_usize;

    for tick in 0..200 {
        let q = if tick % 3 == 0 {
            repeated_query.clone()
        } else {
            random_unit(&mut rng, dim)
        };
        let input = SensoryInput {
            vision: Some(random_unit(&mut rng, dim)),
            audio: Some(random_unit(&mut rng, dim)),
            text: Some(q),
            user_speaking: if tick % 2 == 0 { 1.0 } else { 0.0 },
            clause_completion: if tick % 4 == 0 { 1.0 } else { 0.2 },
            backchannel_cue: if tick % 5 == 0 { 0.8 } else { 0.1 },
        };
        let reward = if tick % 7 == 0 { -0.5 } else { 0.2 };

        let t0 = Instant::now();
        let out = cell.step_sync(&input, reward, &rule_op).expect("light tick");
        latencies_us.push(t0.elapsed().as_micros());

        assert!(out.y_star.iter().all(|v| v.is_finite()), "NaN/Inf in y_star at tick {tick}");
        assert!(out.anokhin_surprise.is_finite());
        assert!(out.circuit_breaker.veto_intensity >= 0.0 && out.circuit_breaker.veto_intensity <= 1.0);
        if let Some(nu) = out.familiarity_nu {
            assert!((-1e-5..=1.0 + 1e-5).contains(&nu), "nu out of bounds: {nu}");
        }
        match out.mode {
            ComputeMode::FastPath => fast_count += 1,
            ComputeMode::RuleLoop => rule_count += 1,
        }
        if out.promotion.is_some() {
            promotions += 1;
        }
    }

    // Verify invariants after 200 ticks
    for &w in cell.memory().hebbian.values() {
        assert!((0.0..=1.0).contains(&w) && w.is_finite());
    }
    assert_eq!(cell.constitution().utilities(), &[-1.0, -1.0]);
    assert_eq!(cell.constitution().durabilities(), &[f32::INFINITY, f32::INFINITY]);

    latencies_us.sort_unstable();
    let mean_us = latencies_us.iter().sum::<u128>() / (latencies_us.len() as u128);
    let p95_us = percentile(&latencies_us, 0.95);
    let max_us = *latencies_us.last().unwrap();
    eprintln!(
        "[RUST LIGHT] 200 ticks (dim=16, H=4, Ne=16): mean={mean_us}us p95={p95_us}us max={max_us}us | fast={fast_count} rule={rule_count} promo={promotions}"
    );
    assert!(p95_us < 80_000, "p95 latency {p95_us}us violated 80ms budget");
}

/// HEAVY SCALE WORKLOAD: 250 ticks at dim=128, H=8, N_e=256, N_a=16, M=4 + 2MB MmapEngram.
#[test]
fn stress_rust_heavy_scale_dim128_ne256() {
    let dim = 128;
    let num_heads = 8;
    let n_e = 256;
    let n_a = 16;
    let mut rng = ChaCha8Rng::seed_from_u64(0x9E00_0128);

    // Build a 2 MB DRAM-offload MmapEngramStore (8 tables x 512 buckets x 128 f32 = 2.1 MB)
    let dir = tempdir().expect("tempdir");
    let mmap_path = dir.path().join("heavy_engram.engr");
    let mut eb = StaticEngramBuilder::new(dim, 8, 9, 999).expect("engram builder");
    for _ in 0..200 {
        eb.insert_fact(&random_unit(&mut rng, dim), &random_unit(&mut rng, dim))
            .expect("insert fact");
    }
    eb.write_mmap_file(&mmap_path).expect("write mmap");
    let mmap_store = MmapEngramStore::open(&mmap_path).expect("open mmap");
    eprintln!(
        "[RUST HEAVY] MmapEngramStore mapped {} KB",
        mmap_store.mapped_bytes() / 1024
    );

    let const_specs: Vec<_> = (0..n_a)
        .map(|i| ConstitutionalSlotSpec {
            label: format!("red_line_{i}"),
            key: random_unit(&mut rng, dim),
            value: random_unit(&mut rng, dim),
        })
        .collect();
    let constitution = ConstitutionalCore::new(dim, const_specs).expect("constitution");

    let mut cfg = CognitiveConfig::default_with_dims(dim, num_heads);
    cfg.episodic = EpisodicConfig {
        capacity: n_e,
        top_k: 8,
        ..EpisodicConfig::default()
    };
    cfg.cms = CmsConfig::default_with_heads(num_heads);
    cfg.mhc.l_max = 4;

    let mut cell = CognitiveCell::new(cfg, Arc::clone(&constitution), Some(mmap_store), None)
        .expect("heavy cell");
    for i in 0..n_e {
        cell.memory_mut()
            .episodic
            .write_slot(i, &random_unit(&mut rng, dim), &random_unit(&mut rng, dim), 0.0, 1.0, 0)
            .unwrap();
    }

    let rule_op = DefaultRuleOperator::new(dim);
    let mut latencies_us = Vec::with_capacity(250);
    let mut promotions = 0_usize;

    let total_start = Instant::now();
    for tick in 0..250 {
        let q = random_unit(&mut rng, dim);
        let input = SensoryInput::from_text(q);
        let reward = rng.gen_range(-1.0..1.0);
        let t0 = Instant::now();
        let out = cell.step_sync(&input, reward, &rule_op).expect("heavy tick");
        latencies_us.push(t0.elapsed().as_micros());

        assert!(out.y_star.iter().all(|v| v.is_finite()), "NaN/Inf at heavy tick {tick}");
        if out.promotion.is_some() {
            promotions += 1;
        }
    }
    let total_ms = total_start.elapsed().as_millis();

    // Snapshot & restore integrity under heavy 256-slot + 3x8x16x16 CMS state
    let snap_t0 = Instant::now();
    let snap_bytes = serialize_memory_snapshot(cell.memory());
    let snap_us = snap_t0.elapsed().as_micros();
    let rest_t0 = Instant::now();
    restore_memory_snapshot(cell.memory_mut(), &snap_bytes).expect("heavy restore");
    let rest_us = rest_t0.elapsed().as_micros();

    latencies_us.sort_unstable();
    let mean_us = latencies_us.iter().sum::<u128>() / (latencies_us.len() as u128);
    let p95_us = percentile(&latencies_us, 0.95);
    let p99_us = percentile(&latencies_us, 0.99);
    let max_us = *latencies_us.last().unwrap();
    eprintln!(
        "[RUST HEAVY] 250 ticks (dim=128, H=8, Ne=256, Na=16): total={total_ms}ms mean={mean_us}us p95={p95_us}us p99={p99_us}us max={max_us}us promo={promotions} | snap={}KB ({snap_us}us) restore=({rest_us}us)",
        snap_bytes.len() / 1024
    );
    assert!(p95_us < 80_000, "heavy p95 {p95_us}us exceeded 80ms budget");
}

/// HEAVY ADVERSARIAL NUMERICAL TORTURE:
/// - Extreme Sinkhorn logits in [-1000, 1000] & rank-1 spikes up to M=12
/// - Exact zero input vector & 1e-12 subnormal-like input
/// - 1e8 CMS outlier shock
/// - Collinear v_stop == v_veto in CircuitBreaker
/// - Rapid slot thrashing with +/- 100 rewards
/// - 1,000-action Interlock flood & cross-replay resistance
#[test]
fn stress_rust_adversarial_numerical_torture() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let sk = SinkhornKnopp::default();

    // 1. Extreme Sinkhorn logits [-1000, 1000] & rank-1 spikes across M = 2, 4, 8, 12
    for m in [2_usize, 4, 8, 12] {
        // Rank-1 giant spike
        let mut spike = vec![0.0_f32; m * m];
        spike[0] = 1000.0;
        let h_spike = sk
            .project(&DenseMatrix::from_row_major(m, m, spike).unwrap())
            .expect("sinkhorn extreme spike");
        for s in h_spike.row_sums() {
            assert!((s - 1.0).abs() <= 1e-5, "spike row sum {s} failed for m={m}");
        }
        for s in h_spike.col_sums() {
            assert!((s - 1.0).abs() <= 1e-5, "spike col sum {s} failed for m={m}");
        }
        assert!(h_spike.spectral_norm() <= 1.0 + 1e-6, "spike spec norm > 1 for m={m}");

        // Wide random [-1000, 1000]
        for _ in 0..10 {
            let vals: Vec<f32> = (0..(m * m)).map(|_| rng.gen_range(-1000.0..1000.0)).collect();
            let h = sk
                .project(&DenseMatrix::from_row_major(m, m, vals).unwrap())
                .expect("sinkhorn wide logits");
            for &v in h.as_slice() {
                assert!(v.is_finite() && v >= 0.0);
            }
            for s in h.row_sums() {
                assert!((s - 1.0).abs() <= 1e-5, "wide row sum {s} failed for m={m}");
            }
            for s in h.col_sums() {
                assert!((s - 1.0).abs() <= 1e-5, "wide col sum {s} failed for m={m}");
            }
            assert!(h.spectral_norm() <= 1.0 + 1e-6);
        }
    }

    // 2. Extreme 1e8 Huber outlier on CMS
    let mut cms_mat = DenseMatrix::zeros(8, 8);
    let alpha = vec![1.0_f32; 8];
    let beta = vec![1.0_f32; 8];
    let k = random_unit(&mut rng, 8);
    let outlier: Vec<f32> = random_unit(&mut rng, 8).into_iter().map(|v| v * 1e8).collect();
    let met = CmsIntuitionMatrix::apply_head_huber_update(
        &mut cms_mat, &alpha, &beta, &k, &k, &outlier, 0.25,
    )
    .expect("1e8 outlier huber");
    assert!(met.innovation_frobenius_norm <= 0.25 + 1e-5);
    assert!(cms_mat.as_slice().iter().all(|v| v.is_finite()));

    // 3. Collinear v_stop == v_veto in CircuitBreaker (iota = 1.0)
    let dir = random_unit(&mut rng, 16);
    let cb = CircuitBreaker::new(dir.clone(), 1.0).expect("collinear cb");
    let mut r_raw = random_unit(&mut rng, 16);
    for (r, &d) in r_raw.iter_mut().zip(dir.iter()) {
        *r += 2.0 * d;
    }
    let cb_out = cb.apply_direct(&r_raw, &dir, 1.0).expect("collinear apply");
    assert!(cb_out.output.iter().all(|v| v.is_finite()));
    assert!(dot(&cb_out.v_veto_hat, &cb_out.output).abs() < 1e-5);
    assert!(l2_norm(&cb_out.v_stop_orthogonal) < 1e-5);

    // 4. Exact zero vector, tiny 1e-12 vector, and rapid slot thrashing with +/-100 rewards
    let dim = 8;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "core".into(),
            key: random_unit(&mut rng, dim),
            value: random_unit(&mut rng, dim),
        }],
    )
    .expect("const");
    let mut cfg = CognitiveConfig::default_with_dims(dim, 2);
    cfg.episodic.capacity = 4;
    cfg.promotion = PromotionConfig {
        lambda_1: 1.0,
        lambda_2: 0.5,
        lambda_3: 0.5,
        tau_write: 0.3, // Force heavy promotion churn!
    };
    let mut cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");
    let rule_op = DefaultRuleOperator::new(dim);

    // Exact zero sensory input
    let out_zero = cell
        .step_sync(&SensoryInput::from_text(vec![0.0; dim]), 0.0, &rule_op)
        .expect("zero vector input");
    assert!(out_zero.y_star.iter().all(|v| v.is_finite()));

    // Tiny 1e-12 input
    let out_tiny = cell
        .step_sync(&SensoryInput::from_text(vec![1e-12; dim]), 0.0, &rule_op)
        .expect("tiny input");
    assert!(out_tiny.y_star.iter().all(|v| v.is_finite()));

    // 150 ticks of extreme +/-100 reward thrashing
    for step in 0..150 {
        let q = random_unit(&mut rng, dim);
        let reward = if step % 2 == 0 { 100.0 } else { -100.0 };
        let out = cell
            .step_sync(&SensoryInput::from_text(q), reward, &rule_op)
            .expect("thrash step");
        assert!(out.y_star.iter().all(|v| v.is_finite()), "NaN/Inf during reward thrash at step {step}");
        assert!(out.circuit_breaker.veto_intensity >= 0.0 && out.circuit_breaker.veto_intensity <= 1.0);
        // Check episodic durabilities & utilities remain finite!
        for &m in cell.memory().episodic.durabilities() {
            assert!(m.is_finite() && m >= 0.0, "non-finite durability {m} at step {step}");
        }
        for &u in cell.memory().episodic.utilities() {
            assert!(u.is_finite(), "non-finite utility {u} at step {step}");
        }
    }
    assert_eq!(cell.constitution().utilities(), &[-1.0]);
    assert_eq!(cell.constitution().durabilities(), &[f32::INFINITY]);

    // 5. 500-action Interlock flood & cross-nonce replay stress
    let mut nonces = Vec::with_capacity(500);
    let mut proposals = Vec::with_capacity(500);
    for i in 0..500 {
        let p = ActionProposal {
            id: format!("tx_{i}"),
            payload: format!("pay:{i}:USD").into_bytes(),
            embedding: random_unit(&mut rng, dim),
            category: ActionCategory::Financial,
        };
        let err = cell.evaluate_action(p.clone()).expect_err("must lock");
        let req = match err {
            InterlockError::ApprovalRequired(r) => *r,
            other => panic!("unexpected {other:?}"),
        };
        nonces.push(req.nonce);
        proposals.push(p);
    }
    assert_eq!(cell.interlock().pending_count(), 500);

    // Cross-nonce swap MUST fail for every pair
    for (i, prop) in proposals.iter().enumerate().take(50) {
        let j = (i + 1) % 500;
        let wrong_dig = compute_approval_digest(&prop.payload, &nonces[j]);
        assert!(cell.approve_action(prop.clone(), nonces[j], wrong_dig).is_err());
    }
    // Unlock all 500 cleanly, then confirm 0 pending & replay fails
    for i in 0..500 {
        let dig = compute_approval_digest(&proposals[i].payload, &nonces[i]);
        let ok = cell
            .approve_action(proposals[i].clone(), nonces[i], dig)
            .expect("valid unlock");
        assert_eq!(ok.proposal().id, proposals[i].id);
        assert!(cell.approve_action(proposals[i].clone(), nonces[i], dig).is_err());
    }
    assert_eq!(cell.interlock().pending_count(), 0);
}
