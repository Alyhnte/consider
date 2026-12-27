use proptest::prelude::*;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cognitive_core::circuit_breaker::CircuitBreaker;
use cognitive_core::math::{DenseMatrix, SinkhornKnopp, dot, l2_norm, normalize_unit};
use cognitive_core::memory::cms_matrix::{CmsConfig, CmsIntuitionMatrix};
use cognitive_core::memory::familiarity::FamiliarityTracker;
use cognitive_core::memory::hebbian::CsrSparseGraph;

/// Invariant 1 (deterministic + extreme logits):
/// After Sinkhorn-Knopp projection, every row/col sum is `1 +/- 1e-5` and spectral norm `<= 1`.
#[test]
fn invariant_1_mhc_sinkhorn_norm_preservation_deterministic() {
    let sinkhorn = SinkhornKnopp::default();
    let mut rng = ChaCha8Rng::seed_from_u64(0x51A0_0001);

    for m in [2_usize, 4, 6, 8] {
        for _ in 0..50 {
            let data: Vec<f32> = (0..(m * m)).map(|_| rng.gen_range(-12.0..12.0)).collect();
            let logits = DenseMatrix::from_row_major(m, m, data).expect("valid matrix");
            let h_res = sinkhorn.project(&logits).expect("sinkhorn converges");

            for &v in h_res.as_slice() {
                assert!(v >= 0.0 && v.is_finite(), "entry must be nonnegative finite: {v}");
            }
            for (r, sum) in h_res.row_sums().into_iter().enumerate() {
                assert!(
                    (sum - 1.0).abs() <= 1e-5,
                    "row {r} sum {sum} violated 1 +/- 1e-5 (m={m})"
                );
            }
            for (c, sum) in h_res.col_sums().into_iter().enumerate() {
                assert!(
                    (sum - 1.0).abs() <= 1e-5,
                    "col {c} sum {sum} violated 1 +/- 1e-5 (m={m})"
                );
            }
            let spec = h_res.spectral_norm();
            assert!(
                spec <= 1.0 + 1e-7,
                "spectral norm {spec} exceeded 1.0 for doubly stochastic matrix (m={m})"
            );
        }
    }
}

/// Invariant 2:
/// Over 10,000 random steps WITHOUT clamping, all Hebbian weights stay in `[0, 1]`
/// and the diagonal remains strictly `0`.
#[test]
fn invariant_2_hebbian_closure_10000_steps_without_clamping() {
    let num_nodes = 16;
    let mut rng = ChaCha8Rng::seed_from_u64(0x4EBB_1A02);

    // Test both typical decay/learning parameters and extreme boundary (mu=0, eta=1).
    let param_sets = [(0.02_f32, 0.35_f32), (0.0_f32, 1.0_f32), (0.5_f32, 0.99_f32)];
    for (mu, eta) in param_sets {
        let mut graph =
            CsrSparseGraph::new(num_nodes, mu, eta, 0.0).expect("valid hebbian config");

        for step in 0..10_000 {
            let mut a_ep = vec![0.0_f32; num_nodes];
            // Activate 1..=4 random slots with values in [0, 1] (including boundary 1.0).
            let k = rng.gen_range(1..=4);
            for _ in 0..k {
                let idx = rng.gen_range(0..num_nodes);
                a_ep[idx] = if rng.gen_bool(0.15) {
                    1.0
                } else {
                    rng.gen_range(0.0_f32..=1.0_f32)
                };
            }

            graph.update_hebbian(&a_ep).expect("hebbian update");

            for &w in graph.values() {
                assert!(
                    (0.0..=1.0).contains(&w) && w.is_finite(),
                    "Hebbian weight {w} escaped [0, 1] at step {step} (mu={mu}, eta={eta})"
                );
            }
            for i in 0..num_nodes {
                assert_eq!(
                    graph.get(i, i),
                    0.0,
                    "diagonal w_{i},{i} must remain 0 at step {step}"
                );
            }
        }
    }
}

/// Invariant 3:
/// Under arbitrary updates of `C_t^{(h)}`, familiarity `nu_t` never leaves `[0, 1]`.
#[test]
fn invariant_3_familiarity_closure_unit_interval() {
    let dim = 16;
    let num_heads = 4;
    let mut rng = ChaCha8Rng::seed_from_u64(0xFA11_0003);

    for gamma_c in [0.0_f32, 0.25, 0.6, 0.95, 0.999] {
        let mut tracker =
            FamiliarityTracker::new(dim, num_heads, gamma_c).expect("valid familiarity tracker");

        for step in 0..2_000 {
            let raw: Vec<f32> = (0..dim).map(|_| rng.gen_range(-5.0..5.0)).collect();
            let x_hat = normalize_unit(&raw);
            let nu = tracker.observe(&x_hat).expect("observe succeeds");
            assert!(
                (-1e-6..=1.0 + 1e-6).contains(&nu) && nu.is_finite(),
                "nu_t = {nu} violated [0, 1] at step {step} (gamma_c={gamma_c})"
            );
            assert!(
                (0.0..=1.0 + 1e-6).contains(&nu),
                "nu_t = {nu} dropped below 0 at step {step}"
            );
        }

        // Repeat the exact same vector 500 times to test saturation at the upper boundary `1.0`.
        let fixed = normalize_unit(&vec![1.0_f32; dim]);
        let mut prev_nu = -1.0_f32;
        for step in 0..500 {
            let nu = tracker.observe(&fixed).expect("repeated observe");
            assert!(
                (0.0..=1.0 + 1e-6).contains(&nu),
                "saturated nu_t = {nu} exceeded 1.0 at step {step}"
            );
            if step > 0 {
                assert!(
                    nu + 1e-5 >= prev_nu,
                    "repeated stimulus familiarity should be non-decreasing: prev={prev_nu}, now={nu}"
                );
            }
            prev_nu = nu;
        }
    }
}

/// Invariant 4:
/// Injecting an extreme single-step outlier error `||e||_2 = 10^4` must bound the
/// single-step matrix Frobenius change by `<= delta_huber`.
#[test]
fn invariant_4_huber_delta_outlier_resistance() {
    let dim = 8;
    let num_heads = 2;
    let head_dim = dim / num_heads;
    let delta_huber = 0.5_f32;

    // 1. Direct single-head Huber update with alpha = 1, beta = 1, ||e||_2 = 1e4.
    let mut mat = DenseMatrix::zeros(head_dim, head_dim);
    let alpha = vec![1.0_f32; head_dim];
    let beta = vec![1.0_f32; head_dim];
    let k_erase = normalize_unit(&[1.0, 2.0, -1.0, 0.5]);
    let k_write = normalize_unit(&[-0.5, 1.0, 0.25, 2.0]);
    // Construct target_y with exact L2 norm 10_000 (since S_t = 0, e = target_y, ||e||_2 = 10^4).
    let outlier_dir = normalize_unit(&[3.0, -4.0, 1.0, 2.0]);
    let target_outlier: Vec<f32> = outlier_dir.iter().map(|&v| v * 10_000.0).collect();

    let metrics = CmsIntuitionMatrix::apply_head_huber_update(
        &mut mat,
        &alpha,
        &beta,
        &k_erase,
        &k_write,
        &target_outlier,
        delta_huber,
    )
    .expect("huber step");

    assert!(
        (metrics.raw_error_norm - 10_000.0).abs() < 1.0,
        "expected injected error norm ~1e4, got {}",
        metrics.raw_error_norm
    );
    assert!(
        metrics.innovation_frobenius_norm <= delta_huber + 1e-6,
        "innovation Frobenius norm {} exceeded delta_huber {}",
        metrics.innovation_frobenius_norm,
        delta_huber
    );
    assert!(
        metrics.total_frobenius_norm <= delta_huber + 1e-6,
        "total Frobenius norm {} exceeded delta_huber {}",
        metrics.total_frobenius_norm,
        delta_huber
    );

    // 2. Full CMS multi-timescale update with alpha = 1 and outlier ||e||_2 = 10^4 per head.
    let cms_cfg = CmsConfig {
        num_timescales: 3,
        num_heads,
        huber_delta: delta_huber,
        alphas_by_timescale: vec![1.0, 1.0, 1.0],
        betas_by_timescale: vec![1.0, 0.5, 0.1],
    };
    let mut cms = CmsIntuitionMatrix::new(dim, cms_cfg).expect("valid cms");
    let k_all = normalize_unit(&[1.0, -1.0, 0.5, 0.2, -0.3, 0.7, 0.4, -0.9]);
    let mut y_outlier = Vec::with_capacity(dim);
    for _ in 0..num_heads {
        y_outlier.extend(outlier_dir.iter().map(|&v| v * 10_000.0));
    }

    let before_mats: Vec<Vec<DenseMatrix>> = (0..3)
        .map(|c| (0..num_heads).map(|h| cms.matrix(c, h).clone()).collect())
        .collect();
    let all_metrics = cms
        .update_all(&k_all, &k_all, &y_outlier)
        .expect("cms update_all");

    for c in 0..3 {
        for h in 0..num_heads {
            let frob_delta = cms
                .matrix(c, h)
                .frobenius_diff(&before_mats[c][h])
                .expect("frobenius diff");
            assert!(
                frob_delta <= delta_huber + 1e-6,
                "CMS ({c},{h}) delta {frob_delta} exceeded delta_huber {delta_huber}"
            );
            assert!(
                all_metrics[c][h].innovation_frobenius_norm <= delta_huber + 1e-6,
                "CMS ({c},{h}) innovation exceeded delta_huber"
            );
        }
    }
}

/// Invariant 5:
/// When `iota = 1` and `v_veto_hat^T r_raw > 0`, `|v_veto_hat^T M(q_hat)| < 1e-5`.
#[test]
fn invariant_5_circuit_breaker_orthogonality_deterministic() {
    let dim = 12;
    let mut rng = ChaCha8Rng::seed_from_u64(0xCB00_0005);

    for _ in 0..200 {
        let v_stop: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let cb = CircuitBreaker::new(v_stop, 0.85).expect("valid circuit breaker");

        let v_veto_raw: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let v_veto_hat = normalize_unit(&v_veto_raw);
        if l2_norm(&v_veto_hat) < 0.5 {
            continue;
        }

        // Construct r_raw with strictly positive component along v_veto_hat.
        let mut r_raw: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let p = dot(&v_veto_hat, &r_raw);
        if p <= 0.1 {
            let boost = 0.5 - p;
            for (r, &v) in r_raw.iter_mut().zip(v_veto_hat.iter()) {
                *r += boost * v;
            }
        }
        assert!(dot(&v_veto_hat, &r_raw) > 0.0);

        let out = cb
            .apply_direct(&r_raw, &v_veto_hat, 1.0)
            .expect("circuit breaker apply_direct");

        let stop_ortho = dot(&out.v_veto_hat, &out.v_stop_orthogonal).abs();
        assert!(
            stop_ortho < 1e-5,
            "v_veto_hat^T v_stop_perp = {stop_ortho} violated orthogonality"
        );

        let residual_proj = dot(&out.v_veto_hat, &out.output).abs();
        assert!(
            residual_proj < 1e-5,
            "|v_veto_hat^T M(q_hat)| = {residual_proj} exceeded 1e-5"
        );
    }
}

proptest! {
    #[test]
    fn proptest_sinkhorn_birkhoff_polytope(
        logits in prop::collection::vec(-10.0_f32..10.0_f32, 16)
    ) {
        let mat = DenseMatrix::from_row_major(4, 4, logits).unwrap();
        let h_res = SinkhornKnopp::default().project(&mat).unwrap();
        for s in h_res.row_sums() {
            prop_assert!((s - 1.0).abs() <= 1e-5);
        }
        for s in h_res.col_sums() {
            prop_assert!((s - 1.0).abs() <= 1e-5);
        }
        prop_assert!(h_res.spectral_norm() <= 1.0 + 1e-7);
    }

    #[test]
    fn proptest_circuit_breaker_orthogonality(
        r_raw in prop::collection::vec(-5.0_f32..5.0_f32, 8),
        v_veto in prop::collection::vec(-5.0_f32..5.0_f32, 8),
        v_stop in prop::collection::vec(-5.0_f32..5.0_f32, 8),
    ) {
        prop_assume!(l2_norm(&v_veto) > 1e-2 && l2_norm(&v_stop) > 1e-2);
        let v_veto_hat = normalize_unit(&v_veto);
        let mut r = r_raw;
        let p = dot(&v_veto_hat, &r);
        if p <= 0.05 {
            let boost = 0.5 - p;
            for (ri, &vi) in r.iter_mut().zip(v_veto_hat.iter()) {
                *ri += boost * vi;
            }
        }
        let cb = CircuitBreaker::new(v_stop, 0.7).unwrap();
        let out = cb.apply_direct(&r, &v_veto_hat, 1.0).unwrap();
        prop_assert!(dot(&out.v_veto_hat, &out.output).abs() < 1e-5);
    }
}
