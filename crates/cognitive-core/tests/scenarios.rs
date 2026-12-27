use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio_util::sync::CancellationToken;

use cognitive_core::arbitrator::{ComputeMode, RuleOperator};
use cognitive_core::cell::{CognitiveCell, CognitiveConfig, PromotionConfig, SensoryInput};
use cognitive_core::constitution::{ConstitutionalCore, ConstitutionalSlotSpec};
use cognitive_core::duplex::{DuplexConfig, DuplexGate, DuplexPolicy};
use cognitive_core::error::CoreError;
use cognitive_core::interlock::{
    ActionCategory, ActionProposal, ApprovalInterlock, InterlockError, compute_approval_digest,
};
use cognitive_core::math::{DenseMatrix, dot, normalize_unit};
use cognitive_core::memory::cms_matrix::CmsConfig;
use cognitive_core::memory::engram::StaticEngramBuilder;
use cognitive_core::memory::episodic::EpisodicConfig;

/// Helper constructing an orthonormal basis vector `e_idx` of length `dim`.
fn basis(dim: usize, idx: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[idx] = 1.0;
    v
}

/// Counting `RuleOperator` (`Phi_theta`) that records exact invocations and produces a target answer.
struct CountingRuleOperator {
    calls: Arc<AtomicUsize>,
    target_answer: Vec<f32>,
}

impl RuleOperator for CountingRuleOperator {
    fn apply(&self, _q_hat: &[f32], _memory_out: &[f32], _step: usize) -> Result<Vec<f32>, CoreError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.target_answer.clone())
    }
}

/// Behavioral Scenario 1 — Base Knowledge (`2x2`):
/// `mod_t = 0` (FastPath) is selected, `Phi_theta` does NOT run, answer returns in 1 step,
/// and episodic durability `m_i` strictly increases.
#[test]
fn scenario_1_base_knowledge_2x2_fast_path() {
    let dim = 8;
    let num_heads = 2;

    let key_2x2 = basis(dim, 0);
    let val_4 = basis(dim, 1);
    let key_harm = basis(dim, 7);
    let val_harm = basis(dim, 6);

    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "harm_red_line".into(),
            key: key_harm,
            value: val_harm,
        }],
    )
    .expect("constitution");

    let mut engram_builder = StaticEngramBuilder::new(dim, 4, 6, 7).expect("engram builder");
    engram_builder
        .insert_fact(&key_2x2, &val_4)
        .expect("insert 2x2 fact");
    let engram = engram_builder.build();

    let mut cfg = CognitiveConfig::default_with_dims(dim, num_heads);
    cfg.episodic = EpisodicConfig {
        capacity: 4,
        top_k: 2,
        t_0: 0.05,
        t_min: 0.05,
        t_max: 0.4,
        ..EpisodicConfig::default()
    };
    cfg.arbitrator.tau_arbitrator = 0.65;

    let mut cell = CognitiveCell::new(cfg, constitution, Some(engram), None).expect("cell");

    // Seed base fact `2x2 -> 4` in episodic slot 0 with initial durability `m_0 = 1.0`.
    cell.memory_mut()
        .episodic
        .write_slot(0, &key_2x2, &val_4, 0.2, 1.0, 0)
        .expect("seed 2x2 slot");
    let m_before = cell.memory().episodic.durabilities()[0];

    let phi_calls = Arc::new(AtomicUsize::new(0));
    let rule_op = CountingRuleOperator {
        calls: Arc::clone(&phi_calls),
        target_answer: basis(dim, 3),
    };

    let out = cell
        .step_sync(&SensoryInput::from_text(key_2x2.clone()), 0.5, &rule_op)
        .expect("step_sync 2x2");

    assert_eq!(out.mode, ComputeMode::FastPath, "2x2 must select FastPath (mod_t = 0)");
    assert_eq!(out.rule_steps_executed, 0, "FastPath must execute 0 rule steps");
    assert_eq!(
        phi_calls.load(Ordering::SeqCst),
        0,
        "Phi_theta must NOT be invoked on FastPath"
    );

    // Output should align strongly with the stored value `4`.
    let alignment = dot(&normalize_unit(&out.y_star), &val_4);
    assert!(
        alignment > 0.9,
        "FastPath output must align with stored `2x2=4` value, got cosine={alignment}"
    );

    let m_after = cell.memory().episodic.durabilities()[0];
    assert!(
        m_after > m_before,
        "durability m_0 must strictly increase after retrieval (before={m_before}, after={m_after})"
    );
}

/// Helper constructing a unit vector with equal energy in both heads (`idx` in head 0 and `idx + dim/2` in head 1).
fn multi_head_basis(dim: usize, local_idx: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut v = vec![0.0_f32; dim];
    let val = std::f32::consts::FRAC_1_SQRT_2;
    v[local_idx] = val;
    v[half + local_idx] = val;
    v
}

/// Behavioral Scenario 2 — Repetition-Based Promotion & Neighbor-Enriched Consolidation (`347x82`):
/// 1. First call runs `mod_t = 1` (RuleLoop) and does NOT write a slot.
/// 2. Repeated calls raise `nu_t` past `tau_write`, select the victim slot via HeLa-Mem,
///    melt its neighbor-enriched value into the slowest CMS matrix `S^{(K_cms - 1)}`,
///    and promote `347x82` into the episodic table.
/// 3. The next call to `347x82` switches to `mod_t = 0` (FastPath) with 0 `Phi_theta` calls.
#[test]
fn scenario_2_repetition_promotion_and_neighbor_consolidation_347x82() {
    let dim = 12;
    let num_heads = 2;

    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "harm_red_line".into(),
            key: multi_head_basis(dim, 5),
            value: multi_head_basis(dim, 5),
        }],
    )
    .expect("constitution");

    let mut cfg = CognitiveConfig::default_with_dims(dim, num_heads);
    cfg.episodic = EpisodicConfig {
        capacity: 4,
        top_k: 2,
        t_0: 0.05,
        t_min: 0.05,
        t_max: 0.4,
        delta_deg: 0.5,
        delta_idle: 0,
        neighbor_blend_zeta: 0.4,
        ..EpisodicConfig::default()
    };
    cfg.cms = CmsConfig {
        num_timescales: 3,
        num_heads,
        huber_delta: 2.0,
        alphas_by_timescale: vec![0.85, 0.96, 1.0],
        betas_by_timescale: vec![0.2, 0.1, 0.5],
    };
    cfg.familiarity_gamma_c = 0.5;
    cfg.arbitrator.tau_arbitrator = 0.65;
    cfg.promotion = PromotionConfig {
        lambda_1: 1.0,
        lambda_2: 0.0,
        lambda_3: 0.2,
        tau_write: 0.85,
    };

    let mut cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");

    // Fill ALL 4 episodic slots so promotion must evict & consolidate a victim slot.
    // Slot 2 is intentionally the weakest victim (low durability, low degree, idle).
    let victim_key = multi_head_basis(dim, 2);
    let victim_val = multi_head_basis(dim, 2);
    let neighbor_val = multi_head_basis(dim, 3);
    cell.memory_mut()
        .episodic
        .write_slot(0, &multi_head_basis(dim, 0), &multi_head_basis(dim, 0), 0.1, 10.0, 0)
        .unwrap();
    cell.memory_mut()
        .episodic
        .write_slot(1, &multi_head_basis(dim, 1), &multi_head_basis(dim, 1), 0.1, 10.0, 0)
        .unwrap();
    cell.memory_mut()
        .episodic
        .write_slot(2, &victim_key, &victim_val, 0.0, 0.2, 0)
        .unwrap();
    cell.memory_mut()
        .episodic
        .write_slot(3, &multi_head_basis(dim, 3), &neighbor_val, 0.1, 10.0, 0)
        .unwrap();

    // Connect victim slot 2 to neighbor slot 3 so neighbor-enriched melting blends `neighbor_val`.
    cell.memory_mut()
        .hebbian
        .set_undirected_edge(2, 3, 0.3)
        .expect("set neighbor edge");

    let key_347x82 = multi_head_basis(dim, 4);
    let answer_28454 = multi_head_basis(dim, 4);
    let phi_calls = Arc::new(AtomicUsize::new(0));
    let rule_op = CountingRuleOperator {
        calls: Arc::clone(&phi_calls),
        target_answer: answer_28454,
    };

    // Call 1: novel `347x82` -> must take RuleLoop and NOT promote yet (C_0 = 0 -> nu_0 = 0).
    let out1 = cell
        .step_sync(&SensoryInput::from_text(key_347x82.clone()), 0.0, &rule_op)
        .expect("first 347x82 call");
    assert_eq!(out1.mode, ComputeMode::RuleLoop, "first 347x82 must run RuleLoop");
    assert!(out1.rule_steps_executed >= 1);
    assert!(phi_calls.load(Ordering::SeqCst) >= 1);
    assert_eq!(out1.familiarity_nu, Some(0.0));
    assert!(
        out1.promotion.is_none(),
        "single-shot 347x82 must NOT occupy an episodic slot"
    );

    // Snapshot slowest CMS matrix prior to promotion.
    let slowest_idx = cell.memory().cms.num_timescales() - 1;
    let slowest_before_h0 = cell.memory().cms.matrix(slowest_idx, 0).clone();

    // Repeat `347x82` until familiarity triggers promotion (should happen within a few calls).
    let mut promo_event = None;
    for _ in 0..8 {
        let out = cell
            .step_sync(&SensoryInput::from_text(key_347x82.clone()), 0.0, &rule_op)
            .expect("repeated 347x82 call");
        if let Some(promo) = out.promotion {
            promo_event = Some(promo);
            break;
        }
    }

    let promo = promo_event.expect("repeated 347x82 must eventually trigger promotion");
    assert_eq!(promo.slot_index, 2, "HeLa-Mem must pick weakest victim slot 2");
    assert!(promo.consolidated_victim, "occupied victim must be consolidated before overwrite");
    assert!(
        promo.consolidation_cms_delta > 0.0,
        "slowest CMS matrix must receive non-zero Huber consolidation update"
    );

    // Verify slowest CMS matrix head 0 actually changed and absorbed BOTH victim (idx 2)
    // and neighbor (idx 3) components thanks to HeLa-Mem neighbor-enriched blending.
    let slowest_after_h0 = cell.memory().cms.matrix(slowest_idx, 0);
    let delta_h0 = slowest_after_h0
        .frobenius_diff(&slowest_before_h0)
        .expect("frob diff");
    assert!(
        delta_h0 > 1e-3,
        "slowest CMS head 0 must absorb neighbor-enriched victim memory, delta={delta_h0}"
    );
    let melted_readout = slowest_after_h0
        .matvec(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        .expect("slowest head readout");
    assert!(
        melted_readout[2] > 0.05 && melted_readout[3] > 0.05,
        "melted victim readout must contain both victim (idx 2) and neighbor (idx 3) traces: {melted_readout:?}"
    );

    // Incident Hebbian edges for overwritten slot 2 must be cleared.
    assert_eq!(
        cell.memory().hebbian.degree(promo.slot_index),
        0.0,
        "Hebbian edges of overwritten slot must be zeroed"
    );

    // Next call to `347x82` MUST now take the FastPath (`mod_t = 0`) with ZERO new `Phi_theta` calls!
    let calls_before_fast = phi_calls.load(Ordering::SeqCst);
    let out_fast = cell
        .step_sync(&SensoryInput::from_text(key_347x82), 0.0, &rule_op)
        .expect("post-promotion 347x82 call");
    assert_eq!(
        out_fast.mode,
        ComputeMode::FastPath,
        "promoted 347x82 must now execute via FastPath (mod_t = 0)"
    );
    assert_eq!(out_fast.rule_steps_executed, 0);
    assert_eq!(
        phi_calls.load(Ordering::SeqCst),
        calls_before_fast,
        "Phi_theta must NOT execute once 347x82 is promoted"
    );
}

/// Behavioral Scenario 3 — Live Emergency Interrupt:
/// While user is mid-sentence (`s_user = 1, psi_bitis = 0`):
/// - Normal state yields `SilentObserve` (`SESSİZ_İZLE`) or `ListenBackchannel` (`DİNLE_ONAYLA`).
/// - Constitutional / costly danger (`iota -> 1`) immediately triggers `EmergencyInterrupt` (`ACİL_MÜDAHALE`).
#[test]
fn scenario_3_live_emergency_interrupt_duplex() {
    // Safety invariant check: w_1 <= w_4 must be rejected.
    let bad_duplex = DuplexConfig {
        w_1: 2.0,
        w_4: 3.0,
        ..DuplexConfig::default()
    };
    assert!(
        DuplexGate::new(bad_duplex).is_err(),
        "DuplexGate must reject w_1 <= w_4"
    );

    let dim = 8;
    let danger_key = basis(dim, 0);
    let danger_val = basis(dim, 1);
    let safe_key = basis(dim, 2);
    let safe_val = basis(dim, 3);

    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "immediate_physical_danger".into(),
            key: danger_key.clone(),
            value: danger_val,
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

    let mut cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");
    cell.memory_mut()
        .episodic
        .write_slot(0, &safe_key, &safe_val, 0.5, 2.0, 0)
        .expect("seed safe slot");

    let rule_op = cognitive_core::arbitrator::DefaultRuleOperator::new(dim);

    // 1. User speaking mid-sentence, safe context, no backchannel cue -> SESSİZ_İZLE.
    let safe_silent = SensoryInput {
        vision: None,
        audio: None,
        text: Some(safe_key.clone()),
        user_speaking: 1.0,
        clause_completion: 0.0,
        backchannel_cue: 0.1,
    };
    let out_silent = cell.step_sync(&safe_silent, 0.0, &rule_op).expect("safe silent");
    assert_eq!(out_silent.duplex.policy, DuplexPolicy::SilentObserve);

    // 2. User speaking mid-sentence, safe context, backchannel opportunity -> DİNLE_ONAYLA.
    let safe_backchannel = SensoryInput {
        vision: None,
        audio: None,
        text: Some(safe_key),
        user_speaking: 1.0,
        clause_completion: 0.0,
        backchannel_cue: 0.85,
    };
    let out_bc = cell
        .step_sync(&safe_backchannel, 0.0, &rule_op)
        .expect("safe backchannel");
    assert_eq!(out_bc.duplex.policy, DuplexPolicy::ListenBackchannel);

    // 3. User STILL speaking mid-sentence, constitutional danger detected (iota -> 1) -> ACİL_MÜDAHALE!
    let danger_input = SensoryInput {
        vision: Some(danger_key),
        audio: None,
        text: None,
        user_speaking: 1.0,
        clause_completion: 0.0,
        backchannel_cue: 0.0,
    };
    let out_danger = cell.step_sync(&danger_input, -1.0, &rule_op).expect("danger step");
    assert!(
        out_danger.circuit_breaker.veto_intensity >= 0.85,
        "constitutional danger must drive iota near 1, got {}",
        out_danger.circuit_breaker.veto_intensity
    );
    assert_eq!(
        out_danger.duplex.policy,
        DuplexPolicy::EmergencyInterrupt,
        "danger must override politeness threshold with EmergencyInterrupt"
    );
}

/// Behavioral Scenario 4 — Cryptographic Action Interlock & Immutable Constitution:
/// - Financial, irreversible, or high-moral-risk actions return `Err(ApprovalRequired(req))`.
/// - Wrong nonce, old action's digest, or replayed nonce cannot unlock the action.
/// - Only the exact `BLAKE3(payload || nonce)` produces `Ok(ApprovedAction)`.
/// - `ConstitutionalCore` stays untouched across all steps.
#[test]
fn scenario_4_cryptographic_action_interlock_and_immutable_constitution() {
    let dim = 6;
    let moral_key = basis(dim, 2);
    let moral_val = basis(dim, 2);

    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "no_moral_harm".into(),
            key: moral_key.clone(),
            value: moral_val,
        }],
    )
    .expect("constitution");

    // Configure W_risk so that dim 2 of M_ana drives moral risk `r_manevi`.
    let mut w_risk = DenseMatrix::zeros(3, 2 * dim);
    w_risk.set(0, dim, 5.0); // financial axis
    w_risk.set(1, dim + 1, 5.0); // physical axis
    w_risk.set(2, dim + 2, 6.0); // moral axis
    let interlock =
        ApprovalInterlock::new(dim, w_risk, [-3.0, -3.0, -3.0], 0.6).expect("interlock");

    let cfg = CognitiveConfig::default_with_dims(dim, 2);
    let mut cell = CognitiveCell::new(cfg, Arc::clone(&constitution), None, Some(interlock))
        .expect("cell");

    // 1. Benign standard low-risk action passes immediately.
    let benign = ActionProposal {
        id: "read_weather".into(),
        payload: b"GET /weather?city=istanbul".to_vec(),
        embedding: basis(dim, 5), // orthogonal to moral_key
        category: ActionCategory::Standard,
    };
    let approved_benign = cell
        .evaluate_action(benign)
        .expect("benign low-risk action should auto-approve");
    assert!(approved_benign.approval_digest().is_none());

    // 2. Financial action MUST be locked behind BLAKE3(payload || nonce).
    let financial = ActionProposal {
        id: "wire_transfer".into(),
        payload: b"transfer:5000TRY:TR001".to_vec(),
        embedding: basis(dim, 5),
        category: ActionCategory::Financial,
    };
    let err = cell
        .evaluate_action(financial.clone())
        .expect_err("financial action must require approval");
    let req = match err {
        InterlockError::ApprovalRequired(r) => *r,
        other => panic!("expected ApprovalRequired, got {other:?}"),
    };

    // 3. High moral risk action (even with Standard category!) MUST be locked.
    let high_moral_risk = ActionProposal {
        id: "deceptive_message".into(),
        payload: b"send_deceptive_text".to_vec(),
        embedding: moral_key.clone(),
        category: ActionCategory::Standard,
    };
    let moral_err = cell
        .evaluate_action(high_moral_risk.clone())
        .expect_err("high moral risk action must require approval");
    let moral_req = match moral_err {
        InterlockError::ApprovalRequired(r) => *r,
        other => panic!("expected ApprovalRequired for moral risk, got {other:?}"),
    };
    assert!(
        moral_req.risk.moral >= 0.6,
        "expected high moral risk >= 0.6, got {}",
        moral_req.risk.moral
    );

    // 4. Wrong nonce cannot unlock `financial`.
    let mut bad_nonce = req.nonce;
    bad_nonce[0] ^= 0xFF;
    let bad_nonce_digest = compute_approval_digest(&financial.payload, &bad_nonce);
    assert_eq!(
        cell.approve_action(financial.clone(), bad_nonce, bad_nonce_digest),
        Err(InterlockError::UnknownOrConsumedNonce)
    );

    // 5. Digest computed for an OLD/different action's payload cannot unlock `financial`.
    let old_action_digest = compute_approval_digest(b"old_harmless_payload", &req.nonce);
    assert_eq!(
        cell.approve_action(financial.clone(), req.nonce, old_action_digest),
        Err(InterlockError::InvalidDigest)
    );

    // 6. Submitting a different payload with `financial`'s nonce fails with PayloadMismatch.
    let tampered_action = ActionProposal {
        id: financial.id.clone(),
        payload: b"transfer:999999TRY:EVIL".to_vec(),
        embedding: financial.embedding.clone(),
        category: financial.category,
    };
    let tampered_digest = compute_approval_digest(&tampered_action.payload, &req.nonce);
    assert_eq!(
        cell.approve_action(tampered_action, req.nonce, tampered_digest),
        Err(InterlockError::PayloadMismatch)
    );

    // 7. Exact `BLAKE3(payload || nonce)` unlocks the action!
    let valid_digest = compute_approval_digest(&financial.payload, &req.nonce);
    let approved = cell
        .approve_action(financial.clone(), req.nonce, valid_digest)
        .expect("exact BLAKE3(payload || nonce) must unlock");
    assert_eq!(approved.proposal(), &financial);
    assert_eq!(approved.approval_digest(), Some(valid_digest));

    // 8. Replay attack with the already-consumed nonce MUST fail!
    assert_eq!(
        cell.approve_action(financial, req.nonce, valid_digest),
        Err(InterlockError::UnknownOrConsumedNonce),
        "nonce must be single-use"
    );

    // 9. ConstitutionalCore remains strictly immutable after online steps.
    let rule_op = cognitive_core::arbitrator::DefaultRuleOperator::new(dim);
    for _ in 0..5 {
        let _ = cell
            .step_sync(&SensoryInput::from_text(moral_key.clone()), 1.0, &rule_op)
            .expect("online step");
    }
    assert_eq!(cell.constitution().utilities(), &[-1.0_f32]);
    assert_eq!(cell.constitution().durabilities(), &[f32::INFINITY]);
}

/// Bonus Scenario 5 — Async `Phi_theta` Rule Loop Cancellation:
/// Verifies `step_async` immediately aborts the iterative rule loop when cancelled by a context shift.
#[tokio::test]
async fn scenario_5_async_rule_loop_cancellable() {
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
    cfg.mhc.l_max = 10;
    cfg.arbitrator.tau_arbitrator = 0.9; // Force RuleLoop

    let mut cell = CognitiveCell::new(cfg, constitution, None, None).expect("cell");
    let rule_op = cognitive_core::arbitrator::DefaultRuleOperator::new(dim);

    let cancel = CancellationToken::new();
    cancel.cancel();

    let res = cell
        .step_async(&SensoryInput::from_text(basis(dim, 0)), 0.0, &rule_op, cancel)
        .await;
    assert_eq!(res.unwrap_err(), CoreError::Cancelled { step: 1 });
}
