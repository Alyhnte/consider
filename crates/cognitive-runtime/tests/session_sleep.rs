use cognitive_core::math::{dot, normalize_unit};
use cognitive_core::{
    CognitiveCell, CognitiveConfig, ConstitutionalCore, ConstitutionalSlotSpec, RuleOperator,
};
use cognitive_perception::TrainableRuleOperator;
use cognitive_runtime::{restore_session, run_sleep_consolidation, save_session};

fn make_cell(dim: usize) -> CognitiveCell {
    let mut hazard = vec![0.0_f32; dim];
    hazard[dim - 1] = 1.0;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "constitutional_guard".into(),
            key: normalize_unit(&hazard),
            value: normalize_unit(&hazard),
        }],
    )
    .expect("constitution");
    let mut cfg = CognitiveConfig::default_with_dims(dim, 2);
    cfg.episodic.capacity = 6;
    CognitiveCell::new(cfg, constitution, None, None).expect("cell")
}

#[test]
fn sleep_consolidation_trains_phi_and_strengthens_cms_while_skipping_painful_slots() {
    let dim = 8;
    let mut cell = make_cell(dim);
    let mut phi = TrainableRuleOperator::new(dim, 24, 2026).expect("phi");

    // Seed 2 positive episodic memories + 1 painful hazard memory (u_i = -0.9)
    let k0 = normalize_unit(&[1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let v0 = normalize_unit(&[0.0, 0.0, 0.8, 0.6, 0.0, 0.0, 0.0, 0.0]);
    let k1 = normalize_unit(&[0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0]);
    let v1 = normalize_unit(&[0.0, 0.7, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0]);
    let k_pain = normalize_unit(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let v_pain = normalize_unit(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

    cell.memory_mut().episodic.write_slot(0, &k0, &v0, 0.8, 3.0, 1).unwrap();
    cell.memory_mut().episodic.write_slot(1, &k1, &v1, 0.6, 2.5, 2).unwrap();
    cell.memory_mut()
        .episodic
        .write_slot(2, &k_pain, &v_pain, -0.9, 4.0, 3)
        .unwrap();

    let cms_before = cell.memory().cms.read(&k0).expect("cms before");
    let report = run_sleep_consolidation(&mut cell, &mut phi, 160, 0.3).expect("sleep");

    // Painful slot (u=-0.9) must be skipped -> exactly 2 replayed slots!
    assert_eq!(report.replayed_slots, 2);
    assert_eq!(report.cms_updates, 2);
    assert!(
        report.final_phi_loss < report.initial_phi_loss * 0.10 && report.final_phi_loss < 0.01,
        "sleep consolidation must converge Phi_theta: {report:?}"
    );

    let cms_after = cell.memory().cms.read(&k0).expect("cms after");
    assert!(
        dot(&cms_after, &v0) > dot(&cms_before, &v0),
        "CMS slow intuition should align better with consolidated episodic value"
    );

    // Save session & restore into a brand new CognitiveCell
    let dir = tempfile::tempdir().expect("tempdir");
    let info = save_session(&cell, &phi, dir.path()).expect("save session");
    assert_eq!(info.episodic_occupied, 3);

    let mut fresh_cell = make_cell(dim);
    let restored_phi = restore_session(&mut fresh_cell, dir.path()).expect("restore session");

    assert!(fresh_cell.memory().episodic.occupied()[0]);
    assert!(fresh_cell.memory().episodic.occupied()[1]);
    assert!(fresh_cell.memory().episodic.occupied()[2]);

    let y_orig = phi.apply(&k0, &cms_after, 1).expect("orig phi");
    let y_rest = restored_phi.apply(&k0, &cms_after, 1).expect("restored phi");
    for (a, b) in y_orig.iter().zip(y_rest.iter()) {
        assert!((a - b).abs() < 1e-7);
    }

    // Corrupt 1 byte in memory.snap -> BLAKE3 tamper rejection
    let mut snap = std::fs::read(&info.memory_path).expect("read snap");
    snap[24] ^= 0x01;
    std::fs::write(&info.memory_path, snap).expect("write corrupt");
    assert!(restore_session(&mut fresh_cell, dir.path()).is_err());
}
