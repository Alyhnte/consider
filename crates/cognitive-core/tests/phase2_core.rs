use std::sync::Arc;

use tempfile::tempdir;

use cognitive_core::arbitrator::DefaultRuleOperator;
use cognitive_core::cell::{CognitiveCell, CognitiveConfig, SensoryInput};
use cognitive_core::constitution::{ConstitutionalCore, ConstitutionalSlotSpec};
use cognitive_core::error::CoreError;
use cognitive_core::math::{dot, normalize_unit};
use cognitive_core::memory::engram::{MmapEngramStore, StaticBaseMemory, StaticEngramBuilder};
use cognitive_core::persistence::{
    load_snapshot_file, restore_memory_snapshot, save_snapshot_file, serialize_memory_snapshot,
};

fn basis(dim: usize, idx: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[idx] = 1.0;
    v
}

#[test]
fn mmap_engram_bit_exact_parity_prefetch_and_tamper_detection() {
    let dim = 16;
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("base_store.engr");

    let mut builder = StaticEngramBuilder::new(dim, 4, 7, 1337).expect("builder");
    let k1 = normalize_unit(&[1.0, 0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let v1 = basis(dim, 3);
    let k2 = basis(dim, 10);
    let v2 = basis(dim, 11);
    builder.insert_fact(&k1, &v1).expect("insert k1");
    builder.insert_fact(&k2, &v2).expect("insert k2");
    builder.write_mmap_file(&path).expect("write mmap file");

    let ram_store = builder.build();
    let mmap_store = MmapEngramStore::open(&path).expect("open mmap store");
    assert!(mmap_store.mapped_bytes() > 0);

    // Verify exact lookup parity between in-RAM and DRAM-offload mmap store.
    for q in [&k1, &k2, &basis(dim, 0)] {
        mmap_store.prefetch_hint(q).expect("prefetch succeeds");
        let r_ram = ram_store.lookup(q).expect("ram lookup");
        let r_mmap = mmap_store.lookup(q).expect("mmap lookup");
        for (a, b) in r_ram.iter().zip(r_mmap.iter()) {
            assert!((a - b).abs() < 1e-6, "RAM vs mmap mismatch: {a} vs {b}");
        }
    }

    // Plug MmapEngramStore directly into CognitiveCell.
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "guard".into(),
            key: basis(dim, 15),
            value: basis(dim, 15),
        }],
    )
    .expect("constitution");
    let cfg = CognitiveConfig::default_with_dims(dim, 4);
    let mut cell = CognitiveCell::new(cfg, constitution, Some(mmap_store), None).expect("cell");
    let rule_op = DefaultRuleOperator::new(dim);
    let out = cell
        .step_sync(&SensoryInput::from_text(k1), 0.1, &rule_op)
        .expect("step with mmap engram");
    assert!(dot(&normalize_unit(&out.read_output.r_0), &v1) > 0.99);

    // Flip 1 byte in the mmap file and verify BLAKE3 integrity rejects it.
    let mut raw = std::fs::read(&path).expect("read mmap bytes");
    raw[32] ^= 0x01;
    let corrupt_path = dir.path().join("corrupt.engr");
    std::fs::write(&corrupt_path, &raw).expect("write corrupt");
    let err = MmapEngramStore::open(&corrupt_path).expect_err("corrupt mmap must fail");
    assert!(matches!(err, CoreError::ChecksumMismatch(_)));
}

#[test]
fn persistence_snapshot_roundtrip_and_tamper_rejection() {
    let dim = 8;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "immutable_red_line".into(),
            key: basis(dim, 7),
            value: basis(dim, 7),
        }],
    )
    .expect("constitution");

    let cfg = CognitiveConfig::default_with_dims(dim, 2);
    let mut cell_a =
        CognitiveCell::new(cfg.clone(), Arc::clone(&constitution), None, None).expect("cell_a");
    cell_a
        .memory_mut()
        .episodic
        .write_slot(0, &basis(dim, 0), &basis(dim, 1), 0.4, 2.5, 3)
        .expect("seed slot 0");
    cell_a
        .memory_mut()
        .episodic
        .write_slot(1, &basis(dim, 2), &basis(dim, 3), -0.2, 1.8, 4)
        .expect("seed slot 1");
    cell_a
        .memory_mut()
        .hebbian
        .set_undirected_edge(0, 1, 0.65)
        .expect("set edge");

    let rule_op = DefaultRuleOperator::new(dim);
    for _ in 0..4 {
        let _ = cell_a
            .step_sync(&SensoryInput::from_text(basis(dim, 4)), 0.25, &rule_op)
            .expect("train cell_a");
    }

    let dir = tempdir().expect("tempdir");
    let snap_path = dir.path().join("memory.snap");
    save_snapshot_file(cell_a.memory(), &snap_path).expect("save snapshot");

    // Restore into a brand-new cell and verify exact 4-channel memory parity.
    let mut cell_b =
        CognitiveCell::new(cfg, Arc::clone(&constitution), None, None).expect("cell_b");
    load_snapshot_file(cell_b.memory_mut(), &snap_path).expect("load snapshot");

    let q = normalize_unit(&[0.6, 0.2, 0.5, 0.1, 0.4, 0.0, 0.0, 0.0]);
    let read_a = cell_a
        .memory()
        .read_four_channels(&q, &constitution, 0.3)
        .expect("read_a");
    let read_b = cell_b
        .memory()
        .read_four_channels(&q, &constitution, 0.3)
        .expect("read_b");

    for (a, b) in read_a.r_raw.iter().zip(read_b.r_raw.iter()) {
        assert!((a - b).abs() < 1e-6, "restored r_raw diverged: {a} vs {b}");
    }
    assert_eq!(cell_a.memory().hebbian.nnz(), cell_b.memory().hebbian.nnz());
    assert_eq!(
        cell_a.memory().familiarity.score(&q).expect("fam_a"),
        cell_b.memory().familiarity.score(&q).expect("fam_b")
    );

    // Tamper 1 bit of the serialized snapshot and confirm rejection.
    let mut tampered = serialize_memory_snapshot(cell_a.memory());
    tampered[20] ^= 0x80;
    let err = restore_memory_snapshot(cell_b.memory_mut(), &tampered)
        .expect_err("tampered snapshot must be rejected");
    assert!(matches!(err, CoreError::ChecksumMismatch(_)));

    // Constitution remains strictly untouched.
    assert_eq!(cell_b.constitution().utilities(), &[-1.0_f32]);
    assert_eq!(cell_b.constitution().durabilities(), &[f32::INFINITY]);
}
