//! Automatic `BLAKE3`-verified session persistence and offline "sleep phase" consolidation.
//!
//! - [`save_session`] / [`restore_session`]: persists and reloads both online `LiveMemoryState`
//!   (`memory.snap`) and learned `TrainableRuleOperator` weights (`phi_theta.bin`) while leaving
//!   the immutable `Arc<ConstitutionalCore>` strictly untouched.
//! - [`run_sleep_consolidation`]: replays positive/neutral episodic slots during idle periods,
//!   melting neighbor-enriched traces into the slowest CMS intuition timescale and training
//!   `Phi_theta` on those replayed associations.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use cognitive_core::persistence::{load_snapshot_file, save_snapshot_file};
use cognitive_core::{CognitiveCell, CoreError};
use cognitive_perception::TrainableRuleOperator;

const MEMORY_FILENAME: &str = "memory.snap";
const PHI_FILENAME: &str = "phi_theta.bin";

/// Summary returned after persisting a cognitive session to disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionCheckpointInfo {
    pub memory_path: PathBuf,
    pub phi_path: PathBuf,
    pub episodic_occupied: usize,
}

/// Metrics returned after running offline sleep consolidation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SleepConsolidationReport {
    pub replayed_slots: usize,
    pub cms_updates: usize,
    pub initial_phi_loss: f32,
    pub final_phi_loss: f32,
}

/// Saves both `LiveMemoryState` and `TrainableRuleOperator` weights into `dir` using
/// tamper-evident `BLAKE3` checksums. `ConstitutionalCore` is deliberately excluded.
pub fn save_session(
    cell: &CognitiveCell,
    phi: &TrainableRuleOperator,
    dir: impl AsRef<Path>,
) -> Result<SessionCheckpointInfo, CoreError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)
        .map_err(|e| CoreError::Io(format!("failed to create session directory: {e}")))?;

    let memory_path = dir.join(MEMORY_FILENAME);
    let phi_path = dir.join(PHI_FILENAME);

    save_snapshot_file(cell.memory(), &memory_path)?;
    phi.save_checkpoint(&phi_path)?;

    let episodic_occupied = cell
        .memory()
        .episodic
        .occupied()
        .iter()
        .filter(|&&o| o)
        .count();

    Ok(SessionCheckpointInfo {
        memory_path,
        phi_path,
        episodic_occupied,
    })
}

/// Restores `LiveMemoryState` and `TrainableRuleOperator` weights from a `BLAKE3`-verified
/// session directory without ever modifying `cell.constitution()`.
pub fn restore_session(
    cell: &mut CognitiveCell,
    dir: impl AsRef<Path>,
) -> Result<TrainableRuleOperator, CoreError> {
    let dir = dir.as_ref();
    let memory_path = dir.join(MEMORY_FILENAME);
    let phi_path = dir.join(PHI_FILENAME);

    load_snapshot_file(cell.memory_mut(), &memory_path)?;
    TrainableRuleOperator::load_checkpoint(&phi_path)
}

/// Runs offline "sleep phase" consolidation over occupied non-painful episodic slots:
/// 1. Melts each replayed slot (enriched with its Hebbian neighbors) into the slowest
///    Hope CMS timescale via Huber-delta consolidation.
/// 2. Trains `TrainableRuleOperator` (`Phi_theta`) via analytical SGD on the replayed
///    `(key, cms_intuition) -> tanh(value)` targets so learned rules generalize across sessions.
///
/// Negative-valence (`u_i < -0.05`) hazard memories are deliberately skipped during
/// positive sleep reinforcement so danger traces stay strictly inhibitory.
pub fn run_sleep_consolidation(
    cell: &mut CognitiveCell,
    phi: &mut TrainableRuleOperator,
    epochs: usize,
    learning_rate: f32,
) -> Result<SleepConsolidationReport, CoreError> {
    if epochs == 0 || learning_rate <= 0.0 {
        return Err(CoreError::InvalidConfig(
            "sleep consolidation requires epochs > 0 and learning_rate > 0".into(),
        ));
    }

    let cap = cell.memory().episodic.capacity();
    let mut replay_pairs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
    let mut cms_updates = 0_usize;

    for i in 0..cap {
        if !cell.memory().episodic.occupied()[i] {
            continue;
        }
        // Do not positively reinforce painful / hazardous episodic traces during sleep.
        if cell.memory().episodic.utilities()[i] < -0.05 {
            continue;
        }
        let key = cell.memory().episodic.keys()[i].clone();
        let enriched_val = cell
            .memory()
            .episodic
            .neighbor_enriched_value(i, &cell.memory().hebbian);

        // 1. Consolidate neighbor-enriched trace into the slowest CMS intuition timescale
        let _metrics = cell
            .memory_mut()
            .cms
            .consolidate_into_slowest(&key, &enriched_val)?;
        cms_updates += 1;

        // 2. Capture post-consolidation CMS intuition readout as Phi_theta context
        let cms_readout = cell.memory().cms.read(&key)?;
        let target: Vec<f32> = enriched_val.into_iter().map(f32::tanh).collect();
        replay_pairs.push((key, cms_readout, target));
    }

    if replay_pairs.is_empty() {
        return Ok(SleepConsolidationReport {
            replayed_slots: 0,
            cms_updates: 0,
            initial_phi_loss: 0.0,
            final_phi_loss: 0.0,
        });
    }

    let mut initial_phi_loss = 0.0_f32;
    let mut final_phi_loss = 0.0_f32;
    let inv_n = 1.0 / (replay_pairs.len() as f32);

    for epoch in 0..epochs {
        let mut loss_sum = 0.0_f32;
        for (k, m, t) in &replay_pairs {
            loss_sum += phi.train_step(k, m, t, 1, learning_rate, 2.0)?;
        }
        let mean_loss = loss_sum * inv_n;
        if epoch == 0 {
            initial_phi_loss = mean_loss;
        }
        final_phi_loss = mean_loss;
    }

    Ok(SleepConsolidationReport {
        replayed_slots: replay_pairs.len(),
        cms_updates,
        initial_phi_loss,
        final_phi_loss,
    })
}
