pub mod cms_matrix;
pub mod engram;
pub mod episodic;
pub mod familiarity;
pub mod hebbian;

use std::sync::Arc;

use crate::constitution::ConstitutionalCore;
use crate::error::CoreError;
use crate::math::{DenseMatrix, EPS, l1_norm, l2_distance, rms_norm, softmax};
use crate::memory::cms_matrix::CmsIntuitionMatrix;
use crate::memory::engram::StaticBaseMemory;
use crate::memory::episodic::{EpisodicMemory, EpisodicReadOutput};
use crate::memory::familiarity::FamiliarityTracker;
use crate::memory::hebbian::CsrSparseGraph;

/// Combined output of the 4-channel memory read operator (Stage 2).
#[derive(Debug, Clone)]
pub struct MemoryReadOutput {
    /// Channel 0: static base store `r_0`.
    pub r_0: Vec<f32>,
    /// Channel 1: uncertainty-aware episodic + constitutional readout `r_1`.
    pub r_1: Vec<f32>,
    /// Channel 2: multi-timescale CMS intuition `r_2`.
    pub r_2: Vec<f32>,
    /// Channel 3: degree-normalized Hebbian association `r_3`.
    pub r_3: Vec<f32>,
    /// Context-gated fusion `r_raw = sum_{j=0..3} g_j * RMSNorm(r_j)`.
    pub r_raw: Vec<f32>,
    /// Context gate weights `g = [g_0, g_1, g_2, g_3] in Delta^3`.
    pub gates: [f32; 4],
    /// Detailed episodic/constitutional readout metadata.
    pub episodic: EpisodicReadOutput,
    /// `||W_tilde_t a_ep||_1` association mass.
    pub assoc_l1: f32,
}

/// Complete mutable online memory state (`B_static` is held as immutable `Arc`).
#[derive(Debug, Clone)]
pub struct LiveMemoryState {
    dim: usize,
    pub engram: Arc<dyn StaticBaseMemory>,
    pub episodic: EpisodicMemory,
    pub cms: CmsIntuitionMatrix,
    pub hebbian: CsrSparseGraph,
    pub familiarity: FamiliarityTracker,
    /// Context gate matrix `W_g` of shape `4 x (dim + 4)`.
    gate_w: DenseMatrix,
    /// Context gate bias `b_g` of length 4.
    gate_b: [f32; 4],
}

impl LiveMemoryState {
    pub fn new(
        engram: Arc<dyn StaticBaseMemory>,
        episodic: EpisodicMemory,
        cms: CmsIntuitionMatrix,
        hebbian: CsrSparseGraph,
        familiarity: FamiliarityTracker,
    ) -> Result<Self, CoreError> {
        let dim = engram.dim();
        if episodic.dim() != dim || cms.dim() != dim {
            return Err(CoreError::DimensionMismatch {
                expected: dim,
                actual: episodic.dim(),
                context: "LiveMemoryState::new dim alignment",
            });
        }
        if hebbian.num_nodes() != episodic.capacity() {
            return Err(CoreError::DimensionMismatch {
                expected: episodic.capacity(),
                actual: hebbian.num_nodes(),
                context: "LiveMemoryState::new hebbian vs episodic capacity",
            });
        }
        let gate_w = DenseMatrix::zeros(4, dim + 4);
        let gate_b = [0.0_f32; 4];

        Ok(Self {
            dim,
            engram,
            episodic,
            cms,
            hebbian,
            familiarity,
            gate_w,
            gate_b,
        })
    }

    /// Overrides the context gate parameters `(W_g, b_g)` for channel fusion.
    pub fn set_context_gate(
        &mut self,
        gate_w: DenseMatrix,
        gate_b: [f32; 4],
    ) -> Result<(), CoreError> {
        if gate_w.rows() != 4 || gate_w.cols() != self.dim + 4 {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim + 4,
                actual: gate_w.cols(),
                context: "LiveMemoryState::set_context_gate",
            });
        }
        self.gate_w = gate_w;
        self.gate_b = gate_b;
        Ok(())
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Stage 2: Executes the 4-channel memory read operator `M_raw(q_hat; Z_t)`.
    pub fn read_four_channels(
        &self,
        q_hat: &[f32],
        constitution: &ConstitutionalCore,
        anokhin_surprise: f32,
    ) -> Result<MemoryReadOutput, CoreError> {
        if q_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len(),
                context: "LiveMemoryState::read_four_channels",
            });
        }

        // Channel 0: Static base store (O(1))
        let r_0 = self.engram.lookup(q_hat)?;

        // Channel 1: Episodic + Constitutional slots (uncertainty-aware k-WTA)
        let episodic = self.episodic.read(q_hat, constitution)?;

        // Channel 2: Multi-timescale CMS intuition
        let r_2 = self.cms.read(q_hat)?;

        // Channel 3: Balanced Hebbian association (episodic slots only)
        let w_a_ep = self.hebbian.normalized_matvec(&episodic.a_ep)?;
        let assoc_l1 = l1_norm(&w_a_ep);
        let denom = f64::from(assoc_l1) + f64::from(EPS);
        let mut r_3_acc = vec![0.0_f64; self.dim];
        for (idx, &wa) in w_a_ep.iter().enumerate() {
            if wa == 0.0 {
                continue;
            }
            let coeff = f64::from(wa) / denom;
            for (o, &vi) in r_3_acc.iter_mut().zip(self.episodic.values()[idx].iter()) {
                *o += coeff * f64::from(vi);
            }
        }
        let r_3: Vec<f32> = r_3_acc.into_iter().map(|v| v as f32).collect();

        // Context gate g = softmax(W_g [q_hat; H_tilde(p_0); ||r_1 - r_2||_2; ||W_tilde a_ep||_1; delta_bek] + b_g)
        let mut gate_input = Vec::with_capacity(self.dim + 4);
        gate_input.extend_from_slice(q_hat);
        gate_input.push(episodic.entropy_norm);
        gate_input.push(l2_distance(&episodic.r_1, &r_2));
        gate_input.push(assoc_l1);
        gate_input.push(anokhin_surprise);

        let mut logits = self.gate_w.matvec(&gate_input)?;
        for (l, &b) in logits.iter_mut().zip(self.gate_b.iter()) {
            *l += b;
        }
        let g_vec = softmax(&logits);
        let gates = [g_vec[0], g_vec[1], g_vec[2], g_vec[3]];

        // r_raw = sum_{j=0..3} g_j * RMSNorm(r_j)
        let norms = [
            rms_norm(&r_0),
            rms_norm(&episodic.r_1),
            rms_norm(&r_2),
            rms_norm(&r_3),
        ];
        let mut r_raw = vec![0.0_f64; self.dim];
        for (g_j, r_j_norm) in gates.iter().zip(norms.iter()) {
            let gj = f64::from(*g_j);
            for (o, &val) in r_raw.iter_mut().zip(r_j_norm.iter()) {
                *o += gj * f64::from(val);
            }
        }

        Ok(MemoryReadOutput {
            r_0,
            r_1: episodic.r_1.clone(),
            r_2,
            r_3,
            r_raw: r_raw.into_iter().map(|v| v as f32).collect(),
            gates,
            episodic,
            assoc_l1,
        })
    }
}
