use crate::constitution::ConstitutionalCore;
use crate::error::CoreError;
use crate::math::{dot, normalize_unit, normalized_entropy, softmax, top_k_softmax};
use crate::memory::hebbian::CsrSparseGraph;

/// Configuration for uncertainty-aware `k-WTA` episodic readout and HeLa-Mem consolidation.
#[derive(Debug, Clone)]
pub struct EpisodicConfig {
    pub capacity: usize,
    pub top_k: usize,
    pub t_0: f32,
    pub t_min: f32,
    pub t_max: f32,
    /// Durability decay `gamma_m in (0, 1]`.
    pub gamma_m: f32,
    /// Utility magnitude weight `kappa >= 0` in durability update.
    pub kappa: f32,
    /// Utility learning rate `eta_u in (0, 1]`.
    pub eta_u: f32,
    /// HeLa-Mem low-degree pruning threshold `delta_deg`.
    pub delta_deg: f32,
    /// HeLa-Mem idle time pruning threshold `Delta_idle` (in ticks).
    pub delta_idle: u64,
    /// Neighbor enrichment blending factor `zeta in [0, 1]`.
    pub neighbor_blend_zeta: f32,
}

impl Default for EpisodicConfig {
    fn default() -> Self {
        Self {
            capacity: 64,
            top_k: 4,
            t_0: 0.08,
            t_min: 0.05,
            t_max: 0.5,
            gamma_m: 0.995,
            kappa: 0.1,
            eta_u: 0.15,
            delta_deg: 0.25,
            delta_idle: 50,
            neighbor_blend_zeta: 0.3,
        }
    }
}

/// Output of reading combined `[ConstitutionalCore; EpisodicMemory]`.
#[derive(Debug, Clone)]
pub struct EpisodicReadOutput {
    /// Combined value readout `r_1 = V_all^T a`.
    pub r_1: Vec<f32>,
    /// Attention distribution over all `N = N_a + N_e` slots (`TopK-Softmax`).
    pub a_all: Vec<f32>,
    /// Slice of `a_all` over constitutional slots `[0..N_a]`.
    pub a_ana: Vec<f32>,
    /// Slice of `a_all` over learned episodic slots `[N_a..N]`.
    pub a_ep: Vec<f32>,
    /// Normalized entropy `H_tilde(p_0) in [0, 1]`.
    pub entropy_norm: f32,
    /// Effective temperature `T(q_hat)`.
    pub temperature: f32,
    /// Maximum key alignment `rho(q_hat) = max_i (K_all q_hat)_i`.
    pub max_similarity: f32,
}

/// Victim slot snapshot returned before overwriting an episodic slot.
#[derive(Debug, Clone)]
pub struct VictimSlot {
    pub index: usize,
    pub was_occupied: bool,
    pub old_key: Vec<f32>,
    pub old_value: Vec<f32>,
    pub old_durability: f32,
}

/// Online episodic slot table `E_t = (K_t, V_t, u_t, m_t, tau_last_t)`.
#[derive(Debug, Clone)]
pub struct EpisodicMemory {
    dim: usize,
    config: EpisodicConfig,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    utilities: Vec<f32>,
    durabilities: Vec<f32>,
    last_access: Vec<u64>,
    occupied: Vec<bool>,
}

impl EpisodicMemory {
    pub fn new(dim: usize, config: EpisodicConfig) -> Result<Self, CoreError> {
        if dim == 0 || config.capacity == 0 || config.top_k == 0 {
            return Err(CoreError::InvalidConfig(
                "EpisodicMemory dim, capacity, and top_k must be > 0".to_string(),
            ));
        }
        if config.t_0 <= 0.0 || config.t_min <= 0.0 || config.t_max < config.t_min {
            return Err(CoreError::InvalidConfig(
                "invalid episodic temperature bounds".to_string(),
            ));
        }
        let cap = config.capacity;
        Ok(Self {
            dim,
            config,
            keys: vec![vec![0.0_f32; dim]; cap],
            values: vec![vec![0.0_f32; dim]; cap],
            utilities: vec![0.0_f32; cap],
            durabilities: vec![0.0_f32; cap],
            last_access: vec![0_u64; cap],
            occupied: vec![false; cap],
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.config.capacity
    }

    #[must_use]
    pub fn config(&self) -> &EpisodicConfig {
        &self.config
    }

    #[must_use]
    pub fn keys(&self) -> &[Vec<f32>] {
        &self.keys
    }

    #[must_use]
    pub fn values(&self) -> &[Vec<f32>] {
        &self.values
    }

    #[must_use]
    pub fn utilities(&self) -> &[f32] {
        &self.utilities
    }

    #[must_use]
    pub fn durabilities(&self) -> &[f32] {
        &self.durabilities
    }

    #[must_use]
    pub fn last_access(&self) -> &[u64] {
        &self.last_access
    }

    #[must_use]
    pub fn occupied(&self) -> &[bool] {
        &self.occupied
    }

    /// Writes directly into a specific episodic slot (used for initial seeding and promotion).
    pub fn write_slot(
        &mut self,
        index: usize,
        key: &[f32],
        value: &[f32],
        utility: f32,
        durability: f32,
        tick: u64,
    ) -> Result<(), CoreError> {
        if index >= self.config.capacity {
            return Err(CoreError::InvalidConfig(format!(
                "slot index {index} out of bounds for capacity {}",
                self.config.capacity
            )));
        }
        if key.len() != self.dim || value.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: key.len().max(value.len()),
                context: "EpisodicMemory::write_slot",
            });
        }
        self.keys[index] = normalize_unit(key);
        self.values[index] = value.to_vec();
        self.utilities[index] = utility;
        self.durabilities[index] = durability;
        self.last_access[index] = tick;
        self.occupied[index] = true;
        Ok(())
    }

    /// Clears a single episodic slot back to unoccupied zero state.
    pub fn clear_slot(&mut self, index: usize) {
        if index < self.config.capacity {
            self.keys[index].fill(0.0);
            self.values[index].fill(0.0);
            self.utilities[index] = 0.0;
            self.durabilities[index] = 0.0;
            self.last_access[index] = 0;
            self.occupied[index] = false;
        }
    }

    /// Uncertainty-aware `k-WTA` read over `[ConstitutionalCore; EpisodicMemory]`.
    pub fn read(
        &self,
        q_hat: &[f32],
        constitution: &ConstitutionalCore,
    ) -> Result<EpisodicReadOutput, CoreError> {
        if q_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len(),
                context: "EpisodicMemory::read",
            });
        }
        let n_a = constitution.len();
        let n_e = self.config.capacity;
        let total = n_a + n_e;

        let mut sims = Vec::with_capacity(total);
        for k in constitution.keys() {
            sims.push(dot(k, q_hat));
        }
        for k in &self.keys {
            sims.push(dot(k, q_hat));
        }

        let max_similarity = sims
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(0.0);

        // Base distribution p_0 = softmax(K_all q_hat / T_0)
        let logits_0: Vec<f32> = sims.iter().map(|&s| s / self.config.t_0).collect();
        let p_0 = softmax(&logits_0);
        let entropy_norm = normalized_entropy(&p_0);

        // Adaptive temperature T(q_hat) = T_min + (T_max - T_min) * H_tilde(p_0)
        let temperature =
            self.config.t_min + (self.config.t_max - self.config.t_min) * entropy_norm;

        // TopK-Softmax(K_all q_hat / T(q_hat), k)
        let logits_t: Vec<f32> = sims.iter().map(|&s| s / temperature).collect();
        let a_all = top_k_softmax(&logits_t, self.config.top_k);

        // r_1 = V_all^T a
        let mut r_1 = vec![0.0_f64; self.dim];
        for (idx, &weight) in a_all.iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let val_vec = if idx < n_a {
                &constitution.values()[idx]
            } else {
                &self.values[idx - n_a]
            };
            let wf = f64::from(weight);
            for (o, &vi) in r_1.iter_mut().zip(val_vec.iter()) {
                *o += wf * f64::from(vi);
            }
        }

        let a_ana = a_all[..n_a].to_vec();
        let a_ep = a_all[n_a..].to_vec();

        Ok(EpisodicReadOutput {
            r_1: r_1.into_iter().map(|v| v as f32).collect(),
            a_all,
            a_ana,
            a_ep,
            entropy_norm,
            temperature,
            max_similarity,
        })
    }

    /// Selects a victim slot `j*` via the HeLa-Mem triple pruning criterion:
    /// 1. Any unoccupied slot first.
    /// 2. Otherwise, among slots with `degree(i) < delta_deg` and `t - tau_last_i > delta_idle`,
    ///    pick the one with minimum durability `m_i`.
    /// 3. Otherwise, pick the global minimum durability `m_i`.
    #[must_use]
    pub fn select_victim(&self, hebbian: &CsrSparseGraph, current_tick: u64) -> VictimSlot {
        // 1. Prefer an empty slot if one exists.
        if let Some(empty_idx) = self.occupied.iter().position(|&occ| !occ) {
            return VictimSlot {
                index: empty_idx,
                was_occupied: false,
                old_key: self.keys[empty_idx].clone(),
                old_value: self.values[empty_idx].clone(),
                old_durability: self.durabilities[empty_idx],
            };
        }

        // 2. HeLa-Mem triple filter: low degree + idle + minimum durability.
        let mut candidate: Option<(usize, f32)> = None;
        for i in 0..self.config.capacity {
            let deg = hebbian.degree(i);
            let idle = current_tick.saturating_sub(self.last_access[i]);
            if deg < self.config.delta_deg && idle > self.config.delta_idle {
                let m_i = self.durabilities[i];
                if candidate.is_none_or(|(_, best_m)| m_i < best_m) {
                    candidate = Some((i, m_i));
                }
            }
        }

        // 3. Fallback: global minimum durability `m_i`.
        let victim_idx = match candidate {
            Some((idx, _)) => idx,
            None => (0..self.config.capacity)
                .min_by(|&a, &b| self.durabilities[a].total_cmp(&self.durabilities[b]))
                .unwrap_or(0),
        };

        VictimSlot {
            index: victim_idx,
            was_occupied: self.occupied[victim_idx],
            old_key: self.keys[victim_idx].clone(),
            old_value: self.values[victim_idx].clone(),
            old_durability: self.durabilities[victim_idx],
        }
    }

    /// Computes HeLa-Mem neighbor-enriched value `v_tilde_{j*}` prior to melting into CMS:
    ///
    /// `v_tilde_{j*} = (1 - zeta) * v_{j*} + zeta * V_t^T (W_tilde_{:, j*} / (||W_tilde_{:, j*}||_1 + eps))`
    #[must_use]
    pub fn neighbor_enriched_value(&self, victim_idx: usize, hebbian: &CsrSparseGraph) -> Vec<f32> {
        let v_j = &self.values[victim_idx];
        let neighbors = hebbian.normalized_column(victim_idx);
        let l1: f64 = neighbors.iter().map(|&(_, w)| f64::from(w.abs())).sum();
        if l1 <= f64::from(crate::math::EPS) {
            return v_j.clone();
        }
        let denom = l1 + f64::from(crate::math::EPS);
        let mut neighbor_mix = vec![0.0_f64; self.dim];
        for (row_idx, w) in neighbors {
            let weight = f64::from(w) / denom;
            for (o, &vi) in neighbor_mix.iter_mut().zip(self.values[row_idx].iter()) {
                *o += weight * f64::from(vi);
            }
        }
        let zeta = f64::from(self.config.neighbor_blend_zeta);
        let one_minus_zeta = 1.0 - zeta;
        v_j.iter()
            .zip(neighbor_mix.iter())
            .map(|(&vj, &nm)| (one_minus_zeta * f64::from(vj) + zeta * nm) as f32)
            .collect()
    }

    /// Online update of durability `m_i` and utility `u_i` (strictly for episodic slots;
    /// `ConstitutionalCore` is never touched):
    ///
    /// `m_{i, t+1} = gamma_m * m_{i, t} + a_bar_{ep, i} + kappa * |u_{i, t}|`
    /// `u_{i, t+1} = u_{i, t} + eta_u * a_bar_{ep, i} * (R_t - u_{i, t})`
    pub fn update_durability_and_utility(
        &mut self,
        a_bar_ep: &[f32],
        reward: f32,
        current_tick: u64,
    ) -> Result<(), CoreError> {
        if a_bar_ep.len() != self.config.capacity {
            return Err(CoreError::DimensionMismatch {
                expected: self.config.capacity,
                actual: a_bar_ep.len(),
                context: "EpisodicMemory::update_durability_and_utility",
            });
        }
        for (i, &a_i) in a_bar_ep.iter().enumerate() {
            if !self.occupied[i] {
                continue;
            }
            let u_old = self.utilities[i];
            self.durabilities[i] =
                self.config.gamma_m * self.durabilities[i] + a_i + self.config.kappa * u_old.abs();
            self.utilities[i] = u_old + self.config.eta_u * a_i * (reward - u_old);
            if a_i > 0.0 {
                self.last_access[i] = current_tick;
            }
        }
        Ok(())
    }
}
