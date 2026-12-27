use crate::error::CoreError;
use crate::math::EPS;

/// Sparse zero-diagonal Hebbian association graph `W_t in [0, 1]^{N_e x N_e}`
/// stored in Compressed Sparse Row (CSR) format.
///
/// Only learned episodic slots participate in `W_t`; constitutional slots are excluded.
#[derive(Debug, Clone)]
pub struct CsrSparseGraph {
    num_nodes: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f32>,
    /// Decay factor `mu in [0, 1]`.
    decay_mu: f32,
    /// Learning rate `eta in [0, 1]`.
    learning_rate_eta: f32,
    /// Sparsity floor: edges strictly below this threshold after decay may be pruned.
    prune_threshold: f32,
}

impl CsrSparseGraph {
    /// Creates an empty `num_nodes x num_nodes` CSR Hebbian graph (`W_0 = 0`).
    pub fn new(
        num_nodes: usize,
        decay_mu: f32,
        learning_rate_eta: f32,
        prune_threshold: f32,
    ) -> Result<Self, CoreError> {
        if !(0.0..=1.0).contains(&decay_mu) {
            return Err(CoreError::InvalidConfig(format!(
                "Hebbian decay_mu must be in [0, 1], got {decay_mu}"
            )));
        }
        if !(0.0..=1.0).contains(&learning_rate_eta) {
            return Err(CoreError::InvalidConfig(format!(
                "Hebbian learning_rate_eta must be in [0, 1], got {learning_rate_eta}"
            )));
        }
        if prune_threshold < 0.0 {
            return Err(CoreError::InvalidConfig(format!(
                "Hebbian prune_threshold must be >= 0, got {prune_threshold}"
            )));
        }
        Ok(Self {
            num_nodes,
            row_ptr: vec![0; num_nodes + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
            decay_mu,
            learning_rate_eta,
            prune_threshold,
        })
    }

    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    #[must_use]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Returns weight `w_{i, j}` (exact `0.0` if absent or on the diagonal).
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f32 {
        if row >= self.num_nodes || col >= self.num_nodes || row == col {
            return 0.0;
        }
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        match self.col_idx[start..end].binary_search(&col) {
            Ok(offset) => self.values[start + offset],
            Err(_) => 0.0,
        }
    }

    /// Returns the outgoing degree `sum_j w_{i, j}` of node `i`.
    #[must_use]
    pub fn degree(&self, node: usize) -> f32 {
        if node >= self.num_nodes {
            return 0.0;
        }
        let start = self.row_ptr[node];
        let end = self.row_ptr[node + 1];
        self.values[start..end]
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>() as f32
    }

    /// Computes all degrees `D_ii = sum_j w_{i, j} + EPS`.
    #[must_use]
    pub fn degrees_with_eps(&self) -> Vec<f32> {
        (0..self.num_nodes)
            .map(|i| self.degree(i) + EPS)
            .collect()
    }

    /// Applies the saturating zero-diagonal Hebbian update **without clamping**:
    ///
    /// `w_{ij, t+1} = (1 - mu) * w_{ij, t} + eta * (1 - w_{ij, t}) * a_i * a_j` for `i != j`,
    /// `w_{ii, t+1} = 0`.
    ///
    /// Because `mu, eta, a_i, a_j in [0, 1]`, closure in `[0, 1]` holds algebraically.
    pub fn update_hebbian(&mut self, a_ep: &[f32]) -> Result<(), CoreError> {
        if a_ep.len() != self.num_nodes {
            return Err(CoreError::DimensionMismatch {
                expected: self.num_nodes,
                actual: a_ep.len(),
                context: "CsrSparseGraph::update_hebbian",
            });
        }

        // Collect active episodic indices (strictly positive co-activation).
        let active: Vec<(usize, f32)> = a_ep
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v > 0.0)
            .collect();

        let keep = 1.0 - self.decay_mu;
        let eta = self.learning_rate_eta;

        let mut new_row_ptr = Vec::with_capacity(self.num_nodes + 1);
        let mut new_col_idx = Vec::with_capacity(self.col_idx.len() + active.len() * active.len());
        let mut new_values = Vec::with_capacity(self.values.len() + active.len() * active.len());
        new_row_ptr.push(0);

        for (i, &ai) in a_ep.iter().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let old_cols = &self.col_idx[start..end];
            let old_vals = &self.values[start..end];

            if ai <= 0.0 {
                // Only decay existing edges for inactive row `i`.
                for (&col, &w) in old_cols.iter().zip(old_vals.iter()) {
                    if col == i {
                        continue;
                    }
                    let w_next = keep * w;
                    if w_next >= self.prune_threshold && w_next > 0.0 {
                        new_col_idx.push(col);
                        new_values.push(w_next);
                    }
                }
            } else {
                // Merge sorted existing columns with sorted `active` columns.
                let mut oi = 0;
                let mut ai_idx = 0;
                while oi < old_cols.len() || ai_idx < active.len() {
                    let next_old = old_cols.get(oi).copied();
                    let next_act = active.get(ai_idx).copied();

                    let (col, w_old, aj) = match (next_old, next_act) {
                        (Some(oc), Some((ac, aval))) if oc == ac => {
                            let w = old_vals[oi];
                            oi += 1;
                            ai_idx += 1;
                            (oc, w, aval)
                        }
                        (Some(oc), Some((ac, _))) if oc < ac => {
                            let w = old_vals[oi];
                            oi += 1;
                            (oc, w, 0.0)
                        }
                        (Some(oc), None) => {
                            let w = old_vals[oi];
                            oi += 1;
                            (oc, w, 0.0)
                        }
                        (_, Some((ac, aval))) => {
                            ai_idx += 1;
                            (ac, 0.0, aval)
                        }
                        (None, None) => break,
                    };

                    if col == i {
                        // Diagonal is strictly zero (`w_{ii} = 0`).
                        continue;
                    }

                    // Exact saturating Hebbian update WITHOUT clamping.
                    let w_next = keep * w_old + eta * (1.0 - w_old) * ai * aj;
                    if w_next >= self.prune_threshold && w_next > 0.0 {
                        new_col_idx.push(col);
                        new_values.push(w_next);
                    }
                }
            }

            new_row_ptr.push(new_col_idx.len());
        }

        self.row_ptr = new_row_ptr;
        self.col_idx = new_col_idx;
        self.values = new_values;
        Ok(())
    }

    /// Computes `W_tilde * a_ep` where `W_tilde = D^{-1/2} W D^{-1/2}` and `D_ii = sum_j w_{ij} + EPS`.
    pub fn normalized_matvec(&self, a_ep: &[f32]) -> Result<Vec<f32>, CoreError> {
        if a_ep.len() != self.num_nodes {
            return Err(CoreError::DimensionMismatch {
                expected: self.num_nodes,
                actual: a_ep.len(),
                context: "CsrSparseGraph::normalized_matvec",
            });
        }
        let inv_sqrt_d: Vec<f64> = self
            .degrees_with_eps()
            .into_iter()
            .map(|d| 1.0 / f64::from(d).sqrt())
            .collect();

        let mut out = vec![0.0_f32; self.num_nodes];
        for (i, out_i) in out.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut acc = 0.0_f64;
            let inv_i = inv_sqrt_d[i];
            for (&j, &w) in self.col_idx[start..end]
                .iter()
                .zip(self.values[start..end].iter())
            {
                let a_j = f64::from(a_ep[j]);
                if a_j != 0.0 {
                    acc += inv_i * f64::from(w) * inv_sqrt_d[j] * a_j;
                }
            }
            *out_i = acc as f32;
        }
        Ok(out)
    }

    /// Returns column `j` of the normalized adjacency matrix `W_tilde_{:, j}` as `(row_idx, weight)` pairs,
    /// used for HeLa-Mem neighbor-enriched consolidation prior to slot overwrite.
    #[must_use]
    pub fn normalized_column(&self, col: usize) -> Vec<(usize, f32)> {
        if col >= self.num_nodes {
            return Vec::new();
        }
        let inv_sqrt_d: Vec<f64> = self
            .degrees_with_eps()
            .into_iter()
            .map(|d| 1.0 / f64::from(d).sqrt())
            .collect();
        let inv_col = inv_sqrt_d[col];

        let mut entries = Vec::new();
        for (i, &inv_i) in inv_sqrt_d.iter().enumerate() {
            if i == col {
                continue;
            }
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            if let Ok(offset) = self.col_idx[start..end].binary_search(&col) {
                let w = f64::from(self.values[start + offset]);
                let norm_w = (inv_i * w * inv_col) as f32;
                if norm_w > 0.0 {
                    entries.push((i, norm_w));
                }
            }
        }
        entries
    }

    /// Removes all edges incident to `node` (`W_{node, :} = 0`, `W_{:, node} = 0`).
    pub fn zero_node(&mut self, node: usize) {
        if node >= self.num_nodes {
            return;
        }
        let mut new_row_ptr = Vec::with_capacity(self.num_nodes + 1);
        let mut new_col_idx = Vec::with_capacity(self.col_idx.len());
        let mut new_values = Vec::with_capacity(self.values.len());
        new_row_ptr.push(0);

        for i in 0..self.num_nodes {
            if i != node {
                let start = self.row_ptr[i];
                let end = self.row_ptr[i + 1];
                for (&c, &v) in self.col_idx[start..end]
                    .iter()
                    .zip(self.values[start..end].iter())
                {
                    if c != node {
                        new_col_idx.push(c);
                        new_values.push(v);
                    }
                }
            }
            new_row_ptr.push(new_col_idx.len());
        }

        self.row_ptr = new_row_ptr;
        self.col_idx = new_col_idx;
        self.values = new_values;
    }

    /// Sets an undirected edge `(i, j)` directly for deterministic test setup (`i != j`, `w in [0, 1]`).
    pub fn set_undirected_edge(&mut self, i: usize, j: usize, weight: f32) -> Result<(), CoreError> {
        if i >= self.num_nodes || j >= self.num_nodes || i == j {
            return Err(CoreError::InvalidConfig(format!(
                "invalid undirected edge ({i}, {j}) for graph of size {}",
                self.num_nodes
            )));
        }
        if !(0.0..=1.0).contains(&weight) {
            return Err(CoreError::InvalidConfig(format!(
                "edge weight must be in [0, 1], got {weight}"
            )));
        }
        self.set_directed_edge(i, j, weight);
        self.set_directed_edge(j, i, weight);
        Ok(())
    }

    /// Replaces the raw CSR buffers after validating structural invariants (`w in [0, 1]`, zero diagonal).
    pub(crate) fn replace_raw_csr(
        &mut self,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f32>,
    ) -> Result<(), CoreError> {
        if row_ptr.len() != self.num_nodes + 1 || col_idx.len() != values.len() {
            return Err(CoreError::InvalidData(
                "CSR buffer length mismatch during restore".to_string(),
            ));
        }
        if row_ptr.last().copied().unwrap_or(0) != values.len() {
            return Err(CoreError::InvalidData(
                "CSR row_ptr tail does not match nnz".to_string(),
            ));
        }
        for (row, win) in row_ptr.windows(2).enumerate() {
            if win[0] > win[1] || win[1] > values.len() {
                return Err(CoreError::InvalidData(
                    "CSR row_ptr is not monotonic".to_string(),
                ));
            }
            for idx in win[0]..win[1] {
                let col = col_idx[idx];
                let w = values[idx];
                if col >= self.num_nodes || col == row || !(0.0..=1.0).contains(&w) {
                    return Err(CoreError::InvalidData(
                        "CSR entry violates zero-diagonal [0, 1] invariant".to_string(),
                    ));
                }
            }
        }
        self.row_ptr = row_ptr;
        self.col_idx = col_idx;
        self.values = values;
        Ok(())
    }

    fn set_directed_edge(&mut self, row: usize, col: usize, weight: f32) {
        let mut new_row_ptr = Vec::with_capacity(self.num_nodes + 1);
        let mut new_col_idx = Vec::with_capacity(self.col_idx.len() + 1);
        let mut new_values = Vec::with_capacity(self.values.len() + 1);
        new_row_ptr.push(0);

        for r in 0..self.num_nodes {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            if r != row {
                new_col_idx.extend_from_slice(&self.col_idx[start..end]);
                new_values.extend_from_slice(&self.values[start..end]);
            } else {
                let mut inserted = false;
                for (&c, &v) in self.col_idx[start..end]
                    .iter()
                    .zip(self.values[start..end].iter())
                {
                    if !inserted && col < c {
                        if weight > 0.0 {
                            new_col_idx.push(col);
                            new_values.push(weight);
                        }
                        inserted = true;
                    }
                    if c == col {
                        if weight > 0.0 {
                            new_col_idx.push(col);
                            new_values.push(weight);
                        }
                        inserted = true;
                    } else {
                        new_col_idx.push(c);
                        new_values.push(v);
                    }
                }
                if !inserted && weight > 0.0 {
                    new_col_idx.push(col);
                    new_values.push(weight);
                }
            }
            new_row_ptr.push(new_col_idx.len());
        }

        self.row_ptr = new_row_ptr;
        self.col_idx = new_col_idx;
        self.values = new_values;
    }
}
