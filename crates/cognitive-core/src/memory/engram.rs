use std::sync::Arc;

use crate::error::CoreError;
use crate::math::{DenseMatrix, dot, normalize_unit, sigmoid};

/// Frozen `O(1)` static base store `B_statik` (Engram / UltraMem style).
///
/// Uses `B` fixed LSH hyperplane tables `P_lsh^{(b)}` to hash unit queries into
/// preloaded immutable buckets:
///
/// `idx_b(q_hat) = Hash_b(sign(P_lsh^{(b)} q_hat))`
/// `r_0 = sigmoid(w_0^T q_hat) * (1 / B) * sum_{b=1..B} B_statik[idx_b(q_hat)]`
#[derive(Debug, Clone)]
pub struct StaticEngramStore {
    dim: usize,
    num_tables: usize,
    bits_per_table: usize,
    hyperplanes: Vec<DenseMatrix>,
    tables: Vec<Vec<Vec<f32>>>,
    gate_weights: Vec<f32>,
}

/// Builder used at initialization time to populate the frozen `StaticEngramStore`.
#[derive(Debug, Clone)]
pub struct StaticEngramBuilder {
    dim: usize,
    num_tables: usize,
    bits_per_table: usize,
    hyperplanes: Vec<DenseMatrix>,
    tables: Vec<Vec<Vec<f32>>>,
    bucket_counts: Vec<Vec<u32>>,
    gate_weights: Vec<f32>,
}

impl StaticEngramBuilder {
    /// Creates a deterministic builder with `num_tables` LSH tables of `2^bits_per_table` buckets each.
    pub fn new(
        dim: usize,
        num_tables: usize,
        bits_per_table: usize,
        seed: u64,
    ) -> Result<Self, CoreError> {
        if dim == 0 || num_tables == 0 || bits_per_table == 0 || bits_per_table > 16 {
            return Err(CoreError::InvalidConfig(format!(
                "invalid StaticEngramBuilder dimensions: dim={dim}, tables={num_tables}, bits={bits_per_table}"
            )));
        }

        let table_size = 1_usize << bits_per_table;
        let mut hyperplanes = Vec::with_capacity(num_tables);
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;

        for _ in 0..num_tables {
            let mut data = Vec::with_capacity(bits_per_table * dim);
            for _ in 0..(bits_per_table * dim) {
                state = splitmix64(state);
                // Deterministic pseudo-Gaussian-like value in [-1, 1].
                let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
                data.push((u * 2.0 - 1.0) as f32);
            }
            hyperplanes.push(DenseMatrix::from_row_major(bits_per_table, dim, data)?);
        }

        let tables = vec![vec![vec![0.0_f32; dim]; table_size]; num_tables];
        let bucket_counts = vec![vec![0_u32; table_size]; num_tables];
        let gate_weights = vec![0.0_f32; dim];

        Ok(Self {
            dim,
            num_tables,
            bits_per_table,
            hyperplanes,
            tables,
            bucket_counts,
            gate_weights,
        })
    }

    /// Sets the gating weight vector `w_0` used in `sigmoid(w_0^T q_hat)`.
    pub fn with_gate_weights(mut self, gate_weights: Vec<f32>) -> Result<Self, CoreError> {
        if gate_weights.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: gate_weights.len(),
                context: "StaticEngramBuilder::with_gate_weights",
            });
        }
        self.gate_weights = gate_weights;
        Ok(self)
    }

    /// Inserts an immutable base fact `(key, value)` into all `B` LSH tables (running average on collision).
    pub fn insert_fact(&mut self, key: &[f32], value: &[f32]) -> Result<(), CoreError> {
        if key.len() != self.dim || value.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: key.len().max(value.len()),
                context: "StaticEngramBuilder::insert_fact",
            });
        }
        let q_hat = normalize_unit(key);
        for b in 0..self.num_tables {
            let idx = hash_lsh(&self.hyperplanes[b], &q_hat, self.bits_per_table, b);
            let count = self.bucket_counts[b][idx];
            let bucket = &mut self.tables[b][idx];
            if count == 0 {
                bucket.copy_from_slice(value);
            } else {
                let c = f32::from(u16::try_from(count).unwrap_or(u16::MAX));
                for (slot, &val) in bucket.iter_mut().zip(value.iter()) {
                    *slot = (*slot * c + val) / (c + 1.0);
                }
            }
            self.bucket_counts[b][idx] = count.saturating_add(1);
        }
        Ok(())
    }

    /// Freezes the engram store into a read-only `Arc<StaticEngramStore>`.
    #[must_use]
    pub fn build(self) -> Arc<StaticEngramStore> {
        Arc::new(StaticEngramStore {
            dim: self.dim,
            num_tables: self.num_tables,
            bits_per_table: self.bits_per_table,
            hyperplanes: self.hyperplanes,
            tables: self.tables,
            gate_weights: self.gate_weights,
        })
    }
}

impl StaticEngramStore {
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn num_tables(&self) -> usize {
        self.num_tables
    }

    /// Performs `O(1)` lookup `r_0 = sigmoid(w_0^T q_hat) * (1/B) * sum_b B_statik[idx_b(q_hat)]`.
    pub fn lookup(&self, q_hat: &[f32]) -> Result<Vec<f32>, CoreError> {
        if q_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len(),
                context: "StaticEngramStore::lookup",
            });
        }
        let gate = sigmoid(dot(&self.gate_weights, q_hat));
        let inv_b = 1.0_f64 / (self.num_tables as f64);
        let mut acc = vec![0.0_f64; self.dim];

        for b in 0..self.num_tables {
            let idx = hash_lsh(&self.hyperplanes[b], q_hat, self.bits_per_table, b);
            let bucket = &self.tables[b][idx];
            for (o, &val) in acc.iter_mut().zip(bucket.iter()) {
                *o += f64::from(val);
            }
        }

        let scale = f64::from(gate) * inv_b;
        Ok(acc.into_iter().map(|v| (v * scale) as f32).collect())
    }
}

/// Computes `Hash_b(sign(P_lsh^{(b)} q_hat))` in `[0, 2^bits_per_table)`.
fn hash_lsh(hyperplane: &DenseMatrix, q_hat: &[f32], bits: usize, table_idx: usize) -> usize {
    let mut bitmask = 0_usize;
    for bit in 0..bits {
        let proj = dot(hyperplane.row(bit), q_hat);
        if proj >= 0.0 {
            bitmask |= 1_usize << bit;
        }
    }
    // Table-specific bijective mixing within the `2^bits` bucket space.
    let mask = (1_usize << bits) - 1;
    let salt = (table_idx.wrapping_mul(0x9E37_79B9) >> 16) & mask;
    (bitmask ^ salt) & mask
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
