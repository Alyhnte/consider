use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::CoreError;
use crate::math::{DenseMatrix, dot, normalize_unit, sigmoid};

const MMAP_MAGIC: &[u8; 8] = b"ENGR0001";
const MMAP_HEADER_BYTES: usize = 8 + 4 * 4; // magic (8) + dim, num_tables, bits_per_table, reserved (16)

/// Unified read-only interface for `O(1)` static base memory stores (`B_static`),
/// implemented by both in-RAM `StaticEngramStore` and DRAM-offload `MmapEngramStore`.
pub trait StaticBaseMemory: Send + Sync + std::fmt::Debug {
    fn dim(&self) -> usize;
    fn num_tables(&self) -> usize;
    fn lookup(&self, q_hat: &[f32]) -> Result<Vec<f32>, CoreError>;

    /// Optional predictive prefetch hint (InfLLM/InfiniGen style) for queries expected
    /// on upcoming cognitive ticks.
    fn prefetch_hint(&self, _q_hat: &[f32]) -> Result<(), CoreError> {
        Ok(())
    }
}

/// Frozen `O(1)` static base store `B_static` (Engram / UltraMem style).
///
/// Uses `B` fixed LSH hyperplane tables `P_lsh^{(b)}` to hash unit queries into
/// preloaded immutable buckets:
///
/// `idx_b(q_hat) = Hash_b(sign(P_lsh^{(b)} q_hat))`
/// `r_0 = sigmoid(w_0^T q_hat) * (1 / B) * sum_{b=1..B} B_static[idx_b(q_hat)]`
#[derive(Debug, Clone)]
pub struct StaticEngramStore {
    dim: usize,
    num_tables: usize,
    bits_per_table: usize,
    hyperplanes: Vec<DenseMatrix>,
    tables: Vec<Vec<Vec<f32>>>,
    gate_weights: Vec<f32>,
}

/// Builder used at initialization time to populate a frozen `StaticEngramStore`
/// or serialize it into a zero-copy `MmapEngramStore` binary file.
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

    /// Freezes the engram store into an in-memory `Arc<StaticEngramStore>`.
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

    /// Writes the frozen engram tables into a flat, page-aligned binary file suitable
    /// for zero-copy `MmapEngramStore::open`.
    ///
    /// Binary layout (little-endian):
    /// - `[0..8]`:   magic `ENGR0001`
    /// - `[8..24]`:  `u32 dim`, `u32 num_tables`, `u32 bits_per_table`, `u32 reserved(0)`
    /// - `gate_weights`: `dim * f32`
    /// - `hyperplanes`:  `num_tables * bits_per_table * dim * f32`
    /// - `tables`:       `num_tables * (1 << bits_per_table) * dim * f32`
    /// - `trailer`:      32-byte `BLAKE3` integrity digest of all preceding bytes
    pub fn write_mmap_file(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        let file = File::create(path.as_ref())
            .map_err(|e| CoreError::Io(format!("failed to create mmap engram file: {e}")))?;
        let mut writer = BufWriter::new(file);
        let mut hasher = blake3::Hasher::new();

        let write_and_hash = |w: &mut BufWriter<File>, h: &mut blake3::Hasher, bytes: &[u8]| -> Result<(), CoreError> {
            h.update(bytes);
            w.write_all(bytes)
                .map_err(|e| CoreError::Io(format!("failed writing mmap engram file: {e}")))
        };

        write_and_hash(&mut writer, &mut hasher, MMAP_MAGIC)?;
        write_and_hash(&mut writer, &mut hasher, &(self.dim as u32).to_le_bytes())?;
        write_and_hash(&mut writer, &mut hasher, &(self.num_tables as u32).to_le_bytes())?;
        write_and_hash(
            &mut writer,
            &mut hasher,
            &(self.bits_per_table as u32).to_le_bytes(),
        )?;
        write_and_hash(&mut writer, &mut hasher, &0_u32.to_le_bytes())?;

        for &w in &self.gate_weights {
            write_and_hash(&mut writer, &mut hasher, &w.to_le_bytes())?;
        }
        for hp in &self.hyperplanes {
            for &val in hp.as_slice() {
                write_and_hash(&mut writer, &mut hasher, &val.to_le_bytes())?;
            }
        }
        for table in &self.tables {
            for bucket in table {
                for &val in bucket {
                    write_and_hash(&mut writer, &mut hasher, &val.to_le_bytes())?;
                }
            }
        }

        let digest = hasher.finalize();
        writer
            .write_all(digest.as_bytes())
            .map_err(|e| CoreError::Io(format!("failed writing mmap engram checksum: {e}")))?;
        writer
            .flush()
            .map_err(|e| CoreError::Io(format!("failed flushing mmap engram file: {e}")))?;
        Ok(())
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

    /// Performs `O(1)` lookup `r_0 = sigmoid(w_0^T q_hat) * (1/B) * sum_b B_static[idx_b(q_hat)]`.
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

impl StaticBaseMemory for StaticEngramStore {
    fn dim(&self) -> usize {
        self.dim
    }

    fn num_tables(&self) -> usize {
        self.num_tables
    }

    fn lookup(&self, q_hat: &[f32]) -> Result<Vec<f32>, CoreError> {
        StaticEngramStore::lookup(self, q_hat)
    }
}

/// DRAM-offload, memory-mapped `O(1)` static engram store backed by `memmap2::Mmap`.
///
/// Keeps only the compact LSH hyperplanes and gate vector resident in heap memory, while
/// reading bucket vectors directly from read-only OS-mapped pages without heap deserialization.
pub struct MmapEngramStore {
    dim: usize,
    num_tables: usize,
    bits_per_table: usize,
    hyperplanes: Vec<DenseMatrix>,
    gate_weights: Vec<f32>,
    tables_byte_offset: usize,
    mmap: Mmap,
}

impl std::fmt::Debug for MmapEngramStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapEngramStore")
            .field("dim", &self.dim)
            .field("num_tables", &self.num_tables)
            .field("bits_per_table", &self.bits_per_table)
            .field("mapped_bytes", &self.mmap.len())
            .finish()
    }
}

impl MmapEngramStore {
    /// Opens a read-only memory-mapped engram file, verifying its magic header,
    /// layout length, and trailing `BLAKE3` integrity checksum.
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>, CoreError> {
        let file = File::open(path.as_ref())
            .map_err(|e| CoreError::Io(format!("failed to open mmap engram file: {e}")))?;
        // SAFETY: The file is opened read-only and treated as an immutable frozen table;
        // integrity is verified via BLAKE3 checksum before exposing lookups.
        let mmap = unsafe {
            Mmap::map(&file)
                .map_err(|e| CoreError::Io(format!("failed to mmap engram file: {e}")))?
        };

        let bytes: &[u8] = &mmap;
        if bytes.len() < MMAP_HEADER_BYTES + 32 {
            return Err(CoreError::InvalidData(
                "mmap engram file too short".to_string(),
            ));
        }
        if &bytes[0..8] != MMAP_MAGIC {
            return Err(CoreError::InvalidData(
                "invalid mmap engram magic header".to_string(),
            ));
        }

        // Verify trailing BLAKE3 integrity digest before trusting layout offsets.
        let payload_len = bytes.len() - 32;
        let expected_digest = blake3::hash(&bytes[..payload_len]);
        if expected_digest.as_bytes() != &bytes[payload_len..] {
            return Err(CoreError::ChecksumMismatch(
                "mmap engram BLAKE3 checksum verification failed".to_string(),
            ));
        }

        let dim = read_u32_le(bytes, 8) as usize;
        let num_tables = read_u32_le(bytes, 12) as usize;
        let bits_per_table = read_u32_le(bytes, 16) as usize;
        if dim == 0 || num_tables == 0 || bits_per_table == 0 || bits_per_table > 16 {
            return Err(CoreError::InvalidData(
                "invalid dimensions in mmap engram header".to_string(),
            ));
        }

        let table_size = 1_usize << bits_per_table;
        let gate_bytes = dim * 4;
        let hp_floats_per_table = bits_per_table * dim;
        let hp_bytes = num_tables * hp_floats_per_table * 4;
        let tables_byte_offset = MMAP_HEADER_BYTES + gate_bytes + hp_bytes;
        let tables_bytes = num_tables
            .checked_mul(table_size)
            .and_then(|v| v.checked_mul(dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| CoreError::InvalidData("mmap engram size overflow".to_string()))?;

        if tables_byte_offset + tables_bytes != payload_len {
            return Err(CoreError::InvalidData(format!(
                "mmap engram byte length mismatch: expected {}, got {payload_len}",
                tables_byte_offset + tables_bytes
            )));
        }

        // Load compact gate weights and hyperplanes into RAM for fast O(1) hashing.
        let mut cursor = MMAP_HEADER_BYTES;
        let mut gate_weights = Vec::with_capacity(dim);
        for _ in 0..dim {
            gate_weights.push(read_f32_le(bytes, cursor));
            cursor += 4;
        }

        let mut hyperplanes = Vec::with_capacity(num_tables);
        for _ in 0..num_tables {
            let mut data = Vec::with_capacity(hp_floats_per_table);
            for _ in 0..hp_floats_per_table {
                data.push(read_f32_le(bytes, cursor));
                cursor += 4;
            }
            hyperplanes.push(DenseMatrix::from_row_major(bits_per_table, dim, data)?);
        }

        Ok(Arc::new(Self {
            dim,
            num_tables,
            bits_per_table,
            hyperplanes,
            gate_weights,
            tables_byte_offset,
            mmap,
        }))
    }

    #[must_use]
    pub fn mapped_bytes(&self) -> usize {
        self.mmap.len()
    }

    fn bucket_byte_offset(&self, table_idx: usize, bucket_idx: usize) -> usize {
        let table_size = 1_usize << self.bits_per_table;
        let float_index = (table_idx * table_size + bucket_idx) * self.dim;
        self.tables_byte_offset + float_index * 4
    }
}

impl StaticBaseMemory for MmapEngramStore {
    fn dim(&self) -> usize {
        self.dim
    }

    fn num_tables(&self) -> usize {
        self.num_tables
    }

    fn lookup(&self, q_hat: &[f32]) -> Result<Vec<f32>, CoreError> {
        if q_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len(),
                context: "MmapEngramStore::lookup",
            });
        }
        let gate = sigmoid(dot(&self.gate_weights, q_hat));
        let inv_b = 1.0_f64 / (self.num_tables as f64);
        let bytes: &[u8] = &self.mmap;
        let mut acc = vec![0.0_f64; self.dim];

        for b in 0..self.num_tables {
            let idx = hash_lsh(&self.hyperplanes[b], q_hat, self.bits_per_table, b);
            let mut off = self.bucket_byte_offset(b, idx);
            for o in &mut acc {
                *o += f64::from(read_f32_le(bytes, off));
                off += 4;
            }
        }

        let scale = f64::from(gate) * inv_b;
        Ok(acc.into_iter().map(|v| (v * scale) as f32).collect())
    }

    fn prefetch_hint(&self, q_hat: &[f32]) -> Result<(), CoreError> {
        if q_hat.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: q_hat.len(),
                context: "MmapEngramStore::prefetch_hint",
            });
        }
        let bytes: &[u8] = &self.mmap;
        let mut touch_sink = 0_u8;
        for b in 0..self.num_tables {
            let idx = hash_lsh(&self.hyperplanes[b], q_hat, self.bits_per_table, b);
            let off = self.bucket_byte_offset(b, idx);
            // Touch the first and last byte of the bucket so the OS faults pages ahead of time.
            let end = off + self.dim * 4 - 1;
            touch_sink ^= bytes[off] ^ bytes[end];
        }
        std::hint::black_box(touch_sink);
        Ok(())
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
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
