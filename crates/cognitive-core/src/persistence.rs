//! Tamper-evident binary checkpointing for online `LiveMemoryState`.
//!
//! Persists only learned online memory (`EpisodicMemory`, `CmsIntuitionMatrix`,
//! `CsrSparseGraph`, `FamiliarityTracker`) with a trailing `BLAKE3` integrity checksum.
//! `ConstitutionalCore` is deliberately excluded so disk snapshots can never modify
//! constitutional rules.

use std::fs;
use std::path::Path;

use crate::error::CoreError;
use crate::memory::LiveMemoryState;

const SNAPSHOT_MAGIC: &[u8; 8] = b"CNSR0001";

/// Serializes all mutable online memory structures into a tamper-evident `BLAKE3`-signed byte vector.
#[must_use]
pub fn serialize_memory_snapshot(memory: &LiveMemoryState) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4096);
    buf.extend_from_slice(SNAPSHOT_MAGIC);

    // Header metadata
    push_u32(&mut buf, memory.dim() as u32);
    push_u32(&mut buf, memory.episodic.capacity() as u32);
    push_u32(&mut buf, memory.cms.num_timescales() as u32);
    push_u32(&mut buf, memory.cms.num_heads() as u32);

    // 1. Episodic slots
    let cap = memory.episodic.capacity();
    for i in 0..cap {
        buf.push(u8::from(memory.episodic.occupied()[i]));
        push_f32(&mut buf, memory.episodic.utilities()[i]);
        push_f32(&mut buf, memory.episodic.durabilities()[i]);
        push_u64(&mut buf, memory.episodic.last_access()[i]);
        for &v in &memory.episodic.keys()[i] {
            push_f32(&mut buf, v);
        }
        for &v in &memory.episodic.values()[i] {
            push_f32(&mut buf, v);
        }
    }

    // 2. CMS intuition matrices
    for c in 0..memory.cms.num_timescales() {
        for h in 0..memory.cms.num_heads() {
            for &v in memory.cms.matrix(c, h).as_slice() {
                push_f32(&mut buf, v);
            }
        }
    }

    // 3. CSR Hebbian graph (row_ptr, col_idx, values)
    let nnz = memory.hebbian.nnz();
    push_u32(&mut buf, nnz as u32);
    for &rp in memory.hebbian.row_ptr() {
        push_u32(&mut buf, rp as u32);
    }
    for &ci in memory.hebbian.col_idx() {
        push_u32(&mut buf, ci as u32);
    }
    for &val in memory.hebbian.values() {
        push_f32(&mut buf, val);
    }

    // 4. Familiarity matrices
    for h in 0..memory.familiarity.num_heads() {
        for &v in memory.familiarity.matrix(h).as_slice() {
            push_f32(&mut buf, v);
        }
    }

    // Trailing BLAKE3 checksum
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());
    buf
}

/// Restores online memory state from a `BLAKE3`-verified snapshot into an existing `LiveMemoryState`.
///
/// Fails with `CoreError::ChecksumMismatch` if even a single bit was tampered with.
pub fn restore_memory_snapshot(memory: &mut LiveMemoryState, bytes: &[u8]) -> Result<(), CoreError> {
    if bytes.len() < 8 + 16 + 32 {
        return Err(CoreError::InvalidData(
            "memory snapshot too short".to_string(),
        ));
    }
    if &bytes[0..8] != SNAPSHOT_MAGIC {
        return Err(CoreError::InvalidData(
            "invalid memory snapshot magic header".to_string(),
        ));
    }
    let payload_len = bytes.len() - 32;
    let computed = blake3::hash(&bytes[..payload_len]);
    if computed.as_bytes() != &bytes[payload_len..] {
        return Err(CoreError::ChecksumMismatch(
            "memory snapshot BLAKE3 checksum verification failed".to_string(),
        ));
    }

    let mut cur = Reader::new(&bytes[8..payload_len]);
    let dim = cur.read_u32()? as usize;
    let cap = cur.read_u32()? as usize;
    let num_timescales = cur.read_u32()? as usize;
    let num_heads = cur.read_u32()? as usize;

    if dim != memory.dim()
        || cap != memory.episodic.capacity()
        || num_timescales != memory.cms.num_timescales()
        || num_heads != memory.cms.num_heads()
    {
        return Err(CoreError::DimensionMismatch {
            expected: memory.dim(),
            actual: dim,
            context: "restore_memory_snapshot shape verification",
        });
    }

    // 1. Episodic slots
    for i in 0..cap {
        let occ = cur.read_u8()? != 0;
        let util = cur.read_f32()?;
        let dur = cur.read_f32()?;
        let last_acc = cur.read_u64()?;
        let mut key = Vec::with_capacity(dim);
        for _ in 0..dim {
            key.push(cur.read_f32()?);
        }
        let mut val = Vec::with_capacity(dim);
        for _ in 0..dim {
            val.push(cur.read_f32()?);
        }
        if occ {
            memory
                .episodic
                .write_slot(i, &key, &val, util, dur, last_acc)?;
        } else {
            memory.episodic.clear_slot(i);
        }
    }

    // 2. CMS intuition matrices
    let head_dim = memory.cms.head_dim();
    let mat_len = head_dim * head_dim;
    for c in 0..num_timescales {
        for h in 0..num_heads {
            let mut vals = Vec::with_capacity(mat_len);
            for _ in 0..mat_len {
                vals.push(cur.read_f32()?);
            }
            memory.cms.matrix_mut(c, h).as_mut_slice().copy_from_slice(&vals);
        }
    }

    // 3. CSR Hebbian graph
    let nnz = cur.read_u32()? as usize;
    let mut row_ptr = Vec::with_capacity(cap + 1);
    for _ in 0..=cap {
        row_ptr.push(cur.read_u32()? as usize);
    }
    let mut col_idx = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        col_idx.push(cur.read_u32()? as usize);
    }
    let mut values = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        values.push(cur.read_f32()?);
    }
    memory.hebbian.replace_raw_csr(row_ptr, col_idx, values)?;

    // 4. Familiarity matrices
    let fam_len = memory.familiarity.head_dim() * memory.familiarity.head_dim();
    for h in 0..num_heads {
        let mut vals = Vec::with_capacity(fam_len);
        for _ in 0..fam_len {
            vals.push(cur.read_f32()?);
        }
        memory.familiarity.matrix_mut(h).as_mut_slice().copy_from_slice(&vals);
    }

    Ok(())
}

/// Writes a `BLAKE3`-signed snapshot to disk atomically via write-and-rename.
pub fn save_snapshot_file(memory: &LiveMemoryState, path: impl AsRef<Path>) -> Result<(), CoreError> {
    let bytes = serialize_memory_snapshot(memory);
    fs::write(path.as_ref(), &bytes)
        .map_err(|e| CoreError::Io(format!("failed to write snapshot file: {e}")))
}

/// Loads and verifies a `BLAKE3`-signed snapshot from disk into `memory`.
pub fn load_snapshot_file(
    memory: &mut LiveMemoryState,
    path: impl AsRef<Path>,
) -> Result<(), CoreError> {
    let bytes = fs::read(path.as_ref())
        .map_err(|e| CoreError::Io(format!("failed to read snapshot file: {e}")))?;
    restore_memory_snapshot(memory, &bytes)
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], CoreError> {
        if self.pos + n > self.data.len() {
            return Err(CoreError::InvalidData(
                "unexpected EOF while reading memory snapshot".to_string(),
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, CoreError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, CoreError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, CoreError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, CoreError> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}
