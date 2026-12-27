//! Temporal Delta Patch Caching (`TemporalDeltaPatchCache`), inspired by
//! **STC-Cacher** & **StreamingTOM** (CVPR 2026).
//!
//! Exploits the 80–95% temporal redundancy of live desktop screens and webcams:
//! unchanged spatial patches reuse their cached feature embeddings at zero compute cost,
//! while only active dynamic patches (`L1_delta >= threshold`) are recomputed.

use cognitive_core::CoreError;

/// Per-frame patch cache reuse telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeltaCacheStats {
    pub total_patches: usize,
    pub reused_patches: usize,
    pub recomputed_patches: usize,
}

impl DeltaCacheStats {
    #[must_use]
    pub fn hit_rate(&self) -> f32 {
        if self.total_patches == 0 {
            return 0.0;
        }
        (self.reused_patches as f32) / (self.total_patches as f32)
    }
}

/// Caches raw patch signatures and encoded patch embeddings across consecutive video frames.
#[derive(Debug, Clone)]
pub struct TemporalDeltaPatchCache {
    num_patches: usize,
    patch_raw_dim: usize,
    embed_dim: usize,
    delta_threshold: f32,
    valid: Vec<bool>,
    prev_raw: Vec<f32>,
    cached_embeds: Vec<f32>,
}

impl TemporalDeltaPatchCache {
    pub fn new(
        num_patches: usize,
        patch_raw_dim: usize,
        embed_dim: usize,
        delta_threshold: f32,
    ) -> Result<Self, CoreError> {
        if num_patches == 0 || patch_raw_dim == 0 || embed_dim == 0 {
            return Err(CoreError::InvalidConfig(
                "TemporalDeltaPatchCache dimensions must be > 0".into(),
            ));
        }
        Ok(Self {
            num_patches,
            patch_raw_dim,
            embed_dim,
            delta_threshold: delta_threshold.max(0.0),
            valid: vec![false; num_patches],
            prev_raw: vec![0.0_f32; num_patches * patch_raw_dim],
            cached_embeds: vec![0.0_f32; num_patches * embed_dim],
        })
    }

    pub fn reset(&mut self) {
        self.valid.fill(false);
    }

    /// Evaluates each patch `[num_patches * patch_raw_dim]` against the cached raw signature.
    ///
    /// For every patch whose mean L1 change is `>= delta_threshold` (or on cache miss),
    /// invokes `compute_patch(patch_idx, raw_slice, out_embed_slice)` and updates the cache;
    /// static patches copy directly from `cached_embeds` with zero matmul work!
    pub fn encode_with_cache<F>(
        &mut self,
        raw_patches: &[f32],
        mut compute_patch: F,
    ) -> Result<(Vec<f32>, DeltaCacheStats), CoreError>
    where
        F: FnMut(usize, &[f32], &mut [f32]),
    {
        let expected = self.num_patches * self.patch_raw_dim;
        if raw_patches.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: raw_patches.len(),
                context: "TemporalDeltaPatchCache::encode_with_cache",
            });
        }

        let mut out = vec![0.0_f32; self.num_patches * self.embed_dim];
        let mut reused = 0_usize;
        let mut recomputed = 0_usize;
        let inv_raw = 1.0_f32 / (self.patch_raw_dim as f32);

        for p in 0..self.num_patches {
            let r_off = p * self.patch_raw_dim;
            let e_off = p * self.embed_dim;
            let curr_raw = &raw_patches[r_off..r_off + self.patch_raw_dim];
            let prev_raw = &mut self.prev_raw[r_off..r_off + self.patch_raw_dim];
            let dst = &mut out[e_off..e_off + self.embed_dim];

            let is_hit = if self.valid[p] {
                let l1: f32 = curr_raw
                    .iter()
                    .zip(prev_raw.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .sum::<f32>()
                    * inv_raw;
                l1 < self.delta_threshold
            } else {
                false
            };

            if is_hit {
                dst.copy_from_slice(&self.cached_embeds[e_off..e_off + self.embed_dim]);
                reused += 1;
            } else {
                compute_patch(p, curr_raw, dst);
                prev_raw.copy_from_slice(curr_raw);
                self.cached_embeds[e_off..e_off + self.embed_dim].copy_from_slice(dst);
                self.valid[p] = true;
                recomputed += 1;
            }
        }

        Ok((
            out,
            DeltaCacheStats {
                total_patches: self.num_patches,
                reused_patches: reused,
                recomputed_patches: recomputed,
            },
        ))
    }
}

/// Extracts non-overlapping `patch_size x patch_size` RGB patches from CHW `[3, S, S]`
/// into flat `[num_patches * (3 * patch_size * patch_size)]` in row-major grid order.
pub fn extract_chw_patches(
    chw: &[f32],
    stream_size: usize,
    patch_size: usize,
) -> Result<Vec<f32>, CoreError> {
    if patch_size == 0 || !stream_size.is_multiple_of(patch_size) {
        return Err(CoreError::InvalidConfig(
            "stream_size must be divisible by patch_size".into(),
        ));
    }
    let expected = 3 * stream_size * stream_size;
    if chw.len() != expected {
        return Err(CoreError::DimensionMismatch {
            expected,
            actual: chw.len(),
            context: "extract_chw_patches",
        });
    }
    let grid = stream_size / patch_size;
    let plane = stream_size * stream_size;
    let patch_dim = 3 * patch_size * patch_size;
    let mut out = Vec::with_capacity(grid * grid * patch_dim);

    for gy in 0..grid {
        for gx in 0..grid {
            for c in 0..3 {
                let c_off = c * plane;
                for py in 0..patch_size {
                    let row = (gy * patch_size + py) * stream_size + gx * patch_size;
                    out.extend_from_slice(&chw[c_off + row..c_off + row + patch_size]);
                }
            }
        }
    }
    Ok(out)
}
