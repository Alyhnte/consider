//! Portable compute backend abstraction for `cognitive-core` hot-path kernels.
//!
//! Ships with a zero-dependency `CpuBackend` by default and an optional `WgpuBackend`
//! (`--features gpu`) that executes fused WGSL compute shaders across Vulkan, DX12, and Metal.

pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;

use cognitive_core::CoreError;

pub use cpu::CpuBackend;
#[cfg(feature = "gpu")]
pub use gpu::{GpuAdapterInfo, GpuCmsState, GpuEpisodicTable, GpuTrainablePhi, WgpuBackend};

/// Parameters describing a batched multi-head MIRAS-YAAD Huber-delta + RWKV-7 update.
#[derive(Debug, Clone, Copy)]
pub struct CmsBatchParams {
    pub num_heads: usize,
    pub head_dim: usize,
    pub huber_delta: f32,
}

/// Unified compute kernel trait implemented by `CpuBackend` and `WgpuBackend`.
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend name (e.g., `"cpu"` or `"wgpu:AMD Radeon RX 7900 XTX"`).
    fn name(&self) -> &str;

    /// Computes dot-product similarities `out[i] = K[i] . q` across `num_slots` rows of width `dim`.
    fn episodic_cosine_similarities(
        &self,
        keys_flat: &[f32],
        query: &[f32],
        num_slots: usize,
        dim: usize,
    ) -> Result<Vec<f32>, CoreError>;

    /// Executes fused MIRAS-YAAD Huber-delta + RWKV-7 decoupled erase/write updates in-place
    /// across all `num_heads` matrices stored contiguously as `[head][row][col]`.
    #[allow(clippy::too_many_arguments)]
    fn cms_huber_update_batch(
        &self,
        matrices_flat: &mut [f32],
        alphas: &[f32],
        betas: &[f32],
        k_erase: &[f32],
        k_write: &[f32],
        target_y: &[f32],
        params: CmsBatchParams,
    ) -> Result<(), CoreError>;

    /// Computes degree-normalized sparse Hebbian CSR matrix-vector product `D^{-1/2} W D^{-1/2} a_ep`.
    fn hebbian_csr_spmv(
        &self,
        row_ptr: &[u32],
        col_idx: &[u32],
        values: &[f32],
        inv_sqrt_d: &[f32],
        a_ep: &[f32],
    ) -> Result<Vec<f32>, CoreError>;
}
