use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use cognitive_core::{CoreError, EPS};

use crate::{CmsBatchParams, ComputeBackend};

/// Metadata describing the selected WGPU hardware adapter.
#[derive(Debug, Clone)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EpisodicParamsUniform {
    num_slots: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CmsParamsUniform {
    num_heads: u32,
    head_dim: u32,
    huber_delta: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HebbianParamsUniform {
    num_nodes: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SinkhornParamsUniform {
    batch_size: u32,
    m: u32,
    iters: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PhiTrainParamsUniform {
    batch_size: u32,
    dim: u32,
    hidden_dim: u32,
    in_dim: u32,
    lr: f32,
    grad_clip: f32,
    w1_off: u32,
    b1_off: u32,
    w2_off: u32,
    b2_off: u32,
    total_params: u32,
    _pad: u32,
}

/// Portable WGPU/WGSL compute backend executing fused kernels across Vulkan, DX12, and Metal.
pub struct WgpuBackend {
    label: String,
    adapter_info: GpuAdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    episodic_pipeline: wgpu::ComputePipeline,
    cms_huber_pipeline: wgpu::ComputePipeline,
    hebbian_spmv_pipeline: wgpu::ComputePipeline,
    sinkhorn_mhc_pipeline: wgpu::ComputePipeline,
    phi_forward_pipeline: wgpu::ComputePipeline,
    phi_sgd_pipeline: wgpu::ComputePipeline,
}

impl WgpuBackend {
    /// Initializes a high-performance GPU adapter via `wgpu` (Vulkan / DX12 / Metal).
    pub fn try_new() -> Result<Self, CoreError> {
        pollster::block_on(Self::try_new_async())
    }

    pub async fn try_new_async() -> Result<Self, CoreError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| CoreError::InvalidConfig("no compatible WGPU adapter found".into()))?;

        let raw_info = adapter.get_info();
        let adapter_info = GpuAdapterInfo {
            name: raw_info.name.clone(),
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
        };
        let label = format!("wgpu:{}:{}", adapter_info.backend, adapter_info.name);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("cognitive-compute-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| CoreError::Io(format!("failed to create WGPU device: {e}")))?;

        let episodic_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("episodic_sim_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/episodic_sim.wgsl").into()),
        });
        let episodic_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("episodic_sim_pipeline"),
            layout: None,
            module: &episodic_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let cms_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cms_huber_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cms_huber.wgsl").into()),
        });
        let cms_huber_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cms_huber_pipeline"),
            layout: None,
            module: &cms_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let hebbian_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hebbian_spmv_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hebbian_spmv.wgsl").into()),
        });
        let hebbian_spmv_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hebbian_spmv_pipeline"),
                layout: None,
                module: &hebbian_shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let sinkhorn_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sinkhorn_mhc_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sinkhorn_mhc.wgsl").into()),
        });
        let sinkhorn_mhc_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sinkhorn_mhc_pipeline"),
                layout: None,
                module: &sinkhorn_shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let phi_fwd_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("phi_train_forward_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/phi_train_forward.wgsl").into(),
            ),
        });
        let phi_forward_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("phi_train_forward_pipeline"),
                layout: None,
                module: &phi_fwd_shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let phi_sgd_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("phi_train_sgd_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/phi_train_sgd.wgsl").into()),
        });
        let phi_sgd_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("phi_train_sgd_pipeline"),
            layout: None,
            module: &phi_sgd_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            label,
            adapter_info,
            device,
            queue,
            episodic_pipeline,
            cms_huber_pipeline,
            hebbian_spmv_pipeline,
            sinkhorn_mhc_pipeline,
            phi_forward_pipeline,
            phi_sgd_pipeline,
        })
    }

    #[must_use]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    /// Uploads an episodic key matrix (`num_slots x dim`) once into persistent GPU VRAM
    /// so repeated similarity queries avoid per-tick buffer allocations and PCIe key uploads.
    pub fn create_resident_episodic_table(
        &self,
        keys_flat: &[f32],
        num_slots: usize,
        dim: usize,
    ) -> Result<GpuEpisodicTable<'_>, CoreError> {
        if keys_flat.len() != num_slots * dim || num_slots == 0 || dim == 0 {
            return Err(CoreError::DimensionMismatch {
                expected: num_slots * dim,
                actual: keys_flat.len(),
                context: "WgpuBackend::create_resident_episodic_table",
            });
        }
        let uniform = EpisodicParamsUniform {
            num_slots: num_slots as u32,
            dim: dim as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident_episodic_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let keys_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident_episodic_keys"),
                contents: bytemuck::cast_slice(keys_flat),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let query_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_episodic_query"),
            size: (dim * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_bytes = (num_slots * std::mem::size_of::<f32>()) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_episodic_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_episodic_staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = self.episodic_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident_episodic_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: query_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        Ok(GpuEpisodicTable {
            backend: self,
            num_slots,
            dim,
            query_buf,
            out_buf,
            staging_buf,
            bind_group,
            _keys_buf: keys_buf,
            _params_buf: params_buf,
        })
    }

    /// Uploads multi-head CMS matrices once into persistent GPU VRAM so per-tick MIRAS-YAAD
    /// Huber-delta + RWKV-7 updates run entirely in-place without PCIe matrix uploads or readbacks.
    pub fn create_resident_cms_state(
        &self,
        matrices_flat: &[f32],
        params: CmsBatchParams,
    ) -> Result<GpuCmsState<'_>, CoreError> {
        let h_count = params.num_heads;
        let d_h = params.head_dim;
        let vec_len = h_count * d_h;
        let mat_len = h_count * d_h * d_h;
        if h_count == 0 || d_h == 0 || matrices_flat.len() != mat_len {
            return Err(CoreError::DimensionMismatch {
                expected: mat_len,
                actual: matrices_flat.len(),
                context: "WgpuBackend::create_resident_cms_state",
            });
        }

        let uniform = CmsParamsUniform {
            num_heads: h_count as u32,
            head_dim: d_h as u32,
            huber_delta: params.huber_delta,
            eps: EPS,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident_cms_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mat_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident_cms_matrices"),
                contents: bytemuck::cast_slice(matrices_flat),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        let vec_bytes = (vec_len * std::mem::size_of::<f32>()) as u64;
        let make_vec_buf = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: vec_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let alpha_buf = make_vec_buf("resident_cms_alphas");
        let beta_buf = make_vec_buf("resident_cms_betas");
        let ke_buf = make_vec_buf("resident_cms_k_erase");
        let kw_buf = make_vec_buf("resident_cms_k_write");
        let y_buf = make_vec_buf("resident_cms_target_y");

        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_cms_staging"),
            size: (mat_len * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = self.cms_huber_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident_cms_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: alpha_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: beta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ke_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: kw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        Ok(GpuCmsState {
            backend: self,
            params,
            vec_len,
            mat_len,
            mat_buf,
            alpha_buf,
            beta_buf,
            ke_buf,
            kw_buf,
            y_buf,
            staging_buf,
            bind_group,
            _params_buf: params_buf,
        })
    }

    /// Executes batched doubly stochastic Sinkhorn-Knopp mHC projections on the GPU
    /// across `batch_size` matrices of size `m x m` (`1 <= m <= 16`).
    pub fn sinkhorn_project_batch(
        &self,
        logits_flat: &[f32],
        batch_size: usize,
        m: usize,
        iters: u32,
    ) -> Result<Vec<f32>, CoreError> {
        let expected = batch_size * m * m;
        if m == 0 || m > 16 || logits_flat.len() != expected {
            return Err(CoreError::DimensionMismatch {
                expected,
                actual: logits_flat.len(),
                context: "WgpuBackend::sinkhorn_project_batch",
            });
        }
        if batch_size == 0 {
            return Ok(Vec::new());
        }

        let uniform = SinkhornParamsUniform {
            batch_size: batch_size as u32,
            m: m as u32,
            iters: iters.max(1),
            eps: EPS,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sinkhorn_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let logits_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sinkhorn_logits"),
                contents: bytemuck::cast_slice(logits_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sinkhorn_out"),
            size: std::mem::size_of_val(logits_flat) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let layout = self.sinkhorn_mhc_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sinkhorn_bind_group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: logits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sinkhorn_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sinkhorn_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sinkhorn_mhc_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((batch_size as u32).div_ceil(64), 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        self.readback_f32(&out_buf, expected)
    }

    /// Creates a VRAM-resident GPU autodiff trainer for the 2-layer residual MLP `Phi_theta`.
    /// Packed weights layout: `[w1 (hidden x in_dim) | b1 (hidden) | w2 (dim x hidden) | b2 (dim)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_gpu_trainable_phi(
        &self,
        batch_size: usize,
        dim: usize,
        hidden_dim: usize,
        packed_weights: &[f32],
        lr: f32,
        grad_clip: f32,
    ) -> Result<GpuTrainablePhi<'_>, CoreError> {
        let in_dim = 2 * dim + 1;
        let w1_len = hidden_dim * in_dim;
        let b1_len = hidden_dim;
        let w2_len = dim * hidden_dim;
        let b2_len = dim;
        let total_params = w1_len + b1_len + w2_len + b2_len;

        if batch_size == 0 || dim == 0 || hidden_dim == 0 || packed_weights.len() != total_params {
            return Err(CoreError::DimensionMismatch {
                expected: total_params,
                actual: packed_weights.len(),
                context: "WgpuBackend::create_gpu_trainable_phi",
            });
        }

        let uniform = PhiTrainParamsUniform {
            batch_size: batch_size as u32,
            dim: dim as u32,
            hidden_dim: hidden_dim as u32,
            in_dim: in_dim as u32,
            lr,
            grad_clip,
            w1_off: 0,
            b1_off: w1_len as u32,
            w2_off: (w1_len + b1_len) as u32,
            b2_off: (w1_len + b1_len + w2_len) as u32,
            total_params: total_params as u32,
            _pad: 0,
        };

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phi_train_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let weights_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phi_train_weights"),
                contents: bytemuck::cast_slice(packed_weights),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        let make_rw = |label: &str, count: usize, extra: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (count * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };

        let inputs_buf = make_rw("phi_inputs", batch_size * in_dim, wgpu::BufferUsages::COPY_DST);
        let targets_buf = make_rw("phi_targets", batch_size * dim, wgpu::BufferUsages::COPY_DST);
        let h_cache_buf = make_rw("phi_h_cache", batch_size * hidden_dim, wgpu::BufferUsages::empty());
        let d_pre_h_buf = make_rw("phi_d_pre_h", batch_size * hidden_dim, wgpu::BufferUsages::empty());
        let d_pre_out_buf = make_rw("phi_d_pre_out", batch_size * dim, wgpu::BufferUsages::empty());
        let losses_buf = make_rw("phi_losses", batch_size, wgpu::BufferUsages::COPY_SRC);

        let loss_staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phi_loss_staging"),
            size: (batch_size * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weights_staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phi_weights_staging"),
            size: std::mem::size_of_val(packed_weights) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fwd_layout = self.phi_forward_pipeline.get_bind_group_layout(0);
        let fwd_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phi_fwd_bind_group"),
            layout: &fwd_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inputs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: targets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h_cache_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: d_pre_h_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: d_pre_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: losses_buf.as_entire_binding(),
                },
            ],
        });

        let sgd_layout = self.phi_sgd_pipeline.get_bind_group_layout(0);
        let sgd_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phi_sgd_bind_group"),
            layout: &sgd_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inputs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: h_cache_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: d_pre_h_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: d_pre_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: weights_buf.as_entire_binding(),
                },
            ],
        });

        Ok(GpuTrainablePhi {
            backend: self,
            batch_size,
            dim,
            in_dim,
            total_params,
            inputs_buf,
            targets_buf,
            weights_buf,
            losses_buf,
            loss_staging_buf,
            weights_staging_buf,
            fwd_bind_group,
            sgd_bind_group,
            _params_buf: params_buf,
            _h_cache_buf: h_cache_buf,
            _d_pre_h_buf: d_pre_h_buf,
            _d_pre_out_buf: d_pre_out_buf,
        })
    }

    fn readback_f32(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, CoreError> {
        let byte_size = (count * std::mem::size_of::<f32>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_encoder"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| CoreError::Io(format!("GPU map channel failed: {e}")))?
            .map_err(|e| CoreError::Io(format!("GPU buffer map failed: {e}")))?;

        let view = slice.get_mapped_range();
        let floats: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(floats)
    }
}

impl ComputeBackend for WgpuBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn episodic_cosine_similarities(
        &self,
        keys_flat: &[f32],
        query: &[f32],
        num_slots: usize,
        dim: usize,
    ) -> Result<Vec<f32>, CoreError> {
        if query.len() != dim || keys_flat.len() != num_slots * dim {
            return Err(CoreError::DimensionMismatch {
                expected: num_slots * dim,
                actual: keys_flat.len(),
                context: "WgpuBackend::episodic_cosine_similarities",
            });
        }
        if num_slots == 0 {
            return Ok(Vec::new());
        }

        let uniform = EpisodicParamsUniform {
            num_slots: num_slots as u32,
            dim: dim as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("episodic_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let keys_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("episodic_keys"),
                contents: bytemuck::cast_slice(keys_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let query_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("episodic_query"),
                contents: bytemuck::cast_slice(query),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("episodic_out"),
            size: (num_slots * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group_layout = self.episodic_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("episodic_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: query_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("episodic_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("episodic_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.episodic_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (num_slots as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        self.readback_f32(&out_buf, num_slots)
    }

    fn cms_huber_update_batch(
        &self,
        matrices_flat: &mut [f32],
        alphas: &[f32],
        betas: &[f32],
        k_erase: &[f32],
        k_write: &[f32],
        target_y: &[f32],
        params: CmsBatchParams,
    ) -> Result<(), CoreError> {
        let h_count = params.num_heads;
        let d_h = params.head_dim;
        let vec_len = h_count * d_h;
        let mat_len = h_count * d_h * d_h;

        if matrices_flat.len() != mat_len
            || alphas.len() != vec_len
            || betas.len() != vec_len
            || k_erase.len() != vec_len
            || k_write.len() != vec_len
            || target_y.len() != vec_len
        {
            return Err(CoreError::DimensionMismatch {
                expected: mat_len,
                actual: matrices_flat.len(),
                context: "WgpuBackend::cms_huber_update_batch",
            });
        }
        if h_count == 0 || d_h == 0 {
            return Ok(());
        }

        let uniform = CmsParamsUniform {
            num_heads: h_count as u32,
            head_dim: d_h as u32,
            huber_delta: params.huber_delta,
            eps: EPS,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mat_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_matrices"),
                contents: bytemuck::cast_slice(matrices_flat),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let alpha_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_alphas"),
                contents: bytemuck::cast_slice(alphas),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let beta_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_betas"),
                contents: bytemuck::cast_slice(betas),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ke_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_k_erase"),
                contents: bytemuck::cast_slice(k_erase),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let kw_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_k_write"),
                contents: bytemuck::cast_slice(k_write),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cms_target_y"),
                contents: bytemuck::cast_slice(target_y),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let bind_group_layout = self.cms_huber_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cms_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: alpha_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: beta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ke_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: kw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cms_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cms_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cms_huber_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (h_count as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let updated = self.readback_f32(&mat_buf, mat_len)?;
        matrices_flat.copy_from_slice(&updated);
        Ok(())
    }

    fn hebbian_csr_spmv(
        &self,
        row_ptr: &[u32],
        col_idx: &[u32],
        values: &[f32],
        inv_sqrt_d: &[f32],
        a_ep: &[f32],
    ) -> Result<Vec<f32>, CoreError> {
        let n = a_ep.len();
        if row_ptr.len() != n + 1 || inv_sqrt_d.len() != n || col_idx.len() != values.len() {
            return Err(CoreError::DimensionMismatch {
                expected: n + 1,
                actual: row_ptr.len(),
                context: "WgpuBackend::hebbian_csr_spmv",
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        if values.is_empty() {
            return Ok(vec![0.0_f32; n]);
        }

        let uniform = HebbianParamsUniform {
            num_nodes: n as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hebbian_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let row_ptr_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hebbian_row_ptr"),
                contents: bytemuck::cast_slice(row_ptr),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let col_idx_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hebbian_col_idx"),
                contents: bytemuck::cast_slice(col_idx),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let values_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hebbian_values"),
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let inv_d_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hebbian_inv_sqrt_d"),
                contents: bytemuck::cast_slice(inv_sqrt_d),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let a_ep_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hebbian_a_ep"),
                contents: bytemuck::cast_slice(a_ep),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hebbian_out"),
            size: std::mem::size_of_val(a_ep) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group_layout = self.hebbian_spmv_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hebbian_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: row_ptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: col_idx_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: values_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: inv_d_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: a_ep_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hebbian_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hebbian_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.hebbian_spmv_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (n as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        self.readback_f32(&out_buf, n)
    }
}

/// Persistent VRAM-resident episodic key table eliminating per-tick PCIe uploads
/// and GPU buffer allocations.
pub struct GpuEpisodicTable<'a> {
    backend: &'a WgpuBackend,
    num_slots: usize,
    dim: usize,
    query_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _keys_buf: wgpu::Buffer,
    _params_buf: wgpu::Buffer,
}

impl GpuEpisodicTable<'_> {
    /// Uploads only the `dim`-element query vector and runs the WGSL similarity shader
    /// against VRAM-resident keys.
    pub fn query_similarities(&self, query: &[f32]) -> Result<Vec<f32>, CoreError> {
        if query.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
                context: "GpuEpisodicTable::query_similarities",
            });
        }
        let byte_size = (self.num_slots * std::mem::size_of::<f32>()) as u64;
        self.backend
            .queue
            .write_buffer(&self.query_buf, 0, bytemuck::cast_slice(query));

        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident_episodic_encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident_episodic_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.backend.episodic_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups((self.num_slots as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.staging_buf, 0, byte_size);
        self.backend.queue.submit(Some(encoder.finish()));

        let slice = self.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.backend.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| CoreError::Io(format!("GPU map channel failed: {e}")))?
            .map_err(|e| CoreError::Io(format!("GPU buffer map failed: {e}")))?;

        let view = slice.get_mapped_range();
        let floats: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        self.staging_buf.unmap();
        Ok(floats)
    }
}

/// Persistent VRAM-resident multi-head CMS intuition matrix state (`H x d_h x d_h`),
/// executing per-tick MIRAS-YAAD Huber-delta + RWKV-7 updates entirely in VRAM with zero
/// matrix uploads or readbacks between ticks.
pub struct GpuCmsState<'a> {
    backend: &'a WgpuBackend,
    params: CmsBatchParams,
    vec_len: usize,
    mat_len: usize,
    mat_buf: wgpu::Buffer,
    alpha_buf: wgpu::Buffer,
    beta_buf: wgpu::Buffer,
    ke_buf: wgpu::Buffer,
    kw_buf: wgpu::Buffer,
    y_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _params_buf: wgpu::Buffer,
}

impl GpuCmsState<'_> {
    /// Submits one in-place GPU Huber-delta + RWKV-7 update tick without blocking on readback.
    pub fn update_step(
        &self,
        alphas: &[f32],
        betas: &[f32],
        k_erase: &[f32],
        k_write: &[f32],
        target_y: &[f32],
    ) -> Result<(), CoreError> {
        if alphas.len() != self.vec_len
            || betas.len() != self.vec_len
            || k_erase.len() != self.vec_len
            || k_write.len() != self.vec_len
            || target_y.len() != self.vec_len
        {
            return Err(CoreError::DimensionMismatch {
                expected: self.vec_len,
                actual: alphas.len(),
                context: "GpuCmsState::update_step",
            });
        }
        self.backend
            .queue
            .write_buffer(&self.alpha_buf, 0, bytemuck::cast_slice(alphas));
        self.backend
            .queue
            .write_buffer(&self.beta_buf, 0, bytemuck::cast_slice(betas));
        self.backend
            .queue
            .write_buffer(&self.ke_buf, 0, bytemuck::cast_slice(k_erase));
        self.backend
            .queue
            .write_buffer(&self.kw_buf, 0, bytemuck::cast_slice(k_write));
        self.backend
            .queue
            .write_buffer(&self.y_buf, 0, bytemuck::cast_slice(target_y));

        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident_cms_encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident_cms_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.backend.cms_huber_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups((self.params.num_heads as u32).div_ceil(64), 1, 1);
        }
        self.backend.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Synchronizes the GPU queue and reads back the VRAM-resident CMS matrices.
    pub fn readback(&self) -> Result<Vec<f32>, CoreError> {
        let byte_size = (self.mat_len * std::mem::size_of::<f32>()) as u64;
        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident_cms_readback_encoder"),
                });
        encoder.copy_buffer_to_buffer(&self.mat_buf, 0, &self.staging_buf, 0, byte_size);
        self.backend.queue.submit(Some(encoder.finish()));

        let slice = self.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.backend.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| CoreError::Io(format!("GPU map channel failed: {e}")))?
            .map_err(|e| CoreError::Io(format!("GPU buffer map failed: {e}")))?;

        let view = slice.get_mapped_range();
        let floats: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        self.staging_buf.unmap();
        Ok(floats)
    }
}

/// VRAM-resident GPU autodiff trainer for the 2-layer residual MLP `Phi_theta`,
/// executing batched forward, analytical backpropagation, and race-free SGD updates
/// entirely on the GPU without per-step weight uploads or readbacks.
pub struct GpuTrainablePhi<'a> {
    backend: &'a WgpuBackend,
    batch_size: usize,
    dim: usize,
    in_dim: usize,
    total_params: usize,
    inputs_buf: wgpu::Buffer,
    targets_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    losses_buf: wgpu::Buffer,
    loss_staging_buf: wgpu::Buffer,
    weights_staging_buf: wgpu::Buffer,
    fwd_bind_group: wgpu::BindGroup,
    sgd_bind_group: wgpu::BindGroup,
    _params_buf: wgpu::Buffer,
    _h_cache_buf: wgpu::Buffer,
    _d_pre_h_buf: wgpu::Buffer,
    _d_pre_out_buf: wgpu::Buffer,
}

impl GpuTrainablePhi<'_> {
    /// Uploads a training batch `(inputs, targets)` into VRAM once.
    pub fn upload_batch(&self, inputs: &[f32], targets: &[f32]) -> Result<(), CoreError> {
        if inputs.len() != self.batch_size * self.in_dim || targets.len() != self.batch_size * self.dim
        {
            return Err(CoreError::DimensionMismatch {
                expected: self.batch_size * self.in_dim,
                actual: inputs.len(),
                context: "GpuTrainablePhi::upload_batch",
            });
        }
        self.backend
            .queue
            .write_buffer(&self.inputs_buf, 0, bytemuck::cast_slice(inputs));
        self.backend
            .queue
            .write_buffer(&self.targets_buf, 0, bytemuck::cast_slice(targets));
        Ok(())
    }

    /// Executes `steps` consecutive GPU forward + analytical backward + SGD weight update
    /// passes completely inside GPU VRAM with zero host round-trips between steps.
    pub fn train_steps_in_vram(&self, steps: usize) {
        if steps == 0 {
            return;
        }
        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("phi_train_steps_encoder"),
                });
        let fwd_groups = (self.batch_size as u32).div_ceil(64);
        let sgd_groups = (self.total_params as u32).div_ceil(64);

        for _ in 0..steps {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phi_fwd_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.backend.phi_forward_pipeline);
                pass.set_bind_group(0, &self.fwd_bind_group, &[]);
                pass.dispatch_workgroups(fwd_groups, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("phi_sgd_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.backend.phi_sgd_pipeline);
                pass.set_bind_group(0, &self.sgd_bind_group, &[]);
                pass.dispatch_workgroups(sgd_groups, 1, 1);
            }
        }
        self.backend.queue.submit(Some(encoder.finish()));
    }

    /// Reads back the mean MSE loss from the last executed forward pass.
    pub fn readback_mean_loss(&self) -> Result<f32, CoreError> {
        let byte_size = (self.batch_size * std::mem::size_of::<f32>()) as u64;
        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("phi_loss_readback"),
                });
        encoder.copy_buffer_to_buffer(&self.losses_buf, 0, &self.loss_staging_buf, 0, byte_size);
        self.backend.queue.submit(Some(encoder.finish()));

        let slice = self.loss_staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.backend.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| CoreError::Io(format!("GPU map channel failed: {e}")))?
            .map_err(|e| CoreError::Io(format!("GPU buffer map failed: {e}")))?;

        let view = slice.get_mapped_range();
        let losses: &[f32] = bytemuck::cast_slice(&view);
        let mean = losses.iter().copied().sum::<f32>() / (self.batch_size as f32);
        drop(view);
        self.loss_staging_buf.unmap();
        Ok(mean)
    }

    /// Reads back the trained packed weights `[w1 | b1 | w2 | b2]` from VRAM.
    pub fn readback_weights(&self) -> Result<Vec<f32>, CoreError> {
        let byte_size = (self.total_params * std::mem::size_of::<f32>()) as u64;
        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("phi_weights_readback"),
                });
        encoder.copy_buffer_to_buffer(
            &self.weights_buf,
            0,
            &self.weights_staging_buf,
            0,
            byte_size,
        );
        self.backend.queue.submit(Some(encoder.finish()));

        let slice = self.weights_staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.backend.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| CoreError::Io(format!("GPU map channel failed: {e}")))?
            .map_err(|e| CoreError::Io(format!("GPU buffer map failed: {e}")))?;

        let view = slice.get_mapped_range();
        let weights: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        self.weights_staging_buf.unmap();
        Ok(weights)
    }
}
