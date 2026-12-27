//! Heavy GPU scale & stress benchmark for `cognitive-compute` (RX 7900 XTX Vulkan/WGSL vs CPU).

#[cfg(feature = "gpu")]
#[test]
fn stress_gpu_heavy_scale_4096_slots_and_64_heads() {
    use std::time::Instant;

    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use cognitive_compute::{CmsBatchParams, ComputeBackend, CpuBackend, WgpuBackend};
    use cognitive_core::math::normalize_unit;

    let gpu = WgpuBackend::try_new().expect("WGPU adapter");
    let cpu = CpuBackend;
    let mut rng = ChaCha8Rng::seed_from_u64(0x7900_AAAA);

    // 1. Heavy episodic similarity: 4096 slots x 256 dim (1,048,576 floats = 4 MB keys)
    let num_slots = 4096;
    let dim = 256;
    let keys: Vec<f32> = (0..(num_slots * dim))
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    let query = normalize_unit(&(0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>());

    let t_cpu = Instant::now();
    let cpu_sims = cpu
        .episodic_cosine_similarities(&keys, &query, num_slots, dim)
        .expect("cpu heavy sims");
    let cpu_sim_us = t_cpu.elapsed().as_micros();

    let gpu_sims = gpu
        .episodic_cosine_similarities(&keys, &query, num_slots, dim)
        .expect("gpu heavy sims");

    // Resident VRAM path: upload 4 MB key table ONCE, then run 50 queries with zero reallocations.
    let resident = gpu
        .create_resident_episodic_table(&keys, num_slots, dim)
        .expect("resident table");
    let _warm = resident.query_similarities(&query).expect("warmup");
    let t_res = Instant::now();
    let mut last_res = Vec::new();
    for _ in 0..50 {
        last_res = resident.query_similarities(&query).expect("resident query");
    }
    let gpu_res_mean_us = t_res.elapsed().as_micros() / 50;

    let mut max_sim_diff = 0.0_f32;
    for (c, (g, r)) in cpu_sims
        .iter()
        .zip(gpu_sims.iter().zip(last_res.iter()))
    {
        max_sim_diff = max_sim_diff.max((c - g).abs()).max((c - r).abs());
    }
    assert!(max_sim_diff < 1e-4, "heavy GPU episodic sim diff {max_sim_diff}");

    // 2. Heavy fused CMS Huber-delta batch: 64 heads x 32 head_dim (65,536 matrix entries) with 1e6 outliers!
    let num_heads = 64;
    let head_dim = 32;
    let mut cpu_mats: Vec<f32> = (0..(num_heads * head_dim * head_dim))
        .map(|_| rng.gen_range(-0.2..0.2))
        .collect();
    let mut gpu_mats = cpu_mats.clone();
    let alphas = vec![0.96_f32; num_heads * head_dim];
    let betas = vec![0.35_f32; num_heads * head_dim];
    let mut ke = Vec::with_capacity(num_heads * head_dim);
    let mut kw = Vec::with_capacity(num_heads * head_dim);
    let mut ty = Vec::with_capacity(num_heads * head_dim);

    for h in 0..num_heads {
        ke.extend(normalize_unit(&(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>()));
        kw.extend(normalize_unit(&(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>()));
        let scale = if h % 3 == 0 { 1_000_000.0 } else { 0.5 };
        ty.extend(
            normalize_unit(&(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>())
                .into_iter()
                .map(|v| v * scale),
        );
    }
    let params = CmsBatchParams {
        num_heads,
        head_dim,
        huber_delta: 0.5,
    };

    cpu.cms_huber_update_batch(&mut cpu_mats, &alphas, &betas, &ke, &kw, &ty, params)
        .expect("cpu heavy cms");

    let t_gpu_c = Instant::now();
    gpu.cms_huber_update_batch(&mut gpu_mats, &alphas, &betas, &ke, &kw, &ty, params)
        .expect("gpu heavy cms");
    let gpu_cms_us = t_gpu_c.elapsed().as_micros();

    // VRAM-resident GpuCmsState: upload 64x32x32 matrices ONCE, run 50 ticks in-place in VRAM!
    let mut cpu_multi_mats: Vec<f32> = (0..(num_heads * head_dim * head_dim))
        .map(|_| rng.gen_range(-0.2..0.2))
        .collect();
    let resident_cms = gpu
        .create_resident_cms_state(&cpu_multi_mats, params)
        .expect("resident cms");
    let t_cpu_50 = Instant::now();
    for _ in 0..50 {
        cpu.cms_huber_update_batch(&mut cpu_multi_mats, &alphas, &betas, &ke, &kw, &ty, params)
            .expect("cpu 50");
    }
    let cpu_cms_50_mean_us = t_cpu_50.elapsed().as_micros() / 50;

    let t_gpu_50 = Instant::now();
    for _ in 0..50 {
        resident_cms
            .update_step(&alphas, &betas, &ke, &kw, &ty)
            .expect("gpu resident 50");
    }
    let gpu_multi_mats = resident_cms.readback().expect("resident readback");
    let gpu_cms_50_mean_us = t_gpu_50.elapsed().as_micros() / 50;

    let mut max_cms_diff = 0.0_f32;
    for (c, g) in cpu_mats.iter().zip(gpu_mats.iter()) {
        assert!(g.is_finite(), "GPU produced NaN/Inf under 1e6 outlier!");
        max_cms_diff = max_cms_diff.max((c - g).abs());
    }
    for (c, g) in cpu_multi_mats.iter().zip(gpu_multi_mats.iter()) {
        assert!(g.is_finite(), "Resident GPU CMS produced NaN/Inf!");
        max_cms_diff = max_cms_diff.max((c - g).abs());
    }
    assert!(max_cms_diff < 1e-4, "heavy GPU CMS diff {max_cms_diff}");

    // 3. Heavy GPU Hebbian CSR SpMV: 2048 nodes (~16k sparse edges)
    use cognitive_core::memory::hebbian::CsrSparseGraph;
    let n_nodes = 2048;
    let mut graph = CsrSparseGraph::new(n_nodes, 0.02, 0.3, 0.0).expect("heavy graph");
    for i in 0..n_nodes {
        for hop in [1_usize, 7, 31, 127] {
            let j = (i + hop) % n_nodes;
            if i != j {
                graph.set_undirected_edge(i, j, 0.5).expect("edge");
            }
        }
    }
    let a_ep: Vec<f32> = (0..n_nodes).map(|_| rng.gen_range(0.0..1.0)).collect();
    let row_ptr: Vec<u32> = graph.row_ptr().iter().map(|&v| v as u32).collect();
    let col_idx: Vec<u32> = graph.col_idx().iter().map(|&v| v as u32).collect();
    let inv_sqrt_d: Vec<f32> = graph
        .degrees_with_eps()
        .into_iter()
        .map(|d| 1.0 / d.sqrt())
        .collect();
    let cpu_spmv = cpu
        .hebbian_csr_spmv(&row_ptr, &col_idx, graph.values(), &inv_sqrt_d, &a_ep)
        .expect("cpu spmv");
    let t_spmv = Instant::now();
    let gpu_spmv = gpu
        .hebbian_csr_spmv(&row_ptr, &col_idx, graph.values(), &inv_sqrt_d, &a_ep)
        .expect("gpu spmv");
    let gpu_spmv_us = t_spmv.elapsed().as_micros();
    let mut max_spmv_diff = 0.0_f32;
    for (c, g) in cpu_spmv.iter().zip(gpu_spmv.iter()) {
        max_spmv_diff = max_spmv_diff.max((c - g).abs());
    }
    assert!(max_spmv_diff < 1e-4, "heavy GPU SpMV diff {max_spmv_diff}");

    eprintln!(
        "[RUST GPU HEAVY on {}] 4096x256 sims: cpu={cpu_sim_us}us gpu_res_mean={gpu_res_mean_us}us | 64x32x32 CMS (1e6 outliers): cpu_50_mean={cpu_cms_50_mean_us}us gpu_cold={gpu_cms_us}us gpu_res_50_mean={gpu_cms_50_mean_us}us max_diff={max_cms_diff:.2e} | 2048-node Hebbian SpMV: gpu={gpu_spmv_us}us max_diff={max_spmv_diff:.2e}",
        gpu.name()
    );
}
