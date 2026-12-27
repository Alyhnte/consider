use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use cognitive_compute::{CmsBatchParams, ComputeBackend, CpuBackend};
use cognitive_core::math::{DenseMatrix, normalize_unit};
use cognitive_core::memory::cms_matrix::CmsIntuitionMatrix;
use cognitive_core::memory::hebbian::CsrSparseGraph;

#[test]
fn cpu_backend_matches_core_reference_and_respects_huber_bound() {
    let backend = CpuBackend;
    let mut rng = ChaCha8Rng::seed_from_u64(0xC000_0001);

    // 1. Episodic cosine similarity check
    let num_slots = 32;
    let dim = 16;
    let keys: Vec<f32> = (0..(num_slots * dim))
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    let query = normalize_unit(&(0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>());
    let sims = backend
        .episodic_cosine_similarities(&keys, &query, num_slots, dim)
        .expect("episodic sims");
    assert_eq!(sims.len(), num_slots);

    // 2. CMS Huber-delta batch update parity against cognitive_core::CmsIntuitionMatrix
    let num_heads = 4;
    let head_dim = 8;
    let delta = 0.5_f32;
    let mut flat_mats = vec![0.0_f32; num_heads * head_dim * head_dim];
    let alphas = vec![1.0_f32; num_heads * head_dim];
    let betas = vec![1.0_f32; num_heads * head_dim];
    let mut k_erase = Vec::with_capacity(num_heads * head_dim);
    let mut k_write = Vec::with_capacity(num_heads * head_dim);
    let mut target_y = Vec::with_capacity(num_heads * head_dim);

    for _ in 0..num_heads {
        k_erase.extend(normalize_unit(
            &(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>(),
        ));
        k_write.extend(normalize_unit(
            &(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>(),
        ));
        // Inject extreme 10^4 outlier error
        let dir = normalize_unit(
            &(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>(),
        );
        target_y.extend(dir.into_iter().map(|v| v * 10_000.0));
    }

    let before = flat_mats.clone();
    backend
        .cms_huber_update_batch(
            &mut flat_mats,
            &alphas,
            &betas,
            &k_erase,
            &k_write,
            &target_y,
            CmsBatchParams {
                num_heads,
                head_dim,
                huber_delta: delta,
            },
        )
        .expect("cpu cms huber batch");

    for h in 0..num_heads {
        let mut ref_mat = DenseMatrix::zeros(head_dim, head_dim);
        let vo = h * head_dim;
        let mo = h * head_dim * head_dim;
        CmsIntuitionMatrix::apply_head_huber_update(
            &mut ref_mat,
            &alphas[vo..vo + head_dim],
            &betas[vo..vo + head_dim],
            &k_erase[vo..vo + head_dim],
            &k_write[vo..vo + head_dim],
            &target_y[vo..vo + head_dim],
            delta,
        )
        .expect("ref huber update");

        let mut frob_sq = 0.0_f64;
        for idx in 0..(head_dim * head_dim) {
            let diff = f64::from(flat_mats[mo + idx] - before[mo + idx]);
            frob_sq += diff * diff;
            assert!(
                (flat_mats[mo + idx] - ref_mat.as_slice()[idx]).abs() < 1e-5,
                "CPU batch vs core mismatch at head {h} idx {idx}"
            );
        }
        assert!(
            frob_sq.sqrt() <= f64::from(delta) + 1e-5,
            "Huber bound violated on head {h}: {}",
            frob_sq.sqrt()
        );
    }

    // 3. Hebbian CSR SpMV parity against CsrSparseGraph
    let mut graph = CsrSparseGraph::new(6, 0.02, 0.3, 0.0).expect("graph");
    graph.set_undirected_edge(0, 1, 0.4).unwrap();
    graph.set_undirected_edge(1, 3, 0.7).unwrap();
    graph.set_undirected_edge(2, 5, 0.9).unwrap();
    let a_ep = vec![0.5, 0.2, 0.8, 0.1, 0.0, 0.4];
    let expected = graph.normalized_matvec(&a_ep).expect("ref spmv");
    let row_ptr: Vec<u32> = graph.row_ptr().iter().map(|&v| v as u32).collect();
    let col_idx: Vec<u32> = graph.col_idx().iter().map(|&v| v as u32).collect();
    let inv_sqrt_d: Vec<f32> = graph
        .degrees_with_eps()
        .into_iter()
        .map(|d| 1.0 / d.sqrt())
        .collect();
    let got = backend
        .hebbian_csr_spmv(&row_ptr, &col_idx, graph.values(), &inv_sqrt_d, &a_ep)
        .expect("backend spmv");
    for (a, b) in expected.iter().zip(got.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn wgpu_gpu_kernels_match_cpu_on_hardware() {
    use cognitive_compute::WgpuBackend;

    let gpu = WgpuBackend::try_new().expect("WGPU adapter should initialize on RX 7900 XTX");
    let cpu = CpuBackend;
    eprintln!("Running GPU parity test on: {}", gpu.name());

    let mut rng = ChaCha8Rng::seed_from_u64(0x6900_7900);

    // 1. Episodic cosine similarities: 256 slots x 64 dim
    let num_slots = 256;
    let dim = 64;
    let keys: Vec<f32> = (0..(num_slots * dim))
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    let query = normalize_unit(&(0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>());

    let cpu_sims = cpu
        .episodic_cosine_similarities(&keys, &query, num_slots, dim)
        .expect("cpu sims");
    let gpu_sims = gpu
        .episodic_cosine_similarities(&keys, &query, num_slots, dim)
        .expect("gpu sims");
    for (i, (c, g)) in cpu_sims.iter().zip(gpu_sims.iter()).enumerate() {
        assert!(
            (c - g).abs() < 1e-4,
            "GPU vs CPU episodic sim mismatch at slot {i}: cpu={c}, gpu={g}"
        );
    }

    // 2. Fused CMS Huber-delta + RWKV-7 kernel: 16 heads x 16 head_dim (with 10^4 outlier!)
    let num_heads = 16;
    let head_dim = 16;
    let huber_delta = 0.5_f32;
    let mut cpu_mats: Vec<f32> = (0..(num_heads * head_dim * head_dim))
        .map(|_| rng.gen_range(-0.2..0.2))
        .collect();
    let mut gpu_mats = cpu_mats.clone();

    let alphas = vec![0.95_f32; num_heads * head_dim];
    let betas = vec![0.4_f32; num_heads * head_dim];
    let mut k_erase = Vec::with_capacity(num_heads * head_dim);
    let mut k_write = Vec::with_capacity(num_heads * head_dim);
    let mut target_y = Vec::with_capacity(num_heads * head_dim);

    for h in 0..num_heads {
        k_erase.extend(normalize_unit(
            &(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>(),
        ));
        k_write.extend(normalize_unit(
            &(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>(),
        ));
        let scale = if h % 2 == 0 { 10_000.0 } else { 0.3 };
        let dir = normalize_unit(
            &(0..head_dim).map(|_| rng.gen_range(-1.0..1.0)).collect::<Vec<_>>(),
        );
        target_y.extend(dir.into_iter().map(|v| v * scale));
    }

    let params = CmsBatchParams {
        num_heads,
        head_dim,
        huber_delta,
    };
    cpu.cms_huber_update_batch(
        &mut cpu_mats,
        &alphas,
        &betas,
        &k_erase,
        &k_write,
        &target_y,
        params,
    )
    .expect("cpu cms");
    gpu.cms_huber_update_batch(
        &mut gpu_mats,
        &alphas,
        &betas,
        &k_erase,
        &k_write,
        &target_y,
        params,
    )
    .expect("gpu cms");

    let mut max_diff = 0.0_f32;
    for (i, (c, g)) in cpu_mats.iter().zip(gpu_mats.iter()).enumerate() {
        let d = (c - g).abs();
        max_diff = max_diff.max(d);
        assert!(
            d < 1e-4,
            "GPU vs CPU CMS Huber mismatch at idx {i}: cpu={c}, gpu={g}"
        );
    }
    eprintln!("GPU vs CPU max abs diff across 4096 CMS entries: {max_diff:.2e}");

    // 3. GPU Hebbian CSR SpMV shader parity against CPU on 128-node sparse graph
    let n_nodes = 128;
    let mut graph = CsrSparseGraph::new(n_nodes, 0.02, 0.3, 0.0).expect("graph");
    for i in 0..n_nodes {
        for step in [1_usize, 5, 13, 29] {
            let j = (i + step) % n_nodes;
            if i != j {
                let w = rng.gen_range(0.05..0.95);
                graph.set_undirected_edge(i, j, w).expect("edge");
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
    let gpu_spmv = gpu
        .hebbian_csr_spmv(&row_ptr, &col_idx, graph.values(), &inv_sqrt_d, &a_ep)
        .expect("gpu spmv");
    let mut max_spmv_diff = 0.0_f32;
    for (i, (c, g)) in cpu_spmv.iter().zip(gpu_spmv.iter()).enumerate() {
        let d = (c - g).abs();
        max_spmv_diff = max_spmv_diff.max(d);
        assert!(
            d < 1e-4,
            "GPU vs CPU Hebbian SpMV mismatch at node {i}: cpu={c}, gpu={g}"
        );
    }
    eprintln!("GPU vs CPU Hebbian CSR SpMV max abs diff: {max_spmv_diff:.2e}");

    // 4. VRAM-resident GpuCmsState multi-tick parity against CPU
    let init_mats: Vec<f32> = (0..(num_heads * head_dim * head_dim))
        .map(|_| rng.gen_range(-0.15..0.15))
        .collect();
    let mut cpu_multi = init_mats.clone();
    let resident_cms = gpu
        .create_resident_cms_state(&init_mats, params)
        .expect("resident cms");

    for _tick in 0..5 {
        cpu.cms_huber_update_batch(
            &mut cpu_multi,
            &alphas,
            &betas,
            &k_erase,
            &k_write,
            &target_y,
            params,
        )
        .expect("cpu multi");
        resident_cms
            .update_step(&alphas, &betas, &k_erase, &k_write, &target_y)
            .expect("gpu resident step");
    }
    let gpu_multi = resident_cms.readback().expect("gpu resident readback");
    let mut max_res_diff = 0.0_f32;
    for (i, (c, g)) in cpu_multi.iter().zip(gpu_multi.iter()).enumerate() {
        let d = (c - g).abs();
        max_res_diff = max_res_diff.max(d);
        assert!(
            d < 1e-4,
            "VRAM-resident GpuCmsState mismatch at idx {i}: cpu={c}, gpu={g}"
        );
    }
    eprintln!("GPU VRAM-resident 5-tick GpuCmsState max abs diff: {max_res_diff:.2e}");
}
