use burn::backend::{Autodiff, NdArray};
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use cognitive_lm::{
    ConsiderV10Config, ConsiderV10Lm, build_doc_masks, kl_anchored_polish_loss,
    load_v10_safetensors, sapo_rlvr_loss, save_v10_safetensors, sft_masked_ce_loss,
    v10_pretrain_loss,
};
use tempfile::tempdir;

type TestBackend = NdArray<f32>;
type AutoBackend = Autodiff<NdArray<f32>>;

#[test]
fn v10_presets_and_boundaries_match_specification() {
    let f = ConsiderV10Config::v10_final();
    assert_eq!(f.attn_res_boundaries(), vec![4, 7, 10]);
    assert_eq!((0..14).filter(|&l| f.is_global_layer(l)).collect::<Vec<_>>(), vec![3, 7, 11]);
    let p_final = f.estimate_text_params();
    assert!(
        (135_000_000..=150_000_000).contains(&p_final),
        "v10_final text-core expected ~140M, got {p_final}"
    );

    let s = ConsiderV10Config::v10_si1();
    assert_eq!(s.num_layers, 20);
    assert_eq!(s.d_model, 512);
    assert_eq!(s.num_heads, 8);
    assert_eq!(s.num_kv_heads, 2);
    assert_eq!(s.ffn_dim, 1408);
    assert_eq!(s.attn_res_boundaries(), vec![4, 8, 12, 16]);
    let p_si1 = s.estimate_text_params();
    assert!(
        (72_000_000..=92_000_000).contains(&p_si1),
        "v10_si1 text-core expected ~82M, got {p_si1}"
    );
}

#[test]
fn v10_safetensors_roundtrip_is_bit_exact() {
    let device = Default::default();
    let cfg = ConsiderV10Config::v10_tiny(128);
    let model = ConsiderV10Lm::<TestBackend>::new(&cfg, &device);

    let ids_raw = vec![vec![1_u32, 5, 12, 33, 1, 7, 9, 22]];
    let (g, w, dp, _) = build_doc_masks::<TestBackend>(&ids_raw, 1, cfg.sliding_window, &device);
    let inp = Tensor::<TestBackend, 2, Int>::from_ints([[1, 5, 12, 33, 1, 7, 9, 22]], &device);

    let out1 = model.forward(inp.clone(), Some(&g), Some(&w), Some(&dp), true);
    let l1: Vec<f32> = out1.logits.into_data().into_vec().unwrap();
    let m1: Vec<f32> = out1.mtp_logits.unwrap().into_data().into_vec().unwrap();

    let dir = tempdir().unwrap();
    save_v10_safetensors(&model, &cfg, dir.path()).unwrap();
    let (loaded, loaded_cfg) = load_v10_safetensors::<TestBackend>(dir.path(), &device).unwrap();
    assert_eq!(loaded_cfg, cfg);

    let out2 = loaded.forward(inp, Some(&g), Some(&w), Some(&dp), true);
    let l2: Vec<f32> = out2.logits.into_data().into_vec().unwrap();
    let m2: Vec<f32> = out2.mtp_logits.unwrap().into_data().into_vec().unwrap();

    let max_diff_l = l1.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    let max_diff_m = m1.iter().zip(m2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(max_diff_l < 1e-6, "logits roundtrip diff {max_diff_l}");
    assert!(max_diff_m < 1e-6, "mtp roundtrip diff {max_diff_m}");
}

#[test]
fn v10_pretrain_sft_sapo_and_polish_losses_backprop_cleanly() {
    let device = Default::default();
    let cfg = ConsiderV10Config::v10_tiny(128);
    let mut model = ConsiderV10Lm::<AutoBackend>::new(&cfg, &device);
    let mut optim = AdamWConfig::new().init();

    // 1. Pretrain step (CE + z-loss + MTP-KL)
    let ids_raw = vec![vec![1_u32, 10, 20, 30, 40, 1, 50, 60]];
    let (g, w, dp, doc_ids) = build_doc_masks::<AutoBackend>(&ids_raw, 1, cfg.sliding_window, &device);
    let inp = Tensor::<AutoBackend, 2, Int>::from_ints([[1, 10, 20, 30, 40, 1, 50, 60]], &device);
    let tgt = Tensor::<AutoBackend, 2, Int>::from_ints([[10, 20, 30, 40, 2, 50, 60, 2]], &device);
    let out = model.forward(inp.clone(), Some(&g), Some(&w), Some(&dp), true);
    let loss = v10_pretrain_loss(&out, tgt.clone(), &doc_ids, 1e-5, 0.25, 0.25);
    let total_val: f32 = loss.total.clone().into_scalar();
    assert!(total_val.is_finite() && total_val > 0.0);
    let grads = GradientsParams::from_grads(loss.total.backward(), &model);
    model = optim.step(1e-3, model, grads);

    // 2. Assistant-only SFT masked CE
    let mask = Tensor::<AutoBackend, 2>::from_floats([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]], &device);
    let out_sft = model.forward(inp.clone(), None, None, None, false);
    let sft_loss = sft_masked_ce_loss(out_sft.logits, tgt.clone(), mask.clone());
    let sft_val: f32 = sft_loss.clone().into_scalar();
    assert!(sft_val.is_finite() && sft_val > 0.0);
    let grads = GradientsParams::from_grads(sft_loss.backward(), &model);
    model = optim.step(1e-3, model, grads);

    // 3. SAPO + Dr. GRPO RLVR loss
    let old_lp = Tensor::<AutoBackend, 2>::from_floats([[-4.5; 8]], &device);
    let ref_lp = Tensor::<AutoBackend, 2>::from_floats([[-4.5; 8]], &device);
    let adv = Tensor::<AutoBackend, 1>::from_floats([0.5_f32], &device);
    let out_rl = model.forward(inp.clone(), None, None, None, false);
    let (rl_loss, rl_kl) = sapo_rlvr_loss(out_rl.logits, tgt.clone(), old_lp, ref_lp, adv, mask.clone(), 1.0, 1.05, 0.005);
    assert!(rl_loss.clone().into_scalar().is_finite());
    assert!(rl_kl.into_scalar() >= -1e-4);
    let grads = GradientsParams::from_grads(rl_loss.backward(), &model);
    model = optim.step(1e-4, model, grads);

    // 4. KL-anchored polish loss
    let ref_out = model.forward(inp.clone(), None, None, None, false);
    let pol_out = model.forward(inp, None, None, None, false);
    let (pol_loss, _ce, pol_kl) = kl_anchored_polish_loss(pol_out.logits, ref_out.logits, tgt, mask, 0.50);
    assert!(pol_loss.clone().into_scalar().is_finite());
    assert!(pol_kl.into_scalar().abs() < 1e-4, "identical ref KL should be ~0");
    let grads = GradientsParams::from_grads(pol_loss.backward(), &model);
    let _ = optim.step(1e-4, model, grads);
}
