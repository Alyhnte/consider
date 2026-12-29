use burn::backend::NdArray;
use burn::prelude::*;
use cognitive_infer::ConsiderV10Engine;
use cognitive_lm::{ConsiderV10Config, ConsiderV10Lm, save_v10_safetensors};
use tempfile::tempdir;

type TestBackend = NdArray<f32>;

#[test]
fn v10_engine_kv_cache_matches_burn_full_forward_and_mtp_is_lossless() {
    let device = Default::default();
    let cfg = ConsiderV10Config::v10_tiny(128);
    let model = ConsiderV10Lm::<TestBackend>::new(&cfg, &device);

    let dir = tempdir().unwrap();
    save_v10_safetensors(&model, &cfg, dir.path()).unwrap();
    let engine = ConsiderV10Engine::load(dir.path()).unwrap();

    // Compare full Burn forward vs incremental Pure-Rust KV-cache step_token across all positions
    let prompt: Vec<u32> = vec![1, 7, 19, 42, 3, 88, 12, 55, 9, 27];
    let inp_i64: Vec<i64> = prompt.iter().map(|&x| x as i64).collect();
    let inp = Tensor::<TestBackend, 1, Int>::from_ints(inp_i64.as_slice(), &device)
        .reshape([1, prompt.len()]);
    let full_out = model.forward(inp, None, None, None, false);
    let full_logits: Vec<f32> = full_out.logits.into_data().into_vec().unwrap();

    let mut cache = engine.new_cache();
    let mut max_diff = 0.0_f32;
    for (t, &tok) in prompt.iter().enumerate() {
        let step = engine.step_token(tok, &mut cache);
        let burn_slice = &full_logits[t * cfg.vocab_size..(t + 1) * cfg.vocab_size];
        for (a, b) in step.logits.iter().zip(burn_slice.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    assert!(
        max_diff < 1e-4,
        "KV-cache vs Burn full forward max_diff={max_diff} (expected < 1e-4)"
    );

    // Verify 100%-lossless Greedy MTP Self-Speculative Decoding vs standard greedy KV-cache
    let greedy = engine.generate_greedy(&prompt, 16, 2);
    let (mtp_gen, _acc, total_drafts) = engine.generate_greedy_mtp(&prompt, 16, 2);
    assert!(total_drafts > 0);
    assert_eq!(greedy, mtp_gen, "MTP speculative decoding must be 100% lossless vs greedy");

    // Verify RLVR rollout sampling produces finite logprobs
    let (comp, lps) = engine.sample_rollout(&prompt, 12, 2, 0.85, 1337);
    assert!(!comp.is_empty());
    assert_eq!(comp.len(), lps.len());
    assert!(lps.iter().all(|&x| x.is_finite() && x <= 1e-5));
}
