//! Pure-Rust `consider v10-final` + **Superintelligence-1** 4-Stage Reasoning Training & Inference CLI:
//! 1. `train-v10`        — Pretraining (`v10-final` 163M / `v10-si1` 78M / `v10-nano` / `v10-tiny`) with
//!                         NorMuon (`Polar Switch PS2-55` or `Polar Express`) + CWD + WSD (`linear`/`1-sqrt`) + MTP-KL
//! 2. `train-sft-v10`    — Effort-bucketed `<think>...</think>` SFT (length-sorted microbatching, zero WD, assistant-only mask)
//! 3. `train-rlvr-v10`   — Budget-aware `SAPO` + `Dr. GRPO` verifiable reasoning RL (strict accuracy dynamic sampling + KL anchor)
//! 4. `train-polish-v10` — KL-anchored multi-turn chat & reasoning polish (`kl_coef = 0.50`, greeting-leak filter)
//! 5. `infer-v10`        — Pure-Rust KV-cache + Lossless Greedy MTP Self-Speculative inference (`Reasoning effort: ...`)
//! 6. `parity-v10`       — Exact FP32 logit parity dump for cross-checking Pure Rust vs PyTorch checkpoints

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::{AutodiffModule, Param, ParamId};
use burn::nn::Linear;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::ElementConversion;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use cognitive_core::CoreError;
use cognitive_infer::ConsiderV10Engine;
use cognitive_lm::{
    ConsiderV10Config, ConsiderV10Lm, build_doc_masks, kl_anchored_polish_loss,
    load_v10_safetensors, sapo_rlvr_loss, save_v10_safetensors, sft_masked_ce_loss,
    v10_pretrain_loss,
};
use cognitive_tokenizer::{MorphBpeTokenizer, SpecialTokens, Tokenizer};

use crate::optim_v10::{BurnNorMuonState, LrSchedule, MuonOrtho, normuon_step_burn_2d};
use crate::reasoning::{
    MaskedExample, ReasoningEffort, build_effort_reply, dr_grpo_dynamic_advantages,
    extract_answer, has_greeting_leak, score_completion, sort_by_length, strip_think_block,
};
use crate::{ActiveBackend, TrainBackend, active_backend_name, data, flag_val};

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// Applies 100% GPU-native `NorMuon + Polar Switch (PS2-55) / Polar Express + Cautious Weight Decay`
/// to a single 2D Burn `Linear` weight in place, removing its gradient from `grads` so `AdamW`
/// updates ONLY the remaining non-matrix parameters (embeddings, norms, biases, scalars).
#[allow(clippy::too_many_arguments)]
fn apply_normuon_linear(
    lin: &mut Linear<TrainBackend>,
    grads: &mut GradientsParams,
    states: &mut HashMap<ParamId, BurnNorMuonState<ActiveBackend>>,
    lr: f32,
    wd: f32,
    ortho: MuonOrtho,
    device: &<TrainBackend as Backend>::Device,
) {
    let pid = lin.weight.id;
    let Some(g_inner) = grads.remove::<ActiveBackend, 2>(pid) else {
        return;
    };
    let [rows, cols] = g_inner.dims();
    let p_inner = lin.weight.val().inner();
    let st = states
        .entry(pid)
        .or_insert_with(|| BurnNorMuonState::new(rows, cols, device));
    let updated_inner = normuon_step_burn_2d(
        p_inner, g_inner, st, lr, 0.95, 0.95, wd, true, ortho,
    );
    let updated = Tensor::<TrainBackend, 2>::from_inner(updated_inner).require_grad();
    lin.weight = Param::initialized(pid, updated);
}

/// Runs one hybrid `NorMuon (2D matrices) + AdamW (embeddings/norms/scalars)` step on `ConsiderV10Lm`.
#[allow(clippy::too_many_arguments)]
fn step_v10_normuon_hybrid(
    mut model: ConsiderV10Lm<TrainBackend>,
    mut grads: GradientsParams,
    muon_states: &mut HashMap<ParamId, BurnNorMuonState<ActiveBackend>>,
    adam: &mut impl Optimizer<ConsiderV10Lm<TrainBackend>, TrainBackend>,
    adam_lr: f64,
    muon_lr: f32,
    muon_wd: f32,
    use_normuon: bool,
    ortho: MuonOrtho,
    device: &<TrainBackend as Backend>::Device,
) -> ConsiderV10Lm<TrainBackend> {
    if use_normuon {
        for blk in &mut model.blocks {
            apply_normuon_linear(&mut blk.w_q, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut blk.w_k, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut blk.w_v, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut blk.w_o, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            if let Some(gate) = &mut blk.attn_gate {
                apply_normuon_linear(gate, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            }
            if let Some(rd) = &mut blk.reslorb_down {
                apply_normuon_linear(rd, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            }
            if let Some(ru) = &mut blk.reslorb_up {
                apply_normuon_linear(ru, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            }
            apply_normuon_linear(&mut blk.ffn_gate, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut blk.ffn_up, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut blk.ffn_down, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
        }
        if let Some(mh) = &mut model.mtp_head {
            apply_normuon_linear(&mut mh.proj, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut mh.gate, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut mh.up, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
            apply_normuon_linear(&mut mh.down, &mut grads, muon_states, muon_lr, muon_wd, ortho, device);
        }
    }
    adam.step(adam_lr, model, grads)
}

fn load_u32_tokbin(path: &str, max_tokens: usize) -> Result<Vec<u32>, CoreError> {
    let bytes = fs::read(path)
        .map_err(|e| CoreError::Io(format!("read token cache `{path}` failed: {e}")))?;
    let total = bytes.len() / 4;
    let take = if max_tokens > 0 { total.min(max_tokens) } else { total };
    let mut out = Vec::with_capacity(take);
    for chunk in bytes[..take * 4].chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn make_int_2d<B: Backend>(rows: &[Vec<u32>], device: &B::Device) -> Tensor<B, 2, Int> {
    let b = rows.len();
    let t = rows[0].len();
    let flat: Vec<i64> = rows.iter().flat_map(|r| r.iter().map(|&x| x as i64)).collect();
    Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device).reshape([b, t])
}

/// Stage 1: Native Rust `train-v10` Pretraining (`NorMuon PS2-55` + `WSD-Linear` + `MTP-KL`).
pub fn cmd_train_v10(args: &[String]) -> Result<(), CoreError> {
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("missing --out-dir <dir>".into()))?;
    let tok_path = flag_val(args, "--tokenizer")
        .ok_or_else(|| CoreError::InvalidConfig("missing --tokenizer <tok.json>".into()))?;
    let preset = flag_val(args, "--preset").unwrap_or_else(|| "v10-si1".into());
    let steps: usize = flag_val(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(50);
    let batch_size: usize = flag_val(args, "--batch-size").and_then(|s| s.parse().ok()).unwrap_or(2).max(1);
    let seq_len: usize = flag_val(args, "--seq-len").and_then(|s| s.parse().ok()).unwrap_or(128).max(8);
    let lr: f64 = flag_val(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(6e-4);
    let muon_lr_mult: f64 = flag_val(args, "--muon-lr-mult").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let muon_wd: f32 = flag_val(args, "--muon-wd").and_then(|s| s.parse().ok()).unwrap_or(0.1);
    let z_loss: f32 = flag_val(args, "--z-loss").and_then(|s| s.parse().ok()).unwrap_or(1e-5);
    let mtp_w: f32 = flag_val(args, "--mtp-weight").and_then(|s| s.parse().ok()).unwrap_or(0.25);
    let mtp_kl_w: f32 = flag_val(args, "--mtp-kl-weight").and_then(|s| s.parse().ok()).unwrap_or(0.25);
    let warmup: usize = flag_val(args, "--warmup-steps").and_then(|s| s.parse().ok()).unwrap_or((steps / 10).max(2));
    let log_every: usize = flag_val(args, "--log-every").and_then(|s| s.parse().ok()).unwrap_or(10).max(1);
    let seed: u64 = flag_val(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
    let schedule = LrSchedule::from_str_loose(&flag_val(args, "--schedule").unwrap_or_else(|| "wsd_linear".into()));
    let ortho = match flag_val(args, "--ortho").as_deref() {
        Some("polar_express") => MuonOrtho::PolarExpress,
        _ => MuonOrtho::PolarSwitchPs255,
    };
    let use_normuon = flag_val(args, "--optimizer").as_deref() != Some("adamw");

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let device: <TrainBackend as Backend>::Device = Default::default();

    let (mut model, cfg) = if let Some(resume_dir) = flag_val(args, "--resume") {
        let (m, c) = load_v10_safetensors::<TrainBackend>(&resume_dir, &device)?;
        println!("[train-v10] Resumed checkpoint from `{resume_dir}`");
        (m, c)
    } else {
        let mut c = match preset.as_str() {
            "v10-final" => ConsiderV10Config::v10_final(),
            "v10-si1" => ConsiderV10Config::v10_si1(),
            "v10-nano" => ConsiderV10Config::v10_nano(tok.vocab_size()),
            _ => ConsiderV10Config::v10_tiny(tok.vocab_size()),
        };
        c.vocab_size = tok.vocab_size();
        (ConsiderV10Lm::<TrainBackend>::new(&c, &device), c)
    };

    // Load token stream from either `--token-cache <.tokbin>` or `--data <.txt/.jsonl>`
    let stream: Vec<u32> = if let Some(cache_path) = flag_val(args, "--token-cache") {
        let need = (steps * batch_size * (seq_len + 1) * 4).max(200_000);
        load_u32_tokbin(&cache_path, need)?
    } else if let Some(data_path) = flag_val(args, "--data") {
        let docs = data::load_text_corpus(&data_path)?;
        let mut buf = Vec::new();
        for doc in docs {
            buf.push(SpecialTokens::BOS);
            buf.extend(tok.encode(&doc));
            buf.push(SpecialTokens::EOS);
        }
        buf
    } else {
        return Err(CoreError::InvalidConfig("train-v10 requires --token-cache or --data".into()));
    };

    let chunk_stride = seq_len + 1;
    let num_chunks = stream.len() / chunk_stride;
    if num_chunks < batch_size {
        return Err(CoreError::InvalidData(format!(
            "corpus too short ({} tokens -> {} chunks, need >= {batch_size})",
            stream.len(),
            num_chunks
        )));
    }
    let mut chunk_order: Vec<usize> = (0..num_chunks).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    chunk_order.shuffle(&mut rng);

    let mut adam = AdamWConfig::new()
        .with_weight_decay(0.01)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
    let mut muon_states: HashMap<ParamId, BurnNorMuonState<ActiveBackend>> = HashMap::new();

    println!(
        "[train-v10] backend={} | preset={preset} | est_params={:.2}M (L={}, d={}, H={}, kv={}, ffn={}, V0={}, MTP={}) | opt={}({ortho:?}) sched={schedule:?}",
        active_backend_name(),
        cfg.estimate_text_params() as f64 / 1e6,
        cfg.num_layers,
        cfg.d_model,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.ffn_dim,
        cfg.use_value_residual,
        cfg.use_mtp,
        if use_normuon { "normuon+adamw" } else { "adamw" },
    );

    let t0 = Instant::now();
    let mut last_ce = 0.0_f32;
    let mut cursor = 0_usize;

    for step in 0..steps {
        let mult = schedule.multiplier(step, steps, warmup, 0.05, 0.20);
        let cur_lr = lr * mult;
        let cur_muon_lr = (lr * muon_lr_mult * mult) as f32;

        let mut in_rows = Vec::with_capacity(batch_size);
        let mut tgt_rows = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let cid = chunk_order[cursor % num_chunks];
            cursor += 1;
            let off = cid * chunk_stride;
            in_rows.push(stream[off..off + seq_len].to_vec());
            tgt_rows.push(stream[off + 1..off + 1 + seq_len].to_vec());
        }

        let (g_mask, w_mask, doc_pos, doc_ids) =
            build_doc_masks::<TrainBackend>(&in_rows, SpecialTokens::BOS, cfg.sliding_window, &device);
        let inp_t = make_int_2d::<TrainBackend>(&in_rows, &device);
        let tgt_t = make_int_2d::<TrainBackend>(&tgt_rows, &device);

        let out = model.forward(inp_t, Some(&g_mask), Some(&w_mask), Some(&doc_pos), cfg.use_mtp);
        let loss = v10_pretrain_loss(&out, tgt_t, &doc_ids, z_loss, mtp_w, mtp_kl_w);

        let ce_val = loss.ce.into_scalar().elem::<f32>();
        let mtp_val = loss.mtp.into_scalar().elem::<f32>();
        last_ce = ce_val;

        let grads = GradientsParams::from_grads(loss.total.backward(), &model);
        model = step_v10_normuon_hybrid(
            model,
            grads,
            &mut muon_states,
            &mut adam,
            cur_lr,
            cur_muon_lr,
            muon_wd,
            use_normuon,
            ortho,
            &device,
        );

        if step == 0 || (step + 1) % log_every == 0 || step + 1 == steps {
            let tok_s = ((step + 1) * batch_size * seq_len) as f32 / t0.elapsed().as_secs_f32().max(1e-4);
            println!(
                "[train-v10] step {}/{steps} ce={ce_val:.4} ppl={:.2} mtp={mtp_val:.4} lr={cur_lr:.2e} | {tok_s:.0} tok/s",
                step + 1,
                ce_val.min(18.0).exp(),
            );
        }
    }

    save_v10_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!(
        "[train-v10] Saved Pure-Rust SafeTensors checkpoint -> `{out_dir}` (final_ce={last_ce:.4}, elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Builds tokenized `MaskedExample`s for Effort-Bucketed `<think>` SFT (from JSONL or built-in reasoning set).
fn load_sft_examples(
    data_path: Option<&str>,
    tok: &MorphBpeTokenizer,
    max_seq_len: usize,
) -> Result<Vec<MaskedExample>, CoreError> {
    let mut raw_items: Vec<(String, String, String, ReasoningEffort)> = Vec::new();
    if let Some(path) = data_path {
        let content = fs::read_to_string(path)
            .map_err(|e| CoreError::Io(format!("read sft data `{path}` failed: {e}")))?;
        for line in content.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| CoreError::InvalidData(format!("invalid sft jsonl: {e}")))?;
            let q = v
                .get("question")
                .or_else(|| v.get("prompt"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let raw_ans = v.get("answer").and_then(|x| x.as_str()).unwrap_or("").trim();
            if q.is_empty() || raw_ans.is_empty() {
                continue;
            }
            let effort = v
                .get("effort")
                .and_then(|x| x.as_str())
                .map(ReasoningEffort::from_str_loose)
                .unwrap_or(ReasoningEffort::Low);
            let think = v
                .get("think")
                .and_then(|x| x.as_str())
                .map(ToString::to_string)
                .unwrap_or_else(|| {
                    if let Some((cot, _)) = raw_ans.split_once("####") {
                        cot.trim().to_string()
                    } else {
                        String::new()
                    }
                });
            let final_ans = extract_answer(raw_ans)
                .map(|a| format!("\\boxed{{{a}}}"))
                .unwrap_or_else(|| raw_ans.to_string());
            raw_items.push((q, think, final_ans, effort));
        }
    } else {
        // Built-in multi-effort verifiable reasoning seed corpus
        for (q, th, ans, eff) in [
            ("Compute 12 + 15.", "12 + 15 = 27.", "\\boxed{27}", ReasoningEffort::Low),
            ("Compute 8 * 7.", "8 times 7 equals 56.", "\\boxed{56}", ReasoningEffort::None),
            ("Solve 3x + 4 = 19 for x.", "3x = 19 - 4 = 15, so x = 15 / 3 = 5.", "\\boxed{5}", ReasoningEffort::Medium),
            ("A train moves at 60 km/h for 3 hours. Total distance?", "Distance = speed * time = 60 * 3 = 180 km.", "\\boxed{180}", ReasoningEffort::Low),
            ("What is 2^5 + 3^2?", "2^5 = 32 and 3^2 = 9. 32 + 9 = 41.", "\\boxed{41}", ReasoningEffort::Medium),
            ("If a rectangle has sides 9 and 4, what is its area?", "Area = 9 * 4 = 36.", "\\boxed{36}", ReasoningEffort::Low),
            ("Find 144 / 12.", "144 divided by 12 is 12.", "\\boxed{12}", ReasoningEffort::None),
            ("Solve 2x - 6 = 14 for x.", "2x = 20, therefore x = 10.", "\\boxed{10}", ReasoningEffort::High),
        ] {
            raw_items.push((q.into(), th.into(), ans.into(), eff));
        }
    }

    let mut out = Vec::with_capacity(raw_items.len());
    for (q, think, ans, effort) in raw_items {
        let prompt_str = format!(
            "System: {}\nUser: {}\nAssistant: ",
            effort.system_prompt(),
            q
        );
        let reply_str = build_effort_reply(&think, &ans, effort);
        let mut p_ids = vec![SpecialTokens::BOS];
        p_ids.extend(tok.encode(&prompt_str));
        let mut r_ids = tok.encode(&reply_str);
        r_ids.push(SpecialTokens::EOS);

        let mut full = p_ids.clone();
        full.extend_from_slice(&r_ids);
        if full.len() > max_seq_len + 1 {
            full.truncate(max_seq_len + 1);
        }
        if full.len() < 4 || p_ids.len() >= full.len() {
            continue;
        }
        let inp = full[..full.len() - 1].to_vec();
        let tgt = full[1..].to_vec();
        let mut mask = vec![0.0_f32; inp.len()];
        let asst_start = p_ids.len().saturating_sub(1);
        for m in &mut mask[asst_start..] {
            *m = 1.0;
        }
        out.push(MaskedExample {
            input_ids: inp,
            target_ids: tgt,
            loss_mask: mask,
            effort,
        });
    }
    sort_by_length(&mut out);
    Ok(out)
}

fn pad_masked_batch<B: Backend>(
    batch: &[&MaskedExample],
    device: &B::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>, Tensor<B, 2>) {
    let b = batch.len();
    let max_t = batch.iter().map(|x| x.input_ids.len()).max().unwrap_or(1);
    let mut in_flat = vec![0_i64; b * max_t];
    let mut tg_flat = vec![0_i64; b * max_t];
    let mut m_flat = vec![0.0_f32; b * max_t];
    for (bi, ex) in batch.iter().enumerate() {
        for ti in 0..ex.input_ids.len() {
            in_flat[bi * max_t + ti] = ex.input_ids[ti] as i64;
            tg_flat[bi * max_t + ti] = ex.target_ids[ti] as i64;
            m_flat[bi * max_t + ti] = ex.loss_mask[ti];
        }
    }
    (
        Tensor::<B, 1, Int>::from_ints(in_flat.as_slice(), device).reshape([b, max_t]),
        Tensor::<B, 1, Int>::from_ints(tg_flat.as_slice(), device).reshape([b, max_t]),
        Tensor::<B, 1>::from_floats(m_flat.as_slice(), device).reshape([b, max_t]),
    )
}

/// Stage 2: Effort-Bucketed `<think>` SFT (`sft.py` ported to Rust: length-sorted, zero WD, assistant-only mask).
pub fn cmd_train_sft_v10(args: &[String]) -> Result<(), CoreError> {
    let resume_dir = flag_val(args, "--resume")
        .ok_or_else(|| CoreError::InvalidConfig("train-sft-v10 requires --resume <dir>".into()))?;
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("train-sft-v10 requires --out-dir <dir>".into()))?;
    let tok_path = flag_val(args, "--tokenizer")
        .ok_or_else(|| CoreError::InvalidConfig("train-sft-v10 requires --tokenizer <tok.json>".into()))?;
    let data_path = flag_val(args, "--data");
    let steps: usize = flag_val(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(20);
    let batch_size: usize = flag_val(args, "--batch-size").and_then(|s| s.parse().ok()).unwrap_or(2).max(1);
    let lr: f64 = flag_val(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(2e-4);
    let max_seq_len: usize = flag_val(args, "--max-seq-len").and_then(|s| s.parse().ok()).unwrap_or(256);

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let device: <TrainBackend as Backend>::Device = Default::default();
    let (mut model, cfg) = load_v10_safetensors::<TrainBackend>(&resume_dir, &device)?;
    let examples = load_sft_examples(data_path.as_deref(), &tok, max_seq_len)?;
    if examples.is_empty() {
        return Err(CoreError::InvalidData("no valid SFT examples loaded".into()));
    }

    // Zero weight decay for SFT (exact Superintelligence-1 `sft.py` recipe!)
    let mut adam = AdamWConfig::new()
        .with_weight_decay(0.0)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    println!(
        "[train-sft-v10] Loaded {} length-sorted effort-bucketed examples | zero-WD assistant-only SFT for {steps} steps",
        examples.len()
    );
    let t0 = Instant::now();
    let mut last_loss = 0.0_f32;
    let n_ex = examples.len();
    for step in 0..steps {
        let mult = LrSchedule::Cosine.multiplier(step, steps, (steps / 10).max(1), 0.05, 0.2);
        let cur_lr = lr * mult;
        let base = (step * batch_size) % n_ex;
        let batch: Vec<&MaskedExample> = (0..batch_size).map(|i| &examples[(base + i) % n_ex]).collect();
        let (inp, tgt, mask) = pad_masked_batch::<TrainBackend>(&batch, &device);
        let out = model.forward(inp, None, None, None, false);
        let loss = sft_masked_ce_loss(out.logits, tgt, mask);
        last_loss = loss.clone().into_scalar().elem::<f32>();
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = adam.step(cur_lr, model, grads);
        if step == 0 || (step + 1) % 5 == 0 || step + 1 == steps {
            println!("[train-sft-v10] step {}/{steps} sft_ce={last_loss:.4} lr={cur_lr:.2e}", step + 1);
        }
    }
    save_v10_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!(
        "[train-sft-v10] Saved SFT checkpoint -> `{out_dir}` (final_ce={last_loss:.4}, elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Stage 3: Budget-Aware `SAPO` + `Dr. GRPO` Verifiable Reasoning RL (`grpo.py` / `grpo_r2.py` in Pure Rust!).
pub fn cmd_train_rlvr_v10(args: &[String]) -> Result<(), CoreError> {
    let resume_dir = flag_val(args, "--resume")
        .ok_or_else(|| CoreError::InvalidConfig("train-rlvr-v10 requires --resume <dir>".into()))?;
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("train-rlvr-v10 requires --out-dir <dir>".into()))?;
    let tok_path = flag_val(args, "--tokenizer")
        .ok_or_else(|| CoreError::InvalidConfig("train-rlvr-v10 requires --tokenizer <tok.json>".into()))?;
    let data_path = flag_val(args, "--data");
    let steps: usize = flag_val(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(10);
    let group_size: usize = flag_val(args, "--group-size").and_then(|s| s.parse().ok()).unwrap_or(4).max(2);
    let max_new: usize = flag_val(args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(48).max(8);
    let lr: f64 = flag_val(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(1e-5);
    let kl_coef: f32 = flag_val(args, "--kl-coef").and_then(|s| s.parse().ok()).unwrap_or(0.005);
    let tau_pos: f32 = flag_val(args, "--tau-pos").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let tau_neg: f32 = flag_val(args, "--tau-neg").and_then(|s| s.parse().ok()).unwrap_or(1.05);
    let budget_penalty: f32 = flag_val(args, "--budget-penalty").and_then(|s| s.parse().ok()).unwrap_or(0.15);
    let temperature: f32 = flag_val(args, "--temperature").and_then(|s| s.parse().ok()).unwrap_or(0.85);
    let allow_soft_fallback = has_flag(args, "--allow-format-fallback");

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let device: <TrainBackend as Backend>::Device = Default::default();
    let (mut model, cfg) = load_v10_safetensors::<TrainBackend>(&resume_dir, &device)?;
    let ref_engine = ConsiderV10Engine::load(&resume_dir)?;

    // Load verifiable math/science problems
    let mut prompts: Vec<(String, String, ReasoningEffort)> = Vec::new();
    if let Some(p) = data_path {
        let content = fs::read_to_string(&p)
            .map_err(|e| CoreError::Io(format!("read rlvr data `{p}` failed: {e}")))?;
        for line in content.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| CoreError::InvalidData(format!("invalid rlvr jsonl: {e}")))?;
            let q = v.get("question").and_then(|x| x.as_str()).unwrap_or("").trim();
            let raw_a = v.get("answer").and_then(|x| x.as_str()).unwrap_or("").trim();
            if let Some(gold) = extract_answer(raw_a) {
                prompts.push((q.to_string(), gold, ReasoningEffort::Low));
            }
        }
    } else {
        for (q, a) in [
            ("Compute 12 + 15. Put your final answer inside \\boxed{}.", "27"),
            ("Compute 8 * 7. Put your final answer inside \\boxed{}.", "56"),
            ("Solve 3x + 4 = 19 for x. Put your final answer inside \\boxed{}.", "5"),
            ("Find 144 / 12. Put your final answer inside \\boxed{}.", "12"),
        ] {
            prompts.push((q.into(), a.into(), ReasoningEffort::Low));
        }
    }

    let mut adam = AdamWConfig::new()
        .with_weight_decay(0.0)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    println!(
        "[train-rlvr-v10] SAPO + Dr. GRPO RLVR | problems={} G={group_size} tau=({tau_pos},{tau_neg}) kl={kl_coef} budget_pen={budget_penalty}",
        prompts.len()
    );
    let t0 = Instant::now();
    let tmp_sync = Path::new(&out_dir).join("_rlvr_rollout_sync");
    let mut updates_applied = 0_usize;

    for step in 0..steps {
        // Sync current policy weights to fast Pure-Rust KV-cache engine for blazing rollouts
        save_v10_safetensors(&model.valid(), &cfg, &tmp_sync)?;
        let rollout_engine = ConsiderV10Engine::load(&tmp_sync)?;

        let (q, gold, effort) = &prompts[step % prompts.len()];
        let p_str = format!("System: {}\nUser: {}\nAssistant: ", effort.system_prompt(), q);
        let mut p_ids = vec![SpecialTokens::BOS];
        p_ids.extend(tok.encode(&p_str));

        let mut comps: Vec<Vec<u32>> = Vec::with_capacity(group_size);
        let mut old_lps: Vec<Vec<f32>> = Vec::with_capacity(group_size);
        let mut rewards = Vec::with_capacity(group_size);
        let mut corrects = Vec::with_capacity(group_size);

        for gi in 0..group_size {
            let (c_ids, lp) = rollout_engine.sample_rollout(
                &p_ids,
                max_new,
                SpecialTokens::EOS,
                temperature,
                (step as u64 + 1) * 1009 + gi as u64,
            );
            let decoded = tok.decode(&c_ids).unwrap_or_default();
            let (r, ok) = score_completion(
                &decoded,
                gold,
                c_ids.len(),
                effort.token_budget(),
                if allow_soft_fallback { 0.1 } else { 0.0 },
                budget_penalty,
            );
            comps.push(c_ids);
            old_lps.push(lp);
            rewards.push(r);
            corrects.push(ok);
        }

        // Strict accuracy-only dynamic sampling (SI-1 grpo.py); optional fallback only if flag explicitly set
        let adv_opt = dr_grpo_dynamic_advantages(&rewards, &corrects).or_else(|| {
            if allow_soft_fallback {
                let mean = rewards.iter().sum::<f32>() / (group_size as f32);
                let mut a: Vec<f32> = rewards.iter().map(|&r| r - mean).collect();
                if a.iter().all(|&x| x.abs() < 1e-8) {
                    // Inject length-efficiency tie-breaker only for smoke verification when flag set
                    let avg_l = comps.iter().map(|c| c.len() as f32).sum::<f32>() / (group_size as f32);
                    a = comps.iter().map(|c| ((avg_l - c.len() as f32) / avg_l.max(1.0)).clamp(-0.5, 0.5)).collect();
                }
                Some(a)
            } else {
                None
            }
        });

        let n_ok = corrects.iter().filter(|&&c| c).count();
        let Some(advantages) = adv_opt else {
            println!(
                "[train-rlvr-v10] step {}/{steps} SKIPPED by strict dynamic sampling (correct={n_ok}/{group_size})",
                step + 1
            );
            continue;
        };

        // Compute exact reference-model logprobs via frozen `ref_engine` KV-cache
        let max_len = comps.iter().map(|c| p_ids.len() + c.len()).max().unwrap_or(p_ids.len() + 1);
        let seq_t = max_len.saturating_sub(1).max(1);
        let mut in_flat = vec![0_i64; group_size * seq_t];
        let mut tg_flat = vec![0_i64; group_size * seq_t];
        let mut old_flat = vec![0.0_f32; group_size * seq_t];
        let mut ref_flat = vec![0.0_f32; group_size * seq_t];
        let mut m_flat = vec![0.0_f32; group_size * seq_t];

        for gi in 0..group_size {
            let mut full = p_ids.clone();
            full.extend_from_slice(&comps[gi]);
            let mut ref_cache = ref_engine.new_cache();
            let mut ref_out = ref_engine.step_token(full[0], &mut ref_cache);
            for t_idx in 0..(full.len() - 1) {
                let nxt = full[t_idx + 1];
                in_flat[gi * seq_t + t_idx] = full[t_idx] as i64;
                tg_flat[gi * seq_t + t_idx] = nxt as i64;
                if t_idx + 1 >= p_ids.len() {
                    let c_pos = t_idx + 1 - p_ids.len();
                    m_flat[gi * seq_t + t_idx] = 1.0;
                    old_flat[gi * seq_t + t_idx] = old_lps[gi][c_pos];
                    let ml = ref_out.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lz = ref_out.logits.iter().map(|&x| (x - ml).exp()).sum::<f32>().ln() + ml;
                    ref_flat[gi * seq_t + t_idx] = ref_out.logits[nxt as usize] - lz;
                }
                if t_idx + 1 < full.len() - 1 {
                    ref_out = ref_engine.step_token(nxt, &mut ref_cache);
                }
            }
        }

        let inp_t = Tensor::<TrainBackend, 1, Int>::from_ints(in_flat.as_slice(), &device).reshape([group_size, seq_t]);
        let tgt_t = Tensor::<TrainBackend, 1, Int>::from_ints(tg_flat.as_slice(), &device).reshape([group_size, seq_t]);
        let old_t = Tensor::<TrainBackend, 1>::from_floats(old_flat.as_slice(), &device).reshape([group_size, seq_t]);
        let ref_t = Tensor::<TrainBackend, 1>::from_floats(ref_flat.as_slice(), &device).reshape([group_size, seq_t]);
        let m_t = Tensor::<TrainBackend, 1>::from_floats(m_flat.as_slice(), &device).reshape([group_size, seq_t]);
        let adv_t = Tensor::<TrainBackend, 1>::from_floats(advantages.as_slice(), &device);

        let out = model.forward(inp_t, None, None, None, false);
        let (rl_loss, kl_val_t) = sapo_rlvr_loss(
            out.logits, tgt_t, old_t, ref_t, adv_t, m_t, tau_pos, tau_neg, kl_coef,
        );
        let lv = rl_loss.clone().into_scalar().elem::<f32>();
        let kv = kl_val_t.into_scalar().elem::<f32>();
        let grads = GradientsParams::from_grads(rl_loss.backward(), &model);
        model = adam.step(lr, model, grads);
        updates_applied += 1;
        println!(
            "[train-rlvr-v10] step {}/{steps} sapo_loss={lv:.4} kl={kv:.4} correct={n_ok}/{group_size}",
            step + 1
        );
    }

    let _ = fs::remove_dir_all(&tmp_sync);
    save_v10_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!(
        "[train-rlvr-v10] Saved RLVR checkpoint -> `{out_dir}` (updates={updates_applied}/{steps}, elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Stage 4: KL-Anchored Multi-Turn Polish (`polish.py` in Pure Rust: `kl_coef = 0.50`, leak filter).
pub fn cmd_train_polish_v10(args: &[String]) -> Result<(), CoreError> {
    let resume_dir = flag_val(args, "--resume")
        .ok_or_else(|| CoreError::InvalidConfig("train-polish-v10 requires --resume <dir>".into()))?;
    let out_dir = flag_val(args, "--out-dir")
        .ok_or_else(|| CoreError::InvalidConfig("train-polish-v10 requires --out-dir <dir>".into()))?;
    let tok_path = flag_val(args, "--tokenizer")
        .ok_or_else(|| CoreError::InvalidConfig("train-polish-v10 requires --tokenizer <tok.json>".into()))?;
    let steps: usize = flag_val(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(10);
    let lr: f64 = flag_val(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(1.8e-5);
    let kl_coef: f32 = flag_val(args, "--kl-coef").and_then(|s| s.parse().ok()).unwrap_or(0.50);

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let device: <TrainBackend as Backend>::Device = Default::default();
    let (mut model, cfg) = load_v10_safetensors::<TrainBackend>(&resume_dir, &device)?;
    let (ref_model, _) = load_v10_safetensors::<TrainBackend>(&resume_dir, &device)?;

    // Multi-turn clean dialogues with prior `<think>` stripped and greeting-leaks rejected
    let convs = [
        ("Hello!", "Hi! How can I help you?", "What is 7 + 8?", "7 + 8 = 15.", "\\boxed{15}", ReasoningEffort::Low),
        ("Explain gravity briefly.", "Gravity pulls objects with mass toward each other.", "And 6 * 9?", "6 * 9 = 54.", "\\boxed{54}", ReasoningEffort::Low),
        ("Hi there.", "Hello! Ready to help.", "Solve x + 5 = 12.", "x = 12 - 5 = 7.", "\\boxed{7}", ReasoningEffort::Medium),
    ];
    let mut examples = Vec::new();
    for (u1, a1, u2, th2, a2, eff) in convs {
        let a1_clean = strip_think_block(a1);
        if has_greeting_leak(&a1_clean) {
            continue;
        }
        let prompt = format!(
            "System: {}\nUser: {u1}\nAssistant: {a1_clean}\nUser: {u2}\nAssistant: ",
            eff.system_prompt()
        );
        let reply = build_effort_reply(th2, a2, eff);
        let mut p_ids = vec![SpecialTokens::BOS];
        p_ids.extend(tok.encode(&prompt));
        let mut r_ids = tok.encode(&reply);
        r_ids.push(SpecialTokens::EOS);
        let mut full = p_ids.clone();
        full.extend_from_slice(&r_ids);
        let inp = full[..full.len() - 1].to_vec();
        let tgt = full[1..].to_vec();
        let mut mask = vec![0.0_f32; inp.len()];
        for m in &mut mask[p_ids.len().saturating_sub(1)..] {
            *m = 1.0;
        }
        examples.push(MaskedExample {
            input_ids: inp,
            target_ids: tgt,
            loss_mask: mask,
            effort: eff,
        });
    }

    let mut adam = AdamWConfig::new()
        .with_weight_decay(0.0)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    println!("[train-polish-v10] KL-Anchored Multi-Turn Polish | kl_coef={kl_coef} steps={steps}");
    let t0 = Instant::now();
    for step in 0..steps {
        let ex = &examples[step % examples.len()];
        let (inp, tgt, mask) = pad_masked_batch::<TrainBackend>(&[ex], &device);
        let ref_out = ref_model.forward(inp.clone(), None, None, None, false);
        let out = model.forward(inp, None, None, None, false);
        let (tot, ce, kl) = kl_anchored_polish_loss(out.logits, ref_out.logits, tgt, mask, kl_coef);
        let tv = tot.clone().into_scalar().elem::<f32>();
        let cv = ce.into_scalar().elem::<f32>();
        let kv = kl.into_scalar().elem::<f32>();
        let grads = GradientsParams::from_grads(tot.backward(), &model);
        model = adam.step(lr, model, grads);
        if step == 0 || (step + 1) % 5 == 0 || step + 1 == steps {
            println!("[train-polish-v10] step {}/{steps} total={tv:.4} ce={cv:.4} kl={kv:.5}", step + 1);
        }
    }

    save_v10_safetensors(&model.valid(), &cfg, &out_dir)?;
    println!(
        "[train-polish-v10] Saved Polished checkpoint -> `{out_dir}` (elapsed={:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Pure-Rust zero-Python KV-cache + Lossless Greedy MTP Self-Speculative CLI inference.
pub fn cmd_infer_v10(args: &[String]) -> Result<(), CoreError> {
    let model_dir = flag_val(args, "--model")
        .ok_or_else(|| CoreError::InvalidConfig("infer-v10 requires --model <dir>".into()))?;
    let tok_path = flag_val(args, "--tokenizer")
        .ok_or_else(|| CoreError::InvalidConfig("infer-v10 requires --tokenizer <tok.json>".into()))?;
    let prompt = flag_val(args, "--prompt").unwrap_or_else(|| "Solve 3x + 7 = 22.".into());
    let effort = ReasoningEffort::from_str_loose(&flag_val(args, "--effort").unwrap_or_else(|| "medium".into()));
    let max_tokens: usize = flag_val(args, "--max-tokens").and_then(|s| s.parse().ok()).unwrap_or(48);
    let use_mtp = has_flag(args, "--mtp-speculative");

    let tok = MorphBpeTokenizer::load_json(&tok_path)?;
    let engine = ConsiderV10Engine::load(&model_dir)?;
    let full_prompt = format!("System: {}\nUser: {prompt}\nAssistant: ", effort.system_prompt());
    let mut ids = vec![SpecialTokens::BOS];
    ids.extend(tok.encode(&full_prompt));

    let t0 = Instant::now();
    let (gen_ids, note) = if use_mtp {
        let (g, acc, tot) = engine.generate_greedy_mtp(&ids, max_tokens, SpecialTokens::EOS);
        let pct = 100.0 * (acc as f64) / (tot.max(1) as f64);
        (g, format!("lossless-MTP accept={acc}/{tot} ({pct:.1}%)"))
    } else {
        let g = engine.generate_greedy(&ids, max_tokens, SpecialTokens::EOS);
        (g, "standard-KV-cache".to_string())
    };
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let text = tok.decode(&gen_ids).unwrap_or_default();
    println!(
        "[infer-v10] mode={note} | effort={} | generated={} tokens in {:.2}s ({:.1} tok/s)\n>>> {}",
        effort.as_str(),
        gen_ids.len(),
        elapsed,
        gen_ids.len() as f64 / elapsed,
        text
    );
    Ok(())
}

/// Dumps exact Pure-Rust FP32 logits for a fixed token sequence to verify `< 1e-4` PyTorch parity.
pub fn cmd_parity_v10(args: &[String]) -> Result<(), CoreError> {
    let model_dir = flag_val(args, "--model")
        .ok_or_else(|| CoreError::InvalidConfig("parity-v10 requires --model <dir>".into()))?;
    let ids_str = flag_val(args, "--ids").unwrap_or_else(|| "1,42,100,256,512,777".into());
    let ids: Vec<u32> = ids_str
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    let engine = ConsiderV10Engine::load(&model_dir)?;
    let mut cache = engine.new_cache();
    let mut out = engine.step_token(ids[0], &mut cache);
    for &tok in &ids[1..] {
        out = engine.step_token(tok, &mut cache);
    }
    let mut indexed: Vec<(usize, f32)> = out.logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("RUST_PARITY_TOP5: {:?}", &indexed[..5.min(indexed.len())]);
    println!("RUST_PARITY_FIRST8: {:?}", &out.logits[..8.min(out.logits.len())]);
    Ok(())
}
