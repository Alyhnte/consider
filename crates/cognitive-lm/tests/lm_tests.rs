#![recursion_limit = "256"]

use burn::backend::{Autodiff, NdArray};
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;

use cognitive_codec::{AudioCodecConfig, RfsqAudioCodec};
use cognitive_lm::{
    CognitiveLm, CognitiveLmConfig, load_lm_safetensors, omni_training_loss, save_lm_safetensors,
};
use cognitive_tokenizer::{MorphBpeConfig, MorphBpeTokenizer, Tokenizer};

#[allow(clippy::type_complexity)]
fn make_multilingual_omni_batch<B: Backend>(
    tok: &MorphBpeTokenizer,
    k_stages: usize,
    device: &B::Device,
) -> (
    Tensor<B, 2, Int>,
    Tensor<B, 2, Int>,
    Vec<Tensor<B, 2, Int>>,
    Vec<Tensor<B, 2, Int>>,
    Vec<Tensor<B, 2, Int>>,
    Tensor<B, 3>,
) {
    let phrases = [
        "Merhaba dünya, kırmızı kabloyu kesmeden dur!",
        "Hello world, native full-duplex speech model!",
    ];
    let seq_len = 8_usize;
    let batch = phrases.len();

    let mut in_text = Vec::with_capacity(batch * seq_len);
    let mut tgt_text = Vec::with_capacity(batch * seq_len);
    for p in phrases {
        let ids = tok.encode(p);
        for t in 0..seq_len {
            let cur = ids[t % ids.len()] as i32;
            let nxt = ids[(t + 1) % ids.len()] as i32;
            in_text.push(cur);
            tgt_text.push(nxt);
        }
    }

    let in_text_t = Tensor::<B, 1, Int>::from_ints(in_text.as_slice(), device).reshape([batch, seq_len]);
    let tgt_text_t = Tensor::<B, 1, Int>::from_ints(tgt_text.as_slice(), device).reshape([batch, seq_len]);

    let mut user_audio = Vec::with_capacity(k_stages);
    let mut agent_audio = Vec::with_capacity(k_stages);
    let mut tgt_audio = Vec::with_capacity(k_stages);
    for k in 0..k_stages {
        let mut ua = Vec::with_capacity(batch * seq_len);
        let mut aa = Vec::with_capacity(batch * seq_len);
        let mut ta = Vec::with_capacity(batch * seq_len);
        for b in 0..batch {
            for t in 0..seq_len {
                ua.push(((b * 13 + t * 7 + k * 29) % 1000) as i32);
                aa.push(((b * 11 + t * 5 + k * 17) % 1000) as i32);
                ta.push(((b * 19 + (t + 1) * 7 + k * 31) % 1000) as i32);
            }
        }
        user_audio.push(Tensor::<B, 1, Int>::from_ints(ua.as_slice(), device).reshape([batch, seq_len]));
        agent_audio.push(Tensor::<B, 1, Int>::from_ints(aa.as_slice(), device).reshape([batch, seq_len]));
        tgt_audio.push(Tensor::<B, 1, Int>::from_ints(ta.as_slice(), device).reshape([batch, seq_len]));
    }

    // Target multilingual duplex probabilities: [psi_end, psi_cue, emergency]
    let mut dup = Vec::with_capacity(batch * seq_len * 3);
    for b in 0..batch {
        for t in 0..seq_len {
            let psi_end = if t + 1 == seq_len { 0.95 } else { 0.15 };
            let psi_cue = if t == 3 { 0.85 } else { 0.10 };
            let emergency = if b == 0 && t == 5 { 0.95 } else { 0.02 };
            dup.extend_from_slice(&[psi_end, psi_cue, emergency]);
        }
    }
    let tgt_duplex = Tensor::<B, 1>::from_floats(dup.as_slice(), device).reshape([batch, seq_len, 3]);

    (in_text_t, tgt_text_t, user_audio, agent_audio, tgt_audio, tgt_duplex)
}

#[test]
fn multilingual_omni_lm_trains_jointly_emits_native_tts_pcm_and_roundtrips_safetensors() {
    type TrainB = Autodiff<NdArray<f32>>;
    let device = Default::default();

    let corpus = [
        "Merhaba dünya, kırmızı kabloyu kesmeden dur! Evlerimizden geliyorum.",
        "Hello world, native full-duplex speech model! Building unbreakable safety.",
    ];
    let tok = MorphBpeTokenizer::train(
        &corpus,
        MorphBpeConfig {
            vocab_size: 360,
            min_frequency: 2,
            use_morph_constraints: true,
            ..MorphBpeConfig::default()
        },
    )
    .expect("train tokenizer");

    let cfg = CognitiveLmConfig::tiny_test(tok.vocab_size());
    let mut model = CognitiveLm::<TrainB>::new(&cfg, &device);
    let mut optim = AdamWConfig::new().init();

    let (in_txt, tgt_txt, u_aud, a_aud, tgt_aud, tgt_dup) =
        make_multilingual_omni_batch::<TrainB>(&tok, cfg.num_audio_codebooks, &device);

    let out0 = model.forward_train(in_txt.clone(), &u_aud, &a_aud, &tgt_aud, 0, 0);
    let init_loss = omni_training_loss(&out0, tgt_txt.clone(), &tgt_aud, tgt_dup.clone())
        .total
        .into_scalar();

    let mut final_loss = init_loss;
    for _ in 0..35 {
        let out = model.forward_train(in_txt.clone(), &u_aud, &a_aud, &tgt_aud, 0, 0);
        let losses = omni_training_loss(&out, tgt_txt.clone(), &tgt_aud, tgt_dup.clone());
        final_loss = losses.total.clone().into_scalar();
        let grads = losses.total.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(1e-2, model, grads);
    }

    assert!(final_loss.is_finite());
    assert!(
        final_loss < init_loss * 0.25,
        "CognitiveLm joint Omni loss failed to converge: init={init_loss:.4}, final={final_loss:.4}"
    );
    eprintln!(
        "[CPU CognitiveLm] 35 joint STT+Text+TTS+Duplex steps: loss {init_loss:.4} -> {final_loss:.4}"
    );

    // Save & reload framework-agnostic SafeTensors + verify bit-exact logits + RuleLoop depth
    let dir = tempfile::tempdir().expect("tempdir");
    let infer_model = model.valid();
    save_lm_safetensors(&infer_model, &cfg, dir.path()).expect("save safetensors");

    let (reloaded, reloaded_cfg) =
        load_lm_safetensors::<NdArray<f32>>(dir.path(), &device).expect("load safetensors");
    assert_eq!(reloaded_cfg, cfg);

    let (i_txt, _, iu_aud, ia_aud, it_aud, _) =
        make_multilingual_omni_batch::<NdArray<f32>>(&tok, cfg.num_audio_codebooks, &device);

    let o1 = infer_model.forward_train(i_txt.clone(), &iu_aud, &ia_aud, &it_aud, 0, 2);
    let o2 = reloaded.forward_train(i_txt.clone(), &iu_aud, &ia_aud, &it_aud, 0, 2);
    let v1: Vec<f32> = o1.text_logits.into_data().convert::<f32>().into_vec().unwrap();
    let v2: Vec<f32> = o2.text_logits.into_data().convert::<f32>().into_vec().unwrap();
    for (a, b) in v1.iter().zip(v2.iter()) {
        assert!((a - b).abs() < 1e-5, "SafeTensors LM mismatch: {a} vs {b}");
    }

    // End-to-End Native Speech-to-Speech Pipeline (Zero External Wrappers!):
    // CognitiveLm -> predicted text + RFSQ acoustic tokens -> RfsqAudioCodec -> real 80ms 16kHz PCM!
    let inf = reloaded.infer_step(i_txt, &iu_aud, &ia_aud, 0, 1);
    assert_eq!(inf.audio_codes.len(), cfg.num_audio_codebooks);
    assert_eq!(inf.duplex_probs.dims(), [2, 8, 3]);

    let codec_cfg = AudioCodecConfig {
        sample_rate_hz: 16_000,
        frame_samples: 1280,
        base_channels: 8,
        latent_dim: 16,
        num_rfsq_stages: cfg.num_audio_codebooks,
    };
    let codec = RfsqAudioCodec::<NdArray<f32>>::new(&codec_cfg, &device);
    let pcm_out = codec.decode_tokens(&inf.audio_codes, &device);
    assert_eq!(pcm_out.dims(), [2, 1, 8 * 1280]); // 8 ticks x 80 ms = 640 ms @ 16 kHz PCM!

    // Flip 1 byte in model.safetensors -> BLAKE3 tamper check MUST reject
    let st_path = dir.path().join("model.safetensors");
    let mut raw = std::fs::read(&st_path).expect("read");
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    std::fs::write(&st_path, raw).expect("write corrupt");
    assert!(load_lm_safetensors::<NdArray<f32>>(dir.path(), &device).is_err());
}

#[cfg(feature = "gpu")]
#[test]
fn consider_nano_cognitive_lm_trains_natively_on_vulkan_gpu() {
    use burn::backend::Wgpu;
    use std::time::Instant;

    type GpuTrainB = Autodiff<Wgpu<f32, i32>>;
    let device = Default::default();

    let corpus = [
        "Merhaba dünya, kırmızı kabloyu kesmeden dur! Evlerimizden geliyorum.",
        "Hello world, native full-duplex speech model! Building unbreakable safety.",
    ];
    let tok = MorphBpeTokenizer::train(
        &corpus,
        MorphBpeConfig {
            vocab_size: 512,
            min_frequency: 2,
            use_morph_constraints: true,
            ..MorphBpeConfig::default()
        },
    )
    .expect("train tok");

    let cfg = CognitiveLmConfig {
        vocab_size: tok.vocab_size(),
        audio_vocab_size: 1000,
        num_audio_codebooks: 4,
        d_model: 128,
        num_layers: 4,
        num_heads: 4,
        ffn_dim: 256,
        mhc_streams: 4,
        depth_dim: 96,
        max_seq_len: 128,
    };
    let mut model = CognitiveLm::<GpuTrainB>::new(&cfg, &device);
    let mut optim = AdamWConfig::new().init();

    let (in_txt, tgt_txt, u_aud, a_aud, tgt_aud, tgt_dup) =
        make_multilingual_omni_batch::<GpuTrainB>(&tok, cfg.num_audio_codebooks, &device);

    let out0 = model.forward_train(in_txt.clone(), &u_aud, &a_aud, &tgt_aud, 0, 1);
    let init_loss = omni_training_loss(&out0, tgt_txt.clone(), &tgt_aud, tgt_dup.clone())
        .total
        .into_scalar();

    let started = Instant::now();
    let mut final_loss = init_loss;
    for _ in 0..30 {
        let out = model.forward_train(in_txt.clone(), &u_aud, &a_aud, &tgt_aud, 0, 1);
        let losses = omni_training_loss(&out, tgt_txt.clone(), &tgt_aud, tgt_dup.clone());
        final_loss = losses.total.clone().into_scalar();
        let grads = losses.total.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(5e-3, model, grads);
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    assert!(final_loss.is_finite());
    assert!(
        final_loss < init_loss * 0.30,
        "GPU CognitiveLm failed to converge on Vulkan: init={init_loss:.4}, final={final_loss:.4}"
    );
    eprintln!(
        "[RX 7900 XTX VULKAN CognitiveLm (4L, d=128, M=4 mHC, K=4 RFSQ)] 30 joint steps: loss {init_loss:.4} -> {final_loss:.4} in {elapsed_ms:.1} ms"
    );
}
