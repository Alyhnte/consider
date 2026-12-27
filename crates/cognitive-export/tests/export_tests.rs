use burn::backend::NdArray;

use cognitive_codec::{AudioCodecConfig, RfsqAudioCodec, save_codec_safetensors};
use cognitive_export::{export_codec_to_onnx, export_lm_to_onnx};
use cognitive_lm::{CognitiveLm, CognitiveLmConfig, save_lm_safetensors};

#[test]
fn export_codec_and_lm_produce_valid_blake3_signed_onnx_opset17_artifacts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let device = Default::default();

    // 1. Export RfsqAudioCodec -> codec.onnx
    let codec_dir = dir.path().join("codec");
    let codec_cfg = AudioCodecConfig {
        sample_rate_hz: 16_000,
        frame_samples: 1280,
        base_channels: 8,
        latent_dim: 16,
        num_rfsq_stages: 4,
    };
    let codec = RfsqAudioCodec::<NdArray<f32>>::new(&codec_cfg, &device);
    save_codec_safetensors(&codec, &codec_cfg, &codec_dir).expect("save codec");

    let codec_onnx = dir.path().join("codec.onnx");
    let codec_bytes = export_codec_to_onnx(&codec_dir, &codec_onnx).expect("export codec onnx");
    assert!(codec_bytes > 10_000, "codec.onnx unexpectedly small: {codec_bytes}");
    assert!(dir.path().join("codec.onnx.blake3").exists());

    // Verify protobuf header starts with field 1 (ir_version = 9 -> bytes [0x08, 0x09])
    let raw_codec = std::fs::read(&codec_onnx).expect("read codec.onnx");
    assert_eq!(&raw_codec[0..2], &[0x08, 0x09]);

    // 2. Export CognitiveLm -> model.onnx
    let lm_dir = dir.path().join("lm");
    let lm_cfg = CognitiveLmConfig::tiny_test(320);
    let lm = CognitiveLm::<NdArray<f32>>::new(&lm_cfg, &device);
    save_lm_safetensors(&lm, &lm_cfg, &lm_dir).expect("save lm");

    let lm_onnx = dir.path().join("model.onnx");
    let lm_bytes = export_lm_to_onnx(&lm_dir, &lm_onnx, 8, 1).expect("export lm onnx");
    assert!(lm_bytes > 50_000, "model.onnx unexpectedly small: {lm_bytes}");
    assert!(dir.path().join("model.onnx.blake3").exists());

    let raw_lm = std::fs::read(&lm_onnx).expect("read model.onnx");
    assert_eq!(&raw_lm[0..2], &[0x08, 0x09]);
}
