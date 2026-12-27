use std::process::Command;

#[test]
fn cognitive_train_demo_pipeline_produces_tokenizer_safetensors_and_onnx() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bin = env!("CARGO_BIN_EXE_cognitive-train");

    let output = Command::new(bin)
        .args([
            "demo-pipeline",
            "--out-dir",
            dir.path().to_str().expect("utf8 path"),
            "--steps",
            "12",
        ])
        .output()
        .expect("failed running cognitive-train");

    assert!(
        output.status.success(),
        "cognitive-train failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(dir.path().join("tokenizer.json").exists());
    assert!(dir.path().join("codec/codec.safetensors").exists());
    assert!(dir.path().join("codec/codec.blake3").exists());
    assert!(dir.path().join("lm/model.safetensors").exists());
    assert!(dir.path().join("lm/model.blake3").exists());
    assert!(dir.path().join("onnx/codec.onnx").exists());
    assert!(dir.path().join("onnx/codec.onnx.blake3").exists());
    assert!(dir.path().join("onnx/model.onnx").exists());
    assert!(dir.path().join("onnx/model.onnx.blake3").exists());
}
