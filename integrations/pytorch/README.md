# PyTorch & HuggingFace Training Ecosystem Bridge (`consider_hf`)

Train `consider` multilingual Omni-LLM models (`consider-nano` / `consider-small` / custom scales) using **any existing training framework**—PyTorch DDP, HuggingFace `Trainer`, `accelerate`, DeepSpeed, FSDP, PyTorch Lightning, or TorchTitan—and deploy the exact resulting `SafeTensors` checkpoint directly into the Rust 80 ms real-time engine or export it to standard `ONNX` (Opset 17) for GPUs, NPUs, and TPUs.

## Quickstart

```bash
# 1. Train natively in Rust (CPU or RX 7900 XTX / NVIDIA / Metal via --features gpu)
cargo run --release -p cognitive-train -- demo-pipeline --out-dir ./out_demo --steps 20

# 2. Verify 1:1 bit-close numerical parity across Rust SafeTensors <-> PyTorch <-> ONNX Runtime
python integrations/pytorch/train_hf.py --verify-dir ./out_demo

# 3. Train in PyTorch / HuggingFace and export directly back to Rust SafeTensors
python integrations/pytorch/train_hf.py --train-out ./out_hf --steps 25
```

## Framework Interoperability Contract

| Artifact | Rust (`cognitive-lm` / `cognitive-codec`) | PyTorch / HuggingFace (`consider_hf`) | ONNX Runtime / NPU / TPU |
|---|---|---|---|
| `config.json` / `codec_config.json` | Native Serde JSON | `ConsiderConfig.from_rust_json()` | Static dims baked on export |
| `model.safetensors` / `codec.safetensors` | `Linear`: `[in, out]` | Auto-transposed `[out, in] <-> [in, out]` | Embedded `TensorProto` initializers |
| `tokenizer.json` | 32K Multilingual `MorphBPE` + `BLAKE3` | Same JSON merge table | Standard integer token IDs |
| `model.onnx` / `codec.onnx` | Exported via pure-Rust `cognitive-export` (IR v9, Opset 17) | Verified `< 1e-4` parity vs PyTorch | Runs on DirectML, CoreML/ANE, Ryzen AI NPU, OpenXLA/TPU |
