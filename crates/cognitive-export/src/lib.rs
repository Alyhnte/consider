//! Pure-Rust standard ONNX (IR v9, Opset 17) static-graph exporter for `consider`.
//!
//! Translates `BLAKE3`-verified `SafeTensors` + `config.json` checkpoints of
//! `RfsqAudioCodec` and `CognitiveLm` into standard binary `.onnx` protobuf models
//! runnable on ONNX Runtime, DirectML, Apple CoreML/ANE, AMD Ryzen AI / Intel / Qualcomm NPUs,
//! and StableHLO/OpenXLA (Google TPU / Tenstorrent / IREE) with zero Python dependencies.

pub mod codec_onnx;
pub mod lm_onnx;
pub mod proto;
pub mod vision_onnx;

pub use codec_onnx::export_codec_to_onnx;
pub use lm_onnx::export_lm_to_onnx;
pub use proto::{OnnxAttribute, OnnxDtype, OnnxGraphBuilder, OnnxNode, OnnxTensor, OnnxValueInfo};
pub use vision_onnx::export_vision_to_onnx;
