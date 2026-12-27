# consider

**A living, full-duplex, online-learning hybrid cognitive memory core in Rust with compile-time safety guarantees.**

Instead of the traditional "wait for message -> generate reply" loop, `consider` models the division of labor found in human cognition inside a deterministic 80 ms Rust core:

- **Four-Channel Hybrid Memory:** $O(1)$ static base recall (`r_0` in-RAM or `memmap2` DRAM-offload with predictive prefetching), uncertainty-aware episodic slots (`r_1`), multi-timescale Huber-resilient intuition matrices (`r_2`), and a sparse saturating Hebbian association graph (`r_3`).
- **Effortless Recall vs. Deliberate Thought & Consolidation:** Familiar knowledge resolves in a single step without invoking reasoning; novel problems enter an iterative, cancellable Sinkhorn-Knopp mHC rule loop ($\Phi_\theta$) and promote to fast recall only through repetition. When memory is full, outgoing slots are blended with their associative neighbors and melted into slow intuition rather than discarded.
- **Non-Blocking 80 ms Full-Duplex Runtime & Orthogonal Circuit Breaker:** Lock-free `rtrb` media ring buffers feed live perception without ever stalling on background deliberation, overriding politeness in real danger via activation-level orthogonal suppression (`EmergencyInterrupt`) and preemptive `CancellationToken` abort.
- **Compile-Time Constitution, Tamper-Evident Persistence & Cryptographic Consent:** Online learning can never obtain `&mut` access to `Arc<ConstitutionalCore>`. Learned memory checkpoints and memory-mapped engrams are `BLAKE3`-verified, and financial, irreversible, or high-risk actions require a single-use `BLAKE3(payload || nonce)` approval.

---

## Vision Film (Code-Generated)

![consider showcase preview](assets/consider-preview.gif)

- **Watch Full Film (720p + original synthesized score):** [assets/consider-showcase.mp4](assets/consider-showcase.mp4)
- **Procedural Cinema Generator:** [scripts/generate_showcase_video.py](scripts/generate_showcase_video.py)

---

## Quickstart

```bash
# Run full CPU workspace tests & strict lints
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Run the live 80 ms full-duplex telemetry inspector (CLI demo, browser dashboard, or live mic!)
cargo run -p cognitive-inspector -- --demo
cargo run -p cognitive-inspector -- --web --port 7878
cargo run -p cognitive-inspector -- --list-devices
cargo run -p cognitive-inspector -- --live-mic --ticks 50

# Run portable WGPU/WGSL GPU compute, Sinkhorn-Knopp & VRAM autodiff training tests (Vulkan / DX12 / Metal)
cargo test --release -p cognitive-compute --features gpu -- --nocapture

# Run native Burn/CubeCL GPU training tests for the 80 ms RFSQ Audio Codec & Multilingual CognitiveLM
cargo test --release -p cognitive-codec -p cognitive-lm --features gpu -- --nocapture

# Run the native Rust end-to-end training + SafeTensors + ONNX Opset 18 export CLI
cargo run --release -p cognitive-train -- demo-pipeline --out-dir ./out_demo --steps 20

# Run the live 80 ms stateful KV-cache + INT8 voice & 3-modality (See+Hear+Speak) loops!
cargo run --release -p cognitive-inspector -- --sim-omni --model-dir ./out_demo --int8 --ticks 12
cargo run --release -p cognitive-inspector -- --live-omni --model-dir ./out_demo --memory-dir ./mem_state --screen --int8 --ticks 50
cargo run --release -p cognitive-inspector -- --bench-vision
cargo run --release -p cognitive-inspector -- --bench-video assets/consider-showcase.mp4 --fps 4 --max-frames 100 --preset hd --int8
cargo run --release -p cognitive-inspector -- --bench-live-screen --seconds 3 --fps 4 --preset hd --int8
cargo run --release -p cognitive-inspector -- --web --port 7878 --model-dir ./out_demo --int8

# Prepare high-IQ English-first 1B curriculum (STEM + Code + Cryptography + Lean 4 + distilled 2026 frontier math)
python integrations/pytorch/prepare_dataset.py --track en-reasoning-1b --profile small-1b --out-dir ./data_1b_en
# Or prepare the multilingual TR+EN track (for Phase-2 Turkish continual pretraining)
python integrations/pytorch/prepare_dataset.py --track tr-en-omni --profile quick --out-dir ./data_p8b

# Train directly on your local GPU (e.g. AMD RX 7900 XTX Vulkan via burn/wgpu) with any parameter scale!
cargo run --release -p cognitive-train --features gpu -- train-tokenizer --data ./data_p8b/text/train.jsonl --out ./runs/tokenizer.json --vocab-size 32768
cargo run --release -p cognitive-train --features gpu -- train-codec --wav ./data_p8b/audio/wavs --out-dir ./runs/codec --steps 200 --batch-size 4 --frames-per-clip 4
cargo run --release -p cognitive-train --features gpu -- train-vision --images ./data_vision/vision_manifest.jsonl --out-dir ./runs/vision --preset hd --out-dim 384 --steps 200
cargo run --release -p cognitive-train --features gpu -- train-lm --data ./data_p8b/text/train.jsonl --tokenizer ./runs/tokenizer.json --out-dir ./runs/lm --preset nano --steps 500 --batch-size 4 --seq-len 64 --codec-dir ./runs/codec --duplex-manifest ./data_p8b/audio/duplex_manifest.jsonl --vision-dir ./runs/vision --vision-manifest ./data_vision/vision_manifest.jsonl

# Evaluate on validation TR/EN Perplexity, BILGEM-AI Turkish benchmarks & RFSQ STFT/SNR
python integrations/pytorch/eval_bilgem.py --bundle-dir ./runs --dataset-dir ./data_p8b

# Or train in PyTorch / HuggingFace Trainer / Accelerate / DeepSpeed / FSDP & verify 3-way parity (Codec + Vision + LM)!
python integrations/pytorch/train_hf.py --verify-dir ./out_demo --train-out ./out_hf --train-vision-out ./out_hf_vis --steps 25
```

**Verified Contract (66/66 Rust workspace + GPU tests + 3-way Rust/PyTorch/ONNX Runtime parity across Codec, Vision & LM):**
- **5 Mathematical Invariants:** Sinkhorn-Knopp Birkhoff norm preservation ($1 \pm 10^{-5}$, spectral norm $\le 1$), 10,000-step clamp-free Hebbian closure in $[0, 1]$, familiarity closure $\nu_t \in [0, 1]$, Huber-delta resistance to $\|e\|_2 = 10^4$ outliers, and Kahan-Parlett two-pass circuit-breaker orthogonality ($|\hat{v}_{\text{veto}}^\top \mathcal{M}(\hat{q})| < 10^{-5}$).
- **4 Behavioral Scenarios + Compile-Time Proof:** Instant base recall (`2x2`), repetition-driven promotion and neighbor-enriched consolidation (`347x82`), live emergency interrupt, single-use `BLAKE3` action interlock, and a `compile_fail` doctest proving `ConstitutionalCore` immutability.
- **Native Multilingual Omni-LLM Foundation Stack & Universal Interop (Zero External LLM/STT/TTS Wrappers):**
  - `cognitive-tokenizer`: 32K multilingual Byte-Level **`MorphBPE`** (TR & EN primary, 7-script lossless UTF-8 roundtrip, +22% morpheme boundary F1 vs vanilla BPE, `BLAKE3`-signed `tokenizer.json`).
  - `cognitive-codec`: Language-agnostic 80 ms (12.5 Hz) 1D-Conv + 8-stage **Robust Residual FSQ (`RFSQ`)** audio codec with static-shape multi-scale Hann-STFT + Mel perceptual loss (`SafeTensors` + `BLAKE3`).
  - `cognitive-vision`: Static-shape **Foveated Dual-Stream** (Area-Average anti-aliased + 3×3 unsharp Global + true **`1:1` pixel-exact** motion/cursor Fovea crop up to **`HD 256×256`** and **`UHD 384×384`**) + **STC-Cacher / StreamingTOM `TemporalDeltaPatchCache`** (>97% static patch reuse) + 2×2 PixelUnshuffle + 2D-RoPE `ConsiderVisionEncoder` (`SafeTensors` + `BLAKE3` + `vision.onnx`).
  - `cognitive-lm`: Static-shape, AI-chip-portable **`CognitiveLm`** (`consider-nano` / `consider-small`) combining `CognitiveBlock` + `TMRoPE` + Sinkhorn-Knopp `M`-stream mHC + Huber-bounded CMS + `Inner Monologue` (native STT/text) + `AcousticDepthHead` (native RFSQ TTS) + `MM-When2Speak` multilingual duplex head (`loss 13.22 -> 0.0068` on RX 7900 XTX Vulkan).
  - `cognitive-export` + `cognitive-train` + `integrations/pytorch/`: Pure-Rust **ONNX (IR v9, Opset 18)** binary exporter, streaming `.txt`/`.jsonl`/`.wav`/`.png`/`.jpg`/`.webp` Rust training CLI, and 1:1 **PyTorch / HuggingFace `Trainer` / Accelerate / DeepSpeed / FSDP** bridge (`ConsiderAudioCodec`, `ConsiderVisionEncoder`, `ConsiderForOmniLM`)—verified to **`4.47e-8`** (codec), **`1.19e-7`** (vision), and **`4.77e-7`** (LM) parity across Rust `SafeTensors` ↔ PyTorch ↔ `ONNX Runtime 1.30`.
  - `cognitive-infer`: Pure-Rust **80 ms stateful KV-cache + per-channel symmetric `INT8` (~3.8× compression)** inference engine (`OmniLmEngine` + `StreamingCodecEngine` + `FullDuplexVoiceSession`) wired directly into `EchoTracker`, `CognitiveCell` constitutional override, live `cpal` mic/speaker (`--live-chat` / `--sim-chat`), and browser `/api/chat` (`--web --model-dir`).
- **Full-Duplex Systems, Actions, Sleep Consolidation & GPU Kernels:** `MmapEngramStore`, `BLAKE3`-signed session checkpoints & offline sleep consolidation, lock-free `rtrb` rings, bidirectional `cpal` mic/speaker I/O + closed-loop `EchoTracker`, compile-time gated `ActionExecutor`, live HTTP/SSE browser dashboard (`--web`), and fused `WgpuBackend` WGSL kernels verified on AMD Radeon RX 7900 XTX (Vulkan).

### Workspace Layout

```text
crates/
├── cognitive-core/       # 6-stage F_system engine, immutable constitution, memmap2 Engram & BLAKE3 snapshots
├── cognitive-compute/    # Portable ComputeBackend: CpuBackend + WgpuBackend (WGSL + Sinkhorn + GPU Phi autodiff)
├── cognitive-runtime/    # Lock-free rtrb rings, non-blocking 80 ms DuplexRuntime, session persistence & sleep consolidation
├── cognitive-perception/ # Streaming text/audio/vision encoders, EchoTracker, agglutinative syntax & TrainableRuleOperator
├── cognitive-media/      # Bidirectional OS mic/speaker I/O (cpal), 80 ms resampler & pluggable neural codec adapters
├── cognitive-actions/    # Cryptographically gated ActionExecutor requiring single-use BLAKE3 ApprovedAction tokens
├── cognitive-tokenizer/  # 32K Multilingual MorphBPE byte-level tokenizer (TR+EN primary, zero-UNK UTF-8, BLAKE3 JSON)
├── cognitive-codec/      # 80 ms (12.5 Hz) language-agnostic 1D-Conv + 8-stage RFSQ audio codec (STFT+Mel loss)
├── cognitive-vision/     # Static-shape Foveated Dual-Stream + STC-Cacher DeltaCache + 2D-RoPE Vision Patch Encoder
├── cognitive-lm/         # Native Omni-LLM backbone (CognitiveBlock, TMRoPE, Sinkhorn mHC, Inner Monologue, Depth TTS)
├── cognitive-export/     # Pure-Rust binary Protobuf ONNX (IR v9, Opset 18) exporter (codec.onnx, vision.onnx, model.onnx)
├── cognitive-train/      # Native Rust streaming .txt/.jsonl/.wav/vision GPU training CLI & export pipeline
├── cognitive-infer/      # Real-time 80 ms StreamingVLM Attention-Sink KV-cache + INT8 3-modality inference engine
└── cognitive-inspector/  # Live 80 ms ANSI CLI (--demo / --live-chat / --live-omni --screen) + browser dashboard (--web)
integrations/
└── pytorch/              # Exact 1:1 PyTorch & HuggingFace Trainer / Accelerate / DeepSpeed / FSDP bridge (`consider_hf`)
```

---

## TODO

Completed milestones and upcoming large-scale pretraining roadmap:

- [x] **Streaming Multimodal Encoders, Bidirectional Audio & Echo Tracking:** Deterministic encoders, lock-free `cpal` mic + speaker playback feeding `EchoTracker`, and `BLAKE3`-verified neural adapters (`cognitive-perception`, `cognitive-media`).
- [x] **Cryptographic Action Executor, Sleep Consolidation & Browser SSE Dashboard:** Compile-time gated `ActionExecutor`, offline sleep replay, and interactive `BLAKE3` approval web UI (`cognitive-actions`, `cognitive-runtime`, `cognitive-inspector`).
- [x] **32K Multilingual `MorphBPE` Tokenizer:** Turkish & English primary morphological merge-constrained BPE with lossless UTF-8 fallback across all scripts (`cognitive-tokenizer`).
- [x] **Native 80 ms (12.5 Hz) `RFSQ` Audio Codec (Zero Codebook Collapse):** Language-agnostic 1D-Conv + 8-stage RFSQ trained on Vulkan GPU with `SafeTensors` export (`cognitive-codec`).
- [x] **Native Full-Duplex Omni-LLM Backbone (`consider-nano` / `consider-small`):** `CognitiveBlock` + `TMRoPE` + Sinkhorn mHC + Inner Monologue (STT/Text) + Acoustic Depth Head (TTS) + learned multilingual turn-taking (`cognitive-lm`).
- [x] **Native Rust Trainer, Pure-Rust ONNX Opset 18 Exporter & PyTorch/HuggingFace Bridge:** Train natively in Rust (`cognitive-train`) OR in standard PyTorch/HF/DeepSpeed/FSDP clusters (`integrations/pytorch/consider_hf`) and export directly to `SafeTensors` and `ONNX` for any GPU, NPU, or TPU (`cognitive-export`).
- [x] **Phase 8A — Real-Time 80 ms KV-Cache + INT8 Inference & Full-Duplex Voice Chat:** Pure-Rust sliding-window KV-cache `OmniLmEngine`, per-channel symmetric `INT8` quantization, streaming `RfsqAudioCodec`, and `FullDuplexVoiceSession` wired into live mic/speaker I/O (`--live-chat` / `--sim-chat`) and browser chat (`--web --model-dir`) (`cognitive-infer`, `cognitive-inspector`).
- [x] **Phase 8B — Real Multilingual TR+EN Speech+Text Pretraining Pipeline, Multi-Scale STFT/Mel Codec Loss & `BILGEM-AI` Eval Suite:** Static-shape Hann-windowed multi-scale STFT + Mel perceptual loss (`N_fft = 128, 320, 640`), unrestricted model scaling (`tiny`/`nano`/`small`/`medium`/`base` + arbitrary `--d-model`/`--num-layers`), cosine LR + checkpoint `--resume` + joint real RFSQ full-duplex training in `cognitive-train --features gpu` (verified live on AMD RX 7900 XTX Vulkan), streaming `prepare_dataset.py` (`BILGEM-AI` + `SmolLM-Corpus` + `FineWeb-2` + `CommonVoice-TR` + `FLEURS` + `LibriTTS-R` + `LibriSpeech` + 2-channel 80 ms duplex synthesizer), and contamination-free `eval_bilgem.py`.
- [x] **Phase 9 — Live Screen/Camera Vision Ingestion, High-Resolution `1:1` Foveated Dual-Stream (`HD 256×256` / `UHD 384×384`), 3-Modality Joint Training & PyTorch/ONNX Parity:** Non-blocking `LiveScreenCapture` (`xcap` -> lock-free `rtrb` ring), `FoveatedDualStreamPreprocessor` with exact Area-Average (Box) anti-aliased Global downsampling + 3×3 unsharp mask (`100%` 1 px UI line preservation on 1080p vs `0%` bilinear) and true `1:1` pixel-exact Fovea cropping (`INF dB` fidelity vs `11.42 dB` legacy ratio-crop), *STC-Cacher* / *StreamingTOM* `TemporalDeltaPatchCache` (`97.7%–99.0%` reuse -> `58.03 ms` warm INT8 `HD 256×256` on multi-core CPU), 2×2 PixelUnshuffle + 2D-RoPE `ConsiderVisionEncoder` (`tiny`/`nano`/`small`/`hd`/`uhd` + arbitrary `--stream-size`/`--patch-size` + `vision.onnx` Opset 18), real PNG/JPEG/BMP/WebP `--images` & 3-modality `--vision-dir`/`--vision-manifest` joint `CognitiveLm` + `OmniLmEngine` conditioning, *StreamingVLM* Attention-Sink KV-cache, and 1:1 PyTorch/HF `ConsiderVisionEncoder` verified to **`1.19e-7`** parity vs Rust `vision.onnx` (`cognitive-vision`, `cognitive-lm`, `cognitive-infer`, `cognitive-train`, `cognitive-inspector`, `integrations/pytorch/consider_hf`).
- [x] **Phase 10 — End-to-End 3-Modality Agent Action Loop (`See -> Think -> BLAKE3 Consent -> Act`), Zero-Stall Async HD/UHD Vision Worker & Cross-Session Online Memory Persistence:** Dedicated background `AsyncVisionWorker` keeping 80 ms audio ticks at **`max = 10.84 ms` (`13.5%` of 80 ms)** even while encoding full `1920×1080` `HD 256×256` INT8 frames on pure CPU, multilingual TR/EN + `[ACTION:...]` intent dispatcher wired into compile-time `ApprovalInterlock` (`ActionExecutor` + single-use `BLAKE3(payload || nonce)` lock/unlock/deny + immutable audit log), cross-session `BLAKE3`-verified online memory save/restore (`--memory-dir`) & offline sleep consolidation skipping painful negative-utility traces, live `/api/chat` + `/api/session/{approve,deny,sleep}` dashboard endpoints, and real `.mp4` / live `2560×1440` screen stream benchmarks (`cognitive-infer`, `cognitive-media`, `cognitive-inspector`).
