# consider

`consider` is an open-source small language model architecture, Rust multimodal runtime, and single-GPU training pipeline built from scratch.

The goal of the project is straightforward: keep the entire stack (tokenizer, audio and vision front-ends, safety interlock, PyTorch training and post-training scripts, and GGUF/ONNX export) in one inspectable repository that can be trained, audited, and run locally on consumer hardware. Everything here is developed and tested on a single AMD Radeon RX 7900 XTX (24 GB).

---

## Why This Exists

Most small-model experiments rely on external wrappers for tokenization, inference, voice I/O, or action gating, which makes it hard to study how those pieces interact under real latency constraints. `consider` puts them side by side across two interoperable layers:

1. **Rust Runtime & Multimodal Core (`crates/`):** A 14-crate workspace implementing a non-blocking 80 ms full-duplex loop (`rtrb` lock-free audio/vision rings), an immutable `ConstitutionalCore` enforced by Rust's borrow checker, single-use `BLAKE3(payload || nonce)` approval tokens for high-risk actions, a 32K byte-level `MorphBPE` tokenizer (`morphbpe-v2` with single-digit splitting for arithmetic), an 80 ms RFSQ audio codec, a dual-stream foveated vision encoder, a pure-Rust ONNX Opset 18 exporter, and a CLI/browser telemetry inspector.
2. **PyTorch Training & Post-Training Stack (`integrations/pytorch/`):** A 1:1 weight-compatible (`SafeTensors` + `BLAKE3`) implementation of the `consider` transformer (`v10-final` / `v10-si1` presets) supporting pretraining with NorMuon + Polar Express + WSD cooldown, document-boundary `FlexAttention`, SwiGLU Multi-Token Prediction (`t+2`), assistant-masked multi-turn SFT with pretrain replay, KL-anchored DPO, programmatic 5-domain RLVR (Dr. GRPO + DAPO), BF16 GGUF export for `llama.cpp`, and an EleutherAI `lm-eval-harness` bridge.

---

## Architecture Notes (`v10-final`)

The current default text backbone (`v10-final-text`, 143.1M parameters; 163.3M with optional omni audio heads enabled) came out of 44+ single-variable ablations on the same fixed data split:

- **Attention layout:** 3:1 hybrid of Sliding-Window Attention (`W=256`, RoPE `theta=10,000`) and Global NoPE layers with log-temperature scaling (`SSMax`), QK-Norm, Gated Attention, per-head learnable Attention Sinks (exact Flash/Flex LSE formulation), and Value Residuals (`V0`).
- **Residual stability:** Peri-LN RMS bounding, Split-ResLorB, and Delta-AttnRes across depth.
- **Tokenizer (`morphbpe-v2`):** 32K byte-level BPE with morphological merge preferences (TR/EN primary, lossless UTF-8 fallback) and single-digit number splitting (`0-9` never merged into multi-digit chunks), verified to match a native C++ `llama.cpp` pre-tokenizer 11/11 bit-for-bit.
- **Auxiliary head:** Zero-KV SwiGLU Multi-Token Prediction (`t+2`) head used both as a training regularizer and for lossless self-speculative decoding.

---

## Data Provenance & Clean-Room Training

All `consider` models are trained from scratch using publicly available datasets and local programmatic verifiers. **No proprietary model APIs are scraped, queried as teachers, or distilled to produce training data.**

- **Stage 1 (Pretraining, `prepare_dataset_v2.py`):** 100% organic public web, science, math, and code corpora: FineWeb-Edu, DCLM-Edu, FineWeb-HQ, olmOCR Science PDFs, FineMath-4plus, InfiWebMath-4plus, UltraData-Math, UltraData-Code, and FineWiki.
- **Stage 2 (Mid-training / WSD Annealing):** Organic replay mixed with STEM PDFs (peS2o), verified math/code corpora, and formal deductive logic priors (Boardgame-QA, ProofWriter).
- **Stage 3 (Multi-turn SFT):** Openly published Hugging Face instruction, tool-use, CLI, and grounded-QA datasets screened through a 3-layer decontamination filter (normalized exact hash, 13-gram overlap, and question-stem overlap) against held-out benchmarks (GSM8K, HumanEval, ARC-Challenge, MMLU-Pro, BBH).
- **Stage 4 (RLVR, `train_rlvr_v10.py`):** Purely programmatic local rewards: exact numerical/rational checking for math, sandboxed Python subprocess `assert` tests for code, formal truth labels for logic, and strict JSON schema/abstention rules for tool calls and CLI commands. No external LLM-as-a-judge is used.
- **Self-consistency losses:** Any KL term inside `train_slm_v2.py` (`MTP-KL` or optional loop depth KL) operates strictly between the model's own `t+1` logits and its own `t+2` MTP head or pass-1/pass-2 hidden states, never an external teacher model.

---

## Current Measurements & Honest Limitations

Everything below was measured locally on a single consumer desktop (AMD Radeon RX 7900 XTX 24 GB, WSL2 ROCm 10.3 for training, native Windows Vulkan BF16 for inference):

| Component | Measured Result | Notes |
| :--- | :--- | :--- |
| Pretraining throughput (`v10-final-text`, 143M) | `20,311 tok/s` (`19.5 GB` VRAM) | BF16, `seq_len=512`, `bs=12`, shape-batched Polar Express NorMuon |
| Compact BF16 SafeTensors checkpoint | `274 MB` (143M) / `155 MB` (81M) | 2D weights BF16, norms/scalars FP32 (`--save-bf16`) |
| Vulkan BF16 inference (patched `llama.cpp`) | `524 tok/s` (1-slot), `928 tok/s` (4-slot) | Zero quantization, `v10-final` GGUF |
| Native SwiGLU `draft-mtp` (`n=1`) | `95.8%–97.9%` acceptance | 3/3 bit-exact lossless parity vs greedy baseline |
| Multi-prompt batched RLVR rollouts (`P=8, G=6`) | `268.9 tok/s` (`6.55x` end-to-end speedup) | 2,016 rollouts in `5m 32s` vs `36m 16s`; 4/4 bit-exact parity vs `B=1` |
| Stage-4 RLVR (`Dr. GRPO + DAPO`) | Agentic20 `30% -> 55%`, `tool_abstain` `50% -> 100%`, `anti_halluc` `0% -> 75%` | Zero regression on `tool_call` (`75%`) and HumanEval (`2.5%`); GSM8K `pass@1` `1.67% -> 3.33%`, `maj@4` `5.0%` |
| Rust <-> PyTorch <-> ONNX Runtime parity | `4.47e-8` (codec), `1.19e-7` (vision), `4.77e-7` (LM) | 66/66 Rust workspace + WGPU tests passing |
| 80 ms full-duplex loop under CPU HD vision | `10.84 ms` max tick (`13.5%` of 80 ms budget) | `AsyncVisionWorker` + lock-free `rtrb` rings |

**Official EleutherAI `lm-eval-harness` (0-shot, full test sets — 17,695 questions, local 485M-token 163M checkpoint):**

| Benchmark (full split) | `Stage-2` Base (485M tok) | `Stage-4v4` RLVR | Metric |
| :--- | :---: | :---: | :--- |
| SciQ (1,000) | `72.50%` | `65.20%` | `acc` |
| PIQA (1,838) | `55.39%` | `54.73%` | `acc` |
| WinoGrande (1,267) | `51.38%` | `51.54%` | `acc` |
| ARC-Easy (2,376) | `44.28%` | `41.84%` | `acc` |
| HellaSwag (10,042) | `28.25%` | `28.11%` | `acc_norm` |
| ARC-Challenge (1,172) | `24.15%` | `23.72%` | `acc_norm` |

**Honest limitations right now:**
- The current end-to-end local checkpoint (`485M` pretrain + anneal tokens on `163M` parameters, `~3 tokens/param`) is heavily undertrained by scaling-law standards (`~20–40 tokens/param` is where small models become strong at multi-step arithmetic and code generation). Held-out bits-per-byte drops consistently across stages (`Blind_Unseen200_STEM`: `1.10 -> 0.98`, `HumanEval BPB`: `0.69 -> 0.57`, `GroundedQA`: `1.26 -> 0.93`), and tool-call / abstention / anti-hallucination mechanics work reliably, while free-form multi-step GSM8K (`3.3%` pass@1 / `5.0%` maj@4) and HumanEval (`2.5%` pass@1) remain modest until the model sees 2B–4B tokens.
- Notice also the `SciQ` drop between `Stage-2` (`72.5%`) and `Stage-4v4` (`65.2%`): that SFT run completed before `--sft-replay-cache` (12% Stage-2 pretrain replay) and live assistant-masked MTP were added to `train_slm_v2.py`. Future runs use replay by default to avoid base-completion forgetting.
- Training a 2B–4B token run on the `v10-si1-text` (`81M` deep-and-thin) and `v10-final-text` (`143M`) presets is the main upcoming milestone.

---

## Visual Preview

![consider showcase preview](assets/consider-preview.gif)

- Full 720p video with procedurally synthesized audio: [assets/consider-showcase.mp4](assets/consider-showcase.mp4)
- Generator script: [scripts/generate_showcase_video.py](scripts/generate_showcase_video.py)

---

## Quickstart

### 1. Rust Workspace (Core Runtime, Safety Interlock, Codec, Vision, Inspector)

```bash
# Run full CPU workspace tests and clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Run the 80 ms telemetry inspector (terminal demo, web dashboard, or live mic)
cargo run -p cognitive-inspector -- --demo
cargo run -p cognitive-inspector -- --web --port 7878
cargo run -p cognitive-inspector -- --list-devices

# Run WGPU/WGSL GPU compute tests (Vulkan / DX12 / Metal)
cargo test --release -p cognitive-compute --features gpu -- --nocapture

# Build a small demo bundle (SafeTensors + ONNX Opset 18) and run simulated 3-modality loop
cargo run --release -p cognitive-train -- demo-pipeline --out-dir ./out_demo --steps 20
cargo run --release -p cognitive-inspector -- --sim-omni --model-dir ./out_demo --int8 --ticks 12
```

### 2. PyTorch Training, Post-Training & Evaluation (`integrations/pytorch/`)

```bash
# Curate decontaminated organic Stage 1/2/3 datasets (zero proprietary API calls)
python integrations/pytorch/prepare_dataset_v2.py --out-dir ./data_v22

# Pretrain text-only v10-final (143M) with NorMuon + Polar Express + compact BF16 checkpoints
python integrations/pytorch/train_slm_v2.py \
  --token-cache ./data_v22/stage1_v22_sd.tokbin \
  --tokenizer ./tokenizer_sd.json \
  --out-dir ./runs/stage1_v10_text \
  --preset v10-final-text --save-bf16 \
  --steps 24000 --batch-size 12 --grad-accum 2 --seq-len 512

# Multi-turn assistant-masked SFT with Stage-2 replay and live MTP preservation
python integrations/pytorch/train_slm_v2.py \
  --resume ./runs/stage1_v10_text \
  --sft-jsonl ./data_v22/text/stage3_sft_clean.jsonl \
  --sft-replay-cache ./data_v22/stage2_v22_sd.tokbin \
  --sft-replay-ratio 0.12 --sft-mtp-weight 0.15 \
  --tokenizer ./tokenizer_sd.json \
  --out-dir ./runs/stage3a_sft \
  --seq-len 2048 --chunked-ce --save-bf16

# Programmatic 5-domain RLVR (True Dr. GRPO + DAPO + Overlong Masking + Goldilocks sampling)
python integrations/pytorch/train_rlvr_v10.py \
  --init-from ./runs/stage3a_sft \
  --tokenizer ./tokenizer_sd.json \
  --tasks-jsonl ./data_v22/text/stage4_rlvr_tasks_v3.jsonl \
  --out-dir ./runs/stage4_rlvr --build-tasks --goldilocks --save-bf16

# Export BF16 + SwiGLU MTP GGUF and benchmark via EleutherAI lm-eval-harness
python integrations/pytorch/convert_consider_to_gguf.py \
  --ckpt ./runs/stage4_rlvr \
  --tokenizer ./tokenizer_sd.json \
  --out ./runs/consider_v10_bf16_mtp.gguf

python integrations/pytorch/run_lm_eval_consider.py \
  --ckpt ./runs/stage4_rlvr \
  --tokenizer ./tokenizer_sd.json \
  --tasks arc_easy,arc_challenge,piqa,winogrande,hellaswag,sciq \
  --batch-size 32 \
  --out-json ./runs/lm_eval_out.json
```

---

## Repository Layout

```text
crates/
├── cognitive-core/       # Hybrid memory engine, immutable constitution, memmap2 store, BLAKE3 snapshots
├── cognitive-compute/    # ComputeBackend trait: CpuBackend + WgpuBackend (WGSL kernels)
├── cognitive-runtime/    # Lock-free rtrb rings, 80 ms DuplexRuntime, session persistence, sleep replay
├── cognitive-perception/ # Streaming text/audio/vision encoders, EchoTracker, rule operator
├── cognitive-media/      # Bidirectional OS mic/speaker I/O (cpal) and 80 ms resampler
├── cognitive-actions/    # ActionExecutor gated by single-use BLAKE3 ApprovedAction tokens
├── cognitive-tokenizer/  # 32K MorphBPE byte-level tokenizer (morphbpe-v2 single-digit splitting)
├── cognitive-codec/      # 80 ms (12.5 Hz) 1D-Conv + 8-stage RFSQ audio codec
├── cognitive-vision/     # Foveated dual-stream preprocessor, temporal patch cache, 2D-RoPE encoder
├── cognitive-lm/         # Rust Omni-LM backbone (CognitiveBlock, TMRoPE, mHC, MTP, depth TTS)
├── cognitive-export/     # Pure-Rust binary Protobuf ONNX (IR v9, Opset 18) exporter
├── cognitive-train/      # Native Rust streaming GPU training CLI & export pipeline
├── cognitive-infer/      # 80 ms stateful KV-cache + INT8 inference engine
└── cognitive-inspector/  # Terminal telemetry (--demo / --live-omni) and local web UI (--web)
integrations/
└── pytorch/              # 1:1 PyTorch/HF models (consider_hf), v10 trainer, RLVR/DPO, GGUF & eval tools
```

---

## Roadmap

- [x] Rust 14-crate core: 80 ms duplex runtime, immutable `ConstitutionalCore`, `BLAKE3` `ApprovalInterlock`, `MorphBPE`, RFSQ codec, foveated vision, ONNX exporter, and INT8 streaming inference.
- [x] `v10-final` architecture validated across 44+ isolated ablations with 1:1 PyTorch/Rust/ONNX/GGUF weight parity.
- [x] Single-digit `morphbpe-v2` tokenizer with 100% C++ `llama.cpp` parity and native lossless SwiGLU `draft-mtp` support.
- [x] Decontaminated organic dataset builder (`prepare_dataset_v2.py`), assistant-masked SFT with replay/MTP preservation, and programmatic 5-domain RLVR (`train_rlvr_v10.py`).
- [x] Multi-prompt batched zero-sync RLVR rollout engine inside `train_rlvr_v10.py` (`6.5x` rollout speedup with `B=1` exact parity).
- [ ] Full Chinchilla-balanced 2B–4B token pretraining runs on `v10-si1-text` (81M) and `v10-final-text` (143M) with public `lm-eval-harness` results.
- [ ] Publish clean upstream `llama.cpp` PR / standalone patch branch for the `consider` architecture.

---

## Contributing & License

Issues, bug reports, benchmarks on other GPUs (NVIDIA, ROCm, Metal), and PRs are welcome. Please run `cargo test --workspace` and `python -m py_compile` on touched Python scripts before opening a PR.

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
