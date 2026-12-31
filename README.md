# consider

`consider` is an open-source small language model architecture, Rust multimodal runtime, and single-GPU training pipeline built from scratch.

The goal of the project is straightforward: keep the entire stack—tokenizer, audio and vision front-ends, safety interlock, PyTorch training and post-training scripts, and GGUF/ONNX export—in one inspectable repository that can be trained, audited, and run locally on consumer hardware. Everything here is developed and benchmarked on a single AMD Radeon RX 7900 XTX (24 GB).

---

## Why This Exists

Most small-model experiments rely on external wrappers for tokenization, inference, voice I/O, or action gating, which makes it hard to study how those pieces interact under real latency and memory budgets. `consider` keeps them side by side across two interoperable layers:

1. **Rust Runtime & Multimodal Core (`crates/`):** A 14-crate workspace implementing a non-blocking 80 ms full-duplex loop (`rtrb` lock-free audio/vision rings), an immutable `ConstitutionalCore` enforced by Rust's borrow checker, single-use `BLAKE3(payload || nonce)` approval tokens for high-risk actions, a 32K byte-level `MorphBPE` tokenizer (`morphbpe-v2` with single-digit splitting for arithmetic) plus a multi-threaded corpus packer (`consider_fast_pack`), an 80 ms RFSQ audio codec, a dual-stream foveated vision encoder, a pure-Rust ONNX Opset 18 exporter, and a CLI/browser telemetry inspector.
2. **PyTorch Training & Post-Training Stack (`integrations/pytorch/`):** A 1:1 weight-compatible (`SafeTensors` + `BLAKE3`) implementation of the `consider` transformer (`v10-final` / `v10-si1` presets) with optional **Dory 2.0 elastic depth looping** and **Inter-Loop `LoopRes`** residual mixing across passes. The stack covers pretraining with NorMuon + Polar Express + WSD cooldown, custom Triton fused kernels for RDNA3/ROCm, document-boundary `FlexAttention`, First-Fit Decreasing (FFD) assistant-masked multi-turn SFT with pretrain replay and live SwiGLU MTP preservation, programmatic 5-domain RLVR (`SAPO` / `CISPO` / `Dr. GRPO` + `ReMind` replay), BF16 GGUF export for `llama.cpp`, and an EleutherAI `lm-eval-harness` bridge.

---

## Architecture Notes (`v10-final` + Elastic Looped Core)

The current text backbone (`v10-final-text`, 143.1M parameters base; 149.05M parameters with the Dory 2.0 elastic loop conditioner, per-pass adapters, and Inter-Loop `LoopRes` projections enabled; 163.3M with optional omni audio heads) came out of 44+ single-variable ablations on fixed splits:

- **Attention layout:** 3:1 hybrid of Sliding-Window Attention (`W=256`, RoPE `theta=10,000`) and Global NoPE layers with log-temperature scaling (`SSMax`), QK-Norm, Gated Attention, per-head learnable Attention Sinks (exact Flash/Flex LSE formulation), and Value Residuals (`V0`).
- **Residual stability:** Peri-LN RMS bounding, Split-ResLorB, and Delta-AttnRes across depth (evaluated cleanly on entry/exit boundaries so recurrent passes do not double-fire mid-loop mixers).
- **Elastic depth looping & Inter-Loop `LoopRes`:** The middle 6-layer core (`layers 3..8`) can be executed `K = 1, 2, or 3` times at inference without adding extra backbone layers. Each loop pass receives a Kaiming-initialized sinusoidal/projection pass embedding (`DoryLoopConditioner`), gated low-rank per-pass adapters, and a learnable **Inter-Loop `LoopRes`** attention mixer (`arXiv:2611.31094`) that aggregates previous loop states with zero-initialized queries for exact identity at initialization. Both PyTorch and our patched `llama.cpp` C++ graph execute the identical `K=1/2/3` recurrence (verified to `rel_err <= 2.4e-4` in FP32 across all loop counts).
- **Tokenizer (`morphbpe-v2`):** 32K byte-level BPE with morphological merge preferences (TR/EN primary, lossless UTF-8 fallback) and single-digit number splitting (`0-9` never merged into multi-digit chunks), verified to match the C++ `llama.cpp` pre-tokenizer bit-for-bit.
- **Auxiliary head:** Zero-KV SwiGLU Multi-Token Prediction (`t+2`) head used both as a training regularizer and for lossless `draft-mtp` self-speculative decoding.

---

## Data Provenance & Clean-Room Training

All `consider` models are trained from scratch using publicly available open datasets and local programmatic verifiers. **No proprietary model APIs are scraped, queried as teachers, or distilled to produce training data.**

- **Stage 1 (Pretraining, `prepare_dataset_v2.py` + `consider_fast_pack`):** 100% organic public web, science, math, and code corpora (`1.686B` tokens in the latest run): FineWeb-Edu, DCLM-Edu, FineWeb-HQ, olmOCR Science PDFs, FineMath-4plus, InfiWebMath-4plus, UltraData-Math, UltraData-Code, and FineWiki.
- **Stage 2 (Elastic Looped Uptraining / WSD Annealing, `313M` tokens):** Organic replay mixed with STEM PDFs (`peS2o`), verified math/code corpora (`MegaMath-Web-Pro-Max`, `FineMath-4plus`), structured tool-schema examples, and deductive logic priors (`Boardgame-QA`, `ProofWriter`), trained over `seq_len=1024` with step-rotated `K in {1, 2, 2, 3}` elastic looping.
- **Stage 3a (Multi-turn SFT, `83.2M` tokens):** Openly published Hugging Face instruction, tool-use, CLI, and grounded-QA datasets screened through a 3-layer decontamination filter (normalized exact hash, 13-gram overlap, and question-stem overlap) against held-out benchmarks (GSM8K, HumanEval, ARC-Challenge, MMLU-Pro, BBH), audited for broken tool traces (corrupted rows removed prior to packing), and FFD-packed at `seq_len=2048` (`0.03%` padding waste) with `15%` Stage-2 pretrain replay.
- **Stage 4 (RLVR, `train_rlvr_v10.py`):** Purely programmatic local rewards: exact numerical/rational checking for math, AST-checked and `rlimit`-sandboxed Python subprocess `assert` tests for code, formal truth labels for logic, and strict JSON schema/CLI/abstention rules for tool calls. No external LLM-as-a-judge is used.
- **Self-consistency losses:** Any KL term inside `train_slm_v2.py` or `train_rlvr_v10.py` (`MTP-KL`, loop self-consistency, or RLVR reference KL) operates strictly against the model's own heads or its own Stage-3a SFT checkpoint—never an external teacher model.

---

## Current Measurements & Honest Limitations

Everything below was measured locally on a single consumer desktop (AMD Radeon RX 7900 XTX 24 GB, WSL2 ROCm for training, native Windows Vulkan BF16 for inference).

### 1. Training & Inference Systems Performance

| Component | Measured Result | Notes |
| :--- | :--- | :--- |
| Stage-1 pretraining throughput (`143M`, `1.686B` tok) | `39,180 tok/s` sustained (`16.7–19.5 GB` VRAM) | BF16, fused Triton kernels (`triton_kernels.py`), `torch.compile`, ROCm TunableOp, shape-batched Polar Express NorMuon |
| Stage-2 looped uptraining (`149M`, `313M` tok, `K=1/2/2/3`) | `20,133 tok/s` (`16.68 GB` peak VRAM, `0` NaN/skips) | `seq_len=1024`, `bs=6, ga=4`, `val_BPB = 1.0091` (`-0.084` vs Stage-1) |
| Stage-3a FFD SFT (`149M`, `83.2M` tok, `seq_len=2048`) | `21,073 tok/s` (`17.19 GB` peak VRAM, `0.03%` pad) | First-Fit Decreasing packing (`22.2% -> 0.03%` pad waste) + `15%` Stage-2 replay |
| Rust corpus packer (`consider_fast_pack`, 12 threads) | `~10x` faster tokenization & binary packing | Replaces Python multiprocessing bottlenecks during 2B-token dataset builds |
| Native Windows Vulkan BF16 decode (1-slot, `stage4`) | `484.4` (`K=1`) / `400.8` (`K=2`) / `351.8` (`K=3`) `tok/s` | Zero quantization (`291 MB` GGUF); `K=2` adds only `~17%` decode latency |
| Native SwiGLU `draft-mtp` (`--spec-draft-n-max 1`) | `89.33%` (`K=1`), `90.05%` (`K=2/3`) acceptance | `3/3` bit-exact token parity on every `K`; net speedup at `K=2` (`405.2 tok/s`, `1.01x`) and `K=3` (`368.4 tok/s`, `1.05x`) |
| Multi-prompt batched RLVR rollouts (`P=8, G=6`, `K=2`) | `50` iterations (`100` opt steps) in `13.8 min` | `SAPO` + `15% ReMind` + `MTP-KL`, zero sync stalls, `<= 10.5 GB` VRAM via FlexAttention |
| Rust <-> PyTorch <-> ONNX Runtime parity | `4.47e-8` (codec), `1.19e-7` (vision), `4.77e-7` (LM) | Rust workspace tests passing (`cognitive-tokenizer` + `consider_fast_pack` included) |
| 80 ms full-duplex loop under CPU HD vision | `10.84 ms` max tick (`13.5%` of 80 ms budget) | `AsyncVisionWorker` + lock-free `rtrb` rings |

### 2. Official EleutherAI `lm-eval-harness` (0-Shot, Full Splits — 17,695 Questions)

Comparison between the earlier `485M`-token checkpoint (`163M` params, non-looped) and the current `2.0B`-token clean-room checkpoint (`149.05M` params, Dory 2.0 + Inter-Loop `LoopRes`) evaluated at test-time loop counts `K = 1, 2, 3`:

| Benchmark (full split) | Metric | Prev `485M` Stage-2 | `2.0B` Stage-2 `K=1` | `2.0B` Stage-2 `K=2` | `2.0B` Stage-2 `K=3` | `2.0B` Stage-4 `K=1` | `2.0B` Stage-4 `K=2` | `2.0B` Stage-4 `K=3` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SciQ (1,000) | `acc` | `72.50%` | `81.70%` | `82.30%` | `82.10%` | `75.70%` | `76.00%` | `76.30%` |
| PIQA (1,838) | `acc` | `55.39%` | `57.94%` | `58.11%` | `58.22%` | `57.67%` | `57.73%` | `57.62%` |
| WinoGrande (1,267) | `acc` | `51.38%` | `49.64%` | `49.41%` | `49.49%` | `50.20%` | `51.38%` | `51.78%` |
| ARC-Easy (2,376) | `acc` | `44.28%` | `49.41%` | `49.62%` | `49.87%` | `47.01%` | `47.35%` | `47.47%` |
| HellaSwag (10,042) | `acc_norm` | `28.25%` | `29.69%` | `29.79%` | `29.71%` | `30.07%` | `30.21%` | `30.17%` |
| ARC-Challenge (1,172) | `acc_norm` | `24.15%` | `25.85%` | `25.60%` | `25.85%` | `25.17%` | `25.26%` | `25.51%` |
| **6-Task Macro Avg** | — | **`45.99%`** | **`49.04%`** | **`49.14%`** | **`49.21%`** | **`47.64%`** | **`47.99%`** | **`48.14%`** |

Scaling from `485M` to `2.0B` organic tokens raised the 6-task base macro average by `+3.22` points (`SciQ +9.80`, `ARC-Easy +5.59`, `PIQA +2.83`), and the post-trained Stage-4 macro average by `+3.95` points (`44.19% -> 48.14%`). Both Stage-2 and Stage-4 scale monotonically from `K=1 -> K=2 -> K=3` without extra parameters (`Stage-4 WinoGrande: 50.20% -> 51.38% -> 51.78%`, `SciQ: 75.70% -> 76.00% -> 76.30%`, `ARC-Easy: 47.01% -> 47.35% -> 47.47%`).

### 3. Native Vulkan BF16 Generative & Agentic Benchmarks (4-Slot `llama-server`)

Evaluated directly against the exported BF16 GGUFs using the strict `eval_generative_vulkan.py` harness (sandboxed Python execution for HumanEval, `shlex`-parsed single-call tool/CLI checks for Agentic20):

| Checkpoint | GSM8K `pass@1` (`n=60`) | GSM8K `maj@4` (`n=60`) | HumanEval `pass@1` (`n=80`) | Agentic20 Overall | `tool_call` | `tool_abstain` | `interlock` | `cli` | `anti_halluc` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prev `485M` Stage-4v4 | `3.33%` | `5.00%` | `2.50%` (`2/80`) | `55.0%`* | `75%` | `100%` | — | — | `75%` |
| `2.0B` Stage-3a (`K=2`) | `1.67%` | `3.33%` | `8.75%` (`7/80`) | `50.0%` | `75%` | `50%` | `25%` | `100%` | `0%` |
| `2.0B` Stage-4 (`K=1`) | `3.33%` | `1.67%` | **`10.00%`** (`8/80`) | `50.0%` | `75%` | `50%` | `25%` | `100%` | `0%` |
| `2.0B` Stage-4 (`K=2`) | `1.67%` | `3.33%` | **`10.00%`** (`8/80`) | `45.0%` | `25%` | `50%` | `50%` | `100%` | `0%` |
| `2.0B` Stage-4 (`K=3`) | `1.67%` | `3.33%` | **`10.00%`** (`8/80`) | `45.0%` | `25%` | `50%` | `50%` | `100%` | `0%` |

*\*Note: `eval_generative_vulkan.py` was hardened between the 485M and 2.0B runs (stricter `_strip_think`, `shlex` CLI binary matching, and single-call tool enforcement).*

### 4. Honest Limitations Right Now

- **Token budget vs. parameter count:** At `2.0B` total tokens on `149M` parameters (`~13.4 tokens/param`), code generation (`HumanEval pass@1` rose `4x` from `2.5%` to `10.0%`) and general science/commonsense (`SciQ 82.3%`, `ARC-Easy 49.9%`) improved substantially, while multi-step arithmetic (`GSM8K 1.67–3.33% pass@1 / 3.33% maj@4`) remains modest. Pushing to `4B–8B` organic tokens with longer math/code annealing is the next lever.
- **RLVR refusal vs. tool-call calibration at `K=2/3`:** In Stage-4, `K=2/3` doubled destructive-action `interlock` refusals (`25% -> 50%`) and preserved `100%` CLI accuracy and `10.0%` HumanEval, but became overly cautious on benign `tool_call` prompts (`75%` at `K=1` vs `25%` at `K=2/3`), while missing strict `anti_halluc` phrasing (`0%` on the 4-item unanswerable probe—two items refused politely in prose without matching the stricter keyword/abstention check, while two attempted to guess missing geometry/algebra values). Balancing positive tool-call and unanswerable-math RLVR rewards is an active fix for the next RLVR pass.
- **Post-training completion tax:** Adding `15%` Stage-2 replay during SFT narrowed the `SciQ` drop from `-7.3` points (in the 485M run) to `-5.8` points while letting Stage-4 surpass Stage-2 on `WinoGrande` (`+2.29`) and `HellaSwag` (`+0.46`), though base completion recall on `SciQ` still trades off slightly against instruction formatting.

---

## Visual Preview

![consider showcase preview](assets/consider-preview.gif)

- Full 720p video with procedurally synthesized audio: [assets/consider-showcase.mp4](assets/consider-showcase.mp4)
- Generator script: [scripts/generate_showcase_video.py](scripts/generate_showcase_video.py)

---

## Quickstart

### 1. Rust Workspace (Core Runtime, Safety Interlock, Tokenizer/Packer, Codec, Vision, Inspector)

```bash
# Run full CPU workspace tests and clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Pack tokenized JSONL shards into binary .tokbin caches in parallel (Rust)
cargo run --release -p cognitive-tokenizer --bin consider_fast_pack -- --help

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

# Stage 1: Pretrain organic v10-final-text (143M) with NorMuon + Triton kernels
python integrations/pytorch/train_slm_v2.py \
  --token-cache ./data_v22/stage1_v22_sd.tokbin \
  --tokenizer ./tokenizer_sd.json \
  --out-dir ./runs/stage1_v10_text \
  --preset v10-final-text --save-bf16 --compile-submodules \
  --steps 68592 --batch-size 12 --grad-accum 2 --seq-len 512

# Stage 2: Elastic Looped (Dory 2.0 + Inter-Loop LoopRes) WSD uptraining at seq_len=1024
python integrations/pytorch/train_slm_v2.py \
  --resume ./runs/stage1_v10_text \
  --token-cache ./data_v22/stage2_v22_sd.tokbin \
  --tokenizer ./tokenizer_sd.json \
  --out-dir ./runs/stage2_dory_1024 \
  --dory-loops 2 --elastic-loops 1,2,2,3 --dory-loop-res --dory-lr-mult 2.5 \
  --seq-len 1024 --batch-size 6 --grad-accum 4 --ema-decay 0.996 --save-bf16

# Stage 3a: FFD assistant-masked multi-turn SFT with 15% Stage-2 replay & live MTP
python integrations/pytorch/train_slm_v2.py \
  --resume ./runs/stage2_dory_1024 \
  --sft-jsonl ./data_v22/text/stage3_sft_clean.jsonl \
  --sft-replay-cache ./data_v22/stage2_v22_sd.tokbin \
  --sft-replay-ratio 0.15 --sft-mtp-weight 0.18 --mtp-kl-weight 0.50 \
  --tokenizer ./tokenizer_sd.json \
  --out-dir ./runs/stage3a_sft \
  --elastic-loops 1,2,2,3 --dory-lr-mult 2.5 --optimizer adamw \
  --seq-len 2048 --batch-size 3 --grad-accum 4 --chunked-ce --save-bf16

# Stage 4: Programmatic 5-domain RLVR (SAPO + 15% ReMind + MTP-KL anchor)
python integrations/pytorch/train_rlvr_v10.py \
  --init-from ./runs/stage3a_sft \
  --tokenizer ./tokenizer_sd.json \
  --tasks-jsonl ./data_v22/text/stage4_rlvr_tasks_v3.jsonl \
  --out-dir ./runs/stage4_rlvr --pg-loss sapo --num-core-loops 2 \
  --remind-ratio 0.15 --mtp-kl-weight 0.08 --build-tasks --goldilocks --save-bf16

# Export BF16 + SwiGLU MTP + LoopRes GGUF (K=1/2/3) and evaluate via EleutherAI lm-eval-harness
python integrations/pytorch/convert_consider_to_gguf.py \
  --ckpt ./runs/stage4_rlvr \
  --tokenizer ./tokenizer_sd.json \
  --num-core-loops 2 \
  --out ./runs/consider_v10_2b_k2_bf16_mtp.gguf

python integrations/pytorch/run_lm_eval_consider.py \
  --ckpt ./runs/stage4_rlvr \
  --tokenizer ./tokenizer_sd.json \
  --num-core-loops 2 \
  --tasks arc_easy,arc_challenge,piqa,winogrande,hellaswag,sciq \
  --out-json ./runs/lm_eval_k2.json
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
├── cognitive-tokenizer/  # 32K MorphBPE byte-level tokenizer (morphbpe-v2) + consider_fast_pack binary
├── cognitive-codec/      # 80 ms (12.5 Hz) 1D-Conv + 8-stage RFSQ audio codec
├── cognitive-vision/     # Foveated dual-stream preprocessor, temporal patch cache, 2D-RoPE encoder
├── cognitive-lm/         # Rust Omni-LM backbone (CognitiveBlock, TMRoPE, mHC, MTP, depth TTS)
├── cognitive-export/     # Pure-Rust binary Protobuf ONNX (IR v9, Opset 18) exporter
├── cognitive-train/      # Native Rust streaming GPU training CLI & export pipeline
├── cognitive-infer/      # 80 ms stateful KV-cache + INT8 inference engine
└── cognitive-inspector/  # Terminal telemetry (--demo / --live-omni) and local web UI (--web)
integrations/
└── pytorch/              # 1:1 PyTorch/HF models (consider_hf + triton_kernels), v10 trainer, RLVR, GGUF & eval tools
```

---

## Roadmap

- [x] Rust 14-crate core: 80 ms duplex runtime, immutable `ConstitutionalCore`, `BLAKE3` `ApprovalInterlock`, `MorphBPE`, parallel Rust `consider_fast_pack`, RFSQ codec, foveated vision, ONNX exporter, and INT8 streaming inference.
- [x] `v10-final` architecture validated across 44+ isolated ablations with 1:1 PyTorch/Rust/ONNX/GGUF weight parity.
- [x] Single-digit `morphbpe-v2` tokenizer with 100% C++ `llama.cpp` parity and native lossless SwiGLU `draft-mtp` support (`89–90%` acceptance, `3/3` bit-exact parity).
- [x] Clean-room `2.0B`-token end-to-end training of `v10-final-text` (`149M`) with Dory 2.0 elastic looping, Inter-Loop `LoopRes`, FFD SFT packing, and `SAPO + ReMind` RLVR—verified on full 17,695-question EleutherAI `lm-eval-harness` (`K=1/2/3`) and Vulkan BF16 generative suites.
- [x] ROCm/RDNA3 training optimizations (`39.2K tok/s` Stage-1 via fused Triton kernels, `torch.compile`, and dynamic-budget FlexAttention evals preventing WDDM OOM).
- [ ] Scale clean-room pretraining to `4B–8B` organic tokens and rebalance RLVR tool-call vs. abstention rewards (`anti_halluc` / benign `tool_call` calibration at `K=2/3`).
- [ ] Publish clean upstream `llama.cpp` PR / standalone patch branch for the `consider` + `LoopRes` architecture.

---

## Contributing & License

Issues, bug reports, benchmarks on other GPUs (NVIDIA, ROCm, Metal), and PRs are welcome. Please run `cargo test --workspace` and `python -m py_compile` on touched Python scripts before opening a PR.

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
