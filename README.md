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

# Run the live 80 ms full-duplex telemetry inspector demo (or real OS microphone capture!)
cargo run -p cognitive-inspector -- --demo
cargo run -p cognitive-inspector -- --list-devices
cargo run -p cognitive-inspector -- --live-mic --ticks 50

# Run portable WGPU/WGSL GPU compute, Sinkhorn-Knopp & VRAM autodiff training tests (Vulkan / DX12 / Metal)
cargo test --release -p cognitive-compute --features gpu -- --nocapture
```

**Verified Contract (33/33 workspace + GPU hardware tests):**
- **5 Mathematical Invariants:** Sinkhorn-Knopp Birkhoff norm preservation ($1 \pm 10^{-5}$, spectral norm $\le 1$), 10,000-step clamp-free Hebbian closure in $[0, 1]$, familiarity closure $\nu_t \in [0, 1]$, Huber-delta resistance to $\|e\|_2 = 10^4$ outliers, and Kahan-Parlett two-pass circuit-breaker orthogonality ($|\hat{v}_{\text{veto}}^\top \mathcal{M}(\hat{q})| < 10^{-5}$).
- **4 Behavioral Scenarios + Compile-Time Proof:** Instant base recall (`2x2`), repetition-driven promotion and neighbor-enriched consolidation (`347x82`), live emergency interrupt, single-use `BLAKE3` action interlock, and a `compile_fail` doctest proving `ConstitutionalCore` immutability.
- **Systems, Hardware Media & GPU Autodiff Verification:** `MmapEngramStore`, `BLAKE3`-signed memory/$\Phi_\theta$/adapter checkpoints, lock-free `rtrb` backlog dropping, live OS microphone capture (`cpal` WASAPI/CoreAudio/ALSA + lock-free 48 kHz→16 kHz 80 ms resampling), `LinearNeuralAdapter` (Mimi/ViT projection), `EchoTracker` self-voice cancellation, Turkish/English `SyntacticEstimator`, live `cognitive-inspector` CLI (`--demo`, `--list-devices`, `--live-mic`), and `WgpuBackend` WGSL kernels (`episodic_sim`, `cms_huber`, `hebbian_spmv`, `sinkhorn_mhc`, `phi_train_forward`, `phi_train_sgd`) + VRAM-resident `GpuEpisodicTable`, `GpuCmsState`, and `GpuTrainablePhi` verified on AMD Radeon RX 7900 XTX (Vulkan).

### Workspace Layout

```text
crates/
├── cognitive-core/       # 6-stage F_system engine, immutable constitution, memmap2 Engram & BLAKE3 snapshots
├── cognitive-compute/    # Portable ComputeBackend: CpuBackend + WgpuBackend (WGSL + Sinkhorn + GPU Phi autodiff)
├── cognitive-runtime/    # Lock-free rtrb SPSC audio/video/text rings & non-blocking 80 ms DuplexRuntime
├── cognitive-perception/ # Streaming text/audio/vision encoders, EchoTracker, agglutinative syntax & TrainableRuleOperator
├── cognitive-media/      # Hardware OS audio capture (cpal), 80 ms mono resampler & pluggable neural codec adapters
└── cognitive-inspector/  # Runnable live 80 ms full-duplex ANSI telemetry CLI (--demo / --list-devices / --live-mic)
```

---

## TODO

Completed milestones and future research directions:

- [x] **Streaming Multimodal Encoders & Trainable $\Phi_\theta$:** Deterministic text/audio/vision encoders + residual MLP `TrainableRuleOperator` with analytical SGD and `BLAKE3`-verified checkpoints (`cognitive-perception`).
- [x] **Agglutinative Syntactic Completion Estimator:** Streaming clause-completion ($\psi_{\text{end}}$) and backchannel ($\psi_{\text{cue}}$) timing for Turkish & English (`cognitive-perception::syntax`).
- [x] **Live OS Hardware Microphone Capture, Echo Tracking & Neural Codec Adapters:** Lock-free `cpal` WASAPI/CoreAudio/ALSA capture, 80 ms 16 kHz resampling, `EchoTracker` self-voice cancellation, and `BLAKE3`-verified `LinearNeuralAdapter` (`cognitive-media`).
- [x] **Live Telemetry Inspector CLI:** End-to-end 80 ms full-duplex ANSI telemetry dashboard supporting `--demo`, `--list-devices`, and `--live-mic` (`cognitive-inspector`).
- [x] **End-to-End GPU WGSL Shaders, Sinkhorn-Knopp & VRAM Autodiff Training:** GPU `hebbian_spmv`, batched `sinkhorn_mhc`, VRAM-resident `GpuEpisodicTable` & `GpuCmsState`, and full GPU forward/backward/SGD `GpuTrainablePhi` (`cognitive-compute --features gpu`).
- [ ] **Live Camera Capture & On-Device Pretrained Weights (ONNX / Mimi / ViT):** Stream real-time webcam frames and pretrained neural audio/vision weights into `LinearNeuralAdapter` and `SensoryIngress`.
