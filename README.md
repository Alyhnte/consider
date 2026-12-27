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

# Run the live 80 ms full-duplex telemetry inspector demo
cargo run -p cognitive-inspector -- --demo

# Run portable WGPU/WGSL GPU compute kernel parity & stress tests (Vulkan / DX12 / Metal)
cargo test --release -p cognitive-compute --features gpu -- --nocapture
```

**Verified Contract (30/30 workspace + GPU hardware tests):**
- **5 Mathematical Invariants:** Sinkhorn-Knopp Birkhoff norm preservation ($1 \pm 10^{-5}$, spectral norm $\le 1$), 10,000-step clamp-free Hebbian closure in $[0, 1]$, familiarity closure $\nu_t \in [0, 1]$, Huber-delta resistance to $\|e\|_2 = 10^4$ outliers, and Kahan-Parlett two-pass circuit-breaker orthogonality ($|\hat{v}_{\text{veto}}^\top \mathcal{M}(\hat{q})| < 10^{-5}$).
- **4 Behavioral Scenarios + Compile-Time Proof:** Instant base recall (`2x2`), repetition-driven promotion and neighbor-enriched consolidation (`347x82`), live emergency interrupt, single-use `BLAKE3` action interlock, and a `compile_fail` doctest proving `ConstitutionalCore` immutability.
- **Systems, Perception & GPU Verification:** `MmapEngramStore` bit-exact parity + prefetch + tamper rejection, `BLAKE3`-signed memory & $\Phi_\theta$ weight checkpoints, lock-free `rtrb` backlog dropping, self-voice echo cancellation (`EchoTracker`), Turkish/English agglutinative turn-taking (`SyntacticEstimator`), trainable residual MLP `RuleOperator` convergence, live `cognitive-inspector` CLI, and `WgpuBackend` WGSL kernels (`episodic_sim`, `cms_huber`, `hebbian_spmv`) + VRAM-resident `GpuEpisodicTable` & `GpuCmsState` (`max diff 1.49e-8` verified on Vulkan).

### Workspace Layout

```text
crates/
├── cognitive-core/       # 6-stage F_system engine, immutable constitution, memmap2 Engram & BLAKE3 snapshots
├── cognitive-compute/    # Portable ComputeBackend: CpuBackend + optional WgpuBackend (WGSL + VRAM-resident state)
├── cognitive-runtime/    # Lock-free rtrb SPSC audio/video/text rings & non-blocking 80 ms DuplexRuntime
├── cognitive-perception/ # Streaming text/audio/vision encoders, EchoTracker, agglutinative syntax & TrainableRuleOperator
└── cognitive-inspector/  # Runnable live 80 ms full-duplex ANSI telemetry dashboard CLI
```

---

## TODO

Planned capabilities and completed milestones:

- [x] **Streaming Multimodal Encoders & Trainable $\Phi_\theta$:** Deterministic text/audio/vision encoders + residual MLP `TrainableRuleOperator` with analytical SGD and `BLAKE3`-verified checkpoints (`cognitive-perception`).
- [x] **Agglutinative Syntactic Completion Estimator:** Streaming clause-completion ($\psi_{\text{end}}$) and backchannel ($\psi_{\text{cue}}$) timing for Turkish & English (`cognitive-perception::syntax`).
- [x] **Self-Voice Echo Tracking:** Least-squares acoustic echo cancellation (`EchoTracker`) preventing agent speaker feedback from triggering false VAD barge-in.
- [x] **Live Telemetry Inspector CLI:** End-to-end 80 ms full-duplex ANSI telemetry dashboard (`cognitive-inspector`).
- [x] **Extended GPU WGSL Shaders & VRAM-Resident State:** Added GPU CSR `hebbian_spmv.wgsl` and VRAM-resident `GpuEpisodicTable` + `GpuCmsState` (`cognitive-compute --features gpu`).
- [ ] **Live OS Hardware Media Capture & Neural Codecs:** Bind real microphone/camera devices (`cpal` / `nokhwa`) and pretrained neural audio/vision codecs (e.g., Mimi / ViT) directly into `SensoryIngress`.
- [ ] **End-to-End GPU Autodiff (`burn` / `cubecl`):** Train large multi-layer $\Phi_\theta$ and full Sinkhorn-Knopp mHC graphs directly on GPU.
