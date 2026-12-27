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

# Run portable WGPU/WGSL GPU compute kernel parity tests (Vulkan / DX12 / Metal)
cargo test -p cognitive-compute --features gpu -- --nocapture
```

**Verified Contract (20/20 tests including GPU hardware parity):**
- **5 Mathematical Invariants:** Sinkhorn-Knopp Birkhoff norm preservation ($1 \pm 10^{-5}$, spectral norm $\le 1$), 10,000-step clamp-free Hebbian closure in $[0, 1]$, familiarity closure $\nu_t \in [0, 1]$, Huber-delta resistance to $\|e\|_2 = 10^4$ outliers, and circuit-breaker orthogonality ($|\hat{v}_{\text{veto}}^\top \mathcal{M}(\hat{q})| < 10^{-5}$).
- **4 Behavioral Scenarios + Compile-Time Proof:** Instant base recall (`2x2`), repetition-driven promotion and neighbor-enriched consolidation (`347x82`), live emergency interrupt, single-use `BLAKE3` action interlock, and a `compile_fail` doctest proving `ConstitutionalCore` immutability.
- **Phase 2 Systems & GPU Verification:** `MmapEngramStore` bit-exact parity + prefetch + tamper rejection, `BLAKE3`-signed memory snapshot roundtrip, lock-free `rtrb` backlog dropping, non-blocking emergency preemption of slow background $\Phi_\theta$, and `WgpuBackend` vs `CpuBackend` fused WGSL shader parity (`max diff 1.49e-8` verified on Vulkan).

### Workspace Layout

```text
crates/
├── cognitive-core/       # 6-stage F_system engine, immutable constitution, memmap2 Engram & BLAKE3 snapshots
├── cognitive-compute/    # Portable ComputeBackend: CpuBackend + optional WgpuBackend (WGSL fused kernels)
└── cognitive-runtime/    # Lock-free rtrb SPSC audio/video/text rings & non-blocking 80 ms DuplexRuntime
```

---

## TODO

Planned capabilities not yet implemented:

- [ ] **Multimodal Neural Encoders & Trained $\Phi_\theta$:** Vision, streaming audio codec (e.g., Mimi), and text encoders paired with trained latent rule operator weights.
- [ ] **Syntactic Completion Estimator:** Streaming clause-completion ($\psi_{\text{end}}$) and natural backchannel ($\psi_{\text{cue}}$) timing model for agglutinative and head-final languages.
- [ ] **Real Audio/Video Device Capture & Self-Voice Echo Tracking:** Live microphone/camera ingestion into `SensoryIngress` with real-time acoustic echo tracking.
- [ ] **Live Telemetry Inspector UI:** Real-time visualization of `TickTelemetry`, memory consolidation, Hebbian graph topology, and circuit-breaker activations.
- [ ] **Extended GPU Kernel Coverage (`burn` / `cubecl`):** Move full Sinkhorn-Knopp mHC loops, sparse CSR Hebbian updates, and end-to-end training onto fused GPU graphs.
