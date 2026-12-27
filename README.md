# consider

**A living, full-duplex, online-learning hybrid cognitive memory core in Rust with compile-time safety guarantees.**

Instead of the traditional "wait for message -> generate reply" loop, `consider` models the division of labor found in human cognition inside a deterministic 80 ms Rust core:

- **Four-Channel Hybrid Memory:** $O(1)$ static base recall (`r_0`), uncertainty-aware episodic slots (`r_1`), multi-timescale Huber-resilient intuition matrices (`r_2`), and a sparse saturating Hebbian association graph (`r_3`).
- **Effortless Recall vs. Deliberate Thought & Consolidation:** Familiar knowledge resolves in a single step without invoking reasoning; novel problems enter an iterative, cancellable Sinkhorn-Knopp mHC rule loop ($\Phi_\theta$) and promote to fast recall only through repetition. When memory is full, outgoing slots are blended with their associative neighbors and melted into slow intuition rather than discarded.
- **Full-Duplex 80 ms Presence & Orthogonal Circuit Breaker:** Listens continuously without interrupting unfinished sentences (`SilentObserve` / `ListenBackchannel`), while overriding politeness in real danger via activation-level orthogonal suppression (`EmergencyInterrupt`).
- **Compile-Time Constitution & Cryptographic Consent:** Online learning can never obtain `&mut` access to `Arc<ConstitutionalCore>`. Financial, irreversible, or high-risk actions remain deterministically locked until unlocked by a single-use `BLAKE3(payload || nonce)` user approval.

---

## Vision Film (Code-Generated)

![consider showcase preview](assets/consider-preview.gif)

- **Watch Full Film (720p + original synthesized score):** [assets/consider-showcase.mp4](assets/consider-showcase.mp4)
- **Procedural Cinema Generator:** [scripts/generate_showcase_video.py](scripts/generate_showcase_video.py)

---

## Quickstart

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

**Verified Contract (13/13 tests):**
- **5 Mathematical Invariants:** Sinkhorn-Knopp Birkhoff norm preservation ($1 \pm 10^{-5}$, spectral norm $\le 1$), 10,000-step clamp-free Hebbian closure in $[0, 1]$, familiarity closure $\nu_t \in [0, 1]$, Huber-delta resistance to $\|e\|_2 = 10^4$ outliers, and circuit-breaker orthogonality ($|\hat{v}_{\text{veto}}^\top \mathcal{M}(\hat{q})| < 10^{-5}$).
- **4 Behavioral Scenarios + Async Cancellation + Compile-Time Proof:** Instant base recall (`2x2`), repetition-driven promotion and neighbor-enriched consolidation (`347x82`), live emergency interrupt, single-use `BLAKE3` action interlock, `CancellationToken` mid-loop abort, and a `compile_fail` doctest proving `ConstitutionalCore` immutability.

### Module Layout

```text
crates/cognitive-core/src/
├── constitution.rs      # Read-only Arc<ConstitutionalCore>
├── memory/
│   ├── engram.rs        # O(1) LSH static base store (r_0)
│   ├── episodic.rs      # Uncertainty-aware k-WTA & HeLa-Mem consolidation (r_1)
│   ├── cms_matrix.rs    # Hope CMS + MIRAS-YAAD Huber + RWKV-7 (r_2)
│   ├── hebbian.rs       # Clamp-free [0,1] sparse CSR association graph (r_3)
│   └── familiarity.rs   # Head-wise symmetric familiarity tracker (C_t, nu_t)
├── circuit_breaker.rs   # Activation-level orthogonal circuit breaker
├── arbitrator.rs        # KAIST reliability arbitrator, Sinkhorn mHC & Phi_theta
├── duplex.rs            # 80 ms full-duplex communication gate (w_1 > w_4)
├── interlock.rs         # Private-constructor ApprovedAction & BLAKE3 interlock
└── cell.rs              # Integrated CognitiveCell (sync + cancellable async)
```

---

## TODO

Planned capabilities not yet implemented in Phase 1:

- [ ] **Fused GPU Kernels (`burn` + `cubecl`):** Port matrix, CMS, and mHC operations to portable CUDA, ROCm/HIP, and Vulkan/WGPU backends.
- [ ] **DRAM-Offload Engram (`memmap2`):** Memory-mapped $O(1)$ static base tables at million-entry scale with predictive prefetching.
- [ ] **Real-Time 80 ms Audio/Video Pipeline (`rtrb` / `crossbeam`):** Lock-free ring buffers, live sensory capture, and self-voice echo tracking.
- [ ] **Multimodal Encoders & Trained $\Phi_\theta$:** Vision, streaming audio codec, and text encoders paired with learned latent rule operators.
- [ ] **Syntactic Completion Estimator:** Streaming clause-completion and natural backchannel timing model for agglutinative and head-final languages.
- [ ] **Zero-Copy Persistence & Live Telemetry:** Checkpointing for episodic slots, CMS matrices, and Hebbian graphs with a real-time inspection UI.
