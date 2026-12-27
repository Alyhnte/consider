//! Zero-allocation per-layer KV-cache with sliding-window eviction for continuous
//! real-time 80 ms (`12.5 Hz`) full-duplex streaming inference.

/// Per-layer key/value cache storing `[num_heads][max_seq_len][head_dim]` with
/// **StreamingVLM Attention-Sink preservation** (MIT & NVIDIA, ICLR 2026):
/// when `len == max_seq_len`, the initial `sink_tokens` anchor slots (`0..sink_tokens`)
/// are NEVER evicted, preventing attention collapse during infinite live video/audio sessions!
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub num_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    /// Number of permanent initial Attention-Sink slots preserved across sliding eviction.
    pub sink_tokens: usize,
    /// Number of active cached positions (`<= max_seq_len`).
    pub len: usize,
    /// Flat `[num_heads * max_seq_len * head_dim]` rotated keys.
    pub k: Vec<f32>,
    /// Flat `[num_heads * max_seq_len * head_dim]` values.
    pub v: Vec<f32>,
}

impl LayerKvCache {
    #[must_use]
    pub fn new(num_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let msl = max_seq_len.max(1);
        let cap = num_heads * msl * head_dim;
        // Preserve up to 4 initial Attention Sinks when window allows (StreamingVLM)
        let sink_tokens = if msl >= 8 { 4 } else { msl / 2 };
        Self {
            num_heads,
            head_dim,
            max_seq_len: msl,
            sink_tokens,
            len: 0,
            k: vec![0.0_f32; cap],
            v: vec![0.0_f32; cap],
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Appends one tick's rotated `k_step` and `v_step` (both `[num_heads * head_dim]`).
    ///
    /// When the cache reaches `max_seq_len`, slots `0..sink_tokens` remain pinned as
    /// StreamingVLM Attention Sinks while slots `sink_tokens..max_seq_len` slide left by 1.
    pub fn push(&mut self, k_step: &[f32], v_step: &[f32]) {
        debug_assert_eq!(k_step.len(), self.num_heads * self.head_dim);
        debug_assert_eq!(v_step.len(), self.num_heads * self.head_dim);

        if self.len == self.max_seq_len {
            let stride = self.max_seq_len * self.head_dim;
            let sink = self.sink_tokens.min(self.max_seq_len.saturating_sub(1));
            let win_start = sink * self.head_dim;
            let shift_src_start = (sink + 1) * self.head_dim;
            if shift_src_start < stride {
                for h in 0..self.num_heads {
                    let base = h * stride;
                    self.k
                        .copy_within((base + shift_src_start)..(base + stride), base + win_start);
                    self.v
                        .copy_within((base + shift_src_start)..(base + stride), base + win_start);
                }
            }
            self.len = self.max_seq_len - 1;
        }

        let pos = self.len;
        let stride = self.max_seq_len * self.head_dim;
        for h in 0..self.num_heads {
            let src = h * self.head_dim..(h + 1) * self.head_dim;
            let dst_off = h * stride + pos * self.head_dim;
            self.k[dst_off..dst_off + self.head_dim].copy_from_slice(&k_step[src.clone()]);
            self.v[dst_off..dst_off + self.head_dim].copy_from_slice(&v_step[src]);
        }
        self.len += 1;
    }

    #[inline]
    #[must_use]
    pub fn head_k(&self, head: usize, pos: usize) -> &[f32] {
        let off = (head * self.max_seq_len + pos) * self.head_dim;
        &self.k[off..off + self.head_dim]
    }

    #[inline]
    #[must_use]
    pub fn head_v(&self, head: usize, pos: usize) -> &[f32] {
        let off = (head * self.max_seq_len + pos) * self.head_dim;
        &self.v[off..off + self.head_dim]
    }

    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * std::mem::size_of::<f32>()
    }
}

/// Complete stateful streaming KV-cache across all `CognitiveBlock` layers plus optional
/// `RuleLoop` recurrence passes.
#[derive(Debug, Clone)]
pub struct OmniKvCache {
    pub layers: Vec<LayerKvCache>,
    pub rule_layers: Vec<LayerKvCache>,
    pub num_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    /// Monotonic physical 80 ms tick counter (indexes `TMRoPE` modulo `max_seq_len`).
    pub total_ticks: usize,
    /// Recently emitted text token IDs for repetition penalty.
    pub recent_text_tokens: Vec<u32>,
}

impl OmniKvCache {
    #[must_use]
    pub fn new(num_layers: usize, num_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let layers = (0..num_layers)
            .map(|_| LayerKvCache::new(num_heads, head_dim, max_seq_len))
            .collect();
        Self {
            layers,
            rule_layers: Vec::new(),
            num_heads,
            head_dim,
            max_seq_len: max_seq_len.max(1),
            total_ticks: 0,
            recent_text_tokens: Vec::with_capacity(64),
        }
    }

    pub fn ensure_rule_layers(&mut self, extra_rule_steps: usize) {
        while self.rule_layers.len() < extra_rule_steps {
            self.rule_layers.push(LayerKvCache::new(
                self.num_heads,
                self.head_dim,
                self.max_seq_len,
            ));
        }
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
        for l in &mut self.rule_layers {
            l.reset();
        }
        self.total_ticks = 0;
        self.recent_text_tokens.clear();
    }

    #[must_use]
    pub fn active_len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len)
    }

    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let base: usize = self.layers.iter().map(LayerKvCache::memory_bytes).sum();
        let rule: usize = self.rule_layers.iter().map(LayerKvCache::memory_bytes).sum();
        base + rule
    }
}
