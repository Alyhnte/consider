//! 32K Multilingual Byte-Level `MorphBPE` tokenizer implementation with `tokenizer.json`
//! persistence, `BLAKE3` checksum verification, and intrinsic morphological alignment metrics.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use cognitive_core::CoreError;

use crate::morph::split_morpheme_boundaries;

/// Pluggable text tokenizer trait so future BLT (Byte Latent Transformer) byte-patchers
/// can drop into `CognitiveLM` without changing downstream model code.
pub trait Tokenizer: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> Result<String, CoreError>;
}

/// Built-in multilingual full-duplex Omni-LLM control tokens (`IDs 0..12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpecialToken {
    Pad = 0,
    Bos = 1,
    Eos = 2,
    User = 3,
    Agent = 4,
    InnerMonologue = 5,
    Backchannel = 6,
    Emergency = 7,
    LangAuto = 8,
    LangTr = 9,
    LangEn = 10,
    LangOther = 11,
}

impl SpecialToken {
    pub const COUNT: usize = 12;

    #[must_use]
    pub const fn all() -> [Self; Self::COUNT] {
        [
            Self::Pad,
            Self::Bos,
            Self::Eos,
            Self::User,
            Self::Agent,
            Self::InnerMonologue,
            Self::Backchannel,
            Self::Emergency,
            Self::LangAuto,
            Self::LangTr,
            Self::LangEn,
            Self::LangOther,
        ]
    }

    #[must_use]
    pub const fn id(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pad => "<|pad|>",
            Self::Bos => "<|bos|>",
            Self::Eos => "<|eos|>",
            Self::User => "<|user|>",
            Self::Agent => "<|agent|>",
            Self::InnerMonologue => "<|inner|>",
            Self::Backchannel => "<|backchannel|>",
            Self::Emergency => "<|emergency|>",
            Self::LangAuto => "<|lang:auto|>",
            Self::LangTr => "<|lang:tr|>",
            Self::LangEn => "<|lang:en|>",
            Self::LangOther => "<|lang:other|>",
        }
    }
}

/// Convenience accessor for built-in special token IDs.
pub struct SpecialTokens;

impl SpecialTokens {
    pub const PAD: u32 = SpecialToken::Pad.id();
    pub const BOS: u32 = SpecialToken::Bos.id();
    pub const EOS: u32 = SpecialToken::Eos.id();
    pub const USER: u32 = SpecialToken::User.id();
    pub const AGENT: u32 = SpecialToken::Agent.id();
    pub const INNER_MONOLOGUE: u32 = SpecialToken::InnerMonologue.id();
    pub const BACKCHANNEL: u32 = SpecialToken::Backchannel.id();
    pub const EMERGENCY: u32 = SpecialToken::Emergency.id();
    pub const LANG_AUTO: u32 = SpecialToken::LangAuto.id();
    pub const LANG_TR: u32 = SpecialToken::LangTr.id();
    pub const LANG_EN: u32 = SpecialToken::LangEn.id();
    pub const LANG_OTHER: u32 = SpecialToken::LangOther.id();
    pub const BYTE_OFFSET: u32 = SpecialToken::COUNT as u32;
    pub const MERGE_OFFSET: u32 = Self::BYTE_OFFSET + 256;
}

/// Configuration for training a multilingual `MorphBpeTokenizer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphBpeConfig {
    /// Target vocabulary size (default: `32_768` for multilingual TR+EN primary coverage).
    pub vocab_size: usize,
    /// Minimum pair frequency required to execute a BPE merge.
    pub min_frequency: usize,
    /// When `true` (default), enforces MorphBPE morphological boundary constraints during training.
    pub use_morph_constraints: bool,
    /// When `true`, splits every ASCII digit (`0`-`9`) into an isolated single-character chunk
    /// and never fuses leading spaces or letters onto digits (Qwen/DeepSeek/Gemma math standard).
    #[serde(default)]
    pub single_digit_numbers: bool,
}

impl Default for MorphBpeConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32_768,
            min_frequency: 2,
            use_morph_constraints: true,
            single_digit_numbers: false,
        }
    }
}

/// Intrinsic morphological evaluation metrics (MorphBPE, ACL Findings 2026).
#[derive(Debug, Clone, Copy)]
pub struct MorphMetrics {
    /// Boundary alignment F1 score (`mu_c in [0, 1]`) between tokenizer splits and true morphemes.
    pub boundary_f1: f32,
    /// Mean number of tokens per word (fertility; lower is more compact).
    pub fertility: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedTokenizer {
    format_version: String,
    vocab_size: usize,
    use_morph_constraints: bool,
    #[serde(default)]
    single_digit_numbers: bool,
    special_tokens: Vec<(u32, String)>,
    merges: Vec<(u32, u32, u32)>,
    blake3_hex: String,
}

/// Multilingual Byte-Level `MorphBPE` tokenizer (`12` special tokens + `256` UTF-8 bytes + merges).
#[derive(Debug, Clone)]
pub struct MorphBpeTokenizer {
    vocab_size: usize,
    use_morph_constraints: bool,
    single_digit_numbers: bool,
    /// Ordered merges `(left_id, right_id, merged_id)` in priority rank order.
    merges: Vec<(u32, u32, u32)>,
    /// Fast lookup `(left_id, right_id) -> (rank, merged_id)`.
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    /// Byte expansion table for every token ID (`0..vocab_size`).
    id_to_bytes: Vec<Vec<u8>>,
    /// Special string lookup (`"<|emergency|>" -> id`).
    special_str_to_id: HashMap<String, u32>,
}

impl MorphBpeTokenizer {
    /// Trains a multilingual Byte-Level `MorphBPE` tokenizer from raw UTF-8 text documents.
    pub fn train(corpus: &[&str], config: MorphBpeConfig) -> Result<Self, CoreError> {
        let base_size = SpecialTokens::MERGE_OFFSET as usize;
        if config.vocab_size < base_size {
            return Err(CoreError::InvalidConfig(format!(
                "vocab_size ({}) must be >= base size ({base_size})",
                config.vocab_size
            )));
        }

        // 1. Pre-tokenize corpus into weighted chunks (applying NFC + optional MorphBPE splits)
        let mut word_freqs: HashMap<Vec<u32>, usize> = HashMap::new();
        for &doc in corpus {
            let nfc: String = doc.nfc().collect();
            for chunk in pretokenize_preserving_spaces(&nfc, config.single_digit_numbers) {
                let segments = if config.use_morph_constraints {
                    split_morpheme_boundaries(&chunk)
                } else {
                    vec![chunk]
                };
                for seg in segments {
                    if seg.is_empty() {
                        continue;
                    }
                    let ids: Vec<u32> = seg
                        .as_bytes()
                        .iter()
                        .map(|&b| SpecialTokens::BYTE_OFFSET + u32::from(b))
                        .collect();
                    *word_freqs.entry(ids).or_insert(0) += 1;
                }
            }
        }

        // Convert to mutable sequence list with incremental inverted-index + max-heap BPE merging
        // (O(U + V log V) instead of O(V * U), preserving identical deterministic tie-breaking).
        let mut seqs: Vec<(Vec<u32>, usize)> = word_freqs.into_iter().collect();
        let max_merges = config.vocab_size - base_size;
        let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(max_merges);

        let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
        let mut pair_to_words: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (word_idx, (seq, freq)) in seqs.iter().enumerate() {
            let f = *freq as i64;
            for w in seq.windows(2) {
                let pair = (w[0], w[1]);
                *pair_counts.entry(pair).or_insert(0) += f;
                pair_to_words.entry(pair).or_default().push(word_idx);
            }
        }

        let min_freq = config.min_frequency as i64;
        let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> = BinaryHeap::with_capacity(pair_counts.len());
        for (&pair, &count) in &pair_counts {
            if count >= min_freq {
                heap.push((count, Reverse(pair)));
            }
        }

        let mut dirty_pairs: HashSet<(u32, u32)> = HashSet::new();

        for step in 0..max_merges {
            let best_pair = loop {
                let Some((count, Reverse(pair))) = heap.pop() else {
                    break None;
                };
                let cur = pair_counts.get(&pair).copied().unwrap_or(0);
                if cur == count && cur >= min_freq {
                    break Some(pair);
                }
            };

            let Some((left, right)) = best_pair else {
                break;
            };

            let new_id = SpecialTokens::MERGE_OFFSET + (step as u32);
            merges.push((left, right, new_id));

            let Some(mut word_indices) = pair_to_words.remove(&(left, right)) else {
                pair_counts.insert((left, right), 0);
                continue;
            };
            word_indices.sort_unstable();
            word_indices.dedup();
            dirty_pairs.clear();

            for word_idx in word_indices {
                let (ref mut seq, freq) = seqs[word_idx];
                if seq.len() < 2 || !seq.windows(2).any(|w| w[0] == left && w[1] == right) {
                    continue;
                }
                let f = freq as i64;
                for w in seq.windows(2) {
                    let p = (w[0], w[1]);
                    if let Some(c) = pair_counts.get_mut(&p) {
                        *c -= f;
                    }
                    dirty_pairs.insert(p);
                }
                apply_single_merge_in_place(seq, left, right, new_id);
                for w in seq.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_counts.entry(p).or_insert(0) += f;
                    pair_to_words.entry(p).or_default().push(word_idx);
                    dirty_pairs.insert(p);
                }
            }

            pair_counts.insert((left, right), 0);
            for &p in &dirty_pairs {
                if let Some(&c) = pair_counts.get(&p)
                    && c >= min_freq
                {
                    heap.push((c, Reverse(p)));
                }
            }
        }

        Self::from_merges_with_options(
            merges,
            config.use_morph_constraints,
            config.single_digit_numbers,
        )
    }

    /// Reconstructs a `MorphBpeTokenizer` from an ordered merge table (legacy `single_digit_numbers = false`).
    pub fn from_merges(
        merges: Vec<(u32, u32, u32)>,
        use_morph_constraints: bool,
    ) -> Result<Self, CoreError> {
        Self::from_merges_with_options(merges, use_morph_constraints, false)
    }

    /// Reconstructs a `MorphBpeTokenizer` from an ordered merge table with explicit pre-tokenization options.
    pub fn from_merges_with_options(
        merges: Vec<(u32, u32, u32)>,
        use_morph_constraints: bool,
        single_digit_numbers: bool,
    ) -> Result<Self, CoreError> {
        let base_size = SpecialTokens::MERGE_OFFSET as usize;
        let vocab_size = base_size + merges.len();
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        let mut special_str_to_id = HashMap::with_capacity(SpecialToken::COUNT);

        for sp in SpecialToken::all() {
            id_to_bytes.push(sp.as_str().as_bytes().to_vec());
            special_str_to_id.insert(sp.as_str().to_string(), sp.id());
        }
        for b in 0..=255_u8 {
            id_to_bytes.push(vec![b]);
        }

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, &(left, right, merged_id)) in merges.iter().enumerate() {
            let expected_id = SpecialTokens::MERGE_OFFSET + (rank as u32);
            if merged_id != expected_id
                || (left as usize) >= id_to_bytes.len()
                || (right as usize) >= id_to_bytes.len()
            {
                return Err(CoreError::InvalidData(
                    "invalid MorphBPE merge table ordering or token id".into(),
                ));
            }
            let mut combined = id_to_bytes[left as usize].clone();
            combined.extend_from_slice(&id_to_bytes[right as usize]);
            id_to_bytes.push(combined);
            merge_ranks.insert((left, right), (rank, merged_id));
        }

        Ok(Self {
            vocab_size,
            use_morph_constraints,
            single_digit_numbers,
            merges,
            merge_ranks,
            id_to_bytes,
            special_str_to_id,
        })
    }

    #[must_use]
    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    #[must_use]
    pub fn use_morph_constraints(&self) -> bool {
        self.use_morph_constraints
    }

    #[must_use]
    pub fn single_digit_numbers(&self) -> bool {
        self.single_digit_numbers
    }

    /// Fast raw byte decode for streaming `.tokbin` retokenization (lossy UTF-8 safe).
    #[must_use]
    pub fn decode_lossy(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(tok_bytes) = self.id_to_bytes.get(id as usize)
                && id >= SpecialTokens::BYTE_OFFSET
            {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encodes a single pre-tokenized chunk with an external memoization cache (10-30x faster for bulk retokenization).
    pub fn encode_cached_into(
        &self,
        text: &str,
        cache: &mut HashMap<String, Vec<u32>>,
        out: &mut Vec<u32>,
    ) {
        let nfc: String = text.nfc().collect();
        for chunk in pretokenize_preserving_spaces(&nfc, self.single_digit_numbers) {
            if let Some(cached) = cache.get(&chunk) {
                out.extend_from_slice(cached);
                continue;
            }
            let mut ids: Vec<u32> = chunk
                .as_bytes()
                .iter()
                .map(|&b| SpecialTokens::BYTE_OFFSET + u32::from(b))
                .collect();
            while ids.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_pair = None;
                for w in ids.windows(2) {
                    if let Some(&(rank, merged)) = self.merge_ranks.get(&(w[0], w[1]))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_pair = Some((w[0], w[1], merged));
                    }
                }
                let Some((l, r, m)) = best_pair else {
                    break;
                };
                apply_single_merge_in_place(&mut ids, l, r, m);
            }
            out.extend_from_slice(&ids);
            if cache.len() < 300_000 {
                cache.insert(chunk, ids);
            }
        }
    }

    /// Encodes text while recognizing explicit `<|...|>` special control tokens inline.
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let nfc: String = text.nfc().collect();
        let mut out = Vec::new();
        let mut rest = nfc.as_str();

        while !rest.is_empty() {
            // Find earliest special token marker.
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (sp_str, &sp_id) in &self.special_str_to_id {
                if let Some(pos) = rest.find(sp_str.as_str()) {
                    let cand = (pos, sp_str.len(), sp_id);
                    if earliest.is_none_or(|e| cand.0 < e.0) {
                        earliest = Some(cand);
                    }
                }
            }

            if let Some((pos, len, sp_id)) = earliest {
                if pos > 0 {
                    self.encode_plain_into(&rest[..pos], &mut out);
                }
                out.push(sp_id);
                rest = &rest[pos + len..];
            } else {
                self.encode_plain_into(rest, &mut out);
                break;
            }
        }
        out
    }

    /// Evaluates intrinsic `MorphBPE` boundary F1 (`mu_c`) and fertility on labeled words.
    #[must_use]
    pub fn evaluate_morph_metrics(&self, labeled_words: &[(&str, &[&str])]) -> MorphMetrics {
        if labeled_words.is_empty() {
            return MorphMetrics {
                boundary_f1: 1.0,
                fertility: 0.0,
            };
        }

        let mut tp = 0_usize;
        let mut pred_total = 0_usize;
        let mut gold_total = 0_usize;
        let mut token_count_sum = 0_usize;

        for &(word, gold_morphemes) in labeled_words {
            let ids = self.encode(word);
            token_count_sum += ids.len();

            // Internal byte boundaries produced by tokenizer
            let mut pred_bounds = HashSet::new();
            let mut off = 0_usize;
            for &id in &ids[..ids.len().saturating_sub(1)] {
                off += self.id_to_bytes[id as usize].len();
                pred_bounds.insert(off);
            }

            // Gold internal byte boundaries
            let mut gold_bounds = HashSet::new();
            let mut g_off = 0_usize;
            for &m in &gold_morphemes[..gold_morphemes.len().saturating_sub(1)] {
                g_off += m.len();
                gold_bounds.insert(g_off);
            }

            pred_total += pred_bounds.len();
            gold_total += gold_bounds.len();
            tp += pred_bounds.intersection(&gold_bounds).count();
        }

        let boundary_f1 = if pred_total + gold_total == 0 {
            1.0
        } else {
            (2.0 * tp as f32) / ((pred_total + gold_total) as f32)
        };
        let fertility = (token_count_sum as f32) / (labeled_words.len() as f32);

        MorphMetrics {
            boundary_f1,
            fertility,
        }
    }

    /// Saves the tokenizer to a standard JSON artifact signed with `BLAKE3`.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        let special_tokens: Vec<(u32, String)> = SpecialToken::all()
            .into_iter()
            .map(|sp| (sp.id(), sp.as_str().to_string()))
            .collect();
        let blake3_hex = compute_merges_blake3(
            self.vocab_size,
            self.use_morph_constraints,
            self.single_digit_numbers,
            &self.merges,
        );

        let payload = SerializedTokenizer {
            format_version: if self.single_digit_numbers {
                "morphbpe-v2".into()
            } else {
                "morphbpe-v1".into()
            },
            vocab_size: self.vocab_size,
            use_morph_constraints: self.use_morph_constraints,
            single_digit_numbers: self.single_digit_numbers,
            special_tokens,
            merges: self.merges.clone(),
            blake3_hex,
        };
        let json = serde_json::to_string_pretty(&payload)
            .map_err(|e| CoreError::Io(format!("tokenizer JSON serialize failed: {e}")))?;
        fs::write(path.as_ref(), json)
            .map_err(|e| CoreError::Io(format!("tokenizer write failed: {e}")))
    }

    /// Loads and verifies a `BLAKE3`-signed `tokenizer.json` artifact.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let json = fs::read_to_string(path.as_ref())
            .map_err(|e| CoreError::Io(format!("tokenizer read failed: {e}")))?;
        let parsed: SerializedTokenizer = serde_json::from_str(&json)
            .map_err(|e| CoreError::InvalidData(format!("tokenizer JSON parse failed: {e}")))?;
        let expected_hash = compute_merges_blake3(
            parsed.vocab_size,
            parsed.use_morph_constraints,
            parsed.single_digit_numbers,
            &parsed.merges,
        );
        if expected_hash != parsed.blake3_hex {
            return Err(CoreError::ChecksumMismatch(
                "tokenizer.json BLAKE3 integrity verification failed".into(),
            ));
        }
        Self::from_merges_with_options(
            parsed.merges,
            parsed.use_morph_constraints,
            parsed.single_digit_numbers,
        )
    }

    fn encode_plain_into(&self, text: &str, out: &mut Vec<u32>) {
        // Pure standard Byte-Level BPE inference — ZERO runtime morphological overhead!
        for chunk in pretokenize_preserving_spaces(text, self.single_digit_numbers) {
            let mut ids: Vec<u32> = chunk
                .as_bytes()
                .iter()
                .map(|&b| SpecialTokens::BYTE_OFFSET + u32::from(b))
                .collect();

            while ids.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_pair = None;
                for w in ids.windows(2) {
                    if let Some(&(rank, merged)) = self.merge_ranks.get(&(w[0], w[1]))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_pair = Some((w[0], w[1], merged));
                    }
                }
                let Some((l, r, m)) = best_pair else {
                    break;
                };
                apply_single_merge_in_place(&mut ids, l, r, m);
            }
            out.extend_from_slice(&ids);
        }
    }
}

impl Tokenizer for MorphBpeTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let nfc: String = text.nfc().collect();
        let mut out = Vec::new();
        self.encode_plain_into(&nfc, &mut out);
        out
    }

    fn decode(&self, ids: &[u32]) -> Result<String, CoreError> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            let Some(tok_bytes) = self.id_to_bytes.get(id as usize) else {
                return Err(CoreError::InvalidData(format!(
                    "token id {id} out of vocabulary range (vocab_size={})",
                    self.vocab_size
                )));
            };
            bytes.extend_from_slice(tok_bytes);
        }
        String::from_utf8(bytes)
            .map_err(|e| CoreError::InvalidData(format!("decoded bytes are not valid UTF-8: {e}")))
    }
}

/// Lossless GPT-style pre-tokenizer splitting words while attaching a single leading space
/// to the following word chunk so `chunks.concat() == text`.
///
/// When `single_digit_numbers == true` (`morphbpe-v2`):
/// - Every ASCII digit (`'0'..='9'`) is emitted as an isolated 1-char chunk.
/// - Leading spaces ONLY attach to alphabetic runs (`is_alphabetic`), never to digits.
/// - Alphabetic runs stop at digits (e.g., `"3x"` -> `["3", "x"]`, `" 789"` -> `[" ", "7", "8", "9"]`).
fn pretokenize_preserving_spaces(text: &str, single_digit_numbers: bool) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();

    let is_word_char = |ch: char| -> bool {
        if single_digit_numbers {
            ch.is_alphabetic()
        } else {
            ch.is_alphanumeric()
        }
    };

    while let Some(c) = chars.next() {
        if c == ' ' {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            cur.push(' ');
            // Attach following word run (letters only when single_digit_numbers=true).
            if chars.peek().is_some_and(|&n| is_word_char(n)) {
                while let Some(&n) = chars.peek() {
                    if is_word_char(n) {
                        cur.push(n);
                        chars.next();
                    } else {
                        break;
                    }
                }
                chunks.push(std::mem::take(&mut cur));
            } else {
                chunks.push(std::mem::take(&mut cur));
            }
        } else if single_digit_numbers && c.is_ascii_digit() {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            chunks.push(c.to_string());
        } else if is_word_char(c) {
            cur.push(c);
            while let Some(&n) = chars.peek() {
                if is_word_char(n) {
                    cur.push(n);
                    chars.next();
                } else {
                    break;
                }
            }
            chunks.push(std::mem::take(&mut cur));
        } else {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            chunks.push(c.to_string());
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn apply_single_merge_in_place(seq: &mut Vec<u32>, left: u32, right: u32, new_id: u32) {
    let mut write = 0_usize;
    let mut read = 0_usize;
    let len = seq.len();
    while read < len {
        if read + 1 < len && seq[read] == left && seq[read + 1] == right {
            seq[write] = new_id;
            write += 1;
            read += 2;
        } else {
            seq[write] = seq[read];
            write += 1;
            read += 1;
        }
    }
    seq.truncate(write);
}

fn compute_merges_blake3(
    vocab_size: usize,
    use_morph_constraints: bool,
    single_digit_numbers: bool,
    merges: &[(u32, u32, u32)],
) -> String {
    let mut hasher = blake3::Hasher::new();
    if single_digit_numbers {
        hasher.update(b"consider::morphbpe-v2");
    } else {
        hasher.update(b"consider::morphbpe-v1");
    }
    hasher.update(&(vocab_size as u64).to_le_bytes());
    hasher.update(&[u8::from(use_morph_constraints)]);
    if single_digit_numbers {
        hasher.update(&[1_u8]);
    }
    for &(l, r, m) in merges {
        hasher.update(&l.to_le_bytes());
        hasher.update(&r.to_le_bytes());
        hasher.update(&m.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}
