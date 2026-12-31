//! High-speed 12-core Rust corpus deduplicator & MorphBPE `.tokbin` packer for `consider`.
//!
//! Zero external crates beyond `cognitive-tokenizer`'s existing workspace dependencies
//! (`blake3`, `serde`, `serde_json`, `std::thread`).
//!
//! Subcommands:
//!   1. `pack <in.jsonl> <tokenizer.json> <out.tokbin> [threads]`
//!      Bit-exact parallel `MorphBpeTokenizer` encoder -> little-endian `i32` `.tokbin` stream
//!      with `[BOS] + ids + [EOS]` per document and strict input line ordering.
//!   2. `dedup <manifest.json> <out.jsonl> <stats.json> <apply_subdoc:0|1> [threads]`
//!      Parallel Adaptive Subdocument Dedup (arXiv:2608.03089) + 64-perm 8-band MinHash LSH
//!      with weighted round-robin source mixing and exact per-source quotas.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use cognitive_tokenizer::{MorphBpeTokenizer, SpecialTokens};
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Mode 1: Bit-Exact Multi-Core MorphBPE `.tokbin` Packer (~15-30M tok/s)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TextLine {
    #[serde(default)]
    text: String,
}

fn run_pack(jsonl_path: &str, tok_path: &str, out_bin: &str, n_threads: usize) {
    let t0 = Instant::now();
    let tok = Arc::new(
        MorphBpeTokenizer::load_json(Path::new(tok_path))
            .expect("failed to load MorphBPE tokenizer.json"),
    );
    let n_workers = n_threads.max(1);
    let batch_lines: usize = 2048;

    let mut worker_txs = Vec::with_capacity(n_workers);
    let (res_tx, res_rx) = mpsc::sync_channel::<(usize, Vec<u8>, u64, u64)>(n_workers * 4);
    let mut handles = Vec::with_capacity(n_workers);

    for _ in 0..n_workers {
        let (tx, rx) = mpsc::sync_channel::<(usize, Vec<String>)>(4);
        worker_txs.push(tx);
        let tok_c = Arc::clone(&tok);
        let out_tx = res_tx.clone();
        handles.push(thread::spawn(move || {
            let mut cache: HashMap<String, Vec<u32>> = HashMap::with_capacity(65_536);
            let mut ids: Vec<u32> = Vec::with_capacity(4096);
            while let Ok((batch_id, lines)) = rx.recv() {
                let mut bytes: Vec<u8> = Vec::with_capacity(lines.len() * 2048);
                let mut docs: u64 = 0;
                let mut toks: u64 = 0;
                for line in &lines {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(parsed) = serde_json::from_str::<TextLine>(trimmed) else {
                        continue;
                    };
                    if parsed.text.is_empty() {
                        continue;
                    }
                    ids.clear();
                    ids.push(SpecialTokens::BOS);
                    tok_c.encode_cached_into(&parsed.text, &mut cache, &mut ids);
                    ids.push(SpecialTokens::EOS);
                    toks += ids.len() as u64;
                    docs += 1;
                    for &id in &ids {
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                }
                if out_tx.send((batch_id, bytes, docs, toks)).is_err() {
                    break;
                }
            }
        }));
    }
    drop(res_tx);

    // Ordered writer thread so output `.tokbin` is 100% deterministic & bit-exact with sequential Python
    let out_path_owned = out_bin.to_string();
    let jsonl_name = Path::new(jsonl_path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| jsonl_path.to_string());

    let writer_handle = thread::spawn(move || -> (u64, u64) {
        if let Some(parent) = Path::new(&out_path_owned).parent() {
            let _ = fs::create_dir_all(parent);
        }
        let f_out = File::create(&out_path_owned).expect("failed to create output .tokbin");
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, f_out);
        let mut pending: BTreeMap<usize, (Vec<u8>, u64, u64)> = BTreeMap::new();
        let mut next_id: usize = 0;
        let mut total_docs: u64 = 0;
        let mut total_toks: u64 = 0;
        let mut next_log: u64 = 200_000;

        while let Ok((bid, bytes, docs, toks)) = res_rx.recv() {
            pending.insert(bid, (bytes, docs, toks));
            while let Some((b_data, d_cnt, t_cnt)) = pending.remove(&next_id) {
                writer.write_all(&b_data).expect("failed to write .tokbin");
                total_docs += d_cnt;
                total_toks += t_cnt;
                next_id += 1;
                if total_docs >= next_log {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    eprintln!(
                        "[consider-fast-pack][pack] {}: {} docs, {} toks ({:.0} tok/s)",
                        jsonl_name,
                        total_docs,
                        total_toks,
                        (total_toks as f64) / dt
                    );
                    next_log += 200_000;
                }
            }
        }
        writer.flush().expect("failed to flush .tokbin");
        (total_docs, total_toks)
    });

    let f_in = File::open(jsonl_path).expect("failed to open input jsonl");
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, f_in);
    let mut batch: Vec<String> = Vec::with_capacity(batch_lines);
    let mut batch_id: usize = 0;
    let mut line_buf = String::with_capacity(8192);

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf).expect("read_line failed");
        if n == 0 {
            break;
        }
        batch.push(std::mem::take(&mut line_buf));
        if batch.len() >= batch_lines {
            let to_send = std::mem::replace(&mut batch, Vec::with_capacity(batch_lines));
            worker_txs[batch_id % n_workers]
                .send((batch_id, to_send))
                .expect("worker send failed");
            batch_id += 1;
        }
    }
    if !batch.is_empty() {
        worker_txs[batch_id % n_workers]
            .send((batch_id, batch))
            .expect("worker final send failed");
    }
    drop(worker_txs);

    for h in handles {
        h.join().expect("worker panicked");
    }
    let (total_docs, total_toks) = writer_handle.join().expect("writer panicked");
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let tps = (total_toks as f64) / dt;
    eprintln!(
        "[consider-fast-pack][pack] DONE {} -> {} ({} tokens, {} docs in {:.2}s = {:.0} tok/s)",
        jsonl_path, out_bin, total_toks, total_docs, dt, tps
    );
    println!(
        "{{\"docs\":{},\"tokens\":{},\"elapsed_sec\":{:.3},\"tok_per_sec\":{:.1}}}",
        total_docs, total_toks, dt, tps
    );
}

// ---------------------------------------------------------------------------
// Mode 2: Parallel Adaptive Subdocument Dedup + 64-Perm 8-Band MinHash LSH
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct DedupSourceSpec {
    tag: String,
    path: String,
    quota: usize,
    weight: usize,
}

#[derive(Deserialize)]
struct DedupManifest {
    sources: Vec<DedupSourceSpec>,
    #[serde(default = "default_max_para")]
    max_para_copies: u32,
}

fn default_max_para() -> u32 {
    2
}

#[derive(Serialize)]
struct DedupOutputStats {
    total_written: usize,
    exact_dup: usize,
    subdoc_dropped: usize,
    lsh_near_dup: usize,
    kept_by_tag: HashMap<String, usize>,
    elapsed_sec: f64,
}

const N_PERM: usize = 64;
const N_BANDS: usize = 8;
const ROWS_PER_BAND: usize = 8;

fn make_minhash_coeffs() -> ([u64; N_PERM], [u64; N_PERM]) {
    let mut state: u64 = 20261229_u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mask = (1_u64 << 61) - 1;
    let mut a = [0_u64; N_PERM];
    let mut b = [0_u64; N_PERM];
    for i in 0..N_PERM {
        a[i] = (next_u64() & mask) | 1;
        b[i] = next_u64() & mask;
    }
    (a, b)
}

fn norm_ws_hash_16(s: &str) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    let mut first = true;
    for w in s.split_whitespace() {
        if !first {
            hasher.update(b" ");
        }
        first = false;
        if w.is_ascii() {
            let low: Vec<u8> = w.bytes().map(|b| b.to_ascii_lowercase()).collect();
            hasher.update(&low);
        } else {
            hasher.update(w.to_lowercase().as_bytes());
        }
    }
    let out = hasher.finalize();
    let mut key = [0_u8; 16];
    key.copy_from_slice(&out.as_bytes()[..16]);
    key
}

fn norm_ws_hash_8(s: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    let mut first = true;
    for w in s.split_whitespace() {
        if !first {
            hasher.update(b" ");
        }
        first = false;
        if w.is_ascii() {
            let low: Vec<u8> = w.bytes().map(|b| b.to_ascii_lowercase()).collect();
            hasher.update(&low);
        } else {
            hasher.update(w.to_lowercase().as_bytes());
        }
    }
    let out = hasher.finalize();
    u64::from_le_bytes(out.as_bytes()[..8].try_into().unwrap())
}

fn compute_minhash_bands(
    text: &str,
    a: &[u64; N_PERM],
    b: &[u64; N_PERM],
) -> Option<[[u8; 32]; N_BANDS]> {
    // Extract ASCII [a-z0-9_]+ words lowercased (exact mirror of re.findall(r"[a-z0-9_]+", text.lower()))
    let bytes = text.as_bytes();
    let mut word_spans: Vec<(usize, usize)> = Vec::with_capacity(640);
    let mut i = 0_usize;
    let n = bytes.len();
    while i < n && word_spans.len() < 605 {
        while i < n && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let start = i;
        while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i > start {
            word_spans.push((start, i));
        }
    }
    if word_spans.len() < 5 {
        return None;
    }

    let n_shingles = (word_spans.len() - 4).min(600);
    let mut sig = [u64::MAX; N_PERM];
    let mut buf: Vec<u8> = Vec::with_capacity(128);

    for s_idx in 0..n_shingles {
        buf.clear();
        for k in 0..5 {
            if k > 0 {
                buf.push(b' ');
            }
            let (st, en) = word_spans[s_idx + k];
            for &ch in &bytes[st..en] {
                buf.push(ch.to_ascii_lowercase());
            }
        }
        let h_bytes = blake3::hash(&buf);
        let sh = u64::from_le_bytes(h_bytes.as_bytes()[..8].try_into().unwrap());
        for p in 0..N_PERM {
            let v = sh.wrapping_mul(a[p]).wrapping_add(b[p]) >> 32;
            if v < sig[p] {
                sig[p] = v;
            }
        }
    }

    let mut bands = [[0_u8; 32]; N_BANDS];
    for b_i in 0..N_BANDS {
        for r in 0..ROWS_PER_BAND {
            let val = sig[b_i * ROWS_PER_BAND + r] as u32;
            bands[b_i][r * 4..(r + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    Some(bands)
}

struct PrecomputedDoc {
    src_idx: usize,
    raw_line: String,
    text: String,
    h_full: [u8; 16],
    para_hashes: Vec<(usize, usize, Option<u64>)>, // (byte_start, byte_end, optional hash if trimmed len >= 200)
    bands: Option<[[u8; 32]; N_BANDS]>,
}

fn precompute_doc(
    src_idx: usize,
    raw_line: String,
    apply_subdoc: bool,
    a: &[u64; N_PERM],
    b: &[u64; N_PERM],
) -> Option<PrecomputedDoc> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed: TextLine = serde_json::from_str(trimmed).ok()?;
    if parsed.text.is_empty() {
        return None;
    }
    let h_full = norm_ws_hash_16(&parsed.text);
    let mut para_hashes = Vec::new();
    if apply_subdoc {
        let mut offset = 0_usize;
        for p in parsed.text.split("\n\n") {
            let end = offset + p.len();
            let ps = p.trim();
            let hp = if ps.len() >= 200 {
                Some(norm_ws_hash_8(ps))
            } else {
                None
            };
            para_hashes.push((offset, end, hp));
            offset = end + 2;
        }
    }
    let bands = compute_minhash_bands(&parsed.text, a, b);
    Some(PrecomputedDoc {
        src_idx,
        raw_line,
        text: parsed.text,
        h_full,
        para_hashes,
        bands,
    })
}

fn run_dedup(
    manifest_path: &str,
    out_jsonl: &str,
    stats_json: &str,
    apply_subdoc: bool,
    n_threads: usize,
) {
    let t0 = Instant::now();
    let manifest_str = fs::read_to_string(manifest_path).expect("failed to read dedup manifest");
    let manifest: DedupManifest =
        serde_json::from_str(&manifest_str).expect("invalid dedup manifest JSON");

    let n_src = manifest.sources.len();
    let mut readers: Vec<Option<BufReader<File>>> = Vec::with_capacity(n_src);
    let mut kept = vec![0_usize; n_src];
    let mut eof = vec![false; n_src];

    for sp in &manifest.sources {
        if Path::new(&sp.path).is_file() {
            let f = File::open(&sp.path).expect("failed to open source cache jsonl");
            readers.push(Some(BufReader::with_capacity(512 * 1024, f)));
        } else {
            readers.push(None);
            eof[readers.len() - 1] = true;
        }
    }

    if let Some(parent) = Path::new(out_jsonl).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let f_out = File::create(out_jsonl).expect("failed to create deduped output jsonl");
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, f_out);

    let (a_coeff, b_coeff) = make_minhash_coeffs();
    let mut seen_exact: HashSet<[u8; 16]> = HashSet::with_capacity(1_800_000);
    let mut para_counts: HashMap<u64, u32> = HashMap::with_capacity(2_000_000);
    let mut lsh_buckets: Vec<HashSet<[u8; 32]>> = (0..N_BANDS)
        .map(|_| HashSet::with_capacity(1_800_000))
        .collect();

    let mut total_written: usize = 0;
    let mut exact_dup: usize = 0;
    let mut subdoc_dropped: usize = 0;
    let mut lsh_near_dup: usize = 0;
    let mut next_log: usize = 100_000;

    let n_workers = n_threads.max(1);
    let wave_cap: usize = 8192;

    loop {
        // Fill one weighted round-robin wave of raw lines from active sources
        let mut wave: Vec<(usize, String)> = Vec::with_capacity(wave_cap);
        let mut any_active = true;
        while wave.len() < wave_cap && any_active {
            any_active = false;
            for s_idx in 0..n_src {
                if eof[s_idx] || kept[s_idx] >= manifest.sources[s_idx].quota {
                    continue;
                }
                let Some(ref mut rd) = readers[s_idx] else {
                    eof[s_idx] = true;
                    continue;
                };
                let rem = manifest.sources[s_idx].quota - kept[s_idx];
                let burst = manifest.sources[s_idx].weight.max(1).min(rem);
                for _ in 0..burst {
                    if wave.len() >= wave_cap {
                        break;
                    }
                    let mut line = String::with_capacity(4096);
                    let n = rd.read_line(&mut line).expect("source read_line failed");
                    if n == 0 {
                        eof[s_idx] = true;
                        break;
                    }
                    any_active = true;
                    wave.push((s_idx, line));
                }
            }
        }
        if wave.is_empty() {
            break;
        }

        // Parallel 12-core precompute of exact hashes, paragraph hashes, and 64-perm MinHash bands
        let chunk_sz = (wave.len() + n_workers - 1) / n_workers;
        let mut precomputed: Vec<Option<PrecomputedDoc>> = Vec::with_capacity(wave.len());
        let mut chunks: Vec<Vec<(usize, String)>> = Vec::with_capacity(n_workers);
        let mut iter_w = wave.into_iter();
        for _ in 0..n_workers {
            let sub: Vec<(usize, String)> = iter_w.by_ref().take(chunk_sz).collect();
            if !sub.is_empty() {
                chunks.push(sub);
            }
        }

        let results: Vec<Vec<Option<PrecomputedDoc>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(chunks.len());
            for ch in chunks {
                handles.push(s.spawn(move || {
                    ch.into_iter()
                        .map(|(si, ln)| precompute_doc(si, ln, apply_subdoc, &a_coeff, &b_coeff))
                        .collect::<Vec<_>>()
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("dedup worker panicked"))
                .collect()
        });
        for mut part in results {
            precomputed.append(&mut part);
        }

        // Exact sequential state transitions (exact dup -> subdoc -> LSH) + zero-reparse fast write
        for maybe_doc in precomputed {
            let Some(doc) = maybe_doc else {
                continue;
            };
            if kept[doc.src_idx] >= manifest.sources[doc.src_idx].quota {
                continue;
            }
            if seen_exact.contains(&doc.h_full) {
                exact_dup += 1;
                continue;
            }

            let mut modified_text: Option<String> = None;
            if apply_subdoc {
                let mut dropped_chars: usize = 0;
                let total_chars = doc.text.len().max(1);
                let mut any_dropped = false;
                let mut kept_spans: Vec<(usize, usize)> = Vec::with_capacity(doc.para_hashes.len());
                for &(st, en, opt_hp) in &doc.para_hashes {
                    if let Some(hp) = opt_hp {
                        let cnt = para_counts.entry(hp).or_insert(0);
                        if *cnt >= manifest.max_para_copies {
                            dropped_chars += doc.text[st..en].trim().len();
                            any_dropped = true;
                            continue;
                        }
                        *cnt += 1;
                    }
                    kept_spans.push((st, en));
                }
                if (dropped_chars as f64) / (total_chars as f64) > 0.50 {
                    subdoc_dropped += 1;
                    continue;
                }
                if any_dropped {
                    let mut joined = String::with_capacity(doc.text.len());
                    for (idx_p, &(st, en)) in kept_spans.iter().enumerate() {
                        if idx_p > 0 {
                            joined.push_str("\n\n");
                        }
                        joined.push_str(&doc.text[st..en]);
                    }
                    let cleaned = joined.trim().to_string();
                    if cleaned.len() < 100 {
                        subdoc_dropped += 1;
                        continue;
                    }
                    modified_text = Some(cleaned);
                }
            }

            let bands_opt = if let Some(ref mt) = modified_text {
                compute_minhash_bands(mt, &a_coeff, &b_coeff)
            } else {
                doc.bands
            };

            if let Some(ref bands) = bands_opt {
                let mut hits = 0_usize;
                for b_i in 0..N_BANDS {
                    if lsh_buckets[b_i].contains(&bands[b_i]) {
                        hits += 1;
                    }
                }
                if hits >= 2 {
                    lsh_near_dup += 1;
                    continue;
                }
                for b_i in 0..N_BANDS {
                    lsh_buckets[b_i].insert(bands[b_i]);
                }
            }

            seen_exact.insert(doc.h_full);
            if let Some(mt) = modified_text {
                if let Ok(mut val) = serde_json::from_str::<Value>(doc.raw_line.trim()) {
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("text".to_string(), Value::String(mt));
                    }
                    let out_s = serde_json::to_string(&val).expect("serialize modified jsonl");
                    writer.write_all(out_s.as_bytes()).expect("write modified jsonl");
                    writer.write_all(b"\n").expect("write nl");
                }
            } else {
                let trimmed = doc.raw_line.trim_end_matches(&['\r', '\n'][..]);
                writer.write_all(trimmed.as_bytes()).expect("write raw jsonl");
                writer.write_all(b"\n").expect("write nl");
            }

            kept[doc.src_idx] += 1;
            total_written += 1;
            if total_written >= next_log {
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[consider-fast-pack][dedup] written={} docs ({:.0} doc/s | exact={} subdoc={} lsh={})",
                    total_written,
                    (total_written as f64) / dt,
                    exact_dup,
                    subdoc_dropped,
                    lsh_near_dup
                );
                next_log += 100_000;
            }
        }
    }

    writer.flush().expect("flush dedup output");
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let mut kept_by_tag = HashMap::new();
    for (i, sp) in manifest.sources.iter().enumerate() {
        kept_by_tag.insert(sp.tag.clone(), kept[i]);
        eprintln!(
            "[consider-fast-pack][dedup] {}: kept={}/{} (total={})",
            sp.tag, kept[i], sp.quota, total_written
        );
    }

    let stats = DedupOutputStats {
        total_written,
        exact_dup,
        subdoc_dropped,
        lsh_near_dup,
        kept_by_tag,
        elapsed_sec: (dt * 100.0).round() / 100.0,
    };
    let stats_str = serde_json::to_string_pretty(&stats).expect("serialize stats");
    fs::write(stats_json, &stats_str).expect("write stats json");
    eprintln!(
        "[consider-fast-pack][dedup] COMPLETE: {} docs in {:.2}s ({:.0} doc/s)",
        total_written,
        dt,
        (total_written as f64) / dt
    );
    println!("{}", stats_str);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  consider_fast_pack pack <in.jsonl> <tokenizer.json> <out.tokbin> [threads]");
        eprintln!("  consider_fast_pack dedup <manifest.json> <out.jsonl> <stats.json> <apply_subdoc:0|1> [threads]");
        std::process::exit(2);
    }
    let default_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(12);
    match args[1].as_str() {
        "pack" => {
            if args.len() < 5 {
                eprintln!("pack requires: <in.jsonl> <tokenizer.json> <out.tokbin> [threads]");
                std::process::exit(2);
            }
            let threads = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(default_threads);
            run_pack(&args[2], &args[3], &args[4], threads);
        }
        "dedup" => {
            if args.len() < 6 {
                eprintln!("dedup requires: <manifest.json> <out.jsonl> <stats.json> <apply_subdoc:0|1> [threads]");
                std::process::exit(2);
            }
            let apply_subdoc = args[5] != "0";
            let threads = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(default_threads);
            run_dedup(&args[2], &args[3], &args[4], apply_subdoc, threads);
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
