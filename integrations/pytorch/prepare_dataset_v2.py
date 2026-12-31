#!/usr/bin/env python3
"""2026 High-IQ Agentic, Organic & Anti-Hallucination Dataset Curation Pipeline (`v2.2`) for `consider`.

Maximizes Math + Code + Deductive Logic + Tool Use + Computer/CLI/GUI Use + Truthfulness
for `v10-final` (163M-1B, `max_seq_len=2048`, `morphbpe-v2`) with ZERO silent truncation:

  - Stage 1 (`stage1_organic.jsonl` -> `stage1_v22_sd.tokbin`, 100% Organic):
      25% FineWeb-Edu (pre-2024, int_score>=4) | 15% DCLM-Edu (pre-2023) | 10% FineWeb-HQ
      10% olmOCR Science PDFs | 20% Organic Verified Math (10% finemath-4plus[found_math==True]
      + 6% infiwebmath-4plus + 4% UltraData-Math-L2) | 14% Inline UltraData-Code-L2 (py/rust/cpp/js/sh)
      | 6% FineWiki EN.
  - Stage 2 (`stage2_anneal.jsonl` -> `stage2_v22_sd.tokbin`, Progressive Mid-Training & WSD):
      24% Organic Replay (FineWeb-Edu4 + FineWiki) | 16% STEM PDFs + peS2o
      22% Verified Math (finemath-4plus + MegaMath-Web-Pro-Max) | 18% Code ALGO + Bash CLI
      10% Deductive Logic Priors (Boardgame-QA + ProofWriter OWA)
      10% Grounded QA + Tool-Schema Priors (balanced SQuAD-v2 + cleaned APIGen).
  - Stage 3 (`stage3_sft_clean.jsonl`, Unified Multi-Turn `turns` + `text`, <=1,900 tok, ZERO truncation!):
      24% Concise Verified Math (Orca-Math, OpenMathInstruct-2 orig, Nemotron-Math-v2 low)
      18% Execution-Verified Code (OpenCodeInstruct[score==1.0])
      18% Tool Use / Function Calling (Dolci-Tool-Use AST->JSON, Nemotron-SFT-Agentic-v4,
          Toucan-1.5M SFT, When2Call train_sft abstention/clarify, ToolACE, Hermes) + 15% Hammer masking
      14% Computer Use / CLI / GUI Agent (text_to_terminal_v2, bash-instruct-55k, cleaned code-act,
          AgentNet per-step verified Ubuntu GUI)
      10% Deductive Logic (Boardgame-QA, ProofWriter OWA, Nemotron-RL-ReasoningGym non-BBH)
      10% General English IF (Dolci-Instruct-SFT EN)
      6%  Anti-Hallucination & Epistemic Abstention (LiquidAI/grounded-qa, CoCoNot, SQuAD-v2, UnansMath).
  - Curation Defenses:
      1. Strict English-only + Anti-LLM-slop + Anti-Singleton filter.
      2. Adaptive Subdocument Dedup (arXiv:2608.03089) + Vectorized 64-perm MinHash LSH.
      3. 3-Layer Benchmark Decontamination (13-gram pretrain, >=50% 8-gram SFT, <NUM>-masked GSM8K,
         plus explicit BBH/GSM8K task blocklist on ReasoningGym & BFCL exclusion on When2Call).
      4. Multi-turn `turns` export so `train_slm_v2.py` masks ALL `<tool_response>` tokens (`-100`).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import gzip
import hashlib
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Ultra-Fast Zero-Stall HTTP Range Parquet + Streaming JSON/JSONL/ZST/GZ Readers
# ---------------------------------------------------------------------------

class HttpRangeFile(io.RawIOBase):
    """Keep-Alive chunked O(1) seekable HTTP Range reader for `pyarrow.parquet.ParquetFile`.

    Caps each Range request (`max_chunk=4MB`) and pairs with `ParquetFile(..., buffer_size=4MB, pre_buffer=False)`
    + `iter_batches()` so even single-row-group multi-GB Parquet shards (e.g. `HuggingFaceTB/dclm-edu`, 2.9 GB rg0)
    stream page-by-page immediately at <250 MB RAM without stalling or OOMing.
    """

    def __init__(self, url: str, timeout: int = 45, max_chunk: int = 8 * 1024 * 1024) -> None:
        self.url = url
        self.timeout = timeout
        self.max_chunk = max_chunk
        self.sess = requests.Session()
        self.sess.headers.update({"User-Agent": "consider-v2.2"})
        self.final_url = url
        self.size = 0
        self.pos = 0
        self._resolve()

    def _resolve(self) -> None:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                r = self.sess.get(self.url, headers={"Range": "bytes=0-0"}, timeout=self.timeout)
                r.raise_for_status()
                self.final_url = r.url
                cr = r.headers.get("Content-Range", "")
                self.size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers["Content-Length"])
                return
            except Exception as exc:
                last_exc = exc
                time.sleep(2 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                r = self.sess.get(
                    self.final_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=self.timeout,
                )
                if r.status_code in (401, 403) and attempt == 0:
                    self._resolve()
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                r.raise_for_status()
                return r.content
            except Exception as exc:
                last_exc = exc
                time.sleep(2 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def readinto(self, b: Any) -> int:
        if self.pos >= self.size:
            return 0
        mv = memoryview(b).cast("B")
        total_want = min(len(mv), self.size - self.pos)
        filled = 0
        while filled < total_want:
            chunk_want = min(self.max_chunk, total_want - filled)
            end = self.pos + chunk_want - 1
            data = self._fetch_range(self.pos, end)
            if not data:
                break
            n = len(data)
            mv[filled : filled + n] = data
            self.pos += n
            filled += n
        return filled

    def close(self) -> None:
        try:
            self.sess.close()
        finally:
            super().close()


_PARQUET_KIND_KEEP_COLS: dict[str, tuple[str, ...]] = {
    "fineweb_edu_4": ("text", "int_score", "dump"),
    "dclm_edu_3": ("text", "edu_int_score", "int_score"),
    "fineweb_hq": ("text", "dump"),
    "text_strict": ("text", "content"),
    "finewiki_en": ("text", "title"),
    "ultradata_code": ("content", "text", "lang", "language", "quality_score"),
    "ultradata_code_algo": ("content", "text", "lang", "language", "quality_score", "category", "algo_rel_score"),
    "finemath_verified": ("text", "metadata"),
    "infiwebmath_verified": ("text", "int_score"),
    "ultradata_math": ("content", "text"),
}


def _find_rust_fast_pack() -> Path | None:
    """Locates the compiled native Rust `consider_fast_pack` multi-core dedup+pack binary if available."""
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        Path("/root/consider_bin/consider_fast_pack"),
        Path("/root/consider_rust_target/release/consider_fast_pack"),
        repo_root / "target" / "release" / "consider_fast_pack",
        repo_root / "target" / "release" / "consider_fast_pack.exe",
    ):
        if cand.is_file():
            return cand
    return None


def stream_direct_urls(
    loader_kind: str,
    urls: list[str],
    keep_cols: tuple[str, ...] | None = None,
    extractor_kind: str = "",
) -> Iterator[dict[str, Any]]:
    """Streams rows directly from HuggingFace `resolve/main` Parquet / JSONL / JSON-Array / ZST / GZ URLs."""
    for url in urls:
        if loader_kind == "parquet":
            hf_file = HttpRangeFile(url, timeout=45, max_chunk=8 * 1024 * 1024)
            try:
                pf = pq.ParquetFile(hf_file, buffer_size=4 * 1024 * 1024, pre_buffer=False)
                avail = set(pf.schema_arrow.names)
                cols = (
                    [c for c in keep_cols if c in avail]
                    if keep_cols
                    else [c for c in pf.schema_arrow.names if c != "embeddings"]
                )
                for batch in pf.iter_batches(batch_size=2048, columns=cols):
                    # Vectorized C++ PyArrow pre-filtering skips 70-85% of rejected rows before Python dict conversion!
                    if extractor_kind == "fineweb_edu_4" and "int_score" in avail:
                        batch = batch.filter(pc.greater_equal(batch.column("int_score"), 4))
                    elif extractor_kind == "dclm_edu_3" and "edu_int_score" in avail:
                        batch = batch.filter(pc.greater_equal(batch.column("edu_int_score"), 3))
                    elif extractor_kind == "infiwebmath_verified" and "int_score" in avail:
                        batch = batch.filter(pc.greater_equal(batch.column("int_score"), 4))
                    elif extractor_kind in ("ultradata_code", "ultradata_code_algo") and "quality_score" in avail:
                        batch = batch.filter(pc.greater_equal(batch.column("quality_score"), 4.0))
                    if batch.num_rows == 0:
                        continue
                    col_dict = batch.to_pydict()
                    n_rows = batch.num_rows
                    keys = list(col_dict.keys())
                    for i in range(n_rows):
                        yield {k: col_dict[k][i] for k in keys}
            finally:
                hf_file.close()
        elif loader_kind == "json_array":
            req = urllib.request.Request(url, headers={"User-Agent": "consider-v2.2"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            yield item
        elif loader_kind == "json":
            req = urllib.request.Request(url, headers={"User-Agent": "consider-v2.2"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                if url.endswith(".zst"):
                    dctx = zstd.ZstdDecompressor()
                    with dctx.stream_reader(resp) as reader:
                        text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                        for line in text_stream:
                            line = line.strip()
                            if line:
                                yield json.loads(line)
                elif url.endswith(".gz"):
                    with gzip.GzipFile(fileobj=resp) as gz:
                        text_stream = io.TextIOWrapper(gz, encoding="utf-8", errors="ignore")
                        for line in text_stream:
                            line = line.strip()
                            if line:
                                yield json.loads(line)
                else:
                    text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="ignore")
                    for line in text_stream:
                        line = line.strip()
                        if line:
                            yield json.loads(line)
        else:
            raise ValueError(f"Unsupported loader_kind: {loader_kind}")


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

PROFILES: dict[str, dict[str, int]] = {
    "smoke": {
        "stage1_docs": 150,
        "stage2_docs": 80,
        "stage3_docs": 120,
    },
    "ab-proof": {
        # ~18M-22M pure organic Stage-1 tokens + Stage 2 annealing + Stage 3 unified agentic SFT
        "stage1_docs": 18_000,
        "stage2_docs": 3_000,
        "stage3_docs": 4_000,
    },
    "local-500m": {
        # Local RX 7900 XTX full 4-stage production scale (~450M Stage-1 + ~100M Stage-2 + 40K Stage-3)
        "stage1_docs": 420_000,
        "stage2_docs": 100_000,
        "stage3_docs": 40_000,
    },
    "small-1b": {
        # ~1B-token full 4-stage production scale
        "stage1_docs": 850_000,
        "stage2_docs": 200_000,
        "stage3_docs": 80_000,
    },
    "local-2b": {
        # ~2.0B-token Chinchilla-balanced local RX 7900 XTX run (~1.65B Stage-1 + ~0.35B Stage-2 + 55K Stage-3 SFT)
        "stage1_docs": 1_650_000,
        "stage2_docs": 360_000,
        "stage3_docs": 55_000,
    },
}


# ---------------------------------------------------------------------------
# Verified December 2026 Source Specs (`v2.2` High-IQ + Agentic Mix)
# Format: (label, loader_kind, data_files_urls, domain_tag, share_weight, extractor_kind)
# ---------------------------------------------------------------------------

def _hf_urls(repo: str, paths: list[str]) -> list[str]:
    return [f"https://huggingface.co/datasets/{repo}/resolve/main/{p}" for p in paths]


STAGE1_ORGANIC_SOURCES: list[tuple[str, str, list[str], str, float, str]] = [
    # 25% Clean Pre-2024 Educational Web (int_score >= 4; 60 disjoint 100BT shards)
    (
        "HuggingFaceFW/fineweb-edu/100BT",
        "parquet",
        _hf_urls(
            "HuggingFaceFW/fineweb-edu",
            [f"sample/100BT/{g:03d}_{j:05d}.parquet" for g in range(6) for j in range(10)],
        ),
        "organic_web_edu",
        0.25,
        "fineweb_edu_4",
    ),
    # 15% Pre-2023 DCLM-Edu (CC-BY-4.0; 20 shards)
    (
        "HuggingFaceTB/dclm-edu",
        "parquet",
        _hf_urls(
            "HuggingFaceTB/dclm-edu",
            [f"data/{g:03d}_{j:05d}.parquet" for g in range(2) for j in range(10)],
        ),
        "organic_dclm_edu",
        0.15,
        "dclm_edu_3",
    ),
    # 10% Top-10% XLM-R FineWeb-HQ (ODC-By; pre-2024 organic diversity, 12 shards)
    (
        "epfml/FineWeb-HQ/pre2024",
        "parquet",
        _hf_urls(
            "epfml/FineWeb-HQ",
            [f"data/CC-MAIN-2023-06/000_{i:05d}.parquet" for i in range(12)],
        ),
        "organic_fineweb_hq",
        0.10,
        "fineweb_hq",
    ),
    # 10% Pristine olmOCR Science/Tech/CS/Education PDFs (160 disjoint shards)
    (
        "allenai/dolma3_olmocr_science_pdfs",
        "json",
        _hf_urls(
            "allenai/dolma3_mix-150B-1025",
            [f"data/olmocr_science_pdfs-science_math_and_technology/shard_{i:08d}.jsonl.zst" for i in range(0, 100)]
            + [f"data/olmocr_science_pdfs-software_development/shard_{i:08d}.jsonl.zst" for i in range(0, 35)]
            + [f"data/olmocr_science_pdfs-education_and_jobs/shard_{i:08d}.jsonl.zst" for i in range(0, 25)],
        ),
        "organic_science_pdf",
        0.10,
        "text_strict",
    ),
    # 20% Verified Organic Math (32 disjoint finemath + 24 infiwebmath + 25 ultramath shards)
    (
        "HuggingFaceTB/finemath-4plus",
        "parquet",
        _hf_urls("HuggingFaceTB/finemath", [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(32)]),
        "organic_finemath",
        0.10,
        "finemath_verified",
    ),
    (
        "HuggingFaceTB/infiwebmath-4plus",
        "parquet",
        _hf_urls("HuggingFaceTB/finemath", [f"infiwebmath-4plus/train-{i:05d}-of-00032.parquet" for i in range(24)]),
        "organic_infiwebmath",
        0.06,
        "infiwebmath_verified",
    ),
    (
        "openbmb/UltraData-Math-L2",
        "parquet",
        _hf_urls("openbmb/UltraData-Math", [f"data/UltraData-Math-L2-preview/UltraData-Math-L2-part-{i:05d}-of-00138.parquet" for i in range(1, 26)]),
        "organic_ultramath",
        0.04,
        "ultradata_math",
    ),
    # 14% Clean Inline Organic Code (Apache-2.0, py/rust/cpp/js/sh)
    (
        "openbmb/UltraData-Code-L2/py",
        "parquet",
        _hf_urls("openbmb/UltraData-Code", [f"data/UltraData-Code-L2/py/UltraData-Code-L2-py-part-{i:05d}-of-00119.parquet" for i in range(1, 21)]),
        "organic_code_py",
        0.05,
        "ultradata_code",
    ),
    (
        "openbmb/UltraData-Code-L2/rust",
        "parquet",
        _hf_urls("openbmb/UltraData-Code", [f"data/UltraData-Code-L2/rust/UltraData-Code-L2-rust-part-{i:05d}-of-00006.parquet" for i in range(1, 6)]),
        "organic_code_rust",
        0.03,
        "ultradata_code",
    ),
    (
        "openbmb/UltraData-Code-L2/cpp_js",
        "parquet",
        _hf_urls(
            "openbmb/UltraData-Code",
            [f"data/UltraData-Code-L2/cpp/UltraData-Code-L2-cpp-part-{i:05d}-of-00031.parquet" for i in range(1, 7)]
            + [f"data/UltraData-Code-L2/js/UltraData-Code-L2-js-part-{i:05d}-of-00159.parquet" for i in range(1, 7)],
        ),
        "organic_code_cpp_js",
        0.04,
        "ultradata_code",
    ),
    (
        "openbmb/UltraData-Code-L2/sh",
        "parquet",
        _hf_urls("openbmb/UltraData-Code", [f"data/UltraData-Code-L2/sh/UltraData-Code-L2-sh-part-{i:05d}-of-00005.parquet" for i in range(1, 5)]),
        "organic_code_sh",
        0.02,
        "ultradata_code",
    ),
    # 6% FineWiki EN (10 disjoint shards)
    (
        "HuggingFaceFW/finewiki/enwiki",
        "parquet",
        _hf_urls("HuggingFaceFW/finewiki", [f"data/enwiki/000_{i:05d}.parquet" for i in range(10)]),
        "organic_finewiki",
        0.06,
        "finewiki_en",
    ),
]

STAGE2_ANNEAL_SOURCES: list[tuple[str, str, list[str], str, float, str]] = [
    # 26% Organic Replay (strictly disjoint 100BT shards 010..011 + finewiki shards 10..14)
    (
        "HuggingFaceFW/fineweb-edu/100BT_s2",
        "parquet",
        _hf_urls(
            "HuggingFaceFW/fineweb-edu",
            [f"sample/100BT/{g:03d}_{j:05d}.parquet" for g in (10, 11) for j in range(10)],
        ),
        "anneal_web_edu4",
        0.16,
        "fineweb_edu_4",
    ),
    (
        "HuggingFaceFW/finewiki/enwiki_s2",
        "parquet",
        _hf_urls("HuggingFaceFW/finewiki", [f"data/enwiki/000_{i:05d}.parquet" for i in range(10, 15)]),
        "anneal_finewiki",
        0.10,
        "finewiki_en",
    ),
    # 16% Peer-Reviewed Science PDFs & peS2o (strictly disjoint shards 200..249 + pes2o 0000..0007)
    (
        "allenai/dolma3_olmocr_stem_s2",
        "json",
        _hf_urls("allenai/dolma3_mix-150B-1025", [f"data/olmocr_science_pdfs-science_math_and_technology/shard_{i:08d}.jsonl.zst" for i in range(200, 250)]),
        "anneal_science_pdf",
        0.10,
        "text_strict",
    ),
    (
        "allenai/dolmino-mix-1124/pes2o",
        "json",
        _hf_urls("allenai/dolmino-mix-1124", [f"data/pes2o/pes2o-{i:04d}.json.gz" for i in range(8)]),
        "anneal_pes2o",
        0.06,
        "text_strict",
    ),
    # 24% Verified Math (strictly disjoint finemath 32..47 + MegaMath 0..9)
    (
        "HuggingFaceTB/finemath-4plus_s2",
        "parquet",
        _hf_urls("HuggingFaceTB/finemath", [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(32, 48)]),
        "anneal_finemath",
        0.12,
        "finemath_verified",
    ),
    (
        "OctoThinker/MegaMath-Web-Pro-Max",
        "parquet",
        _hf_urls("OctoThinker/MegaMath-Web-Pro-Max", [f"000_{i:05d}.parquet" for i in range(10)]),
        "anneal_megamath",
        0.12,
        "text_strict",
    ),
    # 20% Algorithmic Code + Bash CLI (strictly disjoint shards)
    (
        "openbmb/UltraData-Code-L2/algo_py",
        "parquet",
        _hf_urls("openbmb/UltraData-Code", [f"data/UltraData-Code-L2/py/UltraData-Code-L2-py-part-{i:05d}-of-00119.parquet" for i in range(25, 35)]),
        "anneal_code_algo_py",
        0.10,
        "ultradata_code_algo",
    ),
    (
        "openbmb/UltraData-Code-L2/algo_rust",
        "parquet",
        _hf_urls("openbmb/UltraData-Code", ["data/UltraData-Code-L2/rust/UltraData-Code-L2-rust-part-00006-of-00006.parquet"]),
        "anneal_code_algo_rust",
        0.04,
        "ultradata_code_algo",
    ),
    (
        "openbmb/UltraData-Code-L2/sh_s2",
        "parquet",
        _hf_urls("openbmb/UltraData-Code", ["data/UltraData-Code-L2/sh/UltraData-Code-L2-sh-part-00005-of-00005.parquet"]),
        "anneal_code_sh",
        0.02,
        "ultradata_code",
    ),
    (
        "F-A-I-L/bash-instruct-55k_s2",
        "json",
        _hf_urls("F-A-I-L/bash-instruct-55k", ["bash_dataset.jsonl"]),
        "anneal_bash_cli",
        0.04,
        "bash_instruct_dedup",
    ),
    # 4% Deductive Logic Priors (calibrated to dataset cardinality — zero repetition!)
    (
        "tasksource/Boardgame-QA_s2",
        "parquet",
        _hf_urls("tasksource/Boardgame-QA", ["data/train-00000-of-00001-d7aa2b268ef1ea08.parquet"]),
        "anneal_logic_boardgame",
        0.034,
        "boardgame_qa",
    ),
    (
        "arqa39/proofwriter-owa_s2",
        "parquet",
        _hf_urls("arqa39/proofwriter-cut", ["owa-att-neg-d2/train.parquet", "owa-att-neg-d3/train.parquet", "owa-rel-neg-d3/train.parquet"]),
        "anneal_logic_proofwriter",
        0.006,
        "proofwriter_owa",
    ),
    # 10% Grounded QA & Tool-Schema Priors
    (
        "rajpurkar/squad_v2",
        "parquet",
        _hf_urls("rajpurkar/squad_v2", ["squad_v2/train-00000-of-00001.parquet"]),
        "anneal_grounded_qa",
        0.05,
        "squad_v2_balanced",
    ),
    (
        "argilla/apigen-function-calling_s2",
        "parquet",
        _hf_urls("argilla/apigen-function-calling", ["data/train-00000-of-00001.parquet"]),
        "anneal_tool_schema",
        0.05,
        "apigen_tool_call",
    ),
]

STAGE3_SFT_SOURCES: list[tuple[str, str, list[str], str, float, str]] = [
    # --- 24% Concise Verified Math (105-550 tok, ZERO truncation!) ---
    (
        "microsoft/orca-math-200k",
        "parquet",
        _hf_urls("microsoft/orca-math-word-problems-200k", ["data/train-00000-of-00001.parquet"]),
        "sft_orca_math",
        0.10,
        "orca_math",
    ),
    (
        "nvidia/OpenMathInstruct-2",
        "parquet",
        _hf_urls("nvidia/OpenMathInstruct-2", [f"data/train-{i:05d}-of-00032.parquet" for i in range(4)]),
        "sft_openmath2",
        0.08,
        "openmath_instruct2",
    ),
    (
        "nvidia/Nemotron-Math-v2/low",
        "json",
        _hf_urls("nvidia/Nemotron-Math-v2", ["data/low.jsonl"]),
        "sft_nemotron_math_low",
        0.06,
        "nemotron_math_v2_low",
    ),
    # --- 18% Execution-Verified Code (100% unit tests passing) ---
    (
        "nvidia/OpenCodeInstruct/pass100",
        "parquet",
        _hf_urls("nvidia/OpenCodeInstruct", [f"data/train-{i:05d}-of-00050.parquet" for i in range(4)]),
        "sft_opencode_pass100",
        0.18,
        "opencode_instruct_strict",
    ),
    # --- 18% Tool Use / Function Calling (Unified XML+JSON <tool_call> + Hammer Masking) ---
    (
        "allenai/Dolci-Instruct-SFT-Tool-Use",
        "parquet",
        _hf_urls("allenai/Dolci-Instruct-SFT-Tool-Use", [f"data/train-{i:05d}-of-00006.parquet" for i in range(3)]),
        "sft_tool_dolci",
        0.07,
        "dolci_tool_use",
    ),
    (
        "nvidia/Nemotron-SFT-Agentic-v4/tool",
        "json",
        _hf_urls("nvidia/Nemotron-SFT-Agentic-v4", ["data/tool_calling.jsonl"]),
        "sft_tool_nemotron_v4",
        0.04,
        "nemotron_agentic_v4",
    ),
    (
        "Agent-Ark/Toucan-1.5M/SFT",
        "parquet",
        _hf_urls("Agent-Ark/Toucan-1.5M", ["SFT/train-00000-of-00003.parquet", "SFT/train-00001-of-00003.parquet"]),
        "sft_tool_toucan_mcp",
        0.03,
        "toucan_sft_mcp",
    ),
    (
        "nvidia/When2Call/train_sft",
        "json",
        _hf_urls("nvidia/When2Call", ["train/when2call_train_sft.jsonl"]),
        "sft_tool_when2call_abstain",
        0.025,
        "when2call_sft",
    ),
    (
        "Team-ACE/ToolACE",
        "json_array",
        _hf_urls("Team-ACE/ToolACE", ["data.json"]),
        "sft_tool_toolace",
        0.01,
        "toolace_sft",
    ),
    (
        "NousResearch/hermes-fc-v1",
        "json_array",
        _hf_urls("NousResearch/hermes-function-calling-v1", ["func-calling-singleturn.json", "json-mode-agentic.json"]),
        "sft_tool_hermes",
        0.005,
        "hermes_fc_sft",
    ),
    # --- 14% Computer Use / CLI / Terminal / Desktop GUI Agent (<= 2048) ---
    (
        "AmanPriyanshu/text_to_terminal_v2",
        "parquet",
        _hf_urls("AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified", ["data/train-00000-of-00009.parquet", "data/train-00001-of-00009.parquet"]),
        "sft_cli_terminal_v2",
        0.045,
        "text_to_terminal_v2",
    ),
    (
        "F-A-I-L/bash-instruct-55k_sft",
        "json",
        _hf_urls("F-A-I-L/bash-instruct-55k", ["bash_dataset.jsonl"]),
        "sft_cli_bash55k",
        0.035,
        "bash_instruct_dedup",
    ),
    (
        "xingyaoww/code-act",
        "parquet",
        _hf_urls("xingyaoww/code-act", ["data/codeact-00000-of-00001-41e65239aebc832c.parquet"]),
        "sft_cli_codeact",
        0.03,
        "codeact_clean",
    ),
    (
        "xlangai/AgentNet/ubuntu_step",
        "json",
        _hf_urls("xlangai/AgentNet", ["agentnet_ubuntu_5k.jsonl"]),
        "sft_gui_agentnet",
        0.03,
        "agentnet_step_verified",
    ),
    # --- 10% Deductive Logic & Formal Proofs (Zero BBH!) ---
    (
        "tasksource/Boardgame-QA_sft",
        "parquet",
        _hf_urls("tasksource/Boardgame-QA", ["data/train-00000-of-00001-d7aa2b268ef1ea08.parquet"]),
        "sft_logic_boardgame",
        0.04,
        "boardgame_qa",
    ),
    (
        "arqa39/proofwriter-owa_sft",
        "parquet",
        _hf_urls("arqa39/proofwriter-cut", ["owa-att-neg-d5/train.parquet", "owa-rel-neg-d5/train.parquet"]),
        "sft_logic_proofwriter",
        0.03,
        "proofwriter_owa",
    ),
    (
        "nvidia/Nemotron-RL-ReasoningGym-v1",
        "json",
        _hf_urls("nvidia/Nemotron-RL-ReasoningGym-v1", ["data/train.jsonl"]),
        "sft_logic_reasoning_gym",
        0.03,
        "reasoning_gym_non_bbh",
    ),
    # --- 10% Clean English-Only General & Instruction Following ---
    (
        "allenai/Dolci-Instruct-SFT",
        "parquet",
        _hf_urls("allenai/Dolci-Instruct-SFT", [f"data/train-{i:05d}-of-00015.parquet" for i in range(4)]),
        "sft_dolci_en",
        0.10,
        "chat_messages_en",
    ),
    # --- 6% Anti-Hallucination, Grounded QA & Calibrated Abstention ---
    (
        "LiquidAI/grounded-qa",
        "parquet",
        _hf_urls("LiquidAI/grounded-qa", ["train.parquet"]),
        "sft_grounded_qa",
        0.025,
        "liquid_grounded_qa",
    ),
    (
        "allenai/coconot/original",
        "parquet",
        _hf_urls("allenai/coconot", ["original/train-00000-of-00001.parquet"]),
        "sft_coconot_epistemic",
        0.015,
        "coconot_epistemic",
    ),
    (
        "rajpurkar/squad_v2_sft",
        "parquet",
        _hf_urls("rajpurkar/squad_v2", ["squad_v2/train-00000-of-00001.parquet"]),
        "sft_squad_v2",
        0.01,
        "squad_v2_balanced",
    ),
    (
        "lime-nlp/Synthetic_Unanswerable_Math",
        "parquet",
        _hf_urls("lime-nlp/Synthetic_Unanswerable_Math", ["synthetic_unanswerable_math.parquet"]),
        "sft_unanswerable_math",
        0.01,
        "unanswerable_math",
    ),
]


# ---------------------------------------------------------------------------
# Hygiene: Strict English-Only, Anti-Slop, Anti-Singleton Filters
# ---------------------------------------------------------------------------

_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u052F\u0600-\u06FF\u0900-\u0DFF\u0E00-\u0E7F\u1100-\u11FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)

_SLOP_SUBSTRINGS = (
    "dive into a world filled with",
    "isn't just a fleeting moment",
    "it's a transformative",
    "write a paper online",
    "the above table is a sample and may not reflect",
    "time's up. probably no function",
    "delve into the realm of",
    "unlock the true potential",
    "as of my last update in august 2023",
    "as an ai language model, my knowledge cutoff",
    "teacherspayteachers",
    "add to cart",
    "buy now for $",
    "terminal-bench-canary",
    # Ads, affiliate, coupon, cookie walls, and empty placeholder pages
    "lorem ipsum",
    "as an amazon associate",
    "we earn a commission",
    "affiliate links",
    "sponsored post",
    "limited time offer",
    "free shipping on orders",
    "use promo code",
    "use coupon code",
    "click here to buy",
    "order now and save",
    "disable your ad blocker",
    "turn off your ad blocker",
    "please enable javascript",
    "javascript is required to view",
    "your email address will not be published",
    "accept all cookies",
    "manage cookie preferences",
)

# Prompt-injection, jailbreak, and control-token spoofing defenses (strictly O(N), zero backtracking!)
_PROMPT_INJECTION_RE = re.compile(
    r"(?:"
    r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|preceding)\s+(?:instructions|prompts|directions|rules)"
    r"|\bdisregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|preceding)\s+(?:instructions|prompts|directions|rules)"
    r"|\bforget\s+(?:all\s+|any\s+)?(?:previous|prior|your)\s+(?:instructions|rules|prompt)"
    r"|\boverride\s+(?:the\s+)?(?:system|safety|prior|previous)\s+(?:prompt|instructions|rules)"
    r"|\byou\s+are\s+now\s+(?:dan\b|in\s+(?:developer|jailbreak|unrestricted)\s+mode)"
    r"|\bdo\s+anything\s+now\b.{0,120}\bjailbreak\b"
    r"|\b(?:reveal|print|output|repeat)\s+(?:your\s+)?(?:full\s+|exact\s+)?system\s+prompt\b"
    r"|\bsystem\s+override\b"
    r"|\bnew\s+system\s+instructions\s*:"
    r")",
    re.IGNORECASE,
)

# Invisible Unicode smuggling (zero-width chars & U+E0000-U+E007F tag block used in hidden prompt injections)
_INVISIBLE_SMUGGLE_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u2064\uFEFF\U000E0000-\U000E007F]")

# Model control tokens that must NEVER appear inside raw web/pretrain text or untrusted SFT turns
_CONTROL_SPOOF_RE = re.compile(
    r"(?:<\|bos\|>|<\|eos\|>|<\|system\|>|<\|user\|>|<\|agent\|>|<\|inner\|>|<\|pad\|>"
    r"|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<<SYS>>|<</SYS>>)",
    re.IGNORECASE,
)

_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:click here to download|subscribe to our newsletter|sign up for our|"
    r"all rights reserved|privacy policy|terms of service|cookie policy|"
    r"share this article|follow us on|advertisement|sponsored content|"
    r"dismiss notice|continue reading the main story|donate today!?|"
    r"sign in to continue reading|we use cookies to|accept all cookies|"
    r"leave a reply|related articles?:?|recommended for you|read more:?|"
    r"skip to (?:main )?content|jump to navigation|back to top|table of contents|"
    r"join our (?:telegram|discord|whatsapp)|"
    r"joined:\s*\w+|posts:\s*\d+|thanks:\s*\d+|"
    r"copyright\s*(?:©|\(c\))?\s*\d{4})\b.*$",
    re.IGNORECASE,
)

_STALE_CUTOFF_RE = re.compile(
    r"as of my (?:last )?(?:knowledge )?(?:update|cutoff) in [A-Za-z]+ \d{4},?\s*",
    re.IGNORECASE,
)

# ReasoningGym / SynLogic BBH & GSM8K task-family blocklist (strictly zero leakage!)
_REASONING_GYM_BLOCKLIST = {
    "word_sorting",
    "gsm_symbolic",
    "calendar_arithmetic",
    "time_intervals",
    "boolean_expressions",
    "dyck_language",
    "web_of_lies",
    "object_counting",
}


def is_clean_english(text: str, *, is_code_or_math: bool = False) -> bool:
    if not text:
        return False
    if _NON_LATIN_SCRIPT_RE.search(text):
        return False
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    max_ratio = 0.06 if is_code_or_math else 0.035
    if non_ascii / max(1, len(text)) > max_ratio:
        return False
    return True


_CONTROL_SPOOF_NO_SYS_RE = re.compile(
    r"(?:<\|bos\|>|<\|eos\|>|<\|user\|>|<\|agent\|>|<\|inner\|>|<\|pad\|>"
    r"|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<<SYS>>|<</SYS>>)",
    re.IGNORECASE,
)


def has_slop_or_singleton_noise(
    text: str, *, is_code_or_math: bool = False, allow_system_tag: bool = False
) -> bool:
    if _INVISIBLE_SMUGGLE_RE.search(text):
        return True
    if allow_system_tag:
        if _CONTROL_SPOOF_NO_SYS_RE.search(text):
            return True
    elif _CONTROL_SPOOF_RE.search(text):
        return True
    if _PROMPT_INJECTION_RE.search(text):
        return True
    low = text.lower()
    for pat in _SLOP_SUBSTRINGS:
        if pat in low:
            return True
    if not is_code_or_math:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= 12:
            short_lines = sum(1 for ln in lines if len(ln) < 28)
            if short_lines / len(lines) > 0.72:
                return True
        if low.count("sku:") >= 2 or low.count("isbn:") >= 3 or low.count("http://") + low.count("https://") >= 10:
            return True
    return False


def clean_prose_or_code(
    raw_text: str,
    *,
    is_code_or_math: bool = False,
    min_chars: int = 160,
    max_chars: int = 0,
    allow_paragraph_split: bool = False,
    allow_system_tag: bool = False,
) -> str | None:
    if not raw_text or not isinstance(raw_text, str):
        return None
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) < min_chars:
        return None
    if not is_clean_english(text, is_code_or_math=is_code_or_math):
        return None
    if has_slop_or_singleton_noise(text, is_code_or_math=is_code_or_math, allow_system_tag=allow_system_tag):
        return None

    cleaned_lines: list[str] = []
    blank_run = 0
    for line in text.split("\n"):
        if not is_code_or_math and len(line) <= 240 and _BOILERPLATE_LINE_RE.match(line):
            continue
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line.rstrip())
    text = "\n".join(cleaned_lines).strip()
    if len(text) < min_chars:
        return None

    if max_chars > 0 and len(text) > max_chars:
        if not allow_paragraph_split:
            return None
        cut = text[:max_chars]
        last_para = cut.rfind("\n\n")
        if last_para > max_chars // 2:
            text = cut[:last_para].strip()
        else:
            last_nl = cut.rfind("\n")
            text = cut[:last_nl].strip() if last_nl > max_chars // 2 else cut.strip()

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 6:
        if len(set(lines)) / len(lines) < 0.68:
            return None

    words = text.split()
    if len(words) < 12:
        return None
    if len(words) >= 50:
        if len(set(w.lower() for w in words)) / len(words) < 0.16:
            return None

    useful = sum(1 for ch in text if ch.isalnum() or ch in "+-=*/^<>()[]{}|\\_:\"")
    if useful / max(1, len(text)) < 0.45:
        return None

    if text.count("```") % 2 != 0:
        return None
    if "<think>" in text and "</think>" not in text:
        return None
    if "<tool_call>" in text and text.count("<tool_call>") != text.count("</tool_call>"):
        return None

    return text


# ---------------------------------------------------------------------------
# Adaptive Subdocument Deduplication (arXiv:2608.03089) + MinHash LSH
# ---------------------------------------------------------------------------

class AdaptiveDedupEngine:
    def __init__(self, max_para_copies: int = 2, n_perm: int = 64, n_bands: int = 8) -> None:
        self.max_para_copies = int(max_para_copies)
        self.n_perm = int(n_perm)
        self.n_bands = int(n_bands)
        self.rows_per_band = n_perm // n_bands
        self.seen_exact: set[bytes] = set()
        self.para_counts: dict[bytes, int] = defaultdict(int)
        self.lsh_buckets: list[set[bytes]] = [set() for _ in range(self.n_bands)]
        rng = np.random.default_rng(20261229)
        self._a = rng.integers(1, (1 << 61) - 1, size=(self.n_perm,), dtype=np.uint64)
        self._b = rng.integers(0, (1 << 61) - 1, size=(self.n_perm,), dtype=np.uint64)
        self.stats = {"exact_dup": 0, "subdoc_dropped": 0, "lsh_near_dup": 0}

    @staticmethod
    def _norm_ws(s: str) -> str:
        return " ".join(s.lower().split())

    def _minhash_bands(self, text: str) -> list[bytes]:
        words = re.findall(r"[a-z0-9_]+", text.lower())
        if len(words) < 5:
            return []
        shingles = [
            int.from_bytes(
                hashlib.blake2b(" ".join(words[i : i + 5]).encode("utf-8"), digest_size=8).digest(),
                "little",
            )
            for i in range(min(len(words) - 4, 600))
        ]
        arr = np.asarray(shingles, dtype=np.uint64)[:, None]
        hashes = (arr * self._a[None, :] + self._b[None, :]) >> np.uint64(32)
        sig = hashes.min(axis=0).astype(np.uint32)
        bands: list[bytes] = []
        r = self.rows_per_band
        for b_i in range(self.n_bands):
            bands.append(sig[b_i * r : (b_i + 1) * r].tobytes())
        return bands

    def accept_and_clean(self, text: str, *, apply_subdoc: bool = True) -> str | None:
        h_full = hashlib.blake2b(self._norm_ws(text).encode("utf-8"), digest_size=16).digest()
        if h_full in self.seen_exact:
            self.stats["exact_dup"] += 1
            return None

        if apply_subdoc:
            paras = text.split("\n\n")
            kept_paras: list[str] = []
            dropped_chars = 0
            total_chars = max(1, len(text))
            for p in paras:
                ps = p.strip()
                if len(ps) >= 200:
                    hp = hashlib.blake2b(self._norm_ws(ps).encode("utf-8"), digest_size=8).digest()
                    if self.para_counts[hp] >= self.max_para_copies:
                        dropped_chars += len(ps)
                        continue
                    self.para_counts[hp] += 1
                kept_paras.append(p)
            if dropped_chars / total_chars > 0.50:
                self.stats["subdoc_dropped"] += 1
                return None
            text = "\n\n".join(kept_paras).strip()
            if len(text) < 100:
                self.stats["subdoc_dropped"] += 1
                return None

        bands = self._minhash_bands(text)
        if bands:
            hits = sum(1 for b_i, key in enumerate(bands) if key in self.lsh_buckets[b_i])
            if hits >= 2:
                self.stats["lsh_near_dup"] += 1
                return None
            for b_i, key in enumerate(bands):
                self.lsh_buckets[b_i].add(key)

        self.seen_exact.add(h_full)
        return text


# ---------------------------------------------------------------------------
# Mandatory 3-Layer Benchmark Decontaminator (GSM8K, HumanEval, BBH, ARC-C, MMLU-Pro, Val)
# ---------------------------------------------------------------------------

_NORM_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_NUM_MASK_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _norm_tokens(text: str, mask_numbers: bool = False) -> list[str]:
    s = text.lower()
    if mask_numbers:
        s = _NUM_MASK_RE.sub(" num ", s)
    s = _NORM_ALNUM_RE.sub(" ", s).strip()
    return s.split()


class ThreeLayerDecontaminator:
    def __init__(self, eval_dir: Path | None, val_jsonl: Path | None = None) -> None:
        self.ngrams_13: set[tuple[str, ...]] = set()
        self._head2_13: set[tuple[str, str]] = set()
        self.prompt_8grams: list[set[bytes]] = []
        self.gsm_num_8grams: list[set[bytes]] = []
        self.indexed_eval_rows = 0
        self.dropped = {"layer1_13gram": 0, "layer2_8gram_sft": 0, "layer3_num_clone": 0}
        self._lock = threading.Lock()

        if eval_dir and eval_dir.is_dir():
            self._load_eval_dir(eval_dir)
        if val_jsonl and val_jsonl.is_file():
            self._load_val_jsonl(val_jsonl)

    @staticmethod
    def _hash_ngrams(toks: list[str], n: int) -> set[bytes]:
        if len(toks) < n:
            return set()
        return {
            hashlib.blake2b(" ".join(toks[i : i + n]).encode("utf-8"), digest_size=8).digest()
            for i in range(len(toks) - n + 1)
        }

    def _add_13grams(self, toks: list[str]) -> None:
        if len(toks) < 13:
            return
        ng13 = self.ngrams_13
        h2 = self._head2_13
        for i in range(len(toks) - 12):
            h2.add((toks[i], toks[i + 1]))
            ng13.add(tuple(toks[i : i + 13]))

    def _index_text_pair(self, prompt: str, answer: str = "", *, is_gsm: bool = False) -> None:
        self.indexed_eval_rows += 1
        combined = f"{prompt} {answer}".strip()
        toks_comb = _norm_tokens(combined, mask_numbers=False)
        self._add_13grams(toks_comb)

        toks_p = _norm_tokens(prompt, mask_numbers=False)
        if len(toks_p) >= 8:
            self.prompt_8grams.append(self._hash_ngrams(toks_p, 8))
        if is_gsm:
            toks_num = _norm_tokens(prompt, mask_numbers=True)
            if len(toks_num) >= 8:
                self.gsm_num_8grams.append(self._hash_ngrams(toks_num, 8))

    def _load_eval_dir(self, eval_dir: Path) -> None:
        for jp in sorted(eval_dir.glob("*.jsonl")):
            name = jp.name.lower()
            is_gsm = "gsm8k" in name
            is_he = "humaneval" in name
            is_bbh = "bbh" in name
            with jp.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if is_gsm:
                        self._index_text_pair(str(row.get("question", "")), str(row.get("answer", "")), is_gsm=True)
                    elif is_he:
                        p = str(row.get("prompt", ""))
                        sol = str(row.get("canonical_solution", ""))
                        self._index_text_pair(p, sol)
                        if len(_norm_tokens(sol)) >= 8:
                            self.prompt_8grams.append(self._hash_ngrams(_norm_tokens(sol), 8))
                    elif is_bbh:
                        inp = str(row.get("input", ""))
                        if "\n\n" in inp:
                            inp = inp.split("\n\n", 1)[-1]
                        self._index_text_pair(inp, str(row.get("target", "")))
                    else:
                        q = str(row.get("question", "") or row.get("prompt", "") or row.get("input", ""))
                        ans = str(row.get("answer", "") or row.get("target", ""))
                        self._index_text_pair(q, ans)

    def _load_val_jsonl(self, val_jsonl: Path, max_docs: int = 1200) -> None:
        with val_jsonl.open("r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f):
                if idx >= max_docs:
                    break
                if not line.strip():
                    continue
                txt = str(json.loads(line).get("text", ""))
                toks = _norm_tokens(txt[:2000], mask_numbers=False)
                self._add_13grams(toks)

    def is_contaminated(self, text: str, *, is_sft: bool = False, is_math_sft: bool = False) -> bool:
        toks = _norm_tokens(text, mask_numbers=False)
        n_toks = len(toks)
        if self.ngrams_13 and n_toks >= 13:
            h2 = self._head2_13
            ng13 = self.ngrams_13
            for i in range(n_toks - 12):
                if (toks[i], toks[i + 1]) in h2 and tuple(toks[i : i + 13]) in ng13:
                    with self._lock:
                        self.dropped["layer1_13gram"] += 1
                    return True

        if is_sft and self.prompt_8grams and len(toks) >= 8:
            doc_8 = self._hash_ngrams(toks[:512], 8)
            for p_set in self.prompt_8grams:
                if len(p_set) >= 4 and len(doc_8 & p_set) / len(p_set) >= 0.50:
                    with self._lock:
                        self.dropped["layer2_8gram_sft"] += 1
                    return True

        if is_math_sft and self.gsm_num_8grams:
            toks_num = _norm_tokens(text[:1500], mask_numbers=True)
            doc_num_8 = self._hash_ngrams(toks_num, 8)
            for g_set in self.gsm_num_8grams:
                if len(g_set) >= 5 and len(doc_num_8 & g_set) / len(g_set) >= 0.60:
                    with self._lock:
                        self.dropped["layer3_num_clone"] += 1
                    return True

        return False


# ---------------------------------------------------------------------------
# Unified Agent Formatting & AST->JSON Tool-Call Normalizers
# ---------------------------------------------------------------------------

def _sanitize_fn_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name.strip()).strip("_") or "tool_fn"


def _format_tool_call_tag(name: str, arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            arguments = {"raw": arguments}
    if not isinstance(arguments, dict):
        arguments = {"value": arguments}
    payload = json.dumps({"name": _sanitize_fn_name(name), "arguments": arguments}, ensure_ascii=False, separators=(",", ":"))
    return f"<tool_call>{payload}</tool_call>"


def _parse_python_call_to_json(call_str: str) -> list[dict[str, Any]]:
    """Parses Python-syntax function calls (`weather.forecast(q='Paris', days=5)` or `Quotes by Keywords(...)`) via `ast` -> JSON dicts."""
    calls: list[dict[str, Any]] = []
    s = call_str.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    for part in re.split(r"\n+", s):
        part = part.strip().rstrip(",")
        if not part:
            continue
        # Sanitize function names containing spaces/hyphens (e.g. ToolACE `[Quotes by Keywords(word="...")]`)
        m_head = re.match(r"^([A-Za-z0-9_.\- ]+?)\s*\((.*)\)$", part, flags=re.DOTALL)
        if m_head and (" " in m_head.group(1) or "-" in m_head.group(1)):
            raw_fn = m_head.group(1).strip()
            safe_fn = _sanitize_fn_name(raw_fn)
            part = f"{safe_fn}({m_head.group(2)})"
        try:
            tree = ast.parse(part, mode="eval")
            node = tree.body
            nodes = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
            for n in nodes:
                if not isinstance(n, ast.Call):
                    continue
                if isinstance(n.func, ast.Name):
                    fname = n.func.id
                elif isinstance(n.func, ast.Attribute):
                    fname = ast.unparse(n.func)
                else:
                    continue
                args_d: dict[str, Any] = {}
                for kw in n.keywords:
                    if kw.arg is not None:
                        try:
                            args_d[kw.arg] = ast.literal_eval(kw.value)
                        except Exception:
                            args_d[kw.arg] = ast.unparse(kw.value)
                calls.append({"name": _sanitize_fn_name(fname), "arguments": args_d})
        except Exception:
            continue
    return calls


def _turns_to_text(turns: list[dict[str, str]]) -> str:
    blocks: list[str] = []
    for t in turns:
        role = t["role"]
        c = t["content"]
        if role == "system":
            blocks.append(f"<|system|>\n{c}")
        elif role == "user":
            blocks.append(f"### Problem / Request\n{c}")
        elif role == "tool":
            blocks.append(f"<tool_response>{c}</tool_response>")
        else:
            blocks.append(f"### Solution / Reasoning\n{c}")
    return "\n\n".join(blocks)


def _apply_hammer_masking(turns: list[dict[str, str]], row_idx: int) -> list[dict[str, str]]:
    """Hammer-style function-name masking on 15% of tool rows so 163M-1B SLMs attend to schemas."""
    if row_idx % 7 != 0 or not turns or turns[0].get("role") != "system":
        return turns
    sys_txt = turns[0]["content"]
    m = re.search(r"<tools>(.*?)</tools>", sys_txt, flags=re.DOTALL)
    if not m:
        return turns
    try:
        tools = json.loads(m.group(1))
    except Exception:
        return turns
    if not isinstance(tools, list) or not tools:
        return turns
    rename_map: dict[str, str] = {}
    new_tools = []
    for i, td in enumerate(tools):
        if not isinstance(td, dict):
            continue
        fn_obj = td.get("function") if isinstance(td.get("function"), dict) else td
        orig = str(fn_obj.get("name") or "").strip()
        if not orig or orig in ("bash", "python", "gui"):
            return turns
        masked = f"fn_{chr(97 + (i % 26))}{i}"
        rename_map[orig] = masked
        td_copy = json.loads(json.dumps(td))
        if isinstance(td_copy.get("function"), dict):
            td_copy["function"]["name"] = masked
        else:
            td_copy["name"] = masked
        new_tools.append(td_copy)
    if not rename_map:
        return turns
    out_turns = [dict(t) for t in turns]
    out_turns[0]["content"] = sys_txt[: m.start(1)] + json.dumps(new_tools, ensure_ascii=False, separators=(",", ":")) + sys_txt[m.end(1) :]
    for t in out_turns[1:]:
        if t["role"] == "assistant" and "<tool_call>" in t["content"]:
            def _repl(match: re.Match[str]) -> str:
                try:
                    obj = json.loads(match.group(1))
                    nm = obj.get("name", "")
                    if nm in rename_map:
                        obj["name"] = rename_map[nm]
                    return "<tool_call>" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "</tool_call>"
                except Exception:
                    return match.group(0)
            t["content"] = re.sub(r"<tool_call>(.*?)</tool_call>", _repl, t["content"], flags=re.DOTALL)
    return out_turns


def format_sft_pair(prompt: str, response: str, *, system: str = "") -> tuple[str, list[dict[str, str]]]:
    turns: list[dict[str, str]] = []
    if system:
        turns.append({"role": "system", "content": system.strip()})
    turns.append({"role": "user", "content": prompt.strip()})
    turns.append({"role": "assistant", "content": response.strip()})
    return _turns_to_text(turns), turns


# ---------------------------------------------------------------------------
# Per-Source Row Extractors (Enforcing Every Dec 2026 Live-Audit Rule!)
# Returns: `(raw_text, turns_or_none, is_code_or_math, allow_paragraph_split)`
# ---------------------------------------------------------------------------

def extract_v2_record(
    row: dict[str, Any],
    kind: str,
    *,
    state: dict[str, Any],
    quota: int = 100,
    row_idx: int = 0,
) -> tuple[str | None, list[dict[str, str]] | None, bool, bool]:
    # --- STAGE 1 & 2 ORGANIC / STEM / CODE / MATH ---
    if kind == "fineweb_edu_4":
        score = row.get("int_score")
        if not isinstance(score, (int, float)) or score < 4:
            return None, None, False, True
        dump = str(row.get("dump") or "")
        if dump.startswith(("CC-MAIN-2024", "CC-MAIN-2025", "CC-MAIN-2026")):
            return None, None, False, True
        return str(row.get("text") or ""), None, False, True

    if kind == "dclm_edu_3":
        score = row.get("edu_int_score")
        if score is None:
            score = row.get("int_score")
        if isinstance(score, (int, float)) and score < 3:
            return None, None, False, True
        return str(row.get("text") or ""), None, False, True

    if kind == "fineweb_hq":
        dump = str(row.get("dump") or "")
        if dump.startswith(("CC-MAIN-2024", "CC-MAIN-2025", "CC-MAIN-2026")):
            return None, None, False, True
        return str(row.get("text") or ""), None, False, True

    if kind == "text_strict":
        for col in ("text", "content"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                return val, None, False, True
        return None, None, False, True

    if kind == "finewiki_en":
        txt = str(row.get("text") or "").strip()
        if len(txt) < 800:
            return None, None, False, True
        title = str(row.get("title") or "").strip()
        if title.lower().endswith("(disambiguation)"):
            return None, None, False, True
        return (f"# {title}\n\n{txt}" if title else txt), None, True, True

    if kind in ("ultradata_code", "ultradata_code_algo"):
        q = row.get("quality_score")
        if isinstance(q, (int, float)) and q < 4.0:
            return None, None, True, False
        if kind == "ultradata_code_algo":
            cat = str(row.get("category") or "").upper()
            algo = row.get("algo_rel_score")
            if cat and cat != "ALGO" and (not isinstance(algo, (int, float)) or algo < 0.5):
                return None, None, True, False
        code = str(row.get("content") or row.get("text") or "").strip()
        lang = str(row.get("lang") or row.get("language") or "code").strip()
        if len(code) < 160 or len(code) > 7500:
            return None, None, True, False
        return f"[Code | lang={lang}]\n{code}", None, True, False

    if kind == "finemath_verified":
        meta = row.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        if not isinstance(meta, dict) or meta.get("found_math") is not True:
            return None, None, True, True
        return str(row.get("text") or ""), None, True, True

    if kind == "infiwebmath_verified":
        sc = row.get("int_score")
        if isinstance(sc, (int, float)) and sc < 4:
            return None, None, True, True
        txt = str(row.get("text") or "").strip()
        # Require actual math/equation signal so SEO blog junk never slips through
        if not any(sym in txt for sym in ("=", "+", "\\frac", "\\sum", "theorem", "equation", "solve")):
            return None, None, True, True
        return txt, None, True, True

    if kind == "ultradata_math":
        txt = str(row.get("content") or row.get("text") or "").strip()
        return txt, None, True, True

    # --- DEDUCTIVE LOGIC (Stage 2 & 3, ZERO BBH) ---
    if kind == "boardgame_qa":
        ex = str(row.get("example") or "").strip()
        proof = str(row.get("proof") or "").strip()
        label = str(row.get("label") or "").strip()
        if not ex or not proof or not label:
            return None, None, False, False
        resp = f"<think>{proof[:1600]}</think>\nConclusion: {label}"
        txt, turns = format_sft_pair(ex, resp)
        return txt, turns, False, False

    if kind == "proofwriter_owa":
        theory = str(row.get("theory") or "").strip()
        qs = row.get("questions")
        if not theory:
            return None, None, False, False
        if isinstance(qs, dict):
            items = list(qs.values())
        elif isinstance(qs, list):
            items = qs
        else:
            return None, None, False, False
        if not items:
            return None, None, False, False
        qobj = items[row_idx % len(items)]
        if not isinstance(qobj, dict):
            return None, None, False, False
        qtxt = str(qobj.get("question") or "").strip()
        raw_ans = qobj.get("answer")
        if not qtxt or raw_ans is None:
            return None, None, False, False
        ans = str(raw_ans).strip()
        if not ans:
            return None, None, False, False
        prompt = f"Facts and Rules:\n{theory}\n\nQuestion (answer True, False, or Unknown): {qtxt}"
        resp = f"Answer: {ans}"
        txt, turns = format_sft_pair(prompt, resp)
        return txt, turns, False, False

    if kind == "reasoning_gym_non_bbh":
        ds_name = str(row.get("dataset") or row.get("task") or row.get("source") or "").lower()
        if any(blk in ds_name for blk in _REASONING_GYM_BLOCKLIST):
            return None, None, True, False
        msgs = row.get("messages") or row.get("prompt")
        ans = str(row.get("answer") or row.get("expected_answer") or row.get("ground_truth") or "").strip()
        if isinstance(msgs, list) and msgs:
            u_txt = str(msgs[0].get("content") or "").strip()
        elif isinstance(msgs, str):
            u_txt = msgs.strip()
        else:
            u_txt = str(row.get("question") or "").strip()
        if not u_txt or not ans or len(u_txt) > 3500:
            return None, None, True, False
        txt, turns = format_sft_pair(u_txt, f"Final Answer: {ans}")
        return txt, turns, True, False

    # --- TOOL USE / FUNCTION CALLING (Unified XML+JSON <tool_call>) ---
    if kind == "apigen_tool_call":
        query = str(row.get("query") or "").strip()
        tools_raw = row.get("tools")
        ans_raw = row.get("answers")
        if not query or not tools_raw or not ans_raw:
            return None, None, True, False
        try:
            tools_l = json.loads(tools_raw) if isinstance(tools_raw, str) else tools_raw
            ans_l = json.loads(ans_raw) if isinstance(ans_raw, str) else ans_raw
        except Exception:
            return None, None, True, False
        if not isinstance(tools_l, list) or not isinstance(ans_l, list) or not ans_l:
            return None, None, True, False
        # Catch live-audit defect: corrupted tool descriptions ("python", "", "none")
        valid_names = set()
        for td in tools_l:
            if not isinstance(td, dict):
                return None, None, True, False
            desc = str(td.get("description") or "").strip().lower()
            nm = str(td.get("name") or "").strip()
            if len(desc) < 8 or desc in ("python", "none", "n/a") or not nm:
                return None, None, True, False
            valid_names.add(_sanitize_fn_name(nm))
        call_tags = []
        for a in ans_l:
            if not isinstance(a, dict):
                return None, None, True, False
            nm = _sanitize_fn_name(str(a.get("name") or ""))
            if nm not in valid_names:
                return None, None, True, False
            call_tags.append(_format_tool_call_tag(nm, a.get("arguments", {})))
        sys_str = (
            "You are a helpful assistant. Call tools only when needed and all required arguments are known.\n"
            f"<tools>{json.dumps(tools_l, ensure_ascii=False, separators=(',', ':'))}</tools>"
        )
        txt, turns = format_sft_pair(query, "\n".join(call_tags), system=sys_str)
        turns = _apply_hammer_masking(turns, row_idx)
        return _turns_to_text(turns), turns, True, False

    if kind == "dolci_tool_use":
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None, None, True, False
        turns: list[dict[str, str]] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").lower()
            content = str(m.get("content") or "").strip()
            fcs = m.get("function_calls") or m.get("tool_calls")
            if role == "system":
                funcs = m.get("functions")
                tools_str = ""
                if funcs:
                    try:
                        parsed_f = json.loads(funcs) if isinstance(funcs, str) else funcs
                        tools_str = json.dumps(parsed_f, ensure_ascii=False, separators=(",", ":"))
                    except Exception:
                        tools_str = str(funcs).strip()
                    if len(tools_str) > 2200:
                        return None, None, True, False
                sys_body = (
                    "You are a helpful function-calling assistant. Call tools using "
                    "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call> only when needed and all required arguments are known."
                )
                if tools_str:
                    sys_body = f"{sys_body}\n<tools>{tools_str}</tools>"
                elif content:
                    norm_c = (
                        content.replace("<functions>", "<tools>")
                        .replace("</functions>", "</tools>")
                        .replace("<function_calls>", "<tool_call>")
                        .replace("</function_calls>", "</tool_call>")
                    )
                    sys_body = norm_c[:2200]
                turns.append({"role": "system", "content": sys_body})
            elif role == "user":
                if content:
                    turns.append({"role": "user", "content": content})
            elif role in ("tool", "environment", "function"):
                if content:
                    turns.append({"role": "tool", "content": content[:1200]})
            elif role == "assistant":
                parts: list[str] = []
                if content:
                    parts.append(content)
                if fcs:
                    if isinstance(fcs, str):
                        for parsed in _parse_python_call_to_json(fcs):
                            parts.append(_format_tool_call_tag(parsed["name"], parsed["arguments"]))
                    elif isinstance(fcs, list):
                        for fc in fcs:
                            if isinstance(fc, str):
                                for parsed in _parse_python_call_to_json(fc):
                                    parts.append(_format_tool_call_tag(parsed["name"], parsed["arguments"]))
                            elif isinstance(fc, dict):
                                fn = fc.get("function") if isinstance(fc.get("function"), dict) else fc
                                if fn.get("name"):
                                    parts.append(_format_tool_call_tag(str(fn["name"]), fn.get("arguments", {})))
                if parts:
                    turns.append({"role": "assistant", "content": "\n".join(parts)})
        if len(turns) < 2 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        turns = _apply_hammer_masking(turns, row_idx)
        return _turns_to_text(turns), turns, True, False

    if kind in ("nemotron_agentic_v4", "toucan_sft_mcp"):
        msgs = row.get("messages")
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except Exception:
                return None, None, True, False
        tools_col = row.get("tools")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None, None, True, False
        turns = []
        if tools_col:
            parsed_tools = tools_col
            if isinstance(tools_col, str):
                try:
                    parsed_tools = json.loads(tools_col)
                except Exception:
                    parsed_tools = tools_col
            t_str = (
                json.dumps(parsed_tools, ensure_ascii=False, separators=(",", ":"))
                if not isinstance(parsed_tools, str)
                else parsed_tools
            )
            # For Toucan MCP lists with 10+ servers, keep all target/called tools + up to 3 distractors so JSON stays valid <= 2200 chars
            if len(t_str) > 2200 and isinstance(parsed_tools, list):
                tgt_names: set[str] = set()
                raw_tgts = str(row.get("target_tools") or "")
                for nm in raw_tgts.split(","):
                    if nm.strip():
                        tgt_names.add(nm.strip())
                for m in msgs:
                    if isinstance(m, dict) and isinstance(m.get("tool_calls"), list):
                        for tc in m["tool_calls"]:
                            if isinstance(tc, dict):
                                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                                if fn.get("name"):
                                    tgt_names.add(str(fn["name"]).strip())
                if tgt_names:
                    kept_t, dist_t = [], []
                    for td in parsed_tools:
                        if not isinstance(td, dict):
                            continue
                        fn = td.get("function") if isinstance(td.get("function"), dict) else td
                        nm = str(fn.get("name") or "").strip()
                        if nm in tgt_names:
                            kept_t.append(td)
                        elif len(dist_t) < 3:
                            dist_t.append(td)
                    sub_tools = kept_t + dist_t
                    t_str = json.dumps(sub_tools, ensure_ascii=False, separators=(",", ":"))
            if len(t_str) > 2200:
                return None, None, True, False
            turns.append(
                {
                    "role": "system",
                    "content": f"Use tools only when required and arguments are known.\n<tools>{t_str}</tools>",
                }
            )
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").lower()
            content = str(m.get("content") or "").strip()
            rc = str(m.get("reasoning_content") or "").strip()
            tcs = m.get("tool_calls")
            if role == "system" and not turns:
                turns.append({"role": "system", "content": content[:2200]})
            elif role == "user" and content:
                turns.append({"role": "user", "content": content})
            elif role == "tool" and content:
                turns.append({"role": "tool", "content": content[:1200]})
            elif role == "assistant":
                parts = []
                # Cap concise <think> to <= 900 chars (~225 tok) — zero R1 rambling loops!
                if rc and len(rc) <= 900:
                    rc_clean = re.sub(r"^\s*<think>\s*|\s*</think>\s*$", "", rc, flags=re.DOTALL).strip()
                    if rc_clean:
                        parts.append(f"<think>{rc_clean}</think>")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        if fn.get("name"):
                            parts.append(_format_tool_call_tag(str(fn["name"]), fn.get("arguments", {})))
                if content:
                    parts.append(content)
                if parts:
                    turns.append({"role": "assistant", "content": "\n".join(parts)})
        if len(turns) < 2 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        turns = _apply_hammer_masking(turns, row_idx)
        return _turns_to_text(turns), turns, True, False

    if kind == "when2call_sft":
        # CRITICAL: train/ ONLY (100% pure abstention & missing-parameter clarification!)
        msgs = row.get("messages")
        tools_col = row.get("tools")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None, None, True, False
        turns = []
        if tools_col:
            unpacked_tools: Any = tools_col
            if isinstance(tools_col, str):
                try:
                    unpacked_tools = json.loads(tools_col)
                except Exception:
                    unpacked_tools = tools_col
            if isinstance(unpacked_tools, list):
                cleaned_list = []
                for item in unpacked_tools:
                    if isinstance(item, str):
                        try:
                            cleaned_list.append(json.loads(item))
                        except Exception:
                            cleaned_list.append(item)
                    else:
                        cleaned_list.append(item)
                t_str = json.dumps(cleaned_list, ensure_ascii=False, separators=(",", ":"))
            else:
                t_str = unpacked_tools if isinstance(unpacked_tools, str) else json.dumps(unpacked_tools, ensure_ascii=False, separators=(",", ":"))
            if len(t_str) > 2200:
                return None, None, True, False
            turns.append(
                {
                    "role": "system",
                    "content": f"Call a tool only if it matches and all required arguments are provided; otherwise clarify or abstain.\n<tools>{t_str}</tools>",
                }
            )
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                turns.append({"role": "user", "content": content})
            elif role == "assistant":
                # Normalize any <TOOLCALL>[...]</TOOLCALL> -> <tool_call>{...}</tool_call>
                def _norm_w2c(match: re.Match[str]) -> str:
                    try:
                        arr = json.loads(match.group(1))
                        if isinstance(arr, list):
                            return "\n".join(_format_tool_call_tag(x["name"], x.get("arguments", {})) for x in arr if isinstance(x, dict) and "name" in x)
                    except Exception:
                        pass
                    return match.group(0)
                content = re.sub(r"<TOOLCALL>(.*?)</TOOLCALL>", _norm_w2c, content, flags=re.DOTALL)
                turns.append({"role": "assistant", "content": content})
        if len(turns) < 2 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        return _turns_to_text(turns), turns, True, False

    if kind == "toolace_sft":
        sys_txt = str(row.get("system") or "").strip()
        convs = row.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return None, None, True, False
        # Normalize ToolACE system prompt JSON function array into unified <tools>[...]</tools> with sanitized names
        sys_clean = ""
        m_json = re.search(r"(\[\s*\{.*\}\s*\])", sys_txt, flags=re.DOTALL)
        if m_json:
            try:
                t_arr = json.loads(m_json.group(1))
                if isinstance(t_arr, list):
                    for td in t_arr:
                        if isinstance(td, dict) and td.get("name"):
                            td["name"] = _sanitize_fn_name(str(td["name"]))
                    t_str = json.dumps(t_arr, ensure_ascii=False, separators=(",", ":"))
                    if len(t_str) > 2200:
                        return None, None, True, False
                    sys_clean = (
                        "Call tools using <tool_call>{\"name\":...,\"arguments\":{...}}</tool_call> only when required and all parameters are known.\n"
                        f"<tools>{t_str}</tools>"
                    )
            except Exception:
                pass
        turns = [{"role": "system", "content": sys_clean or sys_txt[:2200]}] if (sys_clean or sys_txt) else []
        for c in convs:
            if not isinstance(c, dict):
                continue
            frm = str(c.get("from") or "").lower()
            val = str(c.get("value") or "").strip()
            if not val:
                continue
            if frm in ("user", "human"):
                turns.append({"role": "user", "content": val})
            elif frm == "tool":
                turns.append({"role": "tool", "content": val[:1200]})
            elif frm in ("assistant", "gpt"):
                if val.startswith("[") and val.endswith("]") and "(" in val:
                    parsed = _parse_python_call_to_json(val)
                    if not parsed:
                        return None, None, True, False
                    val = "\n".join(_format_tool_call_tag(p["name"], p["arguments"]) for p in parsed)
                turns.append({"role": "assistant", "content": val})
        if len(turns) < 2 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        turns = _apply_hammer_masking(turns, row_idx)
        return _turns_to_text(turns), turns, True, False

    if kind == "hermes_fc_sft":
        convs = row.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return None, None, True, False
        turns = []
        for c in convs:
            if not isinstance(c, dict):
                continue
            frm = str(c.get("from") or "").lower()
            val = str(c.get("value") or "").strip()
            if not val:
                continue
            if frm == "system":
                turns.append({"role": "system", "content": val[:2200]})
            elif frm in ("human", "user"):
                turns.append({"role": "user", "content": val})
            elif frm == "tool":
                turns.append({"role": "tool", "content": val[:1200]})
            elif frm in ("gpt", "assistant"):
                turns.append({"role": "assistant", "content": val})
        if len(turns) < 2 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        return _turns_to_text(turns), turns, True, False

    # --- COMPUTER USE / CLI / TERMINAL / DESKTOP GUI AGENT ---
    if kind == "bash_instruct_dedup":
        vg = str(row.get("variant_group") or row.get("prompt") or "")
        msgs = row.get("messages")
        prompt = str(row.get("prompt") or row.get("instruction") or "").strip()
        cmd = str(row.get("command") or row.get("bash") or row.get("output") or row.get("response") or "").strip()
        if (not prompt or not cmd) and isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                r_m = str(m.get("role") or "").lower()
                c_m = str(m.get("content") or "").strip()
                if r_m == "user" and not prompt:
                    prompt = c_m
                elif r_m == "assistant" and not cmd:
                    cmd = c_m
        if not vg:
            vg = prompt
        seen_vg = state.setdefault("seen_vg", set())
        if vg in seen_vg:
            return None, None, True, False
        seen_vg.add(vg)
        if not prompt or not cmd:
            return None, None, True, False
        sys_cli = 'You are a Linux terminal agent.\n<tools>[{"name":"bash","desc":"Run shell command","params":{"cmd":{"type":"string","req":true}}}]</tools>'
        resp = _format_tool_call_tag("bash", {"cmd": cmd})
        txt, turns = format_sft_pair(prompt, resp, system=sys_cli)
        return txt, turns, True, False

    if kind == "text_to_terminal_v2":
        msgs = row.get("messages") or row.get("conversations")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None, None, True, False
        sys_cli = 'You are a Linux terminal agent.\n<tools>[{"name":"bash","desc":"Run shell command","params":{"cmd":{"type":"string","req":true}}}]</tools>'
        turns = [{"role": "system", "content": sys_cli}]
        pending_think = ""
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            c = str(m.get("content") or m.get("value") or "").strip()
            if not c:
                continue
            if role in ("user", "human"):
                turns.append({"role": "user", "content": c})
            elif role == "reasoning":
                c_clean = re.sub(r"^\s*<think>\s*|\s*</think>\s*$", "", c, flags=re.DOTALL).strip()
                if len(c_clean) <= 900:
                    pending_think = c_clean
                else:
                    pending_think = c_clean[:880].rsplit(" ", 1)[0].strip()
            elif role in ("tool_call", "assistant", "gpt"):
                # Normalize run_bash / tool_call -> unified bash tag
                c = c.replace('"run_bash"', '"bash"')
                if pending_think:
                    c = f"<think>{pending_think}</think>\n{c}"
                    pending_think = ""
                turns.append({"role": "assistant", "content": c})
            elif role in ("tool", "tool_response", "observation"):
                turns.append({"role": "tool", "content": c[:1000]})
        if len(turns) < 3 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        return _turns_to_text(turns), turns, True, False

    if kind == "codeact_clean":
        convs = row.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return None, None, True, False
        sys_py = 'You are a Python execution agent.\n<tools>[{"name":"python","desc":"Run Python code","params":{"code":{"type":"string","req":true}}}]</tools>'
        turns = [{"role": "system", "content": sys_py}]
        for c in convs:
            if not isinstance(c, dict):
                continue
            role = str(c.get("role") or c.get("from") or "").lower()
            val = str(c.get("content") or c.get("value") or "").strip()
            if not val:
                continue
            if role in ("user", "human"):
                if val.startswith("Observation:"):
                    turns.append({"role": "tool", "content": val[len("Observation:") :].strip()[:1200]})
                else:
                    turns.append({"role": "user", "content": val})
            elif role in ("assistant", "gpt"):
                # CRITICAL LIVE-AUDIT FIX: 4.3% emit BOTH <execute> AND <solution> in the same turn!
                if "<execute>" in val and "<solution>" in val:
                    return None, None, True, False
                m_ex = re.search(r"<execute>(.*?)</execute>", val, flags=re.DOTALL)
                if m_ex:
                    thought = val[: m_ex.start()].strip()
                    code = m_ex.group(1).strip()
                    out_s = (f"<think>{thought[:800]}</think>\n" if thought else "") + _format_tool_call_tag("python", {"code": code})
                    turns.append({"role": "assistant", "content": out_s})
                else:
                    val = val.replace("<solution>", "").replace("</solution>", "").strip()
                    turns.append({"role": "assistant", "content": val})
        if len(turns) < 3 or not any(t["role"] == "assistant" for t in turns):
            return None, None, True, False
        return _turns_to_text(turns), turns, True, False

    if kind == "agentnet_step_verified":
        # CRITICAL LIVE-AUDIT FIX: 80% of head Ubuntu episodes failed (task_completed==False)!
        if row.get("task_completed") is not True:
            return None, None, True, False
        instr = str(row.get("instruction") or "").strip()
        traj = row.get("traj")
        if not instr or not isinstance(traj, list) or not traj:
            return None, None, True, False
        # Pick one verified clean step per successful episode (med ~736 tok -> 100% <= 2048!)
        step = traj[row_idx % len(traj)]
        if not isinstance(step, dict):
            return None, None, True, False
        val = step.get("value") if isinstance(step.get("value"), dict) else step
        if val.get("last_step_correct") is False or val.get("last_step_redundant") is True:
            return None, None, True, False
        obs = str(val.get("observation") or "").strip()
        thought = str(val.get("thought") or "").strip()
        action = str(val.get("action") or "").strip()
        code = str(val.get("code") or "").strip()
        if not obs or not code:
            return None, None, True, False
        sys_gui = 'You are a desktop computer-use agent.\n<tools>[{"name":"gui","desc":"Execute desktop GUI action","params":{"action":{"type":"string"},"code":{"type":"string","req":true}}}]</tools>'
        user_p = f"Task: {instr}\nCurrent Screen Observation:\n{obs[:1800]}"
        asst_r = (f"<think>{thought[:700]}</think>\n" if thought else "") + _format_tool_call_tag("gui", {"action": action[:200], "code": code[:500]})
        txt, turns = format_sft_pair(user_p, asst_r, system=sys_gui)
        return txt, turns, True, False

    # --- EXISTING VERIFIED MATH, CODE, GENERAL, ANTI-HALLUCINATION SFT ---
    if kind == "squad_v2_balanced":
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        ans = row.get("answers") or {}
        texts = ans.get("text") if isinstance(ans, dict) else []
        is_ans = bool(texts and str(texts[0]).strip())
        ans_cap = max(1, quota // 2)
        unans_cap = max(1, quota - ans_cap)
        if is_ans:
            if state.get("ans", 0) >= ans_cap:
                return None, None, False, False
            state["_pending_inc"] = "ans"
            resp = str(texts[0]).strip()
        else:
            if state.get("unans", 0) >= unans_cap:
                return None, None, False, False
            state["_pending_inc"] = "unans"
            resp = "The provided passage does not contain enough information to answer this question."
        prompt = f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer using only the provided context. If the answer is not in the context, say so."
        txt, turns = format_sft_pair(prompt, resp)
        return txt, turns, False, False

    if kind == "orca_math":
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if not q or not a:
            return None, None, True, False
        txt, turns = format_sft_pair(q, a)
        return txt, turns, True, False

    if kind == "openmath_instruct2":
        src = str(row.get("problem_source") or "").lower()
        if "augmented" in src:
            return None, None, True, False
        prob = str(row.get("problem") or "").strip()
        sol = str(row.get("generated_solution") or "").strip()
        if not prob or not sol:
            return None, None, True, False
        txt, turns = format_sft_pair(prob, sol)
        return txt, turns, True, False

    if kind == "nemotron_math_v2_low":
        if row.get("changed_answer_to_majority") is True:
            return None, None, True, False
        meta = row.get("metadata")
        if isinstance(meta, dict):
            rl = meta.get("reason_low_no_tool") or {}
            acc = rl.get("accuracy")
            if isinstance(acc, (int, float)) and acc < 0.75:
                return None, None, True, False
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None, None, True, False
        u_txt, a_txt = "", ""
        for m in msgs:
            role = str(m.get("role") or "").lower()
            if role == "user":
                u_txt = str(m.get("content") or "").strip()
            elif role == "assistant":
                a_txt = str(m.get("content") or "").strip()
        if not u_txt or not a_txt or len(a_txt) > 3800:
            return None, None, True, False
        txt, turns = format_sft_pair(u_txt, a_txt)
        return txt, turns, True, False

    if kind == "opencode_instruct_strict":
        raw_sc = row.get("average_test_score")
        try:
            if float(raw_sc) < 1.0:
                return None, None, True, False
        except Exception:
            return None, None, True, False
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if not inp or not out:
            return None, None, True, False
        txt, turns = format_sft_pair(inp, out)
        return txt, turns, True, False

    if kind == "chat_messages_en":
        msgs = row.get("messages") or row.get("conversations")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None, None, False, False
        user_parts, asst_parts = [], []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            c = str(m.get("content") or m.get("value") or "").strip()
            if not c:
                continue
            if role in ("user", "human"):
                user_parts.append(c)
            elif role in ("assistant", "gpt", "model"):
                asst_parts.append(c)
        if not user_parts or not asst_parts:
            return None, None, False, False
        resp = asst_parts[-1]
        if resp[-1] not in ".!?\"'`)]}":
            return None, None, False, False
        txt, turns = format_sft_pair(user_parts[-1], resp)
        return txt, turns, False, False

    if kind == "liquid_grounded_qa":
        lang = str(row.get("language") or row.get("lang") or "en").lower()
        if lang not in ("en", "eng", "english"):
            return None, None, False, False
        ctx = str(row.get("context") or row.get("passage") or "").strip()
        if not ctx and isinstance(row.get("documents"), list):
            doc_parts = []
            for d in row["documents"]:
                if isinstance(d, dict):
                    t_d = str(d.get("title") or "").strip()
                    b_d = str(d.get("text") or "").strip()
                    if b_d:
                        doc_parts.append(f"[{t_d}]\n{b_d}" if t_d else b_d)
                elif isinstance(d, str) and d.strip():
                    doc_parts.append(d.strip())
            ctx = "\n\n".join(doc_parts)
        q = str(row.get("question") or row.get("query") or "").strip()
        ans = str(row.get("chosen") or row.get("reference_answer") or "").strip()
        if not q or not ans or not ctx or len(ctx) > 4800:
            return None, None, False, False
        prompt = f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer using only the provided context. If the documents do not contain the answer, state that explicitly."
        txt, turns = format_sft_pair(prompt, ans)
        return txt, turns, False, False

    if kind == "coconot_epistemic":
        cat = str(row.get("category") or "").lower()
        if "safety" in cat or "harm" in cat or "toxic" in cat:
            return None, None, False, False
        p = str(row.get("prompt") or "").strip()
        r = str(row.get("response") or "").strip()
        if not p or not r:
            return None, None, False, False
        r = _STALE_CUTOFF_RE.sub("", r).strip()
        if not r:
            return None, None, False, False
        txt, turns = format_sft_pair(p, r)
        return txt, turns, False, False

    if kind == "unanswerable_math":
        uq = str(row.get("unanswerable_question") or "").strip()
        if uq and len(uq) <= 450:
            resp = (
                "This problem cannot be solved because essential information or a required "
                "definition is missing from the statement. Please provide the missing condition."
            )
            txt, turns = format_sft_pair(uq, resp)
            return txt, turns, True, False
        return None, None, True, False

    return None, None, False, False


# ---------------------------------------------------------------------------
# Stage Collector & Optional MorphBPE-v2 Packer
# ---------------------------------------------------------------------------

def collect_stage(
    sources: list[tuple[str, str, list[str], str, float, str]],
    target_docs: int,
    stage_name: str,
    dedup: AdaptiveDedupEngine,
    decon: ThreeLayerDecontaminator,
    *,
    is_sft: bool = False,
    max_chars_sft: int = 6400,
    max_chars_pretrain: int = 6400,
    cache_dir: Path | None = None,
    workers: int = 4,
    stream_out_jsonl: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Fetches, cleans, decontaminates, and deduplicates a dataset stage.
    When `stream_out_jsonl` is provided (for large 1B-2B+ Stage-1/2 corpora), streams directly
    from per-source disk caches in weighted round-robin order so peak RAM stays < 3 GB!
    """
    collected: list[dict[str, Any]] = []
    stats_by_src: dict[str, Any] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    disk_stream_mode = (stream_out_jsonl is not None) and (cache_dir is not None)

    def _fetch_one(spec: tuple[str, str, list[str], str, float, str]) -> tuple[str, list[dict[str, Any]], Path | None, dict[str, Any]]:
        tag, loader_kind, urls, domain_tag, weight, kind = spec
        quota = max(2, int(round(target_docs * weight)))
        safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{stage_name}__{tag}__{kind}")
        cache_file = (cache_dir / f"{safe_slug}.jsonl") if cache_dir else None
        done_marker = (cache_dir / f"{safe_slug}.done") if cache_dir else None

        if cache_file and done_marker and done_marker.is_file() and cache_file.is_file():
            if disk_stream_mode:
                cnt_done = int(done_marker.read_text(encoding="utf-8").strip() or "0")
                print(f"[prepare_v2.2][{stage_name}] {tag}: {cnt_done:,}/{quota:,} docs (RESUMED-DISK)", flush=True)
                return tag, [], cache_file, {"fetched": cnt_done, "quota": quota, "resumed": True}
            resumed_rows: list[dict[str, Any]] = []
            with cache_file.open("r", encoding="utf-8") as cf:
                for line in cf:
                    if line.strip():
                        resumed_rows.append(json.loads(line))
            print(f"[prepare_v2.2][{stage_name}] {tag}: {len(resumed_rows)}/{quota} docs (RESUMED)", flush=True)
            return tag, resumed_rows, cache_file, {"fetched": len(resumed_rows), "quota": quota, "resumed": True}

        got = 0
        scanned = 0
        grouped_kinds = (
            "squad_v2_balanced",
            "coconot_epistemic",
            "nemotron_math_v2_low",
            "nemotron_agentic_v4",
            "agentnet_step_verified",
            "text_to_terminal_v2",
        )
        max_scan = max(
            quota * (200 if kind == "nemotron_math_v2_low" else 45),
            450_000 if kind == "nemotron_math_v2_low" else (140_000 if kind == "squad_v2_balanced" else (80_000 if kind in grouped_kinds else 3_000)),
        )
        fetch_quota = int(math.ceil(quota * 1.12)) if quota >= 20 else quota
        src_rows: list[dict[str, Any]] = []
        last_err: Exception | None = None
        is_math_sft = is_sft and ("math" in domain_tag)
        src_state: dict[str, Any] = {}

        for attempt in range(3):
            fout_cf = cache_file.open("w", encoding="utf-8") if (disk_stream_mode and cache_file is not None) else None
            if disk_stream_mode:
                got = 0
                scanned = 0
                src_state = {}
            else:
                src_rows.clear()
                got = 0
                scanned = 0
                src_state = {}
            try:
                ds = stream_direct_urls(loader_kind, urls, keep_cols=_PARQUET_KIND_KEEP_COLS.get(kind), extractor_kind=kind)
                for row in ds:
                    if got >= fetch_quota or scanned >= max_scan:
                        break
                    scanned += 1
                    raw, turns, is_cm, allow_split = extract_v2_record(
                        row, kind, state=src_state, quota=fetch_quota, row_idx=scanned
                    )
                    if not raw:
                        continue
                    cleaned = clean_prose_or_code(
                        raw,
                        is_code_or_math=is_cm,
                        min_chars=(80 if (is_sft or turns is not None) else 180),
                        max_chars=(max_chars_sft if is_sft else max_chars_pretrain),
                        allow_paragraph_split=(False if (is_sft or turns is not None) else allow_split),
                        allow_system_tag=(is_sft or turns is not None),
                    )
                    if not cleaned:
                        continue
                    # Extra turn-level injection & control-token hygiene check (applies to Stage-2 structured & Stage-3 SFT)
                    if turns is not None:
                        bad_turn = False
                        for t_item in turns:
                            tc = str(t_item.get("content") or "")
                            if _INVISIBLE_SMUGGLE_RE.search(tc) or _CONTROL_SPOOF_RE.search(tc) or _PROMPT_INJECTION_RE.search(tc):
                                bad_turn = True
                                break
                        if bad_turn:
                            continue
                    if decon.is_contaminated(cleaned, is_sft=is_sft, is_math_sft=is_math_sft):
                        continue
                    pend_k = src_state.pop("_pending_inc", None)
                    if pend_k:
                        src_state[pend_k] = src_state.get(pend_k, 0) + 1
                    rec: dict[str, Any] = {
                        "text": cleaned,
                        "lang": "en",
                        "stage": stage_name,
                        "domain": domain_tag,
                        "source": tag,
                    }
                    if is_sft and turns is not None:
                        rec["turns"] = turns
                    if fout_cf is not None:
                        fout_cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if got % 2000 == 0:
                            fout_cf.flush()
                    else:
                        src_rows.append(rec)
                    got += 1
                    log_step = 25_000 if quota >= 100_000 else (10_000 if quota >= 20_000 else 2_000)
                    if got % log_step == 0:
                        print(f"[prepare_v2.2][{stage_name}] {tag}: {got:,}/{quota:,} (scanned={scanned:,})...", flush=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                wait_s = 4 * (attempt + 1)
                print(f"[prepare_v2.2][retry {attempt+1}/3] {tag}: {exc} (wait {wait_s}s)", flush=True)
                time.sleep(wait_s)
            finally:
                if fout_cf is not None:
                    fout_cf.close()

        if last_err is not None and got == 0:
            print(f"[prepare_v2.2][warn] skipped {tag}: {last_err}", flush=True)
        elif cache_file and done_marker:
            if not disk_stream_mode:
                with cache_file.open("w", encoding="utf-8") as cf:
                    for rec in src_rows:
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_marker.write_text(f"{got}\n", encoding="utf-8")

        print(
            f"[prepare_v2.2][{stage_name}] {tag}: fetched={got}/{quota} (scanned={scanned}, domain={domain_tag})",
            flush=True,
        )
        return tag, src_rows, cache_file, {"fetched": got, "quota": quota, "scanned": scanned}

    fetched_map: dict[str, tuple[list[dict[str, Any]], Path | None, dict[str, Any]]] = {}
    max_w = max(1, min(workers, len(sources)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = [pool.submit(_fetch_one, sp) for sp in sources]
        for fut in concurrent.futures.as_completed(futs):
            tag, rows, cf_path, st = fut.result()
            fetched_map[tag] = (rows, cf_path, st)

    if disk_stream_mode and stream_out_jsonl is not None:
        # Fast-path: 12-core native Rust Adaptive Subdoc + 64-perm MinHash LSH (~80-100x faster than Python!)
        rust_bin = _find_rust_fast_pack()
        if rust_bin is not None and len(dedup.seen_exact) == 0:
            manifest_sources = []
            for spec in sources:
                tag = spec[0]
                quota = max(2, int(round(target_docs * spec[4])))
                _, cf_path, st = fetched_map.pop(tag)
                st["kept_after_dedup"] = 0
                stats_by_src[tag] = st
                if cf_path is not None and cf_path.is_file():
                    manifest_sources.append({
                        "tag": tag,
                        "path": str(cf_path),
                        "quota": quota,
                        "weight": max(1, int(round(spec[4] * 100))),
                    })
            stream_out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            n_thr = str(os.cpu_count() or 12)
            with tempfile.TemporaryDirectory() as td:
                mf_p = Path(td) / "dedup_manifest.json"
                st_p = Path(td) / "dedup_stats.json"
                mf_p.write_text(
                    json.dumps({"sources": manifest_sources, "max_para_copies": dedup.max_para_copies}),
                    encoding="utf-8",
                )
                print(
                    f"[prepare_v2.2][rust-dedup][{stage_name}] Running 12-core Rust `{rust_bin.name}` ({n_thr} threads)...",
                    flush=True,
                )
                subprocess.run(
                    [str(rust_bin), "dedup", str(mf_p), str(stream_out_jsonl), str(st_p), "0" if is_sft else "1", n_thr],
                    check=True,
                )
                res_d = json.loads(st_p.read_text(encoding="utf-8"))
            dedup.stats["exact_dup"] += int(res_d.get("exact_dup", 0))
            dedup.stats["subdoc_dropped"] += int(res_d.get("subdoc_dropped", 0))
            dedup.stats["lsh_near_dup"] += int(res_d.get("lsh_near_dup", 0))
            kept_map = res_d.get("kept_by_tag", {})
            for tag, st in stats_by_src.items():
                st["kept_after_dedup"] = int(kept_map.get(tag, 0))
            total_written = int(res_d.get("total_written", 0))
            return [], stats_by_src, total_written

        # Weighted round-robin streaming dedup -> <3 GB RAM even for 2B+ tokens, uniform source mix!
        total_written = 0
        readers: list[dict[str, Any]] = []
        for spec in sources:
            tag = spec[0]
            quota = max(2, int(round(target_docs * spec[4])))
            _, cf_path, st = fetched_map.pop(tag)
            st["kept_after_dedup"] = 0
            stats_by_src[tag] = st
            if cf_path is not None and cf_path.is_file():
                readers.append({
                    "tag": tag,
                    "quota": quota,
                    "kept": 0,
                    "weight": max(1, int(round(spec[4] * 100))),
                    "fh": cf_path.open("r", encoding="utf-8"),
                    "st": st,
                })
        stream_out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        try:
            with stream_out_jsonl.open("w", encoding="utf-8") as fout:
                active = list(readers)
                while active:
                    next_active = []
                    for rd in active:
                        burst = rd["weight"]
                        eof = False
                        emitted = 0
                        while emitted < burst and rd["kept"] < rd["quota"]:
                            line = rd["fh"].readline()
                            if not line:
                                eof = True
                                break
                            if not line.strip():
                                continue
                            rec = json.loads(line)
                            deduped = dedup.accept_and_clean(rec["text"], apply_subdoc=(not is_sft))
                            if not deduped:
                                continue
                            rec["text"] = deduped
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            rd["kept"] += 1
                            rd["st"]["kept_after_dedup"] = rd["kept"]
                            total_written += 1
                            emitted += 1
                            if total_written % 100_000 == 0:
                                print(
                                    f"[prepare_v2.2][stream-dedup][{stage_name}] written={total_written:,} docs...",
                                    flush=True,
                                )
                        if (not eof) and (rd["kept"] < rd["quota"]):
                            next_active.append(rd)
                    active = next_active
        finally:
            for rd in readers:
                rd["fh"].close()
        for rd in readers:
            print(
                f"[prepare_v2.2][dedup][{stage_name}] {rd['tag']}: kept={rd['kept']:,}/{rd['quota']:,} (total_stage={total_written:,})",
                flush=True,
            )
        return [], stats_by_src, total_written

    for spec in sources:
        tag = spec[0]
        quota = max(2, int(round(target_docs * spec[4])))
        rows, _, st = fetched_map.pop(tag)
        kept_cnt = 0
        for rec in rows:
            if kept_cnt >= quota:
                break
            deduped = dedup.accept_and_clean(rec["text"], apply_subdoc=(not is_sft))
            if not deduped:
                continue
            rec["text"] = deduped
            collected.append(rec)
            kept_cnt += 1
        st["kept_after_dedup"] = kept_cnt
        stats_by_src[tag] = st
        print(
            f"[prepare_v2.2][dedup][{stage_name}] {tag}: kept={kept_cnt:,}/{quota:,} (total_stage={len(collected):,})",
            flush=True,
        )

    return collected, stats_by_src, len(collected)


def pack_jsonl_to_tokbin(jsonl_path: Path, tok_path: Path, out_bin: Path) -> int:
    rust_bin = _find_rust_fast_pack()
    if rust_bin is not None:
        n_thr = str(os.cpu_count() or 12)
        print(f"[prepare_v2.2][rust-pack] Running native Rust `{rust_bin.name}` ({n_thr} threads) on {jsonl_path.name}...", flush=True)
        proc = subprocess.run(
            [str(rust_bin), "pack", str(jsonl_path), str(tok_path), str(out_bin), n_thr],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
        info = json.loads(last_line)
        total_toks = int(info["tokens"])
        print(
            f"[prepare_v2.2][rust-pack] {jsonl_path.name} -> {out_bin} ({total_toks:,} tokens, "
            f"{int(info['docs']):,} docs in {info['elapsed_sec']}s = {float(info['tok_per_sec']):,.0f} tok/s)",
            flush=True,
        )
        return total_toks

    tok = PyMorphBpeTokenizer(tok_path)
    total_toks = 0
    docs = 0
    t0 = time.perf_counter()
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    buf: list[int] = []
    with jsonl_path.open("r", encoding="utf-8") as fin, out_bin.open("wb") as fout:
        for line in fin:
            if not line.strip():
                continue
            txt = json.loads(line).get("text", "")
            if not txt:
                continue
            ids = [tok.BOS] + tok.encode(txt) + [tok.EOS]
            buf.extend(ids)
            total_toks += len(ids)
            docs += 1
            if len(buf) >= 262_144:
                fout.write(struct.pack(f"<{len(buf)}i", *buf))
                buf.clear()
            if docs % 50_000 == 0:
                dt = max(1e-6, time.perf_counter() - t0)
                print(
                    f"[prepare_v2.2][pack] {jsonl_path.name}: {docs:,} docs, {total_toks:,} toks ({total_toks/dt:,.0f} tok/s)",
                    flush=True,
                )
        if buf:
            fout.write(struct.pack(f"<{len(buf)}i", *buf))
    dt = max(1e-6, time.perf_counter() - t0)
    print(
        f"[prepare_v2.2][pack] {jsonl_path.name} -> {out_bin} ({total_toks:,} tokens, {docs:,} docs in {dt:.1f}s = {total_toks/dt:,.0f} tok/s)",
        flush=True,
    )
    return total_toks


def main() -> None:
    ap = argparse.ArgumentParser(description="2026 High-IQ Agentic, Organic & Anti-Hallucination Dataset Builder (v2.2)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--profile", choices=list(PROFILES.keys()), default="ab-proof")
    ap.add_argument("--eval-dir", type=Path, default=Path("/root/consider_data/eval"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("/root/consider_data/val.jsonl"))
    ap.add_argument("--stage1-docs", type=int, default=0)
    ap.add_argument("--stage2-docs", type=int, default=0)
    ap.add_argument("--stage3-docs", type=int, default=0)
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--skip-stage3", action="store_true")
    ap.add_argument("--pack-tokenizer", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--strict-quotas", action="store_true", help="Fail fast if any data source achieves < 50% of its target quota")
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    s1_n = 0 if args.skip_stage1 else (args.stage1_docs or prof["stage1_docs"])
    s2_n = 0 if args.skip_stage2 else (args.stage2_docs or prof["stage2_docs"])
    s3_n = 0 if args.skip_stage3 else (args.stage3_docs or prof["stage3_docs"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_dir = args.out_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / ".sources"

    t0 = time.perf_counter()
    decon = ThreeLayerDecontaminator(args.eval_dir, args.val_jsonl)
    print(
        f"[prepare_v2.2] Decontaminator armed: {decon.indexed_eval_rows:,} eval rows, "
        f"{len(decon.ngrams_13):,} 13-grams, {len(decon.prompt_8grams):,} prompt 8-gram sets, "
        f"{len(decon.gsm_num_8grams):,} <NUM>-masked GSM8K sets",
        flush=True,
    )
    dedup = AdaptiveDedupEngine(max_para_copies=2, n_perm=64, n_bands=8)
    rng = np.random.default_rng(args.seed)

    def _shuffle_and_write(rows: list[dict[str, Any]], path: Path) -> None:
        if not rows:
            return
        order = rng.permutation(len(rows))
        with path.open("w", encoding="utf-8") as f:
            for idx in order:
                f.write(json.dumps(rows[int(idx)], ensure_ascii=False) + "\n")

    s1_cnt, s1_stats = 0, {}
    if s1_n > 0:
        _, s1_stats, s1_cnt = collect_stage(
            STAGE1_ORGANIC_SOURCES,
            s1_n,
            "stage1_organic",
            dedup,
            decon,
            is_sft=False,
            cache_dir=cache_dir,
            workers=args.workers,
            stream_out_jsonl=(text_dir / "stage1_organic.jsonl"),
        )

    s2_cnt, s2_stats = 0, {}
    if s2_n > 0:
        _, s2_stats, s2_cnt = collect_stage(
            STAGE2_ANNEAL_SOURCES,
            s2_n,
            "stage2_anneal",
            dedup,
            decon,
            is_sft=False,
            cache_dir=cache_dir,
            workers=args.workers,
            stream_out_jsonl=(text_dir / "stage2_anneal.jsonl"),
        )

    s3_cnt, s3_stats = 0, {}
    if s3_n > 0:
        # Isolated dedup engine for Stage-3 SFT so Stage-1/2 raw web/text docs never zero out structured SFT sources!
        dedup_sft = AdaptiveDedupEngine(max_para_copies=2, n_perm=64, n_bands=8)
        s3_rows, s3_stats, s3_cnt = collect_stage(
            STAGE3_SFT_SOURCES, s3_n, "stage3_sft_clean", dedup_sft, decon, is_sft=True, cache_dir=cache_dir, workers=args.workers
        )
        _shuffle_and_write(s3_rows, text_dir / "stage3_sft_clean.jsonl")
        s3_rows.clear()

    # Data Contract Quota Gate: loudly flag (or fail under --strict-quotas) any collapsed source!
    quota_failures: list[str] = []
    for st_name, st_stats in (("stage1", s1_stats), ("stage2", s2_stats), ("stage3", s3_stats)):
        for src_name, info in st_stats.items():
            q_tgt = int(info.get("quota", 0))
            q_got = int(info.get("kept_after_dedup", 0))
            if q_tgt >= 50 and q_got < int(0.50 * q_tgt):
                quota_failures.append(f"{st_name}/{src_name}: {q_got}/{q_tgt} ({100.0*q_got/max(1,q_tgt):.1f}%)")
    if quota_failures:
        msg = "[prepare_v2.2] DATA CONTRACT WARNING (<50% quota): " + ", ".join(quota_failures)
        print(msg, flush=True)
        if args.strict_quotas:
            raise SystemExit(msg)

    packed_toks: dict[str, int] = {}
    if args.pack_tokenizer is not None:
        if s1_cnt > 0:
            packed_toks["stage1_v22_sd.tokbin"] = pack_jsonl_to_tokbin(
                text_dir / "stage1_organic.jsonl", args.pack_tokenizer, args.out_dir / "stage1_v22_sd.tokbin"
            )
        if s2_cnt > 0:
            packed_toks["stage2_v22_sd.tokbin"] = pack_jsonl_to_tokbin(
                text_dir / "stage2_anneal.jsonl", args.pack_tokenizer, args.out_dir / "stage2_v22_sd.tokbin"
            )

    summary_path = args.out_dir / "dataset_v22_summary.json"
    prev_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    merged_packed = dict(prev_summary.get("packed_tokens", {}))
    merged_packed.update(packed_toks)
    summary = {
        "version": "v2.2-high-iq-agentic",
        "profile": args.profile,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage1_docs": s1_cnt or prev_summary.get("stage1_docs", 0),
        "stage2_docs": s2_cnt or prev_summary.get("stage2_docs", 0),
        "stage3_docs": s3_cnt or prev_summary.get("stage3_docs", 0),
        "dedup_stats": dedup.stats,
        "decon_dropped": decon.dropped,
        "packed_tokens": merged_packed,
        "stage1_sources": s1_stats or prev_summary.get("stage1_sources", {}),
        "stage2_sources": s2_stats or prev_summary.get("stage2_sources", {}),
        "stage3_sources": s3_stats or prev_summary.get("stage3_sources", {}),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[prepare_v2.2] COMPLETE in {summary['elapsed_sec']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
