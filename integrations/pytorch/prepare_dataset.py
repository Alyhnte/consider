"""Streaming High-IQ English-First (1B Small) & Multilingual (TR+EN) Dataset Builder for `consider`.

Supports two curated tracks via `--track`:
1. `en-reasoning-1b` (default): Pure-English high-IQ 3-stage curriculum designed for
   `consider-1b` (the Small 1B production baseline), maximizing logic, mathematics,
   Lean 4 formal verification, cryptography, systems code, and distilled 2026 frontier
   math knowledge per parameter (Turkish can be added cleanly later via continual
   pretraining using the same UTF-8 byte-level MorphBPE tokenizer):
   - Stage 1 (`text/stage1_foundation.jsonl`):
       FineWeb-Edu, SmolLM FineWeb-Edu-Dedup, Cosmopedia-v2, FineMath-4+, InfiWebMath-4+,
       CAMEL Physics, The Stack Smol XL, The Stack Rust Clean, Magicoder OSS Instruct,
       Logicore Number-Theory & Crypto, Post-Quantum Crypto (EN), PQC-Corpus Issues,
       Cryptanalysis Toolkit + Distilled Curated Foundation Knowledge.
   - Stage 2 (`text/stage2_annealing.jsonl`):
       NVIDIA OpenMathReasoning (CoT), NVIDIA OpenCodeReasoning, OpenThoughts3-1.2M,
       Goedel-LM Lean-Workbook-Proofs, InternLM Lean-Workbook, SphereLab FormalMATH-All
       (compiler-verified), FineProofs-SFT, Evol-Instruct-Code, Logicore Crypto +
       Distilled 2026 Frontier Math (Fefferman Clay Navier-Stokes, 2026 NS forced/unforced
       advances, Sawin arXiv:2605.20579 Erdos unit distance n^{1.014114}, 2025-2026 Erdos
       Lean proofs, Oct 2026 377 results, Nov 2026 Alpoge-Claude RH/GRH Lean architecture,
       Asymmetric/ZK/Lattice Cryptanalysis).
   - Stage 3 (`text/stage3_sft.jsonl`):
       AllenAI Tulu-3 SFT Mixture, HuggingFaceTB SmolTalk.
   - Combined curriculum (`text/train.jsonl` + `text/val.jsonl`) for single-pass trainers.
   - Isolated EN High-IQ Evals (`eval/*.jsonl` — NEVER mixed into train):
       GSM8K, ARC-Challenge, MMLU-Pro, HumanEval, BBH Logical Deduction.
   - Native EN 16 kHz / 80 ms Speech & 2-channel Full-Duplex Dialogues:
       LibriTTS-R Clean, LibriSpeech Clean.

2. `tr-en-omni`: Multilingual TR (40%) + EN (45%) + RU/KO/FR/DE (15%) track using
   BILGEM-AI Turkish corpora + BILGEM-AI isolated TR evaluation benchmarks + TR/EN speech.

All streamed text passes through an information-distillation quality filter removing web
boilerplate, navigation clutter, and low-entropy spam while preserving LaTeX, Lean 4, and code.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Audio, get_dataset_config_names, load_dataset

FRAME_SAMPLES_16K = 1280  # exact 80 ms @ 16 kHz
CURATED_KNOWLEDGE_PATH = (
    Path(__file__).resolve().parent / "curated_knowledge" / "frontier_math_crypto_2026.jsonl"
)

PROFILES: dict[str, dict[str, int]] = {
    "quick": {
        "stage1_docs": 120,
        "stage2_docs": 80,
        "stage3_docs": 40,
        "max_text_docs": 240,
        "max_audio_clips": 10,
        "max_duplex_pairs": 6,
        "max_eval_per_bench": 15,
    },
    "nano": {
        "stage1_docs": 20_000,
        "stage2_docs": 8_000,
        "stage3_docs": 4_000,
        "max_text_docs": 32_000,
        "max_audio_clips": 400,
        "max_duplex_pairs": 150,
        "max_eval_per_bench": 200,
    },
    "small-1b": {
        "stage1_docs": 400_000,
        "stage2_docs": 150_000,
        "stage3_docs": 60_000,
        "max_text_docs": 610_000,
        "max_audio_clips": 4_000,
        "max_duplex_pairs": 1_200,
        "max_eval_per_bench": 500,
    },
    "small": {
        "stage1_docs": 120_000,
        "stage2_docs": 45_000,
        "stage3_docs": 20_000,
        "max_text_docs": 185_000,
        "max_audio_clips": 2_500,
        "max_duplex_pairs": 800,
        "max_eval_per_bench": 500,
    },
    "medium": {
        "stage1_docs": 600_000,
        "stage2_docs": 200_000,
        "stage3_docs": 80_000,
        "max_text_docs": 880_000,
        "max_audio_clips": 10_000,
        "max_duplex_pairs": 2_500,
        "max_eval_per_bench": 1000,
    },
    "large": {
        "stage1_docs": 2_000_000,
        "stage2_docs": 600_000,
        "stage3_docs": 200_000,
        "max_text_docs": 2_800_000,
        "max_audio_clips": 40_000,
        "max_duplex_pairs": 8_000,
        "max_eval_per_bench": 2000,
    },
}

# Source spec: (repo_id, config_name, split, domain_tag, share_weight, extractor_kind)
EN_STAGE1_SOURCES: list[tuple[str, str | None, str, str, float, str]] = [
    # --- 42% High-Signal Web & Textbooks ---
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "en_edu", 0.20, "web_edu"),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "en_edu", 0.12, "text"),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "en_textbook", 0.10, "text"),
    # --- 26% Deep Mathematics & STEM ---
    ("HuggingFaceTB/finemath", "finemath-4plus", "train", "en_math", 0.14, "text"),
    ("HuggingFaceTB/finemath", "infiwebmath-4plus", "train", "en_math", 0.08, "text"),
    # --- 22% Clean Systems & Multi-Language Code ---
    ("bigcode/the-stack-smol-xl", None, "train", "en_code", 0.12, "code_content"),
    ("ammarnasr/the-stack-rust-clean", None, "train", "en_rust", 0.08, "code_content"),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", "en_code", 0.06, "problem_solution"),
    # --- 10% Cryptography, Number Theory & Post-Quantum Security ---
    ("Pantherrr14/Logicore-Number-Theory-Crypto", None, "train", "en_crypto_math", 0.04, "logicore_crypto"),
    ("AYI-NEDJIMI/post-quantum-crypto-en", None, "train", "en_crypto_pqc", 0.02, "qa"),
    ("pqc-datasets/pqc-corpus", "issues_filtered", "train", "en_crypto_pqc", 0.02, "title_body"),
    ("darkknight25/Cryptanalysis_Toolkit_Dataset", None, "train", "en_cryptanalysis", 0.02, "crypto_tool"),
]

EN_STAGE2_SOURCES: list[tuple[str, str | None, str, str, float, str]] = [
    # --- 50% Verified CoT Math & Algorithmic Code Reasoning ---
    ("nvidia/OpenMathReasoning", None, "cot", "en_math_cot", 0.20, "openmath_cot"),
    ("nvidia/OpenCodeReasoning", "split_0", "split_0", "en_code_cot", 0.16, "opencode_cot"),
    ("open-thoughts/OpenThoughts3-1.2M", None, "train", "en_reasoning_cot", 0.14, "conversations"),
    # --- 34% Formal Verification & Lean 4 Theorem Proving ---
    ("Goedel-LM/Lean-workbook-proofs", None, "train", "en_lean4", 0.12, "lean_full"),
    ("internlm/Lean-Workbook", None, "train", "en_lean4", 0.08, "lean_workbook"),
    ("SphereLab/FormalMATH-All", None, "train", "en_lean4", 0.08, "formalmath"),
    ("lm-provers/FineProofs-SFT", None, "train", "en_proofs", 0.06, "fineproofs"),
    # --- 16% Cryptographic Number Theory, Deductive Logic & Hard Code Reasoning ---
    ("Pantherrr14/Logicore-Number-Theory-Crypto", None, "train", "en_crypto_math", 0.08, "logicore_crypto"),
    ("tasksource/lsat-ar", None, "train", "en_deductive_logic", 0.04, "lsat_logic"),
    ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", "en_code_reasoning", 0.04, "instruction_output"),
]

EN_STAGE3_SOURCES: list[tuple[str, str | None, str, str, float, str]] = [
    ("allenai/tulu-3-sft-mixture", None, "train", "en_sft", 0.55, "messages"),
    ("HuggingFaceTB/smoltalk", "all", "train", "en_sft", 0.45, "messages"),
]

EN_AUDIO_SOURCES: list[tuple[str, str | None, str, str, float, tuple[str, ...]]] = [
    ("mythicinfinity/libritts_r", "clean", "train.clean.100", "en", 0.70, ("text_normalized", "text_original", "text")),
    ("openslr/librispeech_asr", "clean", "validation", "en", 0.30, ("text", "transcription")),
]

EN_EVAL_BENCHMARKS: list[tuple[str, str | None, tuple[str, ...]]] = [
    ("openai/gsm8k", "main", ("test",)),
    ("allenai/ai2_arc", "ARC-Challenge", ("test",)),
    ("TIGER-Lab/MMLU-Pro", None, ("test",)),
    ("openai/openai_humaneval", None, ("test",)),
    ("lukaemon/bbh", "logical_deduction_five_objects", ("test",)),
]

# Legacy / Phase-2 Multilingual TR+EN track (preserved for Turkish continual pretraining)
TR_EN_TEXT_SOURCES: list[tuple[str, str | None, str, str, float, str]] = [
    ("BILGEM-AI/BILGE-Synthetic-Stories", None, "train", "tr", 0.12, "text"),
    ("BILGEM-AI/BILGE-Synthetic-Web", None, "train", "tr", 0.10, "text"),
    ("BILGEM-AI/BILGE-Synthetic-Math", None, "train", "tr", 0.06, "text"),
    ("BILGEM-AI/BILGE-Wiki-Tr-Plus", None, "train", "tr", 0.05, "text"),
    ("HuggingFaceFW/fineweb-2", "tur_Latn", "train", "tr", 0.07, "text"),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "en", 0.16, "text"),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "en", 0.16, "text"),
    ("HuggingFaceTB/finemath", "finemath-4plus", "train", "en", 0.07, "text"),
    ("roneneldan/TinyStories", None, "train", "en", 0.06, "text"),
    ("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", "ru", 0.04, "text"),
    ("HuggingFaceFW/fineweb-2", "kor_Hang", "train", "ko", 0.04, "text"),
    ("HuggingFaceFW/fineweb-2", "fra_Latn", "train", "fr", 0.04, "text"),
    ("HuggingFaceFW/fineweb-2", "deu_Latn", "train", "de", 0.03, "text"),
]

TR_EN_AUDIO_SOURCES: list[tuple[str, str | None, str, str, float, tuple[str, ...]]] = [
    ("ysdede/commonvoice_17_tr_fixed", None, "train", "tr", 0.40, ("sentence", "text", "transcription")),
    ("google/fleurs", "tr_tr", "train", "tr", 0.10, ("transcription", "raw_transcription", "text")),
    ("mythicinfinity/libritts_r", "clean", "train.clean.100", "en", 0.35, ("text_normalized", "text_original", "text")),
    ("openslr/librispeech_asr", "clean", "validation", "en", 0.15, ("text", "transcription")),
]

TR_EN_EVAL_BENCHMARKS: list[tuple[str, str | None, tuple[str, ...]]] = [
    ("BILGEM-AI/Hellaswag-TR", None, ("test", "validation", "train")),
    ("BILGEM-AI/PIQA-TR", None, ("test", "validation", "train")),
    ("BILGEM-AI/ARC-Challenge-TR", None, ("test", "validation", "train")),
    ("BILGEM-AI/GSM8K-TR", None, ("test", "train")),
    ("BILGEM-AI/EA-MT-Benchmark-1375", None, ("test", "train")),
]

# Boilerplate lines stripped during information distillation (never strips code/LaTeX/proof lines)
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:click here to download|subscribe to our newsletter|sign up for our|"
    r"all rights reserved|privacy policy|terms of service|cookie policy|"
    r"share this article|follow us on|advertisement|sponsored content|"
    r"copyright\s*(?:©|\(c\))?\s*\d{4})\b.*$",
    re.IGNORECASE,
)


def distill_and_filter_text(
    raw_text: str,
    *,
    is_code_or_formal: bool = False,
    max_chars: int = 8000,
) -> str | None:
    """Information-density distillation filter.

    Removes web navigation/boilerplate clutter and rejects low-entropy spam while
    preserving LaTeX equations, Lean 4 proofs, cryptographic derivations, and code indentation.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) < 80:
        return None

    # Strip boilerplate lines on prose documents without disturbing code/Lean blocks
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in text.split("\n"):
        if not is_code_or_formal and _BOILERPLATE_LINE_RE.match(line):
            continue
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line.rstrip())
    text = "\n".join(cleaned_lines).strip()
    if len(text) < 80:
        return None

    if len(text) > max_chars:
        cut = text[:max_chars]
        last_nl = cut.rfind("\n")
        text = cut[:last_nl].strip() if last_nl > max_chars // 2 else cut.strip()

    # Information density checks
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 6:
        unique_line_ratio = len(set(lines)) / len(lines)
        if unique_line_ratio < 0.65:
            return None

    tokens = text.split()
    if len(tokens) < 12:
        return None
    if len(tokens) >= 40:
        unique_tok_ratio = len(set(t.lower() for t in tokens)) / len(tokens)
        if unique_tok_ratio < 0.16:
            return None

    # Require genuine alphabetic/math/code symbol density (reject corrupt binary/punctuation dumps)
    useful_chars = sum(1 for ch in text if ch.isalnum() or ch in "+-=*/^<>()[]{}|\\_:")
    if useful_chars / max(1, len(text)) < 0.45:
        return None

    return text


def format_chat_turns(turns: Any) -> str:
    if not isinstance(turns, list):
        return ""
    blocks: list[str] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or turn.get("from") or "").strip().lower()
        content = str(turn.get("content") or turn.get("value") or "").strip()
        if not content:
            continue
        if role in ("human", "user"):
            blocks.append(f"### Problem / Request\n{content}")
        elif role in ("assistant", "gpt", "model"):
            blocks.append(f"### Solution / Reasoning\n{content}")
        elif role == "system" and len(content) < 600:
            blocks.append(f"### System\n{content}")
        else:
            blocks.append(content)
    return "\n\n".join(blocks)


def extract_record_text(row: dict[str, Any], kind: str) -> tuple[str | None, bool]:
    """Extracts structured high-signal text per dataset schema. Returns `(text, is_code_or_formal)`."""
    if kind == "web_edu":
        int_score = row.get("int_score")
        if isinstance(int_score, (int, float)) and int_score < 3:
            return None, False
        return str(row.get("text") or ""), False

    if kind == "text":
        for col in ("text", "story", "content", "solution", "problem"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                return val, False
        return None, False

    if kind == "code_content":
        alphanum = row.get("alphanum_fraction")
        if isinstance(alphanum, (int, float)) and alphanum < 0.35:
            return None, True
        code = str(row.get("content") or "")
        lang = str(row.get("lang") or "rust").strip()
        path = str(row.get("max_stars_repo_path") or "").strip()
        header = f"[Code | lang={lang}" + (f" | path={path}]" if path else "]")
        return f"{header}\n{code}", True

    if kind == "problem_solution":
        prob = str(row.get("problem") or "").strip()
        sol = str(row.get("solution") or "").strip()
        if not prob or not sol:
            return None, True
        return f"### Problem\n{prob}\n\n### Solution\n{sol}", True

    if kind == "instruction_output":
        ins = str(row.get("instruction") or "").strip()
        out = str(row.get("output") or "").strip()
        if not ins or not out:
            return None, True
        return f"### Task\n{ins}\n\n### Solution\n{out}", True

    if kind == "camel_qa":
        q = str(row.get("message_1") or "").strip()
        a = str(row.get("message_2") or "").strip()
        topic = str(row.get("topic;") or row.get("sub_topic") or "Physics").strip()
        if not q or not a:
            return None, False
        return f"[Physics | {topic}]\n### Question\n{q}\n\n### Derivation\n{a}", False

    if kind == "logicore_crypto":
        fam = str(row.get("family") or "number_theory_crypto").strip()
        diff = str(row.get("difficulty") or "").strip()
        prompt = str(row.get("prompt") or "").strip()
        sol = str(row.get("solution") or "").strip()
        ans = str(row.get("final_answer") or "").strip()
        if not prompt or not sol:
            return None, False
        out = f"[Cryptography & Number Theory | family={fam} | difficulty={diff}]\n### Problem\n{prompt}\n\n### Solution\n{sol}"
        if ans and ans not in sol:
            out += f"\n\n### Final Answer\n{ans}"
        return out, False

    if kind == "qa":
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        cat = str(row.get("category") or "cryptography").strip()
        if not q or not a:
            return None, False
        return f"[Post-Quantum Cryptography | {cat}]\n### Question\n{q}\n\n### Answer\n{a}", False

    if kind == "title_body":
        title = str(row.get("title") or "").strip()
        body = str(row.get("body") or "").strip()
        repo = str(row.get("repo") or "pqc").strip()
        if not title and not body:
            return None, True
        return f"[PQC Engineering Issue | repo={repo}]\n### {title}\n{body}", True

    if kind == "crypto_tool":
        name = str(row.get("Tool Name") or "").strip()
        cat = str(row.get("Category") or "Cryptanalysis").strip()
        desc = str(row.get("Description") or "").strip()
        usage = str(row.get("Usage") or "").strip()
        cmd = str(row.get("Command") or "").strip()
        ex = str(row.get("Example Real-World") or "").strip()
        if not name or not desc:
            return None, False
        return (
            f"[Cryptanalysis Reference | {cat}: {name}]\n"
            f"Description: {desc}\nUsage: {usage}\nCommand: {cmd}\nReal-World Case: {ex}"
        ), False

    if kind == "openmath_cot":
        prob = str(row.get("problem") or "").strip()
        sol = str(row.get("generated_solution") or "").strip()
        ans = str(row.get("expected_answer") or "").strip()
        src = str(row.get("problem_source") or "math").strip()
        if not prob or not sol:
            return None, False
        text = f"[Math Reasoning | {src}]\n### Problem\n{prob}\n\n### Reasoning & Proof\n{sol}"
        if ans:
            text += f"\n\n### Verified Answer\n{ans}"
        return text, False

    if kind == "opencode_cot":
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        sol = str(row.get("solution") or "").strip()
        if not inp or (not out and not sol):
            return None, True
        body = out if out else sol
        return f"[Algorithmic Code Reasoning]\n### Problem\n{inp}\n\n### Reasoning & Code\n{body}", True

    if kind == "conversations":
        return format_chat_turns(row.get("conversations")), False

    if kind == "messages":
        return format_chat_turns(row.get("messages")), False

    if kind == "lean_full":
        pid = str(row.get("problem_id") or "").strip()
        proof = str(row.get("full_proof") or "").strip()
        if not proof:
            return None, True
        return f"[Lean 4 Verified Proof | {pid}]\n```lean\n{proof}\n```", True

    if kind == "lean_workbook":
        status = str(row.get("status") or "").lower()
        if status and status != "proved":
            return None, True
        nl = str(row.get("natural_language_statement") or "").strip()
        fs = str(row.get("formal_statement") or "").strip()
        tac = str(row.get("tactic") or "").strip()
        if not fs:
            return None, True
        return (
            f"[Lean 4 Autoformalization & Tactic]\n"
            f"### Natural Statement\n{nl}\n\n### Formal Statement\n```lean\n{fs}\n```\n\n### Tactic\n```lean\n{tac}\n```"
        ), True

    if kind == "formalmath":
        if row.get("compiler_feedback_bool") is False:
            return None, True
        stmt = str(row.get("refined_statement") or "").strip()
        lean = str(row.get("autoformalization") or "").strip()
        sol = str(row.get("solution") or "").strip()
        dom = str(row.get("domain") or "mathematics").strip()
        if not stmt or not lean:
            return None, True
        out = f"[FormalMATH Lean 4 | {dom}]\n### Theorem\n{stmt}\n\n### Lean 4 Formalization\n```lean\n{lean}\n```"
        if sol:
            out += f"\n\n### Informal Proof\n{sol}"
        return out, True

    if kind == "fineproofs":
        prob = str(row.get("problem") or "").strip()
        rc = str(row.get("reasoning_content") or "").strip()
        proof = str(row.get("proof") or "").strip()
        cat = str(row.get("category") or "Proof").strip()
        if not prob or not proof:
            return None, False
        out = f"[Olympiad Proof | {cat}]\n### Problem\n{prob}\n\n"
        if rc:
            out += f"### Analysis\n{rc[:3500]}\n\n"
        out += f"### Proof\n{proof}"
        return out, False

    if kind == "lsat_logic":
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        answers = row.get("answers") or []
        label = row.get("label")
        if not ctx or not q or not isinstance(answers, list) or not answers:
            return None, False
        opts = "\n".join(f"({chr(65 + i)}) {a}" for i, a in enumerate(answers))
        correct = (
            f"({chr(65 + int(label))}) {answers[int(label)]}"
            if isinstance(label, int) and 0 <= label < len(answers)
            else str(label)
        )
        return (
            f"[Deductive Logic | LSAT Analytical Reasoning]\n### Constraints\n{ctx}\n\n"
            f"### Question\n{q}\n\n### Options\n{opts}\n\n### Verified Conclusion\n{correct}"
        ), False

    return None, False


def extract_text_from_row(row: dict[str, Any], candidates: tuple[str, ...]) -> str:
    for col in candidates:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            return val.strip()
    parts = [
        str(row[k]).strip()
        for k in ("prompt", "question", "problem", "answer", "solution", "response")
        if isinstance(row.get(k), str) and row[k].strip()
    ]
    return "\n".join(parts)


def write_wav_pcm16_16k(path: Path, pcm: np.ndarray) -> None:
    pcm = np.asarray(pcm, dtype=np.float32)
    pcm = np.clip(pcm, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(int16.tobytes())


def read_wav_pcm16_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def decode_audio_bytes_to_16k_mono(audio_bytes: bytes) -> np.ndarray | None:
    """Decodes WAV via stdlib `wave` or any compressed format (FLAC/MP3/OGG) via `ffmpeg`."""
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if ch > 1:
                    pcm = pcm.reshape(-1, ch).mean(axis=1)
                if sr != 16_000 and len(pcm) > 1:
                    new_len = max(1, int(round(len(pcm) * 16_000.0 / sr)))
                    x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
                    pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
                return pcm
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def align_to_80ms(pcm: np.ndarray, max_seconds: float = 4.0) -> np.ndarray | None:
    max_samples = int(max_seconds * 16_000)
    if len(pcm) > max_samples:
        pcm = pcm[:max_samples]
    n_frames = len(pcm) // FRAME_SAMPLES_16K
    if n_frames == 0:
        return None
    trimmed = pcm[: n_frames * FRAME_SAMPLES_16K].copy()
    peak = float(np.max(np.abs(trimmed)))
    if peak < 1e-4:
        return None
    if peak > 0.95:
        trimmed *= 0.95 / peak
    return trimmed


def load_curated_knowledge(stage_filter: str | None = None) -> list[dict[str, str]]:
    """Loads distilled frontier math (2026) & cryptography modules from local JSONL."""
    if not CURATED_KNOWLEDGE_PATH.is_file():
        return []
    docs: list[dict[str, str]] = []
    for line in CURATED_KNOWLEDGE_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if stage_filter and rec.get("stage") != stage_filter:
            continue
        text = str(rec.get("text") or "").strip()
        if not text:
            continue
        docs.append(
            {
                "text": text,
                "lang": "en",
                "stage": str(rec.get("stage") or "stage2_annealing"),
                "domain": str(rec.get("domain") or "frontier_math_crypto"),
                "epistemic_status": str(rec.get("epistemic_status") or "curated"),
                "source": f"curated/{rec.get('id', 'doc')}",
            }
        )
    return docs


def collect_stage_sources(
    sources: list[tuple[str, str | None, str, str, float, str]],
    target_docs: int,
    stage_name: str,
    seen_hashes: set[bytes],
    *,
    lang_override: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    collected: list[dict[str, str]] = []
    source_counts: dict[str, int] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for repo_id, cfg_name, split, domain_tag, weight, kind in sources:
        quota = max(2, int(round(target_docs * weight)))
        tag = f"{repo_id}/{cfg_name or split}"
        safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{stage_name}__{tag}")
        cache_file = (cache_dir / f"{safe_slug}.jsonl") if cache_dir else None
        done_marker = (cache_dir / f"{safe_slug}.done") if cache_dir else None

        # Instant resume from already-completed source cache on disk
        if cache_file and done_marker and done_marker.is_file() and cache_file.is_file():
            got = 0
            with cache_file.open("r", encoding="utf-8") as cf:
                for line in cf:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    distilled = item["text"]
                    seen_hashes.add(hashlib.sha1(distilled[:512].encode("utf-8", errors="ignore")).digest())
                    seen_hashes.add(hashlib.sha1(distilled.encode("utf-8", errors="ignore")).digest())
                    collected.append(item)
                    got += 1
            source_counts[tag] = got
            print(
                f"[prepare_dataset][{stage_name}] {tag}: {got}/{quota} docs (RESUMED from cache)",
                flush=True,
            )
            continue

        got = 0
        scanned = 0
        max_scan = max(quota * 12, 200)
        source_rows: list[dict[str, str]] = []
        last_err: Exception | None = None

        for attempt in range(3):
            try:
                ds = load_dataset(repo_id, cfg_name, split=split, streaming=True)
                for row in ds:
                    if got >= quota or scanned >= max_scan:
                        break
                    scanned += 1
                    raw, is_code = extract_record_text(row, kind)
                    if not raw:
                        continue
                    distilled = distill_and_filter_text(raw, is_code_or_formal=is_code)
                    if not distilled:
                        continue
                    h_prefix = hashlib.sha1(distilled[:512].encode("utf-8", errors="ignore")).digest()
                    h_full = hashlib.sha1(distilled.encode("utf-8", errors="ignore")).digest()
                    if h_prefix in seen_hashes or h_full in seen_hashes:
                        continue
                    seen_hashes.add(h_prefix)
                    seen_hashes.add(h_full)
                    rec = {
                        "text": distilled,
                        "lang": lang_override or ("en" if domain_tag.startswith("en") else domain_tag),
                        "stage": stage_name,
                        "domain": domain_tag,
                        "source": tag,
                    }
                    source_rows.append(rec)
                    got += 1
                    if got % 2500 == 0:
                        print(
                            f"[prepare_dataset][{stage_name}] {tag}: progress {got}/{quota}...",
                            flush=True,
                        )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                wait_s = 5 * (attempt + 1)
                print(
                    f"[prepare_dataset][retry {attempt + 1}/3] {tag}: {exc} (waiting {wait_s}s)",
                    flush=True,
                )
                time.sleep(wait_s)

        if last_err is not None and got == 0:
            print(f"[prepare_dataset][warn] skipped {stage_name} source {tag}: {last_err}", flush=True)
        elif cache_file and done_marker:
            with cache_file.open("w", encoding="utf-8") as cf:
                for rec in source_rows:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_marker.write_text(f"{got}\n", encoding="utf-8")

        collected.extend(source_rows)
        source_counts[tag] = got
        print(
            f"[prepare_dataset][{stage_name}] {tag}: {got}/{quota} distilled docs ({domain_tag})",
            flush=True,
        )

    return collected, source_counts


def prepare_en_reasoning_1b(
    out_dir: Path,
    s1_docs: int,
    s2_docs: int,
    s3_docs: int,
) -> dict[str, Any]:
    """Builds the 3-stage pure-English high-IQ curriculum + distilled 2026 frontier math/crypto."""
    text_dir = out_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".sources"
    seen_hashes: set[bytes] = set()
    rng = np.random.default_rng(2026)

    s1_list, s1_counts = collect_stage_sources(
        EN_STAGE1_SOURCES,
        s1_docs,
        "stage1_foundation",
        seen_hashes,
        lang_override="en",
        cache_dir=cache_dir,
    )
    s2_list, s2_counts = collect_stage_sources(
        EN_STAGE2_SOURCES,
        s2_docs,
        "stage2_annealing",
        seen_hashes,
        lang_override="en",
        cache_dir=cache_dir,
    )
    s3_list, s3_counts = collect_stage_sources(
        EN_STAGE3_SOURCES,
        s3_docs,
        "stage3_sft",
        seen_hashes,
        lang_override="en",
        cache_dir=cache_dir,
    )

    # Inject curated distilled 2026 frontier math & cryptography knowledge
    curated_s1 = load_curated_knowledge("stage1_foundation")
    curated_s2 = load_curated_knowledge("stage2_annealing")
    s1_list.extend(curated_s1)
    s2_list.extend(curated_s2)
    print(
        f"[prepare_dataset][curated] Injected {len(curated_s1)} stage1 + "
        f"{len(curated_s2)} stage2 distilled frontier math/crypto modules"
    )

    # Shuffle within each stage independently (preserves stage curriculum order in combined file)
    def shuffle_list(items: list[dict[str, str]]) -> list[dict[str, str]]:
        if not items:
            return []
        idx = rng.permutation(len(items))
        return [items[int(i)] for i in idx]

    s1_list = shuffle_list(s1_list)
    s2_list = shuffle_list(s2_list)
    s3_list = shuffle_list(s3_list)

    # Hold out 5% validation across all 3 stages cleanly (excluding curated seed from val)
    def split_train_val(items: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        non_curated = [x for x in items if not x["source"].startswith("curated/")]
        curated = [x for x in items if x["source"].startswith("curated/")]
        n_val = max(1, min(len(non_curated) // 10, max(2, int(len(non_curated) * 0.05)))) if len(non_curated) > 5 else 0
        return non_curated[n_val:] + curated, non_curated[:n_val]

    s1_train, s1_val = split_train_val(s1_list)
    s2_train, s2_val = split_train_val(s2_list)
    s3_train, s3_val = split_train_val(s3_list)

    def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(text_dir / "stage1_foundation.jsonl", s1_train)
    write_jsonl(text_dir / "stage2_annealing.jsonl", s2_train)
    write_jsonl(text_dir / "stage3_sft.jsonl", s3_train)

    # Curriculum-ordered combined train.jsonl & val.jsonl for single-pass trainers
    combined_train = s1_train + s2_train + s3_train
    combined_val = s1_val + s2_val + s3_val
    write_jsonl(text_dir / "train.jsonl", combined_train)
    write_jsonl(text_dir / "val.jsonl", combined_val)

    print(
        f"[prepare_dataset][en-reasoning-1b] Saved stage1={len(s1_train)}, "
        f"stage2={len(s2_train)}, stage3={len(s3_train)}, val={len(combined_val)} -> {text_dir}"
    )
    return {
        "stage1_foundation": {"total_train": len(s1_train), "curated_docs": len(curated_s1), "sources": s1_counts},
        "stage2_annealing": {"total_train": len(s2_train), "curated_docs": len(curated_s2), "sources": s2_counts},
        "stage3_sft": {"total_train": len(s3_train), "sources": s3_counts},
        "val_total": len(combined_val),
    }


def prepare_text_multilingual(out_dir: Path, max_docs: int) -> dict[str, int]:
    text_dir = out_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[bytes] = set()
    collected, source_counts = collect_stage_sources(
        TR_EN_TEXT_SOURCES, max_docs, "multilingual", seen_hashes
    )

    rng = np.random.default_rng(2026)
    order = rng.permutation(len(collected))
    ordered = [collected[int(i)] for i in order]
    n_val = max(1, min(len(ordered) // 10, max(4, int(len(ordered) * 0.05)))) if len(ordered) > 5 else 0
    val_docs = ordered[:n_val]
    train_docs = ordered[n_val:]

    with (text_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for item in train_docs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (text_dir / "val.jsonl").open("w", encoding="utf-8") as f:
        for item in val_docs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"[prepare_dataset][tr-en-omni] Saved train={len(train_docs)}, val={len(val_docs)} -> {text_dir}"
    )
    return source_counts


def prepare_audio(
    out_dir: Path,
    max_clips: int,
    audio_sources: list[tuple[str, str | None, str, str, float, tuple[str, ...]]],
) -> list[dict[str, Any]]:
    audio_dir = out_dir / "audio"
    wav_dir = audio_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    clip_idx = 0

    for repo_id, cfg_name, split, lang, weight, text_cols in audio_sources:
        quota = max(1, int(round(max_clips * weight)))
        tag = f"{repo_id}/{cfg_name or split}"
        got = 0
        try:
            ds = load_dataset(repo_id, cfg_name, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for row in ds:
                if got >= quota:
                    break
                aud = row.get("audio")
                if not isinstance(aud, dict):
                    continue
                raw_bytes = aud.get("bytes")
                if not raw_bytes and aud.get("path") and Path(aud["path"]).is_file():
                    raw_bytes = Path(aud["path"]).read_bytes()
                if not raw_bytes:
                    continue
                pcm = decode_audio_bytes_to_16k_mono(raw_bytes)
                if pcm is None:
                    continue
                aligned = align_to_80ms(pcm, max_seconds=3.2)
                if aligned is None:
                    continue
                transcript = extract_text_from_row(row, text_cols)
                wav_path = wav_dir / f"{lang}_{clip_idx:05d}.wav"
                write_wav_pcm16_16k(wav_path, aligned)
                manifest.append(
                    {
                        "wav": str(wav_path.resolve()),
                        "lang": lang,
                        "text": transcript,
                        "frames_80ms": int(len(aligned) // FRAME_SAMPLES_16K),
                        "source": tag,
                    }
                )
                clip_idx += 1
                got += 1
        except Exception as exc:
            print(f"[prepare_dataset][warn] skipped audio source {tag}: {exc}")
        print(f"[prepare_dataset][audio] {tag}: {got}/{quota} clips ({lang})")

    with (audio_dir / "audio_manifest.jsonl").open("w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return manifest


def synthesize_duplex_dialogues(
    out_dir: Path, audio_manifest: list[dict[str, Any]], max_pairs: int
) -> int:
    """Combines clean single-channel speech clips into 2-channel 80 ms full-duplex
    training dialogues (turn-taking, backchannel, barge-in, and emergency interrupt)."""
    if len(audio_manifest) < 2:
        return 0
    duplex_dir = out_dir / "audio" / "duplex"
    duplex_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "audio" / "duplex_manifest.jsonl"

    written = 0
    with manifest_path.open("w", encoding="utf-8") as f:
        for i in range(max_pairs):
            u_item = audio_manifest[i % len(audio_manifest)]
            a_item = audio_manifest[(i + 1) % len(audio_manifest)]
            u_pcm = read_wav_pcm16_16k(Path(u_item["wav"]))
            a_pcm = read_wav_pcm16_16k(Path(a_item["wav"]))

            u_frames = min(12, len(u_pcm) // FRAME_SAMPLES_16K)
            a_frames = min(12, len(a_pcm) // FRAME_SAMPLES_16K)
            u_pcm = u_pcm[: u_frames * FRAME_SAMPLES_16K]
            a_pcm = a_pcm[: a_frames * FRAME_SAMPLES_16K]

            scenario = i % 4
            if scenario == 0:
                total_f = u_frames + a_frames
                u_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                a_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                u_track[: len(u_pcm)] = u_pcm
                a_track[len(u_pcm) : len(u_pcm) + len(a_pcm)] = a_pcm
                targets = []
                for t in range(total_f):
                    if t < max(1, u_frames - 2):
                        targets.append([0.10, 0.15, 0.0])
                    elif t < u_frames:
                        targets.append([0.92, 0.20, 0.0])
                    else:
                        targets.append([0.95, 0.05, 0.0])
            elif scenario == 1:
                total_f = max(u_frames, 6)
                u_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                a_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                u_track[: len(u_pcm)] = u_pcm
                bc_start = max(1, u_frames // 2)
                bc_len = min(2, a_frames, total_f - bc_start)
                if bc_len > 0:
                    a_track[bc_start * FRAME_SAMPLES_16K : (bc_start + bc_len) * FRAME_SAMPLES_16K] = (
                        a_pcm[: bc_len * FRAME_SAMPLES_16K] * 0.5
                    )
                targets = []
                for t in range(total_f):
                    if bc_start <= t < bc_start + bc_len:
                        targets.append([0.20, 0.92, 0.0])
                    else:
                        targets.append([0.15, 0.10, 0.0])
            elif scenario == 2:
                overlap_at = max(2, a_frames // 2)
                total_f = max(a_frames, overlap_at + u_frames)
                u_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                a_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                a_track[: len(a_pcm)] = a_pcm
                u_track[overlap_at * FRAME_SAMPLES_16K : overlap_at * FRAME_SAMPLES_16K + len(u_pcm)] = u_pcm
                targets = []
                for t in range(total_f):
                    if t < overlap_at:
                        targets.append([0.90, 0.05, 0.0])
                    else:
                        targets.append([0.08, 0.10, 0.0])
            else:
                total_f = max(u_frames, 6)
                u_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                a_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                u_track[: len(u_pcm)] = u_pcm
                em_start = max(1, total_f // 2)
                em_len = min(a_frames, total_f - em_start)
                if em_len > 0:
                    a_track[em_start * FRAME_SAMPLES_16K : (em_start + em_len) * FRAME_SAMPLES_16K] = (
                        a_pcm[: em_len * FRAME_SAMPLES_16K]
                    )
                targets = []
                for t in range(total_f):
                    if t >= em_start:
                        targets.append([0.10, 0.0, 0.98])
                    else:
                        targets.append([0.15, 0.15, 0.0])

            u_out = duplex_dir / f"dup_{i:05d}_user.wav"
            a_out = duplex_dir / f"dup_{i:05d}_agent.wav"
            write_wav_pcm16_16k(u_out, u_track)
            write_wav_pcm16_16k(a_out, a_track)

            entry = {
                "scenario": ["turn_taking", "backchannel", "barge_in", "emergency"][scenario],
                "text": f"{u_item['text']} || {a_item['text']}",
                "user_wav": str(u_out.resolve()),
                "agent_wav": str(a_out.resolve()),
                "duplex_targets": targets,
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1

    print(f"[prepare_dataset][duplex] Synthesized {written} 2-channel 80 ms dialogues -> {manifest_path}")
    return written


def prepare_eval_benchmarks(
    out_dir: Path,
    max_per_bench: int,
    benchmarks: list[tuple[str, str | None, tuple[str, ...]]],
) -> dict[str, int]:
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for repo_id, cfg_name, splits in benchmarks:
        slug = repo_id.split("/")[-1].lower()
        got = 0
        rows: list[dict[str, Any]] = []
        configs_to_try: list[str | None] = [cfg_name]
        if cfg_name is None:
            try:
                discovered = get_dataset_config_names(repo_id)
                if discovered:
                    configs_to_try = [discovered[0], None]
            except Exception:
                pass
        for cand_cfg in configs_to_try:
            for sp in splits:
                try:
                    ds = load_dataset(repo_id, cand_cfg, split=sp, streaming=True)
                    for row in ds:
                        if got >= max_per_bench:
                            break
                        rows.append(
                            {k: v for k, v in row.items() if isinstance(v, (str, int, float, bool, list, dict))}
                        )
                        got += 1
                    if got > 0:
                        break
                except Exception:
                    continue
            if got > 0:
                break
        if rows:
            out_p = eval_dir / f"{slug}.jsonl"
            with out_p.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[repo_id] = got
        print(f"[prepare_dataset][eval] {repo_id}: {got} isolated benchmark rows")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Streaming High-IQ English (1B Small) & Multilingual (TR+EN) Dataset Builder for `consider`"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dataset root directory")
    parser.add_argument(
        "--track",
        choices=["en-reasoning-1b", "tr-en-omni"],
        default="en-reasoning-1b",
        help="Curriculum track: pure-English high-IQ 1B (default) or TR+EN multilingual",
    )
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="quick")
    parser.add_argument("--stage1-docs", type=int, default=None)
    parser.add_argument("--stage2-docs", type=int, default=None)
    parser.add_argument("--stage3-docs", type=int, default=None)
    parser.add_argument("--max-text-docs", type=int, default=None)
    parser.add_argument("--max-audio-clips", type=int, default=None)
    parser.add_argument("--max-duplex-pairs", type=int, default=None)
    parser.add_argument("--max-eval-per-bench", type=int, default=None)
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    prof = PROFILES[args.profile]
    max_audio = args.max_audio_clips or prof["max_audio_clips"]
    max_duplex = args.max_duplex_pairs or prof["max_duplex_pairs"]
    max_eval = args.max_eval_per_bench or prof["max_eval_per_bench"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.track == "en-reasoning-1b":
        s1_docs = args.stage1_docs or prof["stage1_docs"]
        s2_docs = args.stage2_docs or prof["stage2_docs"]
        s3_docs = args.stage3_docs or prof["stage3_docs"]
        text_summary: Any = prepare_en_reasoning_1b(args.out_dir, s1_docs, s2_docs, s3_docs)
        audio_sources = EN_AUDIO_SOURCES
        eval_benchmarks = EN_EVAL_BENCHMARKS
    else:
        max_text = args.max_text_docs or prof["max_text_docs"]
        text_summary = prepare_text_multilingual(args.out_dir, max_text)
        audio_sources = TR_EN_AUDIO_SOURCES
        eval_benchmarks = TR_EN_EVAL_BENCHMARKS

    audio_manifest: list[dict[str, Any]] = []
    duplex_count = 0
    if not args.skip_audio:
        audio_manifest = prepare_audio(args.out_dir, max_audio, audio_sources)
        duplex_count = synthesize_duplex_dialogues(args.out_dir, audio_manifest, max_duplex)

    eval_counts: dict[str, int] = {}
    if not args.skip_eval:
        eval_counts = prepare_eval_benchmarks(args.out_dir, max_eval, eval_benchmarks)

    summary = {
        "track": args.track,
        "profile": args.profile,
        "text": text_summary,
        "audio_clips": len(audio_manifest),
        "duplex_dialogues": duplex_count,
        "eval_benchmarks": eval_counts,
    }
    (args.out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[prepare_dataset] Complete! Summary saved to {args.out_dir / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()
