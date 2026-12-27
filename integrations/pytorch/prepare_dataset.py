"""Streaming Multilingual (TR + EN Primary) Text, Speech & Full-Duplex Dataset Builder for `consider`.

Downloads and curates clean, deduplicated, permissively-licensed training corpora via
HuggingFace `datasets` (`streaming=True`) without requiring terabytes of disk up front:

- Text (40% TR / 45% EN / 15% Multilingual):
    TR: BILGEM-AI/BILGE-Synthetic-{Stories,Web,Math}, BILGEM-AI/BILGE-Wiki-Tr-Plus,
        HuggingFaceFW/fineweb-2 (tur_Latn)
    EN: HuggingFaceTB/smollm-corpus (cosmopedia-v2, fineweb-edu-dedup),
        HuggingFaceTB/finemath (finemath-4plus), roneneldan/TinyStories
    ML: HuggingFaceFW/fineweb-2 (rus_Cyrl, kor_Hang, fra_Latn, deu_Latn)
- Speech (16 kHz mono, 80 ms / 1280-sample aligned WAVs):
    TR: ysdede/commonvoice_17_tr_fixed, google/fleurs (tr_tr)
    EN: mythicinfinity/libritts_r, openslr/librispeech_asr (clean)
- Synthetic Full-Duplex 80 ms Dialogue (`audio/duplex_manifest.jsonl`):
    2-channel (user_wav + agent_wav) with per-tick `[psi_end, psi_cue, emergency]` labels
    covering turn-taking, backchannels (chuimsae), barge-in, and emergency interrupts.
- Contamination-Free Eval Benchmarks (`eval/*.jsonl` — NEVER mixed into train):
    BILGEM-AI/{Hellaswag-TR, PIQA-TR, ARC-Challenge-TR, GSM8K-TR, EA-MT-Benchmark-1375}
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Audio, get_dataset_config_names, load_dataset

FRAME_SAMPLES_16K = 1280  # exact 80 ms @ 16 kHz

PROFILES: dict[str, dict[str, int]] = {
    "quick": {
        "max_text_docs": 300,
        "max_audio_clips": 12,
        "max_duplex_pairs": 8,
        "max_eval_per_bench": 20,
    },
    "nano": {
        "max_text_docs": 25_000,
        "max_audio_clips": 400,
        "max_duplex_pairs": 150,
        "max_eval_per_bench": 200,
    },
    "small": {
        "max_text_docs": 150_000,
        "max_audio_clips": 2_500,
        "max_duplex_pairs": 800,
        "max_eval_per_bench": 500,
    },
    "medium": {
        "max_text_docs": 500_000,
        "max_audio_clips": 10_000,
        "max_duplex_pairs": 2_500,
        "max_eval_per_bench": 1000,
    },
    "large": {
        "max_text_docs": 2_000_000,
        "max_audio_clips": 40_000,
        "max_duplex_pairs": 8_000,
        "max_eval_per_bench": 2000,
    },
}

# (repo_id, config_name, split, lang_tag, share_weight, candidate_text_columns)
TEXT_SOURCES: list[tuple[str, str | None, str, str, float, tuple[str, ...]]] = [
    # --- 40% Turkish (BILGEM-AI + FineWeb-2 TR) ---
    ("BILGEM-AI/BILGE-Synthetic-Stories", None, "train", "tr", 0.12, ("text", "story", "content")),
    ("BILGEM-AI/BILGE-Synthetic-Web", None, "train", "tr", 0.10, ("text", "content")),
    ("BILGEM-AI/BILGE-Synthetic-Math", None, "train", "tr", 0.06, ("text", "content", "solution", "problem")),
    ("BILGEM-AI/BILGE-Wiki-Tr-Plus", None, "train", "tr", 0.05, ("text", "content")),
    ("HuggingFaceFW/fineweb-2", "tur_Latn", "train", "tr", 0.07, ("text",)),
    # --- 45% English (SmolLM-Corpus + FineMath + TinyStories) ---
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "en", 0.16, ("text",)),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "en", 0.16, ("text",)),
    ("HuggingFaceTB/finemath", "finemath-4plus", "train", "en", 0.07, ("text",)),
    ("roneneldan/TinyStories", None, "train", "en", 0.06, ("text",)),
    # --- 15% Multilingual Bridge (FineWeb-2) ---
    ("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", "ru", 0.04, ("text",)),
    ("HuggingFaceFW/fineweb-2", "kor_Hang", "train", "ko", 0.04, ("text",)),
    ("HuggingFaceFW/fineweb-2", "fra_Latn", "train", "fr", 0.04, ("text",)),
    ("HuggingFaceFW/fineweb-2", "deu_Latn", "train", "de", 0.03, ("text",)),
]

# (repo_id, config_name, split, lang_tag, share_weight, text_columns)
AUDIO_SOURCES: list[tuple[str, str | None, str, str, float, tuple[str, ...]]] = [
    ("ysdede/commonvoice_17_tr_fixed", None, "train", "tr", 0.40, ("sentence", "text", "transcription")),
    ("google/fleurs", "tr_tr", "train", "tr", 0.10, ("transcription", "raw_transcription", "text")),
    ("mythicinfinity/libritts_r", "clean", "train.clean.100", "en", 0.35, ("text_normalized", "text_original", "text")),
    ("openslr/librispeech_asr", "clean", "validation", "en", 0.15, ("text", "transcription")),
]

EVAL_BENCHMARKS: list[tuple[str, str | None, tuple[str, ...]]] = [
    ("BILGEM-AI/Hellaswag-TR", None, ("test", "validation", "train")),
    ("BILGEM-AI/PIQA-TR", None, ("test", "validation", "train")),
    ("BILGEM-AI/ARC-Challenge-TR", None, ("test", "validation", "train")),
    ("BILGEM-AI/GSM8K-TR", None, ("test", "train")),
    ("BILGEM-AI/EA-MT-Benchmark-1375", None, ("test", "train")),
]


def extract_text_from_row(row: dict[str, Any], candidates: tuple[str, ...]) -> str:
    for col in candidates:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            return val.strip()
    # Fallback: join problem + solution if present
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
            else:
                pcm = None
            if pcm is not None:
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


def prepare_text(out_dir: Path, max_docs: int) -> dict[str, int]:
    text_dir = out_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[bytes] = set()
    collected: list[dict[str, str]] = []
    source_counts: dict[str, int] = {}

    for repo_id, cfg_name, split, lang, weight, cols in TEXT_SOURCES:
        quota = max(2, int(round(max_docs * weight)))
        tag = f"{repo_id}/{cfg_name or split}"
        got = 0
        try:
            ds = load_dataset(repo_id, cfg_name, split=split, streaming=True)
            for row in ds:
                if got >= quota:
                    break
                text = extract_text_from_row(row, cols)
                if len(text) < 40:
                    continue
                # Truncate extremely long web pages cleanly for bounded context chunks
                if len(text) > 4000:
                    text = text[:4000]
                h = hashlib.sha1(text[:512].encode("utf-8", errors="ignore")).digest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                collected.append({"text": text, "lang": lang, "source": tag})
                got += 1
        except Exception as exc:
            print(f"[prepare_dataset][warn] skipped text source {tag}: {exc}")
        source_counts[tag] = got
        print(f"[prepare_dataset][text] {tag}: {got}/{quota} docs ({lang})")

    # Deterministic interleave & 95% train / 5% val split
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
        f"[prepare_dataset][text] Saved train={len(train_docs)}, val={len(val_docs)} -> {text_dir}"
    )
    return source_counts


def prepare_audio(out_dir: Path, max_clips: int) -> list[dict[str, Any]]:
    audio_dir = out_dir / "audio"
    wav_dir = audio_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    clip_idx = 0

    for repo_id, cfg_name, split, lang, weight, text_cols in AUDIO_SOURCES:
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
    """Combines clean single-channel TR/EN speech clips into 2-channel 80 ms full-duplex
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
                # Turn-taking: user finishes -> agent replies
                total_f = u_frames + a_frames
                u_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                a_track = np.zeros(total_f * FRAME_SAMPLES_16K, dtype=np.float32)
                u_track[: len(u_pcm)] = u_pcm
                a_track[len(u_pcm) : len(u_pcm) + len(a_pcm)] = a_pcm
                targets = []
                for t in range(total_f):
                    if t < max(1, u_frames - 2):
                        targets.append([0.10, 0.15, 0.0])  # mid-clause: wait politely
                    elif t < u_frames:
                        targets.append([0.92, 0.20, 0.0])  # clause completion
                    else:
                        targets.append([0.95, 0.05, 0.0])  # agent turn
            elif scenario == 1:
                # Backchannel (chuimsae): brief 2-tick acknowledgement mid-user utterance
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
                # Barge-in: user interrupts while agent is speaking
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
                        targets.append([0.08, 0.10, 0.0])  # yield immediately to user
            else:
                # EmergencyInterrupt: hazard occurs mid-user speech -> agent interrupts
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


def prepare_eval_benchmarks(out_dir: Path, max_per_bench: int) -> dict[str, int]:
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    for repo_id, cfg_name, splits in EVAL_BENCHMARKS:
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
                        rows.append({k: v for k, v in row.items() if isinstance(v, (str, int, float, bool, list, dict))})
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
        description="Streaming TR+EN Multilingual Text, Speech & Full-Duplex Dataset Builder for `consider`"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dataset root directory")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="quick")
    parser.add_argument("--max-text-docs", type=int, default=None)
    parser.add_argument("--max-audio-clips", type=int, default=None)
    parser.add_argument("--max-duplex-pairs", type=int, default=None)
    parser.add_argument("--max-eval-per-bench", type=int, default=None)
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    prof = PROFILES[args.profile]
    max_text = args.max_text_docs or prof["max_text_docs"]
    max_audio = args.max_audio_clips or prof["max_audio_clips"]
    max_duplex = args.max_duplex_pairs or prof["max_duplex_pairs"]
    max_eval = args.max_eval_per_bench or prof["max_eval_per_bench"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_counts = prepare_text(args.out_dir, max_text)

    audio_manifest: list[dict[str, Any]] = []
    duplex_count = 0
    if not args.skip_audio:
        audio_manifest = prepare_audio(args.out_dir, max_audio)
        duplex_count = synthesize_duplex_dialogues(args.out_dir, audio_manifest, max_duplex)

    eval_counts: dict[str, int] = {}
    if not args.skip_eval:
        eval_counts = prepare_eval_benchmarks(args.out_dir, max_eval)

    summary = {
        "profile": args.profile,
        "text_sources": text_counts,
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
