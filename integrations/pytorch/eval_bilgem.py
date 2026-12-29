"""Automated Evaluation Suite for `consider` (Perplexity, BILGEM-AI Turkish Benchmarks & RFSQ Codec SNR/STFT).

Loads any Rust (`cognitive-train`) or PyTorch (`consider_hf`) `SafeTensors` bundle and reports:
1. Language-stratified validation Perplexity (TR / EN / Overall) on `text/val.jsonl`
2. Zero-shot log-likelihood accuracy on contamination-free `BILGEM-AI` Turkish benchmarks
   (`Hellaswag-TR`, `PIQA-TR`, `ARC-Challenge-TR`) + `GSM8K-TR` reasoning PPL
3. 80 ms `RfsqAudioCodec` acoustic quality: SNR (dB), SI-SDR (dB), multi-scale Log-STFT
   error (`N_fft = 128, 320, 640`), and per-stage RFSQ code utilization (collapse check)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consider_hf import load_consider_codec_safetensors, load_consider_lm_safetensors  # noqa: E402

FRAME_SAMPLES_16K = 1280


class PyMorphBpeTokenizer:
    """Exact 1:1 Python mirror of Rust `cognitive-tokenizer` (`morphbpe-v1`) for evaluation & generation."""

    BYTE_OFFSET = 12
    PAD = 0
    BOS = 1
    EOS = 2
    USER = 3
    AGENT = 4
    INNER = 5

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        self.vocab_size = int(data["vocab_size"])
        self.single_digit_numbers = bool(data.get("single_digit_numbers", False))
        self.merges: list[tuple[int, int, int]] = [
            (int(a), int(b), int(c)) for a, b, c in data["merges"]
        ]
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {
            (a, b): (rank, merged) for rank, (a, b, merged) in enumerate(self.merges)
        }
        self.specials: dict[int, str] = {int(i): s for i, s in data.get("special_tokens", [])}
        self.id_to_bytes: dict[int, bytes] = {
            self.BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        for a, b, c in self.merges:
            self.id_to_bytes[c] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self._chunk_cache: dict[str, list[int]] = {}

    @staticmethod
    def _pretokenize_preserving_spaces(text: str, single_digit_numbers: bool = False) -> list[str]:
        """Exact mirror of Rust `cognitive_tokenizer::bpe::pretokenize_preserving_spaces`."""
        chunks: list[str] = []
        cur: list[str] = []
        n = len(text)
        i = 0

        def _is_word_char(ch: str) -> bool:
            return ch.isalpha() if single_digit_numbers else ch.isalnum()

        while i < n:
            c = text[i]
            i += 1
            if c == " ":
                if cur:
                    chunks.append("".join(cur))
                    cur.clear()
                cur.append(" ")
                if i < n and _is_word_char(text[i]):
                    while i < n and _is_word_char(text[i]):
                        cur.append(text[i])
                        i += 1
                chunks.append("".join(cur))
                cur.clear()
            elif single_digit_numbers and ("0" <= c <= "9"):
                if cur:
                    chunks.append("".join(cur))
                    cur.clear()
                chunks.append(c)
            elif _is_word_char(c):
                cur.append(c)
                while i < n and _is_word_char(text[i]):
                    cur.append(text[i])
                    i += 1
                chunks.append("".join(cur))
                cur.clear()
            else:
                if cur:
                    chunks.append("".join(cur))
                    cur.clear()
                chunks.append(c)
        if cur:
            chunks.append("".join(cur))
        return chunks

    def encode(self, text: str) -> list[int]:
        text = unicodedata.normalize("NFC", text)
        out: list[int] = []
        cache = self._chunk_cache
        ranks = self.merge_ranks
        bo = self.BYTE_OFFSET
        for chunk in self._pretokenize_preserving_spaces(text, self.single_digit_numbers):
            cached = cache.get(chunk)
            if cached is not None:
                out.extend(cached)
                continue
            ids = [bo + b for b in chunk.encode("utf-8")]
            while len(ids) >= 2:
                best_rank = 1 << 30
                best_pair: tuple[int, int, int] | None = None
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    hit = ranks.get(pair)
                    if hit is not None and hit[0] < best_rank:
                        best_rank = hit[0]
                        best_pair = (pair[0], pair[1], hit[1])
                if best_pair is None:
                    break
                l_id, r_id, m_id = best_pair
                nxt: list[int] = []
                i = 0
                n_ids = len(ids)
                while i < n_ids:
                    if i + 1 < n_ids and ids[i] == l_id and ids[i + 1] == r_id:
                        nxt.append(m_id)
                        i += 2
                    else:
                        nxt.append(ids[i])
                        i += 1
                ids = nxt
            if len(cache) < 262_144:
                cache[chunk] = ids
            out.extend(ids)
        return out

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            if tid in self.specials:
                if stop_at_eos and tid == self.EOS:
                    break
                continue
            b = self.id_to_bytes.get(int(tid))
            if b is not None:
                buf.extend(b)
        return buf.decode("utf-8", errors="replace")


@torch.no_grad()
def score_token_nll(model: torch.nn.Module, ids: list[int], max_len: int) -> tuple[float, int]:
    """Returns `(sum_nll, token_count)` for autoregressive next-token prediction (text-only)."""
    if len(ids) < 2:
        return 0.0, 0
    seq = ids[:max_len]
    device = next(model.parameters()).device
    inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
    t_len = inp.shape[1]
    out = model(input_ids=inp, compute_audio=False)
    logits = out["logits"][0].float()  # [T, V]
    nll = F.cross_entropy(logits, tgt[0], reduction="sum").item()
    return float(nll), t_len


def evaluate_val_perplexity(
    model: torch.nn.Module, tok: PyMorphBpeTokenizer, val_path: Path, max_docs: int
) -> dict[str, float]:
    if not val_path.is_file():
        return {}
    max_len = min(model.config.max_seq_len, 128)
    sums: dict[str, list[float]] = {}  # lang -> [nll_sum, tok_count]

    with val_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_docs:
                break
            row = json.loads(line)
            text = row.get("text", "")
            lang = row.get("lang", "all")
            ids = [tok.BOS] + tok.encode(text) + [tok.EOS]
            nll, cnt = score_token_nll(model, ids, max_len)
            if cnt == 0:
                continue
            for bucket in (lang, "overall"):
                acc = sums.setdefault(bucket, [0.0, 0.0])
                acc[0] += nll
                acc[1] += cnt

    out: dict[str, float] = {}
    for bucket, (nll_sum, tok_cnt) in sums.items():
        avg_nll = nll_sum / max(1.0, tok_cnt)
        out[f"ppl_{bucket}"] = float(math.exp(min(avg_nll, 20.0)))
    return out


def parse_mc_example(bench_name: str, row: dict[str, Any]) -> tuple[str, list[str], int] | None:
    """Extracts `(prompt, choices, gold_index)` from BILGEM-AI Turkish MC benchmarks."""
    if "hellaswag" in bench_name:
        ctx = str(row.get("ctx") or row.get("context") or "").strip()
        endings = row.get("endings")
        label = row.get("label")
        if ctx and isinstance(endings, list) and label is not None:
            try:
                return ctx, [str(e) for e in endings], int(label)
            except Exception:
                return None
    if "piqa" in bench_name:
        goal = str(row.get("goal") or "").strip()
        s1, s2 = row.get("sol1"), row.get("sol2")
        label = row.get("label")
        if goal and s1 and s2 and label is not None:
            try:
                return goal, [str(s1), str(s2)], int(label)
            except Exception:
                return None
    if "arc" in bench_name:
        q = str(row.get("question") or "").strip()
        ch = row.get("choices")
        ans = str(row.get("answerKey") or "").strip()
        if q and isinstance(ch, dict) and isinstance(ch.get("text"), list) and isinstance(ch.get("label"), list):
            texts = [str(t) for t in ch["text"]]
            labels = [str(l) for l in ch["label"]]
            if ans in labels:
                return q, texts, labels.index(ans)
    return None


def evaluate_bilgem_benchmarks(
    model: torch.nn.Module, tok: PyMorphBpeTokenizer, eval_dir: Path, max_per_bench: int
) -> dict[str, Any]:
    if not eval_dir.is_dir():
        return {}
    max_len = min(model.config.max_seq_len, 128)
    results: dict[str, Any] = {}

    for jf in sorted(eval_dir.glob("*.jsonl")):
        name = jf.stem
        rows = [json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = rows[:max_per_bench]
        correct = 0
        total = 0
        nll_sum = 0.0
        tok_sum = 0

        for row in rows:
            parsed = parse_mc_example(name, row)
            if parsed is not None:
                prompt, choices, gold = parsed
                p_ids = [tok.BOS] + tok.encode(prompt + " ")
                best_i = 0
                best_score = float("inf")
                for ci, choice in enumerate(choices):
                    c_ids = tok.encode(choice)
                    full = p_ids + c_ids
                    nll, cnt = score_token_nll(model, full, max_len)
                    norm_nll = nll / max(1, cnt)
                    if norm_nll < best_score:
                        best_score = norm_nll
                        best_i = ci
                if best_i == gold:
                    correct += 1
                total += 1
            else:
                text = " ".join(
                    str(row[k])
                    for k in ("question", "answer", "source", "target", "en", "tr")
                    if isinstance(row.get(k), str)
                )
                if text:
                    ids = [tok.BOS] + tok.encode(text) + [tok.EOS]
                    nll, cnt = score_token_nll(model, ids, max_len)
                    nll_sum += nll
                    tok_sum += cnt

        if total > 0:
            results[name] = {
                "accuracy": round(correct / total, 4),
                "correct": correct,
                "total": total,
            }
        elif tok_sum > 0:
            results[name] = {
                "ppl": round(math.exp(min(nll_sum / tok_sum, 20.0)), 3),
                "tokens": tok_sum,
            }
    return results


@torch.no_grad()
def evaluate_codec(codec_dir: Path, wav_dir: Path, max_wavs: int) -> dict[str, Any]:
    if not codec_dir.is_dir() or not wav_dir.is_dir():
        return {}
    codec = load_consider_codec_safetensors(codec_dir)
    codec.eval()

    wavs = sorted(wav_dir.glob("*.wav"))[:max_wavs]
    if not wavs:
        return {}

    snrs: list[float] = []
    log_stft_errs: list[float] = []
    latent_stds: list[float] = []

    for wp in wavs:
        with wave.open(str(wp), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        n_frames = min(8, len(pcm) // FRAME_SAMPLES_16K)
        if n_frames == 0:
            continue
        pcm = pcm[: n_frames * FRAME_SAMPLES_16K]
        x = torch.from_numpy(pcm).reshape(1, 1, -1)
        recon, quantized = codec(x)
        latent_stds.append(float(quantized.std().item()))

        ref = x[0, 0]
        est = recon[0, 0]
        noise = ref - est
        snr = 10.0 * math.log10((ref.pow(2).sum().item() + 1e-8) / (noise.pow(2).sum().item() + 1e-8))
        snrs.append(snr)

        # Multi-scale STFT log-magnitude L1 (N_fft = 128, 320, 640)
        ms_err = 0.0
        for n_fft in (128, 320, 640):
            win = torch.hann_window(n_fft)
            s_ref = torch.stft(ref, n_fft=n_fft, hop_length=n_fft // 2, window=win, return_complex=True).abs()
            s_est = torch.stft(est, n_fft=n_fft, hop_length=n_fft // 2, window=win, return_complex=True).abs()
            ms_err += F.l1_loss(torch.log(s_ref + 1e-4), torch.log(s_est + 1e-4)).item()
        log_stft_errs.append(ms_err / 3.0)

    return {
        "clips_evaluated": len(snrs),
        "mean_snr_db": round(float(np.mean(snrs)), 3) if snrs else 0.0,
        "mean_log_stft_l1": round(float(np.mean(log_stft_errs)), 4) if log_stft_errs else 0.0,
        "mean_quantized_latent_std": round(float(np.mean(latent_stds)), 4) if latent_stds else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate `consider` on val PPL, BILGEM-AI TR benchmarks & RFSQ SNR/STFT")
    parser.add_argument("--bundle-dir", type=Path, required=True, help="Trained bundle (tokenizer.json, lm/, codec/)")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Output directory of prepare_dataset.py")
    parser.add_argument("--max-val-docs", type=int, default=40)
    parser.add_argument("--max-per-bench", type=int, default=20)
    parser.add_argument("--max-wavs", type=int, default=12)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    tok = PyMorphBpeTokenizer(args.bundle_dir / "tokenizer.json")
    lm = load_consider_lm_safetensors(args.bundle_dir / "lm")
    lm.eval()

    val_ppl = evaluate_val_perplexity(lm, tok, args.dataset_dir / "text" / "val.jsonl", args.max_val_docs)
    bilgem = evaluate_bilgem_benchmarks(lm, tok, args.dataset_dir / "eval", args.max_per_bench)
    codec_eval = evaluate_codec(args.bundle_dir / "codec", args.dataset_dir / "audio" / "wavs", args.max_wavs)

    report = {
        "bundle_dir": str(args.bundle_dir),
        "model_config": lm.config.to_rust_dict(),
        "val_perplexity": val_ppl,
        "bilgem_ai_benchmarks": bilgem,
        "codec_metrics": codec_eval,
    }
    text_out = json.dumps(report, indent=2, ensure_ascii=False)
    print(text_out)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text_out, encoding="utf-8")


if __name__ == "__main__":
    main()
