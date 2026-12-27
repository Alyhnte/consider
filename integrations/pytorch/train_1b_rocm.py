"""High-Throughput ROCm 10.2 / CUDA BF16 Trainer for `consider-1b` (996M Params).

Directly consumes the packed `int32` `.tokbin` token streams and Rust-trained `RfsqAudioCodec`
+ `duplex_manifest.jsonl`, trains `ConsiderForOmniLM` (`1:1` numerical mirror of Rust
`cognitive-lm`) using native RDNA 3 / CUDA `BF16` Tensor Cores + FlashAttention SDPA +
Gradient Checkpointing, and saves 100% Rust-compatible `SafeTensors` + `config.json` +
`model.blake3` checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from consider_hf import (
    ConsiderConfig,
    ConsiderForOmniLM,
    load_consider_codec_safetensors,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)

FRAME_SAMPLES_16K = 1280


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if total_steps <= 1:
        return max_lr
    w = min(warmup_steps, max(1, total_steps // 2))
    if step < w:
        return max_lr * ((step + 1) / w)
    progress = min(1.0, max(0.0, (step - w) / max(1, total_steps - w)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def load_duplex_audio_codes(
    codec_dir: Path,
    manifest_path: Path,
    num_codebooks: int,
    device: torch.device,
    max_entries: int = 256,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Encodes real 2-channel 80 ms duplex WAVs through the Rust-trained RFSQ codec on GPU."""
    codec = load_consider_codec_safetensors(codec_dir).to(device).eval()
    user_codes: list[list[int]] = [[] for _ in range(num_codebooks)]
    agent_codes: list[list[int]] = [[] for _ in range(num_codebooks)]
    dup_targets: list[list[float]] = []

    lines = [l.strip() for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    with torch.no_grad():
        for line in lines[:max_entries]:
            item = json.loads(line)
            u_wav = read_wav_16k(Path(item["user_wav"]))
            a_wav = read_wav_16k(Path(item["agent_wav"]))
            n_f = min(len(u_wav) // FRAME_SAMPLES_16K, len(a_wav) // FRAME_SAMPLES_16K, len(item["duplex_targets"]))
            if n_f < 2:
                continue
            n_s = n_f * FRAME_SAMPLES_16K
            u_t = torch.from_numpy(u_wav[:n_s]).to(device).view(1, 1, n_s)
            a_t = torch.from_numpy(a_wav[:n_s]).to(device).view(1, 1, n_s)
            u_c = codec.encode_tokens(u_t)
            a_c = codec.encode_tokens(a_t)
            for k in range(min(num_codebooks, len(u_c))):
                user_codes[k].extend(u_c[k][0].cpu().tolist())
                agent_codes[k].extend(a_c[k][0].cpu().tolist())
            for k in range(len(u_c), num_codebooks):
                user_codes[k].extend([0] * n_f)
                agent_codes[k].extend([0] * n_f)
            for t in range(n_f):
                dup_targets.append(item["duplex_targets"][t])

    del codec
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        [np.asarray(c, dtype=np.int64) for c in user_codes],
        [np.asarray(c, dtype=np.int64) for c in agent_codes],
        np.asarray(dup_targets, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="High-speed ROCm/CUDA BF16 Trainer for `consider-1b`")
    parser.add_argument("--token-cache", type=Path, required=True, help="Packed int32 .tokbin file")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output SafeTensors checkpoint directory")
    parser.add_argument("--resume", type=Path, default=None, help="Optional Rust/PyTorch checkpoint dir to resume")
    parser.add_argument("--codec-dir", type=Path, default=None, help="Optional Rust-trained RFSQ codec dir")
    parser.add_argument("--duplex-manifest", type=Path, default=None, help="Optional duplex_manifest.jsonl")
    parser.add_argument("--preset", type=str, default="1b")
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--no-ckpt", action="store_true", help="Disable gradient checkpointing")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if use_bf16 and getattr(torch.version, "hip", None):
        # Windows ROCm AOTriton Flash/MemEfficient kernels can fail with hipErrorInvalidImage
        # on RDNA 3; native rocBLAS BF16 WMMA Math SDPA runs cleanly at full tensor-core speed.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    print(
        f"[train_1b_rocm] device={device} ({torch.cuda.get_device_name(0) if use_bf16 else 'CPU'}) "
        f"| torch={torch.__version__} | hip={getattr(torch.version, 'hip', None)} | bf16={use_bf16}",
        flush=True,
    )

    tokens = np.memmap(args.token_cache, dtype="<i4", mode="r")
    n_tokens = int(tokens.shape[0])
    print(f"[train_1b_rocm] Memory-mapped {n_tokens:,} packed tokens from `{args.token_cache}`", flush=True)

    if args.resume is not None and (args.resume / "model.safetensors").is_file():
        model = load_consider_lm_safetensors(args.resume)
        cfg = model.config
        print(f"[train_1b_rocm] Resumed 1:1 Rust/PyTorch SafeTensors weights from `{args.resume}`", flush=True)
    else:
        cfg = ConsiderConfig.preset(args.preset, vocab_size=args.vocab_size)
        model = ConsiderForOmniLM(cfg)

    model.use_grad_checkpointing = not args.no_ckpt
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train_1b_rocm] preset={args.preset} | params={total_params/1e6:.2f}M "
        f"(d={cfg.d_model}, L={cfg.num_layers}, H={cfg.num_heads}, ffn={cfg.ffn_dim}, V={cfg.vocab_size}, K={cfg.num_audio_codebooks}) "
        f"| batch={args.batch_size}x{args.seq_len} (grad_accum={args.grad_accum} -> {args.batch_size*args.seq_len*args.grad_accum:,} tok/step) "
        f"| grad_ckpt={model.use_grad_checkpointing}",
        flush=True,
    )

    audio_data = None
    if args.codec_dir and args.duplex_manifest and args.duplex_manifest.is_file():
        audio_data = load_duplex_audio_codes(
            args.codec_dir, args.duplex_manifest, cfg.num_audio_codebooks, device
        )
        print(
            f"[train_1b_rocm] Loaded {len(audio_data[2]):,} real 80 ms RFSQ full-duplex audio ticks",
            flush=True,
        )

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1
    )
    same_stage_resume = (
        args.resume is not None and args.resume.resolve() == args.out_dir.resolve()
    )
    start_step = 0
    opt_reinitialized = False
    if same_stage_resume and args.resume is not None:
        state_json_path = args.resume / "train_state.json"
        if state_json_path.is_file():
            try:
                state_meta = json.loads(state_json_path.read_text(encoding="utf-8-sig"))
                start_step = int(state_meta.get("step", 0))
            except Exception as exc:
                print(f"[train_1b_rocm] Warning: failed to read {state_json_path}: {exc}", flush=True)
        opt_state_path = args.resume / "optimizer_state.pt"
        if opt_state_path.is_file():
            try:
                ckpt = torch.load(opt_state_path, map_location="cpu", weights_only=True)
                if "optimizer" in ckpt:
                    optim.load_state_dict(ckpt["optimizer"])
                    start_step = max(start_step, int(ckpt.get("step", 0)))
                    print(f"[train_1b_rocm] Restored AdamW state at step {start_step}", flush=True)
            except Exception as exc:
                opt_reinitialized = True
                print(
                    f"[train_1b_rocm] Warning: corrupted optimizer_state.pt ({exc}); "
                    f"continuing from step {start_step} with fresh AdamW + 25-step soft re-warmup",
                    flush=True,
                )
        elif start_step > 0:
            opt_reinitialized = True
            print(
                f"[train_1b_rocm] Resuming weights at step {start_step} from train_state.json "
                f"with fresh AdamW + 25-step soft re-warmup",
                flush=True,
            )
    elif args.resume is not None:
        print(
            f"[train_1b_rocm] Cross-stage transfer from `{args.resume}` -> `{args.out_dir}`: "
            f"starting fresh AdamW at step 0/{args.steps}",
            flush=True,
        )

    min_lr = args.min_lr if args.min_lr is not None else args.lr * 0.1
    stream_usable = max(1, n_tokens - args.seq_len - 2)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(step_num: int) -> None:
        save_consider_lm_safetensors(model, args.out_dir)
        tmp_state = args.out_dir / "train_state.json.tmp"
        tmp_state.write_text(json.dumps({"step": step_num}, indent=2), encoding="utf-8")
        os.replace(tmp_state, args.out_dir / "train_state.json")
        tmp_opt = args.out_dir / "optimizer_state.pt.tmp"
        torch.save({"step": step_num, "optimizer": optim.state_dict()}, tmp_opt)
        os.replace(tmp_opt, args.out_dir / "optimizer_state.pt")

    model.train()
    t0 = time.perf_counter()
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum

    for step in range(start_step, args.steps):
        cur_lr = cosine_lr(step, args.steps, args.warmup_steps, args.lr, min_lr)
        if opt_reinitialized and (step - start_step) < 25:
            cur_lr *= float(step - start_step + 1) / 25.0
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        optim.zero_grad(set_to_none=True)
        step_total = 0.0
        step_txt = 0.0
        step_aud = 0.0
        step_dup = 0.0

        for micro in range(args.grad_accum):
            micro_idx = step * args.grad_accum + micro
            in_rows = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
            tgt_rows = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
            for bi in range(args.batch_size):
                off = ((micro_idx * args.batch_size + bi) * args.seq_len) % stream_usable
                in_rows[bi] = tokens[off : off + args.seq_len]
                tgt_rows[bi] = tokens[off + 1 : off + 1 + args.seq_len]

            in_t = torch.from_numpy(in_rows).to(device, non_blocking=True)
            tgt_t = torch.from_numpy(tgt_rows).to(device, non_blocking=True)

            u_aud_t: list[torch.Tensor] | None = None
            a_aud_t: list[torch.Tensor] | None = None
            t_aud_t: list[torch.Tensor] | None = None
            dup_t: torch.Tensor | None = None

            if audio_data is not None and len(audio_data[2]) > args.seq_len + 2:
                u_arrs, a_arrs, d_arr = audio_data
                a_usable = len(d_arr) - args.seq_len - 1
                u_aud_t, a_aud_t, t_aud_t = [], [], []
                for k in range(cfg.num_audio_codebooks):
                    u_b = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
                    a_b = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
                    t_b = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
                    for bi in range(args.batch_size):
                        off = ((micro_idx * args.batch_size + bi) * args.seq_len) % a_usable
                        u_b[bi] = u_arrs[k][off : off + args.seq_len]
                        a_b[bi] = a_arrs[k][off : off + args.seq_len]
                        t_b[bi] = a_arrs[k][off + 1 : off + 1 + args.seq_len]
                    u_aud_t.append(torch.from_numpy(u_b).to(device, non_blocking=True))
                    a_aud_t.append(torch.from_numpy(a_b).to(device, non_blocking=True))
                    t_aud_t.append(torch.from_numpy(t_b).to(device, non_blocking=True))
                d_b = np.empty((args.batch_size, args.seq_len, 3), dtype=np.float32)
                for bi in range(args.batch_size):
                    off = ((micro_idx * args.batch_size + bi) * args.seq_len) % a_usable
                    d_b[bi] = d_arr[off : off + args.seq_len]
                dup_t = torch.from_numpy(d_b).to(device, non_blocking=True)

            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    input_ids=in_t,
                    user_audio_ids=u_aud_t,
                    agent_audio_ids=a_aud_t,
                    audio_labels=t_aud_t,
                )
                txt_loss = F.cross_entropy(
                    out["logits"].reshape(-1, cfg.vocab_size), tgt_t.reshape(-1)
                )
                aud_loss = torch.zeros((), device=device, dtype=txt_loss.dtype)
                if t_aud_t is not None:
                    aud_loss = sum(
                        F.cross_entropy(lg.reshape(-1, cfg.audio_vocab_size), tg.reshape(-1))
                        for lg, tg in zip(out["audio_logits"], t_aud_t)
                    ) / max(len(out["audio_logits"]), 1)
                dup_loss = (
                    F.mse_loss(out["duplex_probs"], dup_t)
                    if dup_t is not None
                    else torch.zeros((), device=device, dtype=txt_loss.dtype)
                )
                loss = txt_loss + aud_loss + 0.5 * dup_loss

            (loss / args.grad_accum).backward()
            step_total += float(loss.detach().item()) / args.grad_accum
            step_txt += float(txt_loss.detach().item()) / args.grad_accum
            step_aud += float(aud_loss.detach().item()) / args.grad_accum
            step_dup += float(dup_loss.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

        done = step - start_step + 1
        if done == 1 or (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            elapsed = max(1e-4, time.perf_counter() - t0)
            tok_s = (done * toks_per_step) / elapsed
            vram_gb = (torch.cuda.memory_allocated() / 1e9) if use_bf16 else 0.0
            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if use_bf16 else 0.0
            eta_min = ((args.steps - step - 1) * toks_per_step) / max(1.0, tok_s) / 60.0
            print(
                f"[train_1b_rocm] step {step+1}/{args.steps} total={step_total:.4f} "
                f"(text={step_txt:.4f}, audio={step_aud:.4f}, dup={step_dup:.4f}) "
                f"lr={cur_lr:.2e} | {tok_s:,.0f} tok/s | VRAM={vram_gb:.1f}/{peak_gb:.1f}GB | ETA={eta_min:.1f}m",
                flush=True,
            )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            save_checkpoint(step + 1)
            print(f"[train_1b_rocm] Saved Rust-compatible SafeTensors + BLAKE3 checkpoint @ step {step+1} -> `{args.out_dir}`", flush=True)

    save_checkpoint(args.steps)
    print(f"[train_1b_rocm] Complete! Saved final 1B SafeTensors model -> `{args.out_dir}`", flush=True)


if __name__ == "__main__":
    main()
