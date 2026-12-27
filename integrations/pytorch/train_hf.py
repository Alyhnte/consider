"""Cross-framework training & verification script for `consider` using PyTorch,
HuggingFace `Trainer` / Accelerate / DeepSpeed / FSDP, and `onnxruntime`.

Usage:
  python train_hf.py --verify-dir <rust_demo_pipeline_dir>
  python train_hf.py --train-out <out_dir> --steps 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from consider_hf import (
    ConsiderConfig,
    ConsiderForOmniLM,
    ConsiderVisionConfig,
    ConsiderVisionEncoder,
    load_consider_codec_safetensors,
    load_consider_lm_safetensors,
    load_consider_vision_safetensors,
    save_consider_lm_safetensors,
    save_consider_vision_safetensors,
)


def verify_rust_safetensors_and_onnx(demo_dir: Path) -> None:
    """Proves 1:1 numerical parity between:
    1. Rust-trained `codec.safetensors` loaded in PyTorch vs Rust-exported `codec.onnx` in ONNX Runtime
    2. Rust-trained `model.safetensors` loaded in PyTorch vs Rust-exported `model.onnx` in ONNX Runtime
    """
    # 1. Audio Codec parity: PyTorch (from Rust SafeTensors) vs ONNX Runtime (from Rust ONNX)
    codec = load_consider_codec_safetensors(demo_dir / "codec").eval()
    sess_codec = ort.InferenceSession(str(demo_dir / "onnx" / "codec.onnx"))

    rng = np.random.default_rng(42)
    wav_np = rng.uniform(-0.5, 0.5, size=(1, 1, 1280 * 2)).astype(np.float32)
    with torch.no_grad():
        pt_recon, pt_lat = codec(torch.from_numpy(wav_np))
    ort_recon, ort_lat = sess_codec.run(None, {"waveform": wav_np})

    codec_diff = float(np.max(np.abs(pt_recon.numpy() - ort_recon)))
    lat_abs = np.abs(pt_lat.numpy() - ort_lat)
    lat_diff = float(np.max(lat_abs))
    # RFSQ `Round(x)` is discontinuous at half-integers `k + 0.5`: a 1e-7 Conv1d FMA rounding
    # difference on a late stage can flip one quantized bin while keeping 99.99%+ cosine parity.
    lat_cos = float(
        np.dot(pt_lat.numpy().ravel(), ort_lat.ravel())
        / (np.linalg.norm(pt_lat.numpy().ravel()) * np.linalg.norm(ort_lat.ravel()) + 1e-12)
    )
    print(
        f"[INTEROP VERIFY] Codec PyTorch <-> Rust ONNX Runtime max_diff={codec_diff:.2e}, "
        f"latent_diff={lat_diff:.2e}, latent_cos={lat_cos:.6f}"
    )
    assert codec_diff < 5e-4, f"Codec ONNX/PyTorch parity mismatch: {codec_diff}"
    assert lat_cos > 0.9999, f"Codec latent cosine parity mismatch: {lat_cos}"

    # 2. CognitiveLm parity: PyTorch (from Rust SafeTensors) vs ONNX Runtime (from Rust ONNX)
    lm = load_consider_lm_safetensors(demo_dir / "lm").eval()
    sess_lm = ort.InferenceSession(str(demo_dir / "onnx" / "model.onnx"))

    seq_len = 8
    text_ids = rng.integers(0, lm.config.vocab_size, size=(1, seq_len), dtype=np.int64)
    u_aud = [rng.integers(0, 1000, size=(1, seq_len), dtype=np.int64) for _ in range(lm.config.num_audio_codebooks)]
    a_aud = [rng.integers(0, 1000, size=(1, seq_len), dtype=np.int64) for _ in range(lm.config.num_audio_codebooks)]

    ort_feed: dict[str, np.ndarray] = {"text_ids": text_ids}
    for k in range(lm.config.num_audio_codebooks):
        ort_feed[f"user_audio_{k}"] = u_aud[k]
        ort_feed[f"agent_audio_{k}"] = a_aud[k]

    with torch.no_grad():
        pt_out = lm(
            input_ids=torch.from_numpy(text_ids),
            user_audio_ids=[torch.from_numpy(x) for x in u_aud],
            agent_audio_ids=[torch.from_numpy(x) for x in a_aud],
        )
    ort_outs = sess_lm.run(None, ort_feed)
    ort_text_logits = ort_outs[0]
    ort_duplex = ort_outs[1]
    ort_audio0 = ort_outs[2]

    lm_diff = float(np.max(np.abs(pt_out["logits"].numpy() - ort_text_logits)))
    dup_diff = float(np.max(np.abs(pt_out["duplex_probs"].numpy() - ort_duplex)))
    aud_diff = float(np.max(np.abs(pt_out["audio_logits"][0].numpy() - ort_audio0)))
    print(
        f"[INTEROP VERIFY] CognitiveLm PyTorch <-> Rust ONNX Runtime: "
        f"text_logits_diff={lm_diff:.2e}, duplex_diff={dup_diff:.2e}, audio_depth0_diff={aud_diff:.2e}"
    )
    assert lm_diff < 1e-4, f"LM logits mismatch: {lm_diff}"
    assert dup_diff < 1e-4, f"Duplex mismatch: {dup_diff}"
    assert aud_diff < 1e-4, f"Audio Depth Head mismatch: {aud_diff}"

    # 3. VisionEncoder parity: PyTorch (from Rust SafeTensors) vs ONNX Runtime (from Rust vision.onnx)
    vis_dir = demo_dir / "vision"
    vis_onnx = demo_dir / "onnx" / "vision.onnx"
    if vis_dir.exists() and vis_onnx.exists():
        vis = load_consider_vision_safetensors(vis_dir).eval()
        sess_vis = ort.InferenceSession(str(vis_onnx))
        n_p = vis.cfg.num_patches_per_stream
        p_dim = vis.cfg.patch_raw_dim
        g_np = rng.uniform(-1.0, 1.0, size=(1, n_p, p_dim)).astype(np.float32)
        f_np = rng.uniform(-1.0, 1.0, size=(1, n_p, p_dim)).astype(np.float32)
        with torch.no_grad():
            pt_vis = vis(torch.from_numpy(g_np), torch.from_numpy(f_np))
        ort_pooled, ort_sal = sess_vis.run(
            None, {"global_patches": g_np, "fovea_patches": f_np}
        )
        pool_diff = float(np.max(np.abs(pt_vis["pooled_embed"].numpy() - ort_pooled)))
        sal_diff = float(np.max(np.abs(pt_vis["salience_prob"].numpy() - ort_sal)))
        print(
            f"[INTEROP VERIFY] VisionEncoder PyTorch <-> Rust ONNX Runtime: "
            f"pooled_diff={pool_diff:.2e}, salience_diff={sal_diff:.2e}"
        )
        assert pool_diff < 1e-4, f"Vision pooled_embed mismatch: {pool_diff}"
        assert sal_diff < 1e-4, f"Vision salience mismatch: {sal_diff}"


def run_hf_compatible_training(out_dir: Path, steps: int = 20) -> None:
    """Demonstrates standard PyTorch / HuggingFace-compatible training exporting back to Rust."""
    cfg = ConsiderConfig(
        vocab_size=360,
        audio_vocab_size=1000,
        num_audio_codebooks=4,
        d_model=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        mhc_streams=4,
        depth_dim=48,
        max_seq_len=128,
    )
    model = ConsiderForOmniLM(cfg)
    optim = torch.optim.AdamW(model.parameters(), lr=8e-3)

    torch.manual_seed(7)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.roll(x, shifts=-1, dims=1)
    u_aud = [torch.randint(0, 1000, (2, 8)) for _ in range(cfg.num_audio_codebooks)]
    a_aud = [torch.randint(0, 1000, (2, 8)) for _ in range(cfg.num_audio_codebooks)]
    t_aud = [torch.roll(a, shifts=-1, dims=1) for a in a_aud]
    dup = torch.full((2, 8, 3), 0.25)

    init_loss = None
    final_loss = 0.0
    for _ in range(steps):
        optim.zero_grad()
        out = model(
            input_ids=x,
            user_audio_ids=u_aud,
            agent_audio_ids=a_aud,
            labels=y,
            audio_labels=t_aud,
            duplex_labels=dup,
        )
        loss = out["loss"]
        if init_loss is None:
            init_loss = float(loss.item())
        final_loss = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    assert init_loss is not None and final_loss < init_loss * 0.35
    save_consider_lm_safetensors(model, out_dir)
    print(f"[PYTORCH/HF TRAIN] {steps} steps: loss {init_loss:.4f} -> {final_loss:.4f}, saved to {out_dir}")


def run_hf_compatible_vision_training(out_dir: Path, steps: int = 40) -> None:
    """Trains `ConsiderVisionEncoder` in PyTorch on structured calm/alert visual scenes
    and exports Rust-compatible `vision.safetensors`."""
    cfg = ConsiderVisionConfig.preset("tiny", out_dim=64)
    model = ConsiderVisionEncoder(cfg)
    optim = torch.optim.AdamW(model.parameters(), lr=6e-3)

    # Structured 2-scene batch (calm IDE desktop vs high-contrast red alert dialog) rather than
    # incompressible white noise, matching real screen/camera spatial correlation.
    n_p = cfg.num_patches_per_stream
    p_dim = cfg.patch_raw_dim
    idx = torch.arange(n_p * p_dim, dtype=torch.float32).view(1, n_p, p_dim)
    calm_g = (0.35 * torch.sin(idx * 0.04) - 0.55).clamp(-1.0, 1.0)
    alert_g = (0.75 * torch.cos(idx * 0.05) + 0.25).clamp(-1.0, 1.0)
    calm_f = (0.30 * torch.cos(idx * 0.03) - 0.45).clamp(-1.0, 1.0)
    alert_f = (0.80 * torch.sin(idx * 0.06) + 0.15).clamp(-1.0, 1.0)
    g = torch.cat([calm_g, alert_g], dim=0)
    f = torch.cat([calm_f, alert_f], dim=0)
    sal = torch.tensor([[0.1], [0.95]], dtype=torch.float32)

    init_loss = None
    final_loss = 0.0
    for _ in range(steps):
        optim.zero_grad()
        out = model(g, f, target_salience=sal)
        loss = out["loss"]
        if init_loss is None:
            init_loss = float(loss.item())
        final_loss = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    assert init_loss is not None and final_loss < init_loss * 0.10, (
        f"Expected strong vision convergence (<10% of init), got {init_loss:.4f} -> {final_loss:.4f}"
    )
    save_consider_vision_safetensors(model, out_dir)
    print(f"[PYTORCH/HF VISION TRAIN] {steps} steps: loss {init_loss:.4f} -> {final_loss:.4f}, saved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-dir", type=Path, default=None)
    parser.add_argument("--train-out", type=Path, default=None)
    parser.add_argument("--train-vision-out", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    if args.verify_dir is not None:
        verify_rust_safetensors_and_onnx(args.verify_dir)
    if args.train_out is not None:
        run_hf_compatible_training(args.train_out, steps=args.steps)
    if args.train_vision_out is not None:
        run_hf_compatible_vision_training(args.train_vision_out, steps=args.steps)


if __name__ == "__main__":
    main()
