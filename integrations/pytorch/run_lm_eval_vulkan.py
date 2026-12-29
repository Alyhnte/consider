#!/usr/bin/env python3
"""Standard EleutherAI `lm-eval-harness` Bridge for `consider` via Vulkan BF16 `llama-server`.

Leverages the native `consider` single-digit `morphbpe-v2` tokenizer built into
`B:\\llama.cpp-consider\\build-vk\\bin\\llama-server.exe` so `consider` checkpoints can be
benchmarked apples-to-apples against SmolLM2/3, Qwen3, Gemma-4, and SI-1 on standard suites
(`arc_easy`, `arc_challenge`, `hellaswag`, `piqa`, `winogrande`, `sciq`, `gsm8k`).

Usage:
    python integrations/pytorch/run_lm_eval_vulkan.py \\
        --gguf B:\\consider_runs_mini\\gguf_local500m\\consider_v10_local500m_stage4_rlvr_v3_bf16_mtp.gguf \\
        --tasks arc_challenge,hellaswag,piqa,winogrande,sciq \\
        --out-dir B:\\consider_runs_mini\\ablation\\lm_eval_stage4v3
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def wait_server(url: str, proc: subprocess.Popen[str], timeout_s: float = 45.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}/health")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run EleutherAI lm-eval-harness against Vulkan BF16 consider llama-server")
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--server-bin", type=Path, default=Path(r"B:\llama.cpp-consider\build-vk\bin\llama-server.exe"))
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--tasks", type=str, default="arc_easy,arc_challenge,piqa,winogrande,hellaswag,sciq")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-task sample cap (0 = full standard suite)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    lm_eval_bin = shutil.which("lm_eval")
    if lm_eval_bin is None:
        raise SystemExit(
            "EleutherAI `lm_eval` not installed in this Python env. Install once with:\n"
            "  pip install 'lm-eval[api]'"
        )

    url = f"http://127.0.0.1:{args.port}"
    srv_cmd = [
        str(args.server_bin),
        "-m", str(args.gguf),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-ngl", "99",
        "-np", str(args.slots),
        "-c", str(args.slots * 2048),
        "-fa", "off",
    ]
    print(f"[lm_eval_vk] Starting Vulkan BF16 llama-server: {' '.join(srv_cmd)}", flush=True)
    proc = subprocess.Popen(srv_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
    try:
        wait_server(url, proc)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        model_args = (
            f"model={args.gguf.stem},"
            f"base_url={url}/v1/completions,"
            f"num_concurrent={args.slots},"
            f"tokenized_requests=False,"
            f"max_retries=3"
        )
        cmd = [
            lm_eval_bin,
            "--model", "local-completions",
            "--model_args", model_args,
            "--tasks", args.tasks,
            "--output_path", str(args.out_dir),
            "--log_samples",
        ]
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        print(f"[lm_eval_vk] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
