"""Rebuilds lightweight (~15 MB) strictly unseen held-out `val.jsonl` + isolated `eval/*.jsonl`
in `B:\\consider_data_1b` without re-downloading the 1B training corpus.

Zero overlap with `stage1.tokbin`: streams from high-index shards (never touched during initial
400K-doc stage1 creation) + official isolated test splits for GSM8K, HumanEval, BBH, ARC-C, MMLU-Pro.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi


def pick_last_parquet(repo_id: str, prefix: str) -> str:
    api = HfApi()
    files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet")]
    files.sort()
    if not files:
        raise RuntimeError(f"No parquet files under {repo_id}/{prefix}")
    return f"hf://datasets/{repo_id}/{files[-1]}"


def build_val_jsonl(out_path: Path, target_docs: int = 2400) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    specs = [
        ("HuggingFaceFW/fineweb-edu", "sample/10BT/", "text", 1200),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/", "text", 600),
        ("HuggingFaceTB/finemath", "finemath-4plus/", "text", 600),
    ]
    docs: list[dict[str, str]] = []
    for repo_id, prefix, col, quota in specs:
        uri = pick_last_parquet(repo_id, prefix)
        print(f"[val] Streaming {quota} strictly-unseen tail docs from {uri} ...")
        ds = load_dataset("parquet", data_files=uri, split="train", streaming=True)
        got = 0
        for row in ds:
            if got >= quota:
                break
            txt = str(row.get(col, "")).strip()
            if len(txt) < 300:
                continue
            if len(txt) > 8000:
                txt = txt[:8000]
            docs.append({"text": txt, "source": f"tail/{repo_id}"})
            got += 1
        print(f"  -> collected {got}/{quota}")

    rng = random.Random(20261229)
    rng.shuffle(docs)
    docs = docs[:target_docs]
    with out_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[val] Wrote {len(docs)} unseen docs -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return len(docs)


def build_eval_benchmarks(eval_dir: Path, max_per_bench: int = 250) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, str, str | None, str]] = [
        ("gsm8k_test.jsonl", "openai/gsm8k", "main", "test"),
        ("humaneval.jsonl", "openai/openai_humaneval", None, "test"),
        ("bbh.jsonl", "lukaemon/bbh", "logical_deduction_five_objects", "test"),
        ("arc_challenge.jsonl", "allenai/ai2_arc", "ARC-Challenge", "test"),
        ("mmlu_pro.jsonl", "TIGER-Lab/MMLU-Pro", None, "test"),
    ]
    for fname, repo_id, cfg, split in specs:
        out_p = eval_dir / fname
        print(f"[eval] Downloading {repo_id} ({cfg}/{split}) -> {fname} ...")
        ds = load_dataset(repo_id, cfg, split=split, streaming=True)
        rows: list[dict[str, Any]] = []
        for row in ds:
            if len(rows) >= max_per_bench:
                break
            rows.append({k: v for k, v in row.items() if isinstance(v, (str, int, float, bool, list, dict))})
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  -> wrote {len(rows)} rows ({out_p.stat().st_size / 1e3:.1f} KB)")


def main() -> None:
    root = Path(r"B:\consider_data_1b")
    build_val_jsonl(root / "text" / "val.jsonl", target_docs=2400)
    build_eval_benchmarks(root / "eval", max_per_bench=250)
    print("[DONE] Lightweight unseen val + eval rebuilt successfully!")


if __name__ == "__main__":
    main()
