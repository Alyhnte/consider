#!/usr/bin/env python3
"""Native EleutherAI `lm-eval-harness` Runner for `consider` (`ConsiderForOmniLM` + `morphbpe-v2`).

Runs official EleutherAI `lm-eval-harness` tasks (`arc_easy`, `arc_challenge`, `piqa`,
`winogrande`, `hellaswag`, `sciq`, `boolq`, `openbookqa`, etc.) directly on GPU with
length-sorted right-padded BF16 batching (~15-60s for full standard suites on RX 7900 XTX)
using exact `PyMorphBpeTokenizer` (`morphbpe-v2`) tokenization and zero HF Hub downloads.

Usage:
    python integrations/pytorch/run_lm_eval_consider.py \\
        --ckpt /root/consider_runs_wsl/local500m/stage4_v10_final_rlvr_v4 \\
        --tokenizer /root/consider_data/tokenizer_sd.json \\
        --tasks arc_easy,arc_challenge,piqa,winogrande,hellaswag,sciq \\
        --batch-size 64 \\
        --out-json /mnt/b/consider_runs_mini/ablation/lm_eval_stage4v4.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consider_hf import load_consider_lm_safetensors  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from lm_eval import evaluator  # noqa: E402
from lm_eval.api.model import LM  # noqa: E402


class ConsiderEvalLM(LM):
    """Exact EleutherAI `lm-eval` adapter for `ConsiderForOmniLM` with `PyMorphBpeTokenizer`."""

    def __init__(
        self,
        ckpt_dir: Path,
        tokenizer_path: Path,
        *,
        batch_size: int = 64,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self._device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.use_bf16 = self._device.type == "cuda"
        self._batch_size = max(1, int(batch_size))
        self.tok = PyMorphBpeTokenizer(tokenizer_path)
        self.model = load_consider_lm_safetensors(ckpt_dir).to(self._device).eval()
        self.max_len = int(self.model.config.max_seq_len)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def eot_token_id(self) -> int:
        return int(self.tok.EOS)

    @property
    def max_length(self) -> int:
        return self.max_len

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def tokenizer_name(self) -> str:
        return "morphbpe-v2"

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Matches EleutherAI HFLM._encode_pair space-boundary handling exactly."""
        if not context:
            ctx_ids = [self.tok.BOS]
            cont_ids = self.tok.encode(continuation)
            return ctx_ids, cont_ids

        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = [self.tok.BOS] + self.tok.encode(context + continuation)
        ctx_enc = [self.tok.BOS] + self.tok.encode(context)
        ctx_len = len(ctx_enc)
        cont_ids = whole_enc[ctx_len:]
        if not cont_ids:
            cont_ids = self.tok.encode(continuation) or [self.tok.EOS]
            return ctx_enc, cont_ids
        return whole_enc[:ctx_len], cont_ids

    @torch.no_grad()
    def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        encoded: list[tuple[int, list[int], list[int]]] = []
        for idx, req in enumerate(requests):
            ctx_s, cont_s = req.args
            ctx_ids, cont_ids = self._encode_pair(ctx_s, cont_s)
            if len(cont_ids) >= self.max_len:
                cont_ids = cont_ids[-(self.max_len - 1) :]
                ctx_ids = [self.tok.BOS]
            elif len(ctx_ids) + len(cont_ids) > self.max_len:
                keep_ctx = self.max_len - len(cont_ids)
                ctx_ids = [self.tok.BOS] + ctx_ids[-(keep_ctx - 1) :] if keep_ctx > 1 else [self.tok.BOS]
            encoded.append((idx, ctx_ids, cont_ids))

        # Sort descending by total length to eliminate padding waste across batches
        encoded.sort(key=lambda x: len(x[1]) + len(x[2]), reverse=True)
        results: list[tuple[float, bool]] = [(0.0, False)] * len(requests)

        bs = self._batch_size
        for start in range(0, len(encoded), bs):
            chunk = encoded[start : start + bs]
            max_t = max(len(c) + len(k) for _, c, k in chunk)
            # Causal input is full[:-1], targets are full[1:]
            inp_len = max_t - 1
            inp = torch.zeros((len(chunk), inp_len), dtype=torch.long, device=self._device)
            for bi, (_, ctx_ids, cont_ids) in enumerate(chunk):
                full = ctx_ids + cont_ids
                inp[bi, : len(full) - 1] = torch.tensor(full[:-1], dtype=torch.long, device=self._device)

            with torch.amp.autocast(self._device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                logits = self.model(input_ids=inp, compute_audio=False)["logits"]

            for bi, (orig_idx, ctx_ids, cont_ids) in enumerate(chunk):
                c_len = len(ctx_ids)
                k_len = len(cont_ids)
                sl = logits[bi, c_len - 1 : c_len - 1 + k_len, :].float()
                lp = F.log_softmax(sl, dim=-1)
                tgt = torch.tensor(cont_ids, dtype=torch.long, device=self._device)
                ll = float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
                is_greedy = bool((sl.argmax(dim=-1) == tgt).all().item())
                results[orig_idx] = (ll, is_greedy)

        return results

    @torch.no_grad()
    def loglikelihood_rolling(self, requests: list[Any], disable_tqdm: bool = False) -> list[float]:
        out: list[float] = []
        stride = max(1, self.max_len - 1)
        for req in requests:
            (text,) = req.args
            ids = [self.tok.BOS] + self.tok.encode(text)
            total_ll = 0.0
            for pos in range(0, len(ids) - 1, stride):
                win = ids[pos : pos + self.max_len]
                if len(win) < 2:
                    break
                inp = torch.tensor([win[:-1]], dtype=torch.long, device=self._device)
                tgt = torch.tensor(win[1:], dtype=torch.long, device=self._device)
                with torch.amp.autocast(self._device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    lg = self.model(input_ids=inp, compute_audio=False)["logits"][0].float()
                lp = F.log_softmax(lg, dim=-1)
                total_ll += float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
            out.append(total_ll)
        return out

    @torch.no_grad()
    def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
        outs: list[str] = []
        for req in requests:
            ctx_s, gen_kw = req.args
            until = gen_kw.get("until") or []
            if isinstance(until, str):
                until = [until]
            max_new = int(gen_kw.get("max_gen_toks", self.max_gen_toks))
            ids = [self.tok.BOS] + self.tok.encode(ctx_s)
            if len(ids) + max_new > self.max_len:
                ids = [self.tok.BOS] + ids[-(self.max_len - max_new - 1) :]
            p_t = torch.tensor([ids], dtype=torch.long, device=self._device)
            with torch.amp.autocast(self._device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                o = self.model(input_ids=p_t, use_cache=True, compute_audio=False)
            pkv = o["past_key_values"]
            nxt = int(o["logits"][0, -1, :].argmax().item())
            gen: list[int] = []
            for _ in range(max_new):
                if nxt == self.tok.EOS:
                    break
                gen.append(nxt)
                if until:
                    txt_cur = self.tok.decode(gen, stop_at_eos=True)
                    if any(u in txt_cur for u in until):
                        break
                t_step = torch.tensor([[nxt]], dtype=torch.long, device=self._device)
                with torch.amp.autocast(self._device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    o = self.model(input_ids=t_step, past_key_values=pkv, use_cache=True, compute_audio=False)
                pkv = o["past_key_values"]
                nxt = int(o["logits"][0, -1, :].argmax().item())
            txt = self.tok.decode(gen, stop_at_eos=True)
            for u in until:
                if u in txt:
                    txt = txt.split(u, 1)[0]
            outs.append(txt)
        return outs


def main() -> None:
    ap = argparse.ArgumentParser(description="Run official EleutherAI lm-eval-harness on ConsiderForOmniLM")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--tasks", type=str, default="arc_easy,arc_challenge,piqa,winogrande,hellaswag,sciq")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="Optional per-task limit (0 = FULL official benchmark)")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    lm = ConsiderEvalLM(args.ckpt, args.tokenizer, batch_size=args.batch_size)
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"[lm_eval_consider] Evaluating `{args.ckpt}` on {task_list} (bs={args.batch_size}, limit={args.limit or 'FULL'})...", flush=True)

    res = evaluator.simple_evaluate(
        model=lm,
        tasks=task_list,
        limit=(args.limit if args.limit > 0 else None),
        batch_size=args.batch_size,
        log_samples=False,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    clean_metrics: dict[str, Any] = {}
    for t_name, m_dict in sorted((res.get("results") or {}).items()):
        out_m: dict[str, Any] = {}
        for k, v in m_dict.items():
            if k in ("alias", "name"):
                continue
            if k == "sample_len":
                out_m[k] = int(v)
            elif isinstance(v, (int, float)):
                out_m[k] = round(float(v) * 100.0, 2)
            else:
                out_m[k] = v
        clean_metrics[t_name] = out_m

    summary = {
        "checkpoint": str(args.ckpt),
        "tokenizer": str(args.tokenizer),
        "tasks": task_list,
        "limit": args.limit if args.limit > 0 else "FULL",
        "elapsed_sec": elapsed,
        "results_pct": clean_metrics,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[lm_eval_consider] COMPLETE in {elapsed}s -> {args.out_json}", flush=True)
    print(json.dumps(clean_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
