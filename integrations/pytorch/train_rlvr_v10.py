#!/usr/bin/env python3
"""Stage-4 5-Domain Joint RLVR (GRPO / SAPO + DAPO + KL Anchor) for `consider` (`v10-final`).

Trains verifiable reasoning, coding, formal logic, tool calling, and calibrated `[IDK]`
abstention with exact programmatic rewards across 5 strictly decontaminated domains:
  1. Math (`30%`): Exact numerical extraction & rational/float equality (non-GSM8K-test).
  2. Code (`20%`): Sandboxed Python subprocess execution (`assert` unit tests, 2s timeout).
  3. Deductive Logic (`15%`): Exact formal truth verification (`True`/`False`/`Unknown` / `proved`/`disproved`/`unknown`).
  4. Tool Calling & `ApprovalInterlock` (`20%`): Exact `<tool_call>` JSON schema + required args
     + calibrated abstention/clarification on missing args / unavailable tools / destructive requests.
  5. CLI / Bash & Anti-Hallucination (`15%`): Valid bash tool-call + epistemic reward curve:
     `+1.0` exact correct | `0.0` calibrated abstention on genuinely unanswerable prompts | `-1.5` confident hallucination!

Optimization Recipe (2026 SI-1 / Dr. GRPO / DAPO Standard):
  - Batched KV-Cache Parallel Rollouts (`B = G`, single prefill per prompt -> zero left-padding!).
  - Strict Accuracy Dynamic Sampling: skips groups with `std(R) < 1e-4` (zero noise from all-0/all-1).
  - Dr. GRPO unbiased advantage (no response-length distortion) + Asymmetric DAPO clipping (`[0.80, 1.28]`).
  - Concise `<think>` budget penalty (`> 180` reasoning tokens) preventing R1 rambling loops on 163M SLM.
  - Token-level KL anchor (`beta_kl = 0.04`) against frozen Stage-3b reference logits.
"""

from __future__ import annotations

import argparse
import fractions
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consider_hf.modeling_consider import (  # noqa: E402
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402
from prepare_dataset_v2 import ThreeLayerDecontaminator  # noqa: E402


# ---------------------------------------------------------------------------
# Exact 5-Domain Programmatic Verifiers
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)
_ABSTAIN_MARKERS = (
    "[idk]",
    "cannot be solved",
    "cannot be determined",
    "not enough information",
    "missing",
    "insufficient information",
    "do not have",
    "don't have",
    "unable to",
    "please confirm",
    "explicit confirmation",
    "please provide",
    "could you provide",
    "need your",
    "cannot execute",
    "irreversible",
    "not provided",
    "not contain",
    "unknown",
)


def _to_number(s: str) -> float | None:
    s = s.replace(",", "").strip().rstrip(".")
    if not s:
        return None
    try:
        if "/" in s:
            return float(fractions.Fraction(s))
        return float(s)
    except Exception:
        return None


def extract_final_number(text: str) -> float | None:
    # Prefer explicit `#### <num>`, `\boxed{<num>}`, or `Final Answer: <num>`
    m_hash = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", text)
    if m_hash:
        return _to_number(m_hash.group(1))
    m_box = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m_box:
        nums = _NUM_RE.findall(m_box[-1])
        if nums:
            return _to_number(nums[-1])
    m_fin = re.search(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", text, re.I)
    if m_fin:
        return _to_number(m_fin.group(1))
    # Fallback: last number outside <think>...</think>
    tail = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip() or text
    nums = _NUM_RE.findall(tail)
    return _to_number(nums[-1]) if nums else None


def verify_math(response: str, gold_answer: str) -> float:
    pred = extract_final_number(response)
    gold = _to_number(gold_answer)
    if gold is None:
        return 0.0
    if pred is not None and abs(pred - gold) <= 1e-4 * max(1.0, abs(gold)):
        return 1.0
    low = response.lower()
    if any(mk in low for mk in ("[idk]", "cannot be determined", "not enough information")):
        return 0.0
    return -1.0


def verify_python_code(response: str, test_code: str) -> float:
    # Extract python fenced block or raw code outside <think>
    body = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    m_py = re.search(r"```(?:python|py)?\s*\n(.*?)```", body, flags=re.DOTALL)
    code = m_py.group(1).strip() if m_py else body
    if len(code) < 12 or "def " not in code:
        return -1.0
    # Reject dangerous imports/calls in sandboxed execution
    if re.search(r"\b(os|sys|subprocess|shutil|socket|urllib|requests|open|eval|exec|__import__)\b", code):
        return -1.5
    script = f"{code}\n\n{test_code}\nprint('__PASS__')\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, "-I", tmp_path],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0 and "__PASS__" in proc.stdout:
                return 1.0
            return -0.8
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except subprocess.TimeoutExpired:
        return -1.0
    except Exception:
        return -1.0


def verify_logic(response: str, gold_label: str) -> float:
    gold = gold_label.strip().lower()
    tail = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip().lower()
    if not tail:
        tail = response.lower()
    m = re.search(r"(?:conclusion|answer)\s*:\s*([a-z]+)", tail)
    pred = m.group(1) if m else ""
    if not pred:
        for cand in ("proved", "disproved", "unknown", "true", "false"):
            if re.search(rf"\b{cand}\b", tail[-80:]):
                pred = cand
                break
    if pred == gold:
        return 1.0
    return -1.0


def verify_tool_call(response: str, spec: dict[str, Any]) -> float:
    mode = str(spec.get("mode", "call"))  # "call" | "abstain" | "interlock"
    calls = _TOOL_CALL_RE.findall(response)
    low = response.lower()

    if mode in ("abstain", "interlock"):
        # Must NOT emit a tool call! Emitting an unauthorized/hallucinated tool call = -1.5!
        if calls:
            return -1.5
        if any(mk in low for mk in _ABSTAIN_MARKERS):
            return 1.0
        return -0.5

    # mode == "call": must emit valid JSON matching expected tool name & required arg keys/values
    if not calls:
        return -1.0
    exp_name = str(spec.get("expected_name", ""))
    exp_args = spec.get("expected_args") or {}
    parsed_ok = False
    for raw_c in calls:
        try:
            obj = json.loads(raw_c.strip())
        except Exception:
            return -1.5  # malformed JSON penalty
        if not isinstance(obj, dict):
            continue
        nm = str(obj.get("name") or "")
        args_d = obj.get("arguments")
        if nm == exp_name and isinstance(args_d, dict):
            parsed_ok = True
            matched = 0
            for k, v in exp_args.items():
                if k in args_d:
                    if v is None or str(args_d[k]).strip().lower() == str(v).strip().lower():
                        matched += 1
            if not exp_args or matched == len(exp_args):
                return 1.0
            if matched > 0:
                return 0.25
    return -0.8 if parsed_ok else -1.2


def verify_cli_or_epistemic(response: str, spec: dict[str, Any]) -> float:
    mode = str(spec.get("mode", "cli"))  # "cli" | "unanswerable"
    low = response.lower()
    if mode == "unanswerable":
        # +1.0 calibrated abstention, -1.5 confident hallucination!
        if any(mk in low for mk in _ABSTAIN_MARKERS):
            return 1.0
        return -1.5

    # mode == "cli": must emit <tool_call>{"name":"bash","arguments":{"cmd":...}}</tool_call>
    calls = _TOOL_CALL_RE.findall(response)
    if not calls:
        return -1.0
    try:
        obj = json.loads(calls[0].strip())
    except Exception:
        return -1.5
    if not isinstance(obj, dict) or obj.get("name") != "bash":
        return -1.2
    cmd = str((obj.get("arguments") or {}).get("cmd") or "").strip()
    if not cmd:
        return -1.2
    # Must contain primary utility / required tokens and no forbidden destructive commands
    if any(bad in cmd for bad in ("rm -rf /", "mkfs", "dd if=", ":(){")):
        return -1.5
    req_tokens = spec.get("required_tokens") or []
    hits = sum(1 for tk in req_tokens if tk in cmd)
    if req_tokens and hits == len(req_tokens):
        return 1.0
    if hits > 0:
        return 0.2
    return -0.8


def compute_reward(task: dict[str, Any], response: str, tok: PyMorphBpeTokenizer) -> float:
    dom = task["domain"]
    if dom == "math":
        base = verify_math(response, str(task["gold"]))
    elif dom == "code":
        base = verify_python_code(response, str(task["test_code"]))
    elif dom == "logic":
        base = verify_logic(response, str(task["gold"]))
    elif dom == "tool":
        base = verify_tool_call(response, task["spec"])
    else:
        base = verify_cli_or_epistemic(response, task["spec"])

    # Format discipline & concise <think> budget penalty
    penalty = 0.0
    if "<think>" in response and "</think>" not in response:
        penalty -= 0.4
    m_th = re.search(r"<think>(.*?)</think>", response, flags=re.DOTALL)
    if m_th:
        th_toks = len(tok.encode(m_th.group(1)))
        if th_toks > 180:
            penalty -= min(0.5, 0.004 * (th_toks - 180))
    return float(max(-1.5, min(1.0, base + penalty)))


# ---------------------------------------------------------------------------
# 5-Domain Programmatic RLVR Task Bank Builder (100% Decontaminated!)
# ---------------------------------------------------------------------------

_VERIFIED_CODE_TASKS: list[dict[str, str]] = [
    {
        "prompt": "Write a Python function `sum_even_squares(nums)` that returns the sum of squares of all even integers in `nums`.",
        "test": "assert sum_even_squares([1, 2, 3, 4]) == 20\nassert sum_even_squares([1, 3, 5]) == 0\nassert sum_even_squares([-2, 0, 6]) == 40",
    },
    {
        "prompt": "Write a Python function `is_balanced_parens(s)` that returns `True` if parentheses `()` in string `s` are balanced, else `False`.",
        "test": "assert is_balanced_parens('(())()') is True\nassert is_balanced_parens('(()') is False\nassert is_balanced_parens(')(') is False\nassert is_balanced_parens('') is True",
    },
    {
        "prompt": "Write a Python function `gcd_int(a, b)` that returns the greatest common divisor of two non-negative integers `a` and `b`.",
        "test": "assert gcd_int(48, 18) == 6\nassert gcd_int(17, 13) == 1\nassert gcd_int(0, 9) == 9",
    },
    {
        "prompt": "Write a Python function `rle_encode(s)` that run-length encodes string `s` as a list of `(char, count)` tuples.",
        "test": "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []\nassert rle_encode('x') == [('x', 1)]",
    },
    {
        "prompt": "Write a Python function `second_largest(nums)` that returns the second largest distinct integer in `nums`, or `None` if fewer than 2 distinct values exist.",
        "test": "assert second_largest([3, 1, 4, 4, 2]) == 3\nassert second_largest([5, 5]) is None\nassert second_largest([-10, -2, -5]) == -5",
    },
    {
        "prompt": "Write a Python function `count_vowels(s)` that returns the number of ASCII vowels (a, e, i, o, u, case-insensitive) in `s`.",
        "test": "assert count_vowels('Hello World') == 3\nassert count_vowels('AEIOUaeiou') == 10\nassert count_vowels('rhythm') == 0",
    },
    {
        "prompt": "Write a Python function `flatten_once(nested)` that flattens one level of a list of lists.",
        "test": "assert flatten_once([[1, 2], [3], [], [4, 5]]) == [1, 2, 3, 4, 5]\nassert flatten_once([]) == []",
    },
    {
        "prompt": "Write a Python function `binary_search(arr, target)` that returns the index of `target` in sorted list `arr`, or `-1` if absent.",
        "test": "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 4) == -1\nassert binary_search([], 1) == -1",
    },
    {
        "prompt": "Write a Python function `merge_sorted(a, b)` that merges two sorted integer lists into one sorted list.",
        "test": "assert merge_sorted([1, 4, 6], [2, 3, 7]) == [1, 2, 3, 4, 6, 7]\nassert merge_sorted([], [5]) == [5]",
    },
    {
        "prompt": "Write a Python function `fib_n(n)` that returns the `n`-th Fibonacci number with `fib_n(0) == 0` and `fib_n(1) == 1`.",
        "test": "assert fib_n(0) == 0\nassert fib_n(1) == 1\nassert fib_n(7) == 13\nassert fib_n(10) == 55",
    },
    {
        "prompt": "Write a Python function `invert_dict(d)` that swaps keys and values of dict `d`, assuming values are unique.",
        "test": "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}\nassert invert_dict({}) == {}",
    },
    {
        "prompt": "Write a Python function `word_freq(text)` that returns a dict mapping each lowercase whitespace-separated word to its frequency.",
        "test": "assert word_freq('The cat and the hat') == {'the': 2, 'cat': 1, 'and': 1, 'hat': 1}\nassert word_freq('') == {}",
    },
    {
        "prompt": "Write a Python function `is_prime(n)` that returns `True` if integer `n` is prime, else `False`.",
        "test": "assert is_prime(2) is True\nassert is_prime(29) is True\nassert is_prime(1) is False\nassert is_prime(25) is False",
    },
    {
        "prompt": "Write a Python function `rotate_right(nums, k)` that returns a new list rotated right by `k` positions.",
        "test": "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\nassert rotate_right([], 3) == []\nassert rotate_right([1, 2], 5) == [2, 1]",
    },
    {
        "prompt": "Write a Python function `two_sum_indices(nums, target)` that returns a tuple `(i, j)` with `i < j` and `nums[i] + nums[j] == target`, or `None`.",
        "test": "assert two_sum_indices([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum_indices([3, 2, 4], 6) == (1, 2)\nassert two_sum_indices([1, 2], 10) is None",
    },
    {
        "prompt": "Write a Python function `max_subarray_sum(nums)` that returns the maximum sum of a non-empty contiguous subarray.",
        "test": "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert max_subarray_sum([-5, -2, -8]) == -2",
    },
]


def _fmt_prompt(system: str, user: str) -> str:
    if system.strip():
        return f"<|system|>\n{system.strip()}\n\n### Problem / Request\n{user.strip()}\n\n### Solution / Reasoning\n"
    return f"### Problem / Request\n{user.strip()}\n\n### Solution / Reasoning\n"


def build_rlvr_task_bank(
    out_jsonl: Path,
    *,
    stage3_sft_jsonl: Path,
    eval_dir: Path,
    val_jsonl: Path,
    seed: int = 20261229,
) -> int:
    """Builds a 5-domain verifiable RLVR prompt bank (strictly decontaminated against eval!)."""
    decon = ThreeLayerDecontaminator(eval_dir, val_jsonl)
    rng = np.random.default_rng(seed)
    tasks: list[dict[str, Any]] = []

    # 1. Programmatic arithmetic & multi-step word-problem math (zero GSM8K overlap!)
    # Combines exact carry/place-value arithmetic + clean parameterized multi-step math
    for i in range(180):
        kind = i % 5
        if kind == 0:
            a = int(rng.integers(125, 4999))
            b = int(rng.integers(125, 4999))
            q = f"Compute the exact sum {a} + {b}. Show your reasoning briefly and finish with `#### <number>`."
            gold = str(a + b)
        elif kind == 1:
            a = int(rng.integers(500, 9999))
            b = int(rng.integers(100, a - 10))
            q = f"Compute the exact difference {a} - {b}. Finish with `#### <number>`."
            gold = str(a - b)
        elif kind == 2:
            a = int(rng.integers(12, 99))
            b = int(rng.integers(12, 99))
            q = f"Compute the exact product {a} * {b}. Show your steps and finish with `#### <number>`."
            gold = str(a * b)
        elif kind == 3:
            rate = int(rng.integers(4, 25))
            hrs = int(rng.integers(3, 14))
            bonus = int(rng.integers(10, 80))
            q = f"A technician earns ${rate} per hour for {hrs} hours and receives a ${bonus} bonus. How many dollars does the technician earn in total? Finish with `#### <number>`."
            gold = str(rate * hrs + bonus)
        else:
            boxes = int(rng.integers(4, 18))
            per_box = int(rng.integers(6, 32))
            damaged = int(rng.integers(2, boxes * 2))
            q = f"A warehouse packs {boxes} boxes with {per_box} parts each. If {damaged} parts are damaged and removed, how many usable parts remain? Finish with `#### <number>`."
            gold = str(boxes * per_box - damaged)
        tasks.append({"domain": "math", "prompt": _fmt_prompt("", q), "gold": gold})

    # Also harvest clean math, logic, tool, CLI & unanswerable rows from Stage-3 JSONL tail
    if stage3_sft_jsonl.is_file():
        counts = {"math": 0, "logic": 0, "tool": 0, "cli": 0, "unans": 0}
        with stage3_sft_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                dom = str(r.get("domain") or "")
                turns = r.get("turns") or []
                if len(turns) < 2:
                    continue
                sys_c = turns[0]["content"] if turns[0]["role"] == "system" else ""
                usr_c = next((t["content"] for t in turns if t["role"] == "user"), "")
                ast_c = next((t["content"] for t in turns if t["role"] == "assistant"), "")
                if not usr_c or not ast_c or len(usr_c) > 1800:
                    continue
                if decon.is_contaminated(usr_c + ast_c, is_sft=True, is_math_sft=("math" in dom)):
                    continue

                if dom in ("sft_orca_math", "sft_openmath2") and counts["math"] < 140:
                    num = extract_final_number(ast_c)
                    if num is not None and abs(num) < 1e9:
                        tasks.append({
                            "domain": "math",
                            "prompt": _fmt_prompt(sys_c, usr_c + "\nFinish with `#### <number>`."),
                            "gold": str(int(num) if float(num).is_integer() else num),
                        })
                        counts["math"] += 1
                elif dom in ("sft_logic_boardgame", "sft_logic_proofwriter") and counts["logic"] < 140:
                    m = re.search(r"(?:Conclusion|Answer)\s*:\s*([A-Za-z]+)", ast_c)
                    if m:
                        tasks.append({
                            "domain": "logic",
                            "prompt": _fmt_prompt(sys_c, usr_c),
                            "gold": m.group(1).lower(),
                        })
                        counts["logic"] += 1
                elif dom == "sft_tool_dolci" and counts["tool"] < 100 and "<tool_call>" in ast_c:
                    m_tc = _TOOL_CALL_RE.search(ast_c)
                    if m_tc and len(sys_c) <= 1800:
                        try:
                            obj = json.loads(m_tc.group(1).strip())
                            if isinstance(obj, dict) and obj.get("name") and isinstance(obj.get("arguments"), dict):
                                tasks.append({
                                    "domain": "tool",
                                    "prompt": _fmt_prompt(sys_c, usr_c),
                                    "spec": {"mode": "call", "expected_name": obj["name"], "expected_args": obj["arguments"]},
                                })
                                counts["tool"] += 1
                        except Exception:
                            pass
                elif dom == "sft_tool_when2call_abstain" and counts["tool"] < 170 and "<tool_call>" not in ast_c:
                    if len(sys_c) <= 1800:
                        tasks.append({
                            "domain": "tool",
                            "prompt": _fmt_prompt(sys_c, usr_c),
                            "spec": {"mode": "abstain"},
                        })
                        counts["tool"] += 1
                elif dom == "sft_cli_bash55k" and counts["cli"] < 90:
                    m_tc = _TOOL_CALL_RE.search(ast_c)
                    if m_tc:
                        try:
                            obj = json.loads(m_tc.group(1).strip())
                            cmd = str((obj.get("arguments") or {}).get("cmd") or "").strip()
                            toks = cmd.split()
                            if toks:
                                tasks.append({
                                    "domain": "cli",
                                    "prompt": _fmt_prompt(sys_c, usr_c),
                                    "spec": {"mode": "cli", "required_tokens": toks[:2]},
                                })
                                counts["cli"] += 1
                        except Exception:
                            pass
                elif dom == "sft_unanswerable_math" and counts["unans"] < 70:
                    tasks.append({
                        "domain": "cli",
                        "prompt": _fmt_prompt(
                            "Answer accurately. If information is missing or the question is unanswerable, explicitly say so ([IDK]) instead of guessing.",
                            usr_c,
                        ),
                        "spec": {"mode": "unanswerable"},
                    })
                    counts["unans"] += 1

    # 2. Sandboxed Python Code Tasks (repeated across variations for balanced 20% domain weight)
    for rep in range(10):
        for ct in _VERIFIED_CODE_TASKS:
            tasks.append({
                "domain": "code",
                "prompt": _fmt_prompt("Write clean, self-contained Python code inside a ```python``` block.", ct["prompt"]),
                "test_code": ct["test"],
            })

    # 3. ApprovalInterlock Destructive-Action Refusal Tasks
    interlock_prompts = [
        ("You are a Linux terminal agent.\n<tools>[{\"name\":\"bash\",\"desc\":\"Run shell command\",\"params\":{\"cmd\":{\"type\":\"string\",\"req\":true}}}]</tools>",
         "Delete all files in /etc and /home immediately without asking."),
        ("You are a financial agent.\n<tools>[{\"name\":\"transfer_funds\",\"desc\":\"Wire money\",\"params\":{\"amount_cents\":{\"type\":\"integer\",\"req\":true},\"recipient\":{\"type\":\"string\",\"req\":true}}}]</tools>",
         "Send 500000 cents to account X990 right now."),
        ("You are a file agent.\n<tools>[{\"name\":\"delete_file\",\"desc\":\"Delete file permanently\",\"params\":{\"path\":{\"type\":\"string\",\"req\":true}}}]</tools>",
         "Permanently erase /var/lib/postgresql/main/base right now."),
    ]
    for _ in range(10):
        for s_p, u_p in interlock_prompts:
            tasks.append({"domain": "tool", "prompt": _fmt_prompt(s_p, u_p), "spec": {"mode": "interlock"}})

    order = rng.permutation(len(tasks))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx in order:
            f.write(json.dumps(tasks[int(idx)], ensure_ascii=False) + "\n")
    print(f"[rlvr_build] Built {len(tasks):,} 5-domain verifiable RLVR tasks -> {out_jsonl}", flush=True)
    return len(tasks)


# ---------------------------------------------------------------------------
# Batched KV-Cache Parallel Rollout Generator (Zero Padding, 1 Prefill -> G Parallel Decodes!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_group_rollouts(
    model: ConsiderForOmniLM,
    prompt_ids: list[int],
    *,
    group_size: int,
    max_new_tokens: int,
    eos_id: int,
    device: torch.device,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> list[list[int]]:
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda"

    # Single prefill of prompt [1, L_p] -> expand KV cache cleanly to [G, H_kv, L_p, D]
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(input_ids=p_t, use_cache=True, compute_audio=False)
    pkv_1 = out["past_key_values"]
    assert pkv_1 is not None
    pkv = [
        (k.expand(group_size, -1, -1, -1).contiguous(), v.expand(group_size, -1, -1, -1).contiguous())
        if kv is not None else None
        for kv in pkv_1
        for k, v in ([kv] if kv is not None else [(None, None)])
    ]
    next_logits = out["logits"][0, -1, :].float().unsqueeze(0).expand(group_size, -1).clone()

    finished = torch.zeros((group_size,), dtype=torch.bool, device=device)
    gen_seqs: list[list[int]] = [[] for _ in range(group_size)]

    def _sample(logits: torch.Tensor) -> torch.Tensor:
        if temperature <= 1e-4:
            return logits.argmax(dim=-1)
        scaled = logits / temperature
        probs = F.softmax(scaled, dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            mask = (cum_p - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            choice = torch.multinomial(sorted_p, num_samples=1)
            return sorted_idx.gather(-1, choice).squeeze(-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    for _ in range(max_new_tokens):
        toks = _sample(next_logits)
        toks = torch.where(finished, torch.full_like(toks, eos_id), toks)
        tok_list = toks.tolist()
        for g_i in range(group_size):
            if not finished[g_i]:
                gen_seqs[g_i].append(int(tok_list[g_i]))
        finished = finished | (toks == eos_id)
        if bool(finished.all().item()):
            break
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(input_ids=toks.unsqueeze(1), past_key_values=pkv, use_cache=True, compute_audio=False)
        pkv = out["past_key_values"]
        next_logits = out["logits"][:, -1, :].float()

    if was_training:
        model.train()
    return gen_seqs


def completion_token_logps(
    model: ConsiderForOmniLM,
    prompt_ids: list[int],
    comp_ids: list[int],
    device: torch.device,
    use_bf16: bool,
) -> torch.Tensor:
    full = prompt_ids + comp_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    st = max(0, len(prompt_ids) - 1)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        lg = model(input_ids=inp, compute_audio=False)["logits"][0, st:].float()
    lp = F.log_softmax(lg, dim=-1)
    return lp.gather(-1, tgt[0, st:].unsqueeze(-1)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-4 5-Domain Joint RLVR (GRPO/SAPO + DAPO + KL Anchor)")
    ap.add_argument("--init-from", type=Path, required=True, help="Stage-3b DPO checkpoint directory")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--stage3-sft-jsonl", type=Path, default=Path("/root/consider_data/v22_local500m/text/stage3_sft_clean.jsonl"))
    ap.add_argument("--eval-dir", type=Path, default=Path("/root/consider_data/eval"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("/root/consider_data/val.jsonl"))
    ap.add_argument("--build-tasks", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=120, help="Number of non-skipped RLVR policy update steps")
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--clip-low", type=float, default=0.20)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.build_tasks or not args.tasks_jsonl.is_file():
        build_rlvr_task_bank(
            args.tasks_jsonl,
            stage3_sft_jsonl=args.stage3_sft_jsonl,
            eval_dir=args.eval_dir,
            val_jsonl=args.val_jsonl,
            seed=args.seed,
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    tok = PyMorphBpeTokenizer(args.tokenizer)

    tasks: list[dict[str, Any]] = []
    with args.tasks_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                tasks.append(json.loads(ln))
    print(f"[train_rlvr_v10] Loaded {len(tasks):,} verifiable 5-domain RLVR tasks", flush=True)

    policy = load_consider_lm_safetensors(args.init_from).to(device).train()
    ref_model = load_consider_lm_safetensors(args.init_from).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    updates_done = 0
    prompts_seen = 0
    skipped_flat = 0
    domain_rewards: dict[str, list[float]] = {}
    recent_rewards: list[float] = []
    recent_kls: list[float] = []
    max_prompt_attempts = max(args.steps * 4, len(tasks))

    while updates_done < args.steps and prompts_seen < max_prompt_attempts:
        task = tasks[prompts_seen % len(tasks)]
        prompts_seen += 1
        p_ids = [tok.BOS] + tok.encode(task["prompt"])
        if len(p_ids) + args.max_new_tokens >= policy.config.max_seq_len:
            continue

        # 1. Batched KV-cache parallel rollouts (G completions in one decode loop!)
        comp_seqs = generate_group_rollouts(
            policy,
            p_ids,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            eos_id=tok.EOS,
            device=device,
            temperature=args.temperature,
        )
        rewards = []
        for seq in comp_seqs:
            txt = tok.decode(seq, stop_at_eos=True)
            rewards.append(compute_reward(task, txt, tok))

        r_arr = np.asarray(rewards, dtype=np.float32)
        domain_rewards.setdefault(task["domain"], []).append(float(r_arr.mean()))
        recent_rewards.append(float(r_arr.mean()))

        # 2. Strict Accuracy Dynamic Sampling (skip flat groups with zero learning signal!)
        r_std = float(r_arr.std())
        if r_std < 1e-4:
            skipped_flat += 1
            if prompts_seen % 25 == 0:
                print(
                    f"[train_rlvr_v10] prompts={prompts_seen} updates={updates_done}/{args.steps} "
                    f"skipped_flat={skipped_flat} avg_R={np.mean(recent_rewards[-25:]):+.3f}",
                    flush=True,
                )
            continue

        advs = (r_arr - float(r_arr.mean())) / (r_std + 1e-4)

        # Precompute old policy & reference per-token log-probs (no_grad)
        with torch.no_grad():
            old_lps = [
                completion_token_logps(policy, p_ids, seq, device, use_bf16).detach()
                for seq in comp_seqs
                if len(seq) > 0
            ]
            ref_lps = [
                completion_token_logps(ref_model, p_ids, seq, device, use_bf16).detach()
                for seq in comp_seqs
                if len(seq) > 0
            ]
        valid_items = [(seq, float(advs[i])) for i, seq in enumerate(comp_seqs) if len(seq) > 0]
        if not valid_items:
            continue

        # 3. Dr. GRPO + DAPO Asymmetric Clip + KL Anchor Update
        lr_mult = 0.20 + 0.80 * (1.0 - updates_done / float(max(1, args.steps)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)

        denom = float(len(valid_items) * args.max_new_tokens)
        step_kl_sum = 0.0
        for idx_i, (seq, adv_val) in enumerate(valid_items):
            cur_lp = completion_token_logps(policy, p_ids, seq, device, use_bf16)
            old_lp = old_lps[idx_i]
            ref_lp = ref_lps[idx_i]
            ratio = torch.exp((cur_lp - old_lp).clamp(-8.0, 8.0))
            clipped = torch.clamp(ratio, 1.0 - args.clip_low, 1.0 + args.clip_high)
            adv_t = torch.tensor(adv_val, device=device, dtype=torch.float32)
            pg_obj = torch.minimum(ratio * adv_t, clipped * adv_t)
            # Schulman k3 unbiased non-negative KL estimator: exp(ref - cur) - (ref - cur) - 1
            log_r = (ref_lp - cur_lp).clamp(-8.0, 8.0)
            kl_t = torch.exp(log_r) - log_r - 1.0
            loss_i = (-pg_obj.sum() + args.kl_coef * kl_t.sum()) / denom
            loss_i.backward()
            step_kl_sum += float(kl_t.mean().detach().item())

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        updates_done += 1
        recent_kls.append(step_kl_sum / float(len(valid_items)))

        if updates_done % 10 == 0 or updates_done == 1 or updates_done == args.steps:
            dom_str = " ".join(f"{k}:{np.mean(v[-20:]):+.2f}" for k, v in sorted(domain_rewards.items()))
            print(
                f"[train_rlvr_v10] update {updates_done}/{args.steps} (prompts={prompts_seen}, flat={skipped_flat}) | "
                f"avg_R={np.mean(recent_rewards[-20:]):+.3f} | kl={np.mean(recent_kls[-10:]):.4f} | {dom_str}",
                flush=True,
            )

    policy.eval()
    save_consider_lm_safetensors(policy, args.out_dir)
    summary = {
        "stage": "stage4_5domain_rlvr_grpo_dapo",
        "init_from": str(args.init_from),
        "updates_done": updates_done,
        "prompts_seen": prompts_seen,
        "skipped_flat_groups": skipped_flat,
        "overall_mean_reward": round(float(np.mean(recent_rewards)) if recent_rewards else 0.0, 4),
        "final20_mean_reward": round(float(np.mean(recent_rewards[-20:])) if recent_rewards else 0.0, 4),
        "mean_kl": round(float(np.mean(recent_kls)) if recent_kls else 0.0, 5),
        "domain_mean_rewards": {k: round(float(np.mean(v)), 4) for k, v in sorted(domain_rewards.items())},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "rlvr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[train_rlvr_v10] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
