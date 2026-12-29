#!/usr/bin/env python3
"""Zero-quantization exporter: Pure-Rust / PyTorch `consider v10-final` -> ROCm/ATOM HF format.

Converts Burn `[in_features, out_features]` linear weights into standard PyTorch/ATOM
`[out_features, in_features]` SafeTensors (`F32`, `BF16`, or `F16` — NEVER Q8/Q4),
writes HF-compatible `config.json` with `architectures: ["ConsiderV10ForCausalLM"]`,
and copies `tokenizer.json` if present.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file, save_file


def _to_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dtype).contiguous()


def _t_linear(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Transpose Burn `[in, out]` weight -> PyTorch/ATOM `[out, in]` weight."""
    return t.transpose(0, 1).to(dtype=dtype).contiguous()


def export_consider_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    dtype_str: str = "bf16",
    tokenizer_path: Path | None = None,
) -> dict:
    dtype_map = {
        "fp32": torch.float32,
        "f32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "f16": torch.float16,
    }
    if dtype_str.lower() not in dtype_map:
        raise ValueError(f"Unsupported precision `{dtype_str}` (allowed: f32, bf16, f16; NO Q8/Q4)")
    target_dtype = dtype_map[dtype_str.lower()]

    cfg_path = src_dir / "config.json"
    st_path = src_dir / "model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"Expected config.json and model.safetensors inside {src_dir}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_tensors = load_file(str(st_path))

    num_layers = int(raw_cfg.get("num_layers", raw_cfg.get("num_hidden_layers")))
    d_model = int(raw_cfg.get("d_model", raw_cfg.get("hidden_size")))
    num_heads = int(raw_cfg.get("num_heads", raw_cfg.get("num_attention_heads")))
    num_kv_heads = int(raw_cfg.get("num_kv_heads", raw_cfg.get("num_key_value_heads")))
    ffn_dim = int(raw_cfg.get("ffn_dim", raw_cfg.get("intermediate_size")))
    vocab_size = int(raw_cfg.get("vocab_size", 32768))
    max_seq_len = int(raw_cfg.get("max_seq_len", raw_cfg.get("max_position_embeddings", 2048)))
    rope_theta = float(raw_cfg.get("rope_theta", 500_000.0))
    rope_theta_local = float(raw_cfg.get("rope_theta_local", 10_000.0))

    out: Dict[str, torch.Tensor] = {}

    # 1. Tied word embeddings
    out["model.embed_tokens.weight"] = _to_dtype(raw_tensors["text_embed.weight"], target_dtype)

    # 2. Transformer blocks
    for l in range(num_layers):
        sp = f"blocks.{l}"
        dp = f"model.layers.{l}"

        out[f"{dp}.input_layernorm.weight"] = _to_dtype(raw_tensors[f"{sp}.norm1.gamma"], target_dtype)
        out[f"{dp}.self_attn.q_proj.weight"] = _t_linear(raw_tensors[f"{sp}.w_q.weight"], target_dtype)
        out[f"{dp}.self_attn.k_proj.weight"] = _t_linear(raw_tensors[f"{sp}.w_k.weight"], target_dtype)
        out[f"{dp}.self_attn.v_proj.weight"] = _t_linear(raw_tensors[f"{sp}.w_v.weight"], target_dtype)
        out[f"{dp}.self_attn.o_proj.weight"] = _t_linear(raw_tensors[f"{sp}.w_o.weight"], target_dtype)
        out[f"{dp}.self_attn.q_norm.weight"] = _to_dtype(raw_tensors[f"{sp}.q_norm.gamma"], target_dtype)
        out[f"{dp}.self_attn.k_norm.weight"] = _to_dtype(raw_tensors[f"{sp}.k_norm.gamma"], target_dtype)

        if f"{sp}.attn_gate.weight" in raw_tensors:
            out[f"{dp}.self_attn.attn_gate.weight"] = _t_linear(raw_tensors[f"{sp}.attn_gate.weight"], target_dtype)
        if f"{sp}.attn_gate.bias" in raw_tensors:
            out[f"{dp}.self_attn.attn_gate.bias"] = _to_dtype(raw_tensors[f"{sp}.attn_gate.bias"], target_dtype)
        if f"{sp}.attn_sink" in raw_tensors:
            out[f"{dp}.self_attn.attn_sink"] = _to_dtype(raw_tensors[f"{sp}.attn_sink"], target_dtype)
        if f"{sp}.ssmax_raw" in raw_tensors:
            out[f"{dp}.self_attn.ssmax_raw"] = _to_dtype(raw_tensors[f"{sp}.ssmax_raw"], target_dtype)
        if f"{sp}.v_res_logit" in raw_tensors:
            vr = raw_tensors[f"{sp}.v_res_logit"].reshape(1)
            out[f"{dp}.self_attn.v_res_logit"] = _to_dtype(vr, target_dtype)
        if f"{sp}.post_norm1.gamma" in raw_tensors:
            out[f"{dp}.post_attention_layernorm_peri.weight"] = _to_dtype(
                raw_tensors[f"{sp}.post_norm1.gamma"], target_dtype
            )
        if f"{sp}.reslorb_down.weight" in raw_tensors:
            out[f"{dp}.reslorb.down_proj.weight"] = _t_linear(raw_tensors[f"{sp}.reslorb_down.weight"], target_dtype)
        if f"{sp}.reslorb_up.weight" in raw_tensors:
            out[f"{dp}.reslorb.up_proj.weight"] = _t_linear(raw_tensors[f"{sp}.reslorb_up.weight"], target_dtype)

        out[f"{dp}.post_attention_layernorm.weight"] = _to_dtype(raw_tensors[f"{sp}.norm2.gamma"], target_dtype)
        out[f"{dp}.mlp.gate_proj.weight"] = _t_linear(raw_tensors[f"{sp}.ffn_gate.weight"], target_dtype)
        out[f"{dp}.mlp.up_proj.weight"] = _t_linear(raw_tensors[f"{sp}.ffn_up.weight"], target_dtype)
        out[f"{dp}.mlp.down_proj.weight"] = _t_linear(raw_tensors[f"{sp}.ffn_down.weight"], target_dtype)
        if f"{sp}.post_norm2.gamma" in raw_tensors:
            out[f"{dp}.post_feedforward_layernorm.weight"] = _to_dtype(
                raw_tensors[f"{sp}.post_norm2.gamma"], target_dtype
            )

    # 3. Delta-AttnRes mixers + loop_scales + final_norm
    i = 0
    while f"attn_res.{i}.query" in raw_tensors:
        out[f"model.attn_res.{i}.query"] = _to_dtype(raw_tensors[f"attn_res.{i}.query"], target_dtype)
        i += 1
    if "loop_scales" in raw_tensors:
        out["model.loop_scales"] = _to_dtype(raw_tensors["loop_scales"], target_dtype)
    else:
        ls = torch.ones((2, num_layers), dtype=target_dtype)
        ls[1].fill_(0.7)
        out["model.loop_scales"] = ls
    out["model.norm.weight"] = _to_dtype(raw_tensors["final_norm.gamma"], target_dtype)

    # 4. MTP SwiGLU Head
    if "mtp_proj.weight" in raw_tensors:
        out["mtp.h_norm.weight"] = _to_dtype(raw_tensors["mtp_h_norm.gamma"], target_dtype)
        out["mtp.e_norm.weight"] = _to_dtype(raw_tensors["mtp_e_norm.gamma"], target_dtype)
        out["mtp.proj.weight"] = _t_linear(raw_tensors["mtp_proj.weight"], target_dtype)
        out["mtp.gate_proj.weight"] = _t_linear(raw_tensors["mtp_gate.weight"], target_dtype)
        out["mtp.up_proj.weight"] = _t_linear(raw_tensors["mtp_up.weight"], target_dtype)
        out["mtp.down_proj.weight"] = _t_linear(raw_tensors["mtp_down.weight"], target_dtype)
        out["mtp.out_norm.weight"] = _to_dtype(raw_tensors["mtp_norm.gamma"], target_dtype)

    # Verify zero non-finite values before writing
    bad = [k for k, v in out.items() if not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f"Refusing to export non-finite tensors: {bad[:10]}")

    hf_cfg = {
        "architectures": ["ConsiderV10ForCausalLM"],
        "model_type": "consider_v10",
        "vocab_size": vocab_size,
        "hidden_size": d_model,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "intermediate_size": ffn_dim,
        "head_dim": d_model // num_heads,
        "max_position_embeddings": max_seq_len,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": bool(raw_cfg.get("tie_word_embeddings", True)),
        "logit_softcap": float(raw_cfg.get("logit_softcap", 30.0)),
        "use_qk_norm": bool(raw_cfg.get("use_qk_norm", True)),
        "use_value_residual": bool(raw_cfg.get("use_value_residual", True)),
        "use_gated_attn": bool(raw_cfg.get("use_gated_attn", True)),
        "attn_gate_bias_init": float(raw_cfg.get("attn_gate_bias_init", 2.0)),
        "use_peri_ln": bool(raw_cfg.get("use_peri_ln", True)),
        "use_attn_sink": bool(raw_cfg.get("use_attn_sink", True)),
        "use_ssmax": bool(raw_cfg.get("use_ssmax", True)),
        "rope_theta": rope_theta,
        "rope_theta_local": rope_theta_local,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": rope_theta_local if rope_theta_local > 0 else rope_theta,
        },
        "nope_every": int(raw_cfg.get("nope_every", 4)),
        "sliding_window": int(raw_cfg.get("sliding_window", 256)),
        "attn_res_blocks": int(raw_cfg.get("attn_res_blocks", 4)),
        "reslorb_rank": int(raw_cfg.get("reslorb_rank", 96)),
        "use_mtp": bool(raw_cfg.get("use_mtp", True)),
        "mtp_swiglu": bool(raw_cfg.get("mtp_swiglu", True)),
        "learnable_loop_scales": bool(raw_cfg.get("learnable_loop_scales", True)),
        "torch_dtype": "bfloat16" if target_dtype == torch.bfloat16 else (
            "float16" if target_dtype == torch.float16 else "float32"
        ),
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }

    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst_dir / "model.safetensors"), metadata={"format": "pt"})
    (dst_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    tok_src = tokenizer_path or (src_dir / "tokenizer.json")
    if tok_src and tok_src.is_file():
        shutil.copy2(tok_src, dst_dir / "tokenizer.json")

    total_params = sum(t.numel() for t in out.values())
    return {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "tensors": len(out),
        "params": total_params,
        "dtype": hf_cfg["torch_dtype"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export consider v10 checkpoint to ROCm/ATOM HF format")
    ap.add_argument("--src", required=True, type=Path, help="Source consider checkpoint dir")
    ap.add_argument("--dst", required=True, type=Path, help="Output ATOM HF checkpoint dir")
    ap.add_argument("--dtype", default="bf16", choices=["f32", "bf16", "f16"], help="Weight precision (no Q8/Q4)")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer.json to copy")
    args = ap.parse_args()
    info = export_consider_checkpoint(args.src, args.dst, dtype_str=args.dtype, tokenizer_path=args.tokenizer)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
