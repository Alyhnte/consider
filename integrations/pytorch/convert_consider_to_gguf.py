"""1:1 SafeTensors -> GGUF Converter for `consider` V7/V8/V9 (for custom llama.cpp `consider` arch).

Converts any trained `consider` checkpoint (`model.safetensors` + `config.json`) + `tokenizer.json`
into a native `.gguf` file (`f16` or `f32`, ready for `llama-quantize` into `Q8_0` / `Q4_K_M`,
`llama-bench`, `llama-cli`, `llama-perplexity`, and `llama-server` on Vulkan / ROCm HIP / CPU).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file as _load_st_numpy

def _load_safetensors_f32_dict(path: Path) -> dict[str, np.ndarray]:
    """Loads FP32, FP16, or BF16 SafeTensors safely into FP32 numpy arrays."""
    try:
        raw = _load_st_numpy(str(path))
        return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}
    except TypeError:
        import torch
        from safetensors.torch import load_file as _load_st_torch
        raw_t = _load_st_torch(str(path))
        return {k: v.float().cpu().numpy() for k, v in raw_t.items()}


_CONSIDER_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{- '<|system|>\\n' + message['content'] + '\\n' -}}"
    "{%- elif message['role'] == 'user' -%}"
    "{{- '<|user|>\\n' + message['content'] + '\\n' -}}"
    "{%- elif message['role'] == 'tool' -%}"
    "{{- '<tool_response>' + message['content'] + '</tool_response>\\n' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- '<|agent|>\\n' + message['content'] + '<|eos|>' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|agent|>\\n' -}}"
    "{%- endif -%}"
)

for _gguf_cand in (Path(r"B:\llama.cpp-consider\gguf-py"), Path("/mnt/b/llama.cpp-consider/gguf-py")):
    if _gguf_cand.is_dir() and str(_gguf_cand) not in sys.path:
        sys.path.insert(0, str(_gguf_cand))
        break

import gguf  # noqa: E402

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consider_hf.configuration_consider import ConsiderConfig  # noqa: E402
from eval_bilgem import PyMorphBpeTokenizer  # noqa: E402


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_gpt2_vocab(tok_path: Path) -> tuple[list[str], list[int], list[str]]:
    tok = PyMorphBpeTokenizer(tok_path)
    b2u = _gpt2_bytes_to_unicode()
    tokens: list[str] = []
    tok_types: list[int] = []
    for tid in range(tok.vocab_size):
        if tid in tok.specials:
            tokens.append(tok.specials[tid])
            tok_types.append(int(gguf.TokenType.CONTROL))
        elif tid in tok.id_to_bytes:
            raw = tok.id_to_bytes[tid]
            tokens.append("".join(b2u[b] for b in raw))
            tok_types.append(int(gguf.TokenType.NORMAL))
        else:
            tokens.append(f"<|unused_{tid}|>")
            tok_types.append(int(gguf.TokenType.UNUSED))

    merges: list[str] = []
    for a, b, _c in tok.merges:
        sa = tokens[a]
        sb = tokens[b]
        merges.append(f"{sa} {sb}")
    return tokens, tok_types, merges


def _attn_res_boundaries(cfg: ConsiderConfig) -> list[int]:
    """Exact mirror of `ConsiderForOmniLM` boundary logic (`modeling_consider.py:1154-1168`)."""
    if cfg.attn_res_blocks < 2 or cfg.mhc_streams != 1:
        return []
    b_cnt = min(int(cfg.attn_res_blocks), int(cfg.num_layers))
    override = getattr(cfg, "attn_res_boundaries_override", ()) or ()
    if len(override) > 0:
        return sorted({int(x) for x in override if 0 < int(x) < cfg.num_layers})
    if (
        cfg.attn_res_mode == "delta"
        and b_cnt == 4
        and 0 < cfg.core_start < cfg.core_end < cfg.num_layers
        and (cfg.core_end - cfg.core_start) >= 2
    ):
        mid = (cfg.core_start + cfg.core_end) // 2
        return sorted({cfg.core_start, mid, cfg.core_end})
    bounds = sorted({int(round(k * cfg.num_layers / b_cnt)) for k in range(1, b_cnt)})
    return [x for x in bounds if 0 < x < cfg.num_layers]


def _assert_gguf_supported_config(cfg: ConsiderConfig) -> None:
    """Fail fast if a checkpoint uses architectural flags not yet implemented in `llama.cpp-consider`."""
    unsupported: list[str] = []
    if getattr(cfg, "zero_centered_rmsnorm", False):
        unsupported.append("zero_centered_rmsnorm=True")
    if getattr(cfg, "post_norm_gate", False):
        unsupported.append("post_norm_gate=True")
    if getattr(cfg, "ssmax_scale_sink", False):
        unsupported.append("ssmax_scale_sink=True")
    if getattr(cfg, "use_embed_scale", False):
        unsupported.append("use_embed_scale=True")
    if int(getattr(cfg, "core_loops", 1)) > 1 and not getattr(cfg, "use_dory_elr", False):
        unsupported.append(f"non-Dory core_loops={cfg.core_loops}")
    if getattr(cfg, "use_block_msar", False):
        unsupported.append("use_block_msar=True")
    if int(getattr(cfg, "mhc_streams", 1)) > 1:
        unsupported.append(f"mhc_streams={cfg.mhc_streams}")
    if unsupported:
        raise ValueError(
            f"Checkpoint uses features not implemented in llama.cpp consider arch: {', '.join(unsupported)}"
        )


def _eval_linear_np(tensors: dict[str, np.ndarray], prefix: str, x: np.ndarray) -> np.ndarray:
    """Evaluates Rust-saved Linear `[in, out]` on 1D vector `x` (`[in]`) -> `[out]` in FP32."""
    w = np.asarray(tensors[f"{prefix}.weight"], dtype=np.float32)  # [in, out]
    out = x.astype(np.float32) @ w
    b_key = f"{prefix}.bias"
    if b_key in tensors:
        out = out + np.asarray(tensors[b_key], dtype=np.float32)
    return out


def _silu_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def convert_consider_to_gguf(
    ckpt_dir: Path,
    tok_path: Path,
    out_path: Path,
    out_type: str = "bf16",
    include_mtp: bool = True,
    num_loops: int | None = None,
) -> Path:
    cfg = ConsiderConfig.from_rust_json(ckpt_dir / "config.json")
    _assert_gguf_supported_config(cfg)
    tensors = _load_safetensors_f32_dict(ckpt_dir / "model.safetensors")

    has_dory = bool(getattr(cfg, "use_dory_elr", False) and "loop_conditioner.fc1.weight" in tensors)
    eff_loops = max(1, int(num_loops if (num_loops is not None and num_loops > 0) else getattr(cfg, "core_loops", 1)))
    if not has_dory:
        eff_loops = 1
    c_start = int(getattr(cfg, "core_start", 0))
    c_end = int(getattr(cfg, "core_end", 0))

    has_mtp = bool(include_mtp and cfg.use_mtp and "mtp_proj.weight" in tensors and "mtp_norm.gamma" in tensors)
    n_layer_all = int(cfg.num_layers) + (1 if has_mtp else 0)

    if out_type == "bf16":
        ftype = gguf.LlamaFileType.MOSTLY_BF16
        qtype = gguf.GGMLQuantizationType.BF16
    elif out_type == "f16":
        ftype = gguf.LlamaFileType.MOSTLY_F16
        qtype = gguf.GGMLQuantizationType.F16
    else:
        ftype = gguf.LlamaFileType.ALL_F32
        qtype = gguf.GGMLQuantizationType.F32

    arch = "consider"
    writer = gguf.GGUFWriter(str(out_path), arch=arch)
    writer.add_name(ckpt_dir.name)
    writer.add_file_type(ftype)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    head_dim = cfg.d_model // cfg.num_heads
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(n_layer_all)
    if has_mtp:
        writer.add_uint32(f"{arch}.nextn_predict_layers", 1)
    writer.add_feed_forward_length(cfg.ffn_dim)
    writer.add_head_count(cfg.num_heads)
    writer.add_head_count_kv(cfg.num_kv_heads)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(float(cfg.rope_theta))

    if cfg.logit_softcap > 0.0:
        writer.add_float32(f"{arch}.final_logit_softcapping", float(cfg.logit_softcap))
    if cfg.reslorb_rank > 0:
        writer.add_uint32(f"{arch}.reslorb_rank", int(cfg.reslorb_rank))
    if has_dory:
        writer.add_uint32(f"{arch}.loop.start", c_start)
        writer.add_uint32(f"{arch}.loop.end", c_end)
        writer.add_uint32(f"{arch}.loop.count", eff_loops)
        writer.add_uint32(f"{arch}.loop.gate_rank", int(getattr(cfg, "loop_adapter_rank", 64)))
    if cfg.sliding_window > 0:
        writer.add_uint32(f"{arch}.attention.sliding_window", int(cfg.sliding_window))
        swa_pattern = [
            not ((cfg.nope_every > 0) and ((il + 1) % cfg.nope_every == 0))
            for il in range(cfg.num_layers)
        ]
        if has_mtp:
            swa_pattern.append(False)
        writer.add_array(f"{arch}.attention.sliding_window_pattern", swa_pattern)
        local_theta = float(cfg.rope_theta_local) if float(getattr(cfg, "rope_theta_local", 0.0)) > 0.0 else float(cfg.rope_theta)
        writer.add_float32(f"{arch}.rope.freq_base_swa", local_theta)

    # Tokenizer metadata: exact single-digit morphbpe-v2 pre-tokenizer + native Stage-3a/4 chat template!
    tok_meta = PyMorphBpeTokenizer(tok_path)
    tokens, tok_types, merges = _build_gpt2_vocab(tok_path)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("consider" if tok_meta.single_digit_numbers else "default")
    writer.add_token_list(tokens)
    writer.add_token_types(tok_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(PyMorphBpeTokenizer.BOS)
    writer.add_eos_token_id(PyMorphBpeTokenizer.EOS)
    writer.add_pad_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_chat_template(_CONSIDER_CHAT_TEMPLATE)

    def add_w(gguf_name: str, src_key: str, force_f32: bool = False, transpose: bool = False, scale: float = 1.0) -> None:
        arr = np.asarray(tensors[src_key], dtype=np.float32)
        if scale != 1.0:
            arr = arr * float(scale)
        if transpose and arr.ndim == 2:
            # Rust/consider saves Linear weights as [in_features, out_features];
            # gguf-py reverses numpy shape -> [out_features, in_features] becomes GGML ne=[in, out].
            arr = np.ascontiguousarray(arr.T)
        if force_f32 or arr.ndim <= 1 or qtype == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(gguf_name, arr.astype(np.float32, copy=False))
        elif qtype == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor(gguf_name, gguf.quants.quantize(arr, gguf.GGMLQuantizationType.BF16), raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(gguf_name, arr.astype(np.float16, copy=False))

    loop_scales = np.asarray(tensors["loop_scales"], dtype=np.float32) if "loop_scales" in tensors else None

    add_w("token_embd.weight", "text_embed.weight", transpose=False)
    add_w("output_norm.weight", "final_norm.gamma", force_f32=True)
    if (not cfg.tie_word_embeddings) and ("lm_head.weight" in tensors):
        add_w("output.weight", "lm_head.weight", transpose=True)

    bounds = _attn_res_boundaries(cfg)
    bound_to_mi = {b: mi for mi, b in enumerate(bounds)}
    if cfg.attn_res_blocks > 0 and cfg.attn_res_mode == "delta":
        final_key = f"attn_res.{len(bounds)}.query"
        if final_key in tensors:
            add_w("output_attn_res_query.weight", final_key, force_f32=True)

    # Pre-evaluate static Dory 2.0 loop conditioning vectors for (lp=0..eff_loops-1, total_loops=eff_loops)
    dory_cond_vecs: list[np.ndarray] = []
    if has_dory:
        max_b = max(1, int(getattr(cfg, "loop_max_budget", 4)))
        for lp in range(eff_loops):
            inp_c = np.array([float(lp + 1) / float(max_b), float(eff_loops) / float(max_b)], dtype=np.float32)
            h_c = _silu_np(_eval_linear_np(tensors, "loop_conditioner.fc1", inp_c))
            dory_cond_vecs.append(_eval_linear_np(tensors, "loop_conditioner.fc2", h_c))

        # Global Dory Seam & StateUpdate tensors (numpy shape [n_passes, d] -> GGML ne=[d, n_passes])
        add_w("dory.seam_entry_norm.weight", "loop_seam.entry_norm.gamma", force_f32=True)
        mix_mat = np.stack([_sigmoid_np(_eval_linear_np(tensors, "loop_seam.input_mix", cv)) for cv in dory_cond_vecs], axis=0)
        esc_mat = np.stack([1.0 + _eval_linear_np(tensors, "loop_seam.entry_gamma", cv) for cv in dory_cond_vecs], axis=0)
        ebt_mat = np.stack([_eval_linear_np(tensors, "loop_seam.entry_beta", cv) for cv in dory_cond_vecs], axis=0)
        xsc_mat = np.stack([1.0 + _eval_linear_np(tensors, "loop_seam.exit_gate", cv) for cv in dory_cond_vecs], axis=0)
        writer.add_tensor("dory.seam_input_mix.weight", mix_mat.astype(np.float32))
        writer.add_tensor("dory.seam_entry_scale.weight", esc_mat.astype(np.float32))
        writer.add_tensor("dory.seam_entry_beta.weight", ebt_mat.astype(np.float32))
        writer.add_tensor("dory.seam_exit_scale.weight", xsc_mat.astype(np.float32))
        add_w("dory.state_update_proj.weight", "state_update.proj.weight", transpose=True)
        add_w("dory.state_update_proj.bias", "state_update.proj.bias", force_f32=True)
        raw_a = float(np.asarray(tensors["state_update.base_alpha_raw"], dtype=np.float32).reshape(-1)[0])
        softplus_a = float(np.log1p(np.exp(np.clip(raw_a, -30.0, 30.0))))
        writer.add_tensor("dory.state_update_alpha.weight", np.array([softplus_a], dtype=np.float32))
        if "loop_res.queries" in tensors and "loop_res.loop_keys" in tensors:
            lr_q = np.asarray(tensors["loop_res.queries"], dtype=np.float32)[:eff_loops]
            lr_k = np.asarray(tensors["loop_res.loop_keys"], dtype=np.float32)[: eff_loops + 1]
            writer.add_tensor("dory.loop_res_query.weight", np.ascontiguousarray(lr_q))
            writer.add_tensor("dory.loop_res_key.weight", np.ascontiguousarray(lr_k))

    for i in range(cfg.num_layers):
        p = f"blocks.{i}"
        use_dory_blk = has_dory and (i >= c_start)
        # For non-Dory blocks (or prelude blocks 0..c_start-1), fold pass-0 loop_scale into post_norm/w_o/ffn_down.
        # For Dory-conditioned Core/Output blocks, keep post_norm unscaled and fold loop_scales into dory_res_scale!
        rs = 1.0 if use_dory_blk else (float(loop_scales[0, i]) if (loop_scales is not None and i < loop_scales.shape[1]) else 1.0)
        has_pn1 = f"{p}.post_norm1.gamma" in tensors
        has_pn2 = f"{p}.post_norm2.gamma" in tensors

        add_w(f"blk.{i}.attn_norm.weight", f"{p}.norm1.gamma", force_f32=True)
        add_w(f"blk.{i}.ffn_norm.weight", f"{p}.norm2.gamma", force_f32=True)
        if has_pn1:
            add_w(f"blk.{i}.post_attention_norm.weight", f"{p}.post_norm1.gamma", force_f32=True, scale=rs)
        if has_pn2:
            add_w(f"blk.{i}.post_ffw_norm.weight", f"{p}.post_norm2.gamma", force_f32=True, scale=rs)

        add_w(f"blk.{i}.attn_q.weight", f"{p}.w_q.weight", transpose=True)
        add_w(f"blk.{i}.attn_k.weight", f"{p}.w_k.weight", transpose=True)
        add_w(f"blk.{i}.attn_v.weight", f"{p}.w_v.weight", transpose=True)
        add_w(f"blk.{i}.attn_output.weight", f"{p}.w_o.weight", transpose=True, scale=(1.0 if has_pn1 else rs))

        if f"{p}.q_norm.gamma" in tensors:
            add_w(f"blk.{i}.attn_q_norm.weight", f"{p}.q_norm.gamma", force_f32=True)
        if f"{p}.k_norm.gamma" in tensors:
            add_w(f"blk.{i}.attn_k_norm.weight", f"{p}.k_norm.gamma", force_f32=True)
        if f"{p}.attn_gate.weight" in tensors:
            add_w(f"blk.{i}.attn_gate.weight", f"{p}.attn_gate.weight", transpose=True)
        if f"{p}.attn_gate.bias" in tensors:
            add_w(f"blk.{i}.attn_gate.bias", f"{p}.attn_gate.bias", force_f32=True)
        if f"{p}.attn_sink" in tensors:
            add_w(f"blk.{i}.attn_sinks.weight", f"{p}.attn_sink", force_f32=True)
        if f"{p}.v_res_logit" in tensors:
            logit = float(np.asarray(tensors[f"{p}.v_res_logit"], dtype=np.float32).reshape(-1)[0])
            lam = 1.0 / (1.0 + math.exp(-logit))
            writer.add_tensor(f"blk.{i}.val_res_weights.weight", np.array([1.0 - lam, lam], dtype=np.float32))
        if f"{p}.ssmax_raw" in tensors:
            raw = np.asarray(tensors[f"{p}.ssmax_raw"], dtype=np.float32).reshape(-1)
            bmax = float(getattr(cfg, "ssmax_beta_max", 0.0))
            if bmax > 0.0:
                beta = (bmax / (1.0 + np.exp(-raw))).astype(np.float32)
            else:
                beta = np.log1p(np.exp(np.clip(raw, -30.0, 30.0))).astype(np.float32)
            writer.add_tensor(f"blk.{i}.attn_ssmax_beta.weight", beta)

        add_w(f"blk.{i}.ffn_gate.weight", f"{p}.ffn_gate.weight", transpose=True)
        add_w(f"blk.{i}.ffn_up.weight", f"{p}.ffn_up.weight", transpose=True)
        add_w(f"blk.{i}.ffn_down.weight", f"{p}.ffn_down.weight", transpose=True, scale=(1.0 if has_pn2 else rs))

        if f"{p}.reslorb_down.weight" in tensors:
            add_w(f"blk.{i}.reslorb_down.weight", f"{p}.reslorb_down.weight", transpose=True)
        if f"{p}.reslorb_up.weight" in tensors:
            add_w(f"blk.{i}.reslorb_up.weight", f"{p}.reslorb_up.weight", transpose=True)
        if i in bound_to_mi:
            q_key = f"attn_res.{bound_to_mi[i]}.query"
            if q_key in tensors:
                add_w(f"blk.{i}.attn_res_query.weight", q_key, force_f32=True)

        if use_dory_blk:
            lc_p = f"{p}.loop_cond"
            blk_cvs = dory_cond_vecs if i < c_end else [dory_cond_vecs[-1]]
            g_rows, b_rows, rs_rows, ag_rows = [], [], [], []
            for p_idx, cv in enumerate(blk_cvs):
                ls_row = min(p_idx, loop_scales.shape[0] - 1) if (i < c_end and loop_scales is not None) else 0
                base_rs = float(loop_scales[ls_row, i]) if (loop_scales is not None and i < loop_scales.shape[1]) else (1.0 if p_idx == 0 else 0.7)
                g_rows.append(1.0 + _eval_linear_np(tensors, f"{lc_p}.gamma_head", cv))
                b_rows.append(_eval_linear_np(tensors, f"{lc_p}.beta_head", cv))
                rs_rows.append(base_rs * (1.0 + _eval_linear_np(tensors, f"{lc_p}.gate_head", cv)))
                ag_rows.append(_eval_linear_np(tensors, f"{lc_p}.adapter_gate", cv))
            writer.add_tensor(f"blk.{i}.dory_gamma.weight", np.stack(g_rows, axis=0).astype(np.float32))
            writer.add_tensor(f"blk.{i}.dory_beta.weight", np.stack(b_rows, axis=0).astype(np.float32))
            writer.add_tensor(f"blk.{i}.dory_res_scale.weight", np.stack(rs_rows, axis=0).astype(np.float32))
            writer.add_tensor(f"blk.{i}.dory_adapter_gate.weight", np.stack(ag_rows, axis=0).astype(np.float32))
            add_w(f"blk.{i}.dory_adapter_down.weight", f"{lc_p}.down_proj.weight", transpose=True)
            add_w(f"blk.{i}.dory_adapter_up.weight", f"{lc_p}.up_proj.weight", transpose=True)

    # Native SwiGLU MTP draft head at block index il = cfg.num_layers
    if has_mtp:
        il = int(cfg.num_layers)
        if "mtp_h_norm.gamma" in tensors:
            add_w(f"blk.{il}.nextn.hnorm.weight", "mtp_h_norm.gamma", force_f32=True)
        if "mtp_e_norm.gamma" in tensors:
            add_w(f"blk.{il}.nextn.enorm.weight", "mtp_e_norm.gamma", force_f32=True)
        add_w(f"blk.{il}.nextn.eh_proj.weight", "mtp_proj.weight", transpose=True)
        add_w(f"blk.{il}.nextn.shared_head_norm.weight", "mtp_norm.gamma", force_f32=True)
        if "mtp_gate.weight" in tensors and "mtp_up.weight" in tensors and "mtp_down.weight" in tensors:
            add_w(f"blk.{il}.ffn_gate.weight", "mtp_gate.weight", transpose=True)
            add_w(f"blk.{il}.ffn_up.weight", "mtp_up.weight", transpose=True)
            add_w(f"blk.{il}.ffn_down.weight", "mtp_down.weight", transpose=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(
        f"[convert_consider_to_gguf] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, "
        f"type={out_type}, loops={eff_loops}, dory={has_dory}, mtp={has_mtp}, "
        f"pre={'consider' if tok_meta.single_digit_numbers else 'default'})"
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    default_tok = Path(r"B:\consider_runs_1b\tokenizer_sd.json")
    if not default_tok.is_file() and Path("/root/consider_data/tokenizer_sd.json").is_file():
        default_tok = Path("/root/consider_data/tokenizer_sd.json")
    ap.add_argument("--tokenizer", type=Path, default=default_tok)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outtype", choices=("bf16", "f16", "f32"), default="bf16")
    ap.add_argument("--loops", type=int, default=0, help="Override Dory ELR export loop count K=1..4 (0 = checkpoint cfg.core_loops)")
    ap.add_argument("--no-mtp", action="store_true", help="Omit MTP head tensors from GGUF")
    args = ap.parse_args()
    convert_consider_to_gguf(
        args.ckpt,
        args.tokenizer,
        args.out,
        args.outtype,
        include_mtp=(not args.no_mtp),
        num_loops=(args.loops if args.loops > 0 else None),
    )


if __name__ == "__main__":
    main()
