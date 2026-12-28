"""Isolated Experimental Engine Copy for `consider mini-v4` (Zero-Routing / All-Neurons-Active Dense Core).

Deliberately kept OUTSIDE `consider_hf/modeling_consider.py` so the main `consider` engine
remains untouched while testing an extreme all-neurons-active hypothesis:
- ZERO sparse MoE routing, ZERO `mHC` stream routing, ZERO `CMS` branch gating,
  ZERO attention-head gating, ZERO hash/engram external lookup.
- 100% of active parameters reside inside pure Dense GQA Attention + Dense SwiGLU FFN neurons,
  so EVERY input token engages ALL neurons densely.
- **2-Pass Dense Latent Recurrent Thinking:** `3` entry dense layers -> `8` core dense layers
  executed **2 passes** (22 effective dense layers from 14 physical layers, zero extra params!)
  -> `3` exit dense layers, plus zero-routing Value Residual (`v_0 -> v_l`), QK-Norm,
  Weight Tying, Logit Softcapping, MTP (`t+2`), Document-Boundary Masking, and exact KV-Cache.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


@dataclass
class ConsiderV4DenseConfig:
    vocab_size: int = 32_768
    d_model: int = 768
    num_layers: int = 14
    num_heads: int = 12
    num_kv_heads: int = 4
    ffn_dim: int = 3200
    max_seq_len: int = 2048
    logit_softcap: float = 30.0
    use_mtp: bool = True
    tie_word_embeddings: bool = True
    # Latent recurrent core: layers [core_start : core_end] run `core_loops` times densely
    core_start: int = 3
    core_end: int = 11
    core_loops: int = 2
    engine: str = "v4-pure-dense-allneurons"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ConsiderV4DenseConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(**data)


class RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.gamma


def apply_rope(x: torch.Tensor, offset: int = 0) -> torch.Tensor:
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    pos = torch.arange(offset, offset + seq_len, device=x.device, dtype=torch.float32)
    idx = torch.arange(half, device=x.device, dtype=torch.float32)
    freqs = 1.0 / (10_000.0 ** ((2.0 * idx) / float(head_dim)))
    angles = pos[:, None] * freqs[None, :]
    cos = torch.cos(angles).to(x.dtype).view(1, 1, seq_len, half)
    sin = torch.sin(angles).to(x.dtype).view(1, 1, seq_len, half)
    x_e, x_o = x[..., :half], x[..., half:]
    return torch.cat([x_e * cos - x_o * sin, x_e * sin + x_o * cos], dim=-1)


class PureDenseBlock(nn.Module):
    """Pure all-neurons-active Transformer block (zero routing, zero expert selection)."""

    def __init__(self, cfg: ConsiderV4DenseConfig, allow_v_res: bool = True) -> None:
        super().__init__()
        d = cfg.d_model
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = d // cfg.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads

        self.norm1 = RmsNorm(d)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, self.kv_dim, bias=False)
        self.w_v = nn.Linear(d, self.kv_dim, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.q_norm = RmsNorm(self.head_dim)
        self.k_norm = RmsNorm(self.head_dim)
        self.v_res_logit = nn.Parameter(torch.tensor(-1.5)) if allow_v_res else None

        self.norm2 = RmsNorm(d)
        self.ffn_gate = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_up = nn.Linear(d, cfg.ffn_dim, bias=False)
        self.ffn_down = nn.Linear(cfg.ffn_dim, d, bias=False)

    def _expand_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.kv_groups == 1:
            return kv
        b, n_kv, t, hd = kv.shape
        return kv[:, :, None, :, :].expand(b, n_kv, self.kv_groups, t, hd).reshape(b, self.num_heads, t, hd)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        v0: torch.Tensor | None = None,
        return_v: bool = False,
        residual_scale: float = 1.0,
    ) -> Any:
        h = self.norm1(x)
        b, t, d = h.shape
        q = self.q_norm(self.w_q(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.w_k(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2))
        v_raw = self.w_v(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        v = v_raw
        if self.v_res_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        offset = past_kv[0].shape[2] if past_kv is not None else 0
        q = apply_rope(q, offset)
        k = apply_rope(k, offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        k_att = self._expand_kv(k)
        v_att = self._expand_kv(v)

        if q.device.type == "cuda" and (self.training or attn_mask is not None or past_kv is not None):
            if attn_mask is not None:
                ctx_h = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
            else:
                ctx_h = F.scaled_dot_product_attention(
                    q, k_att, v_att, is_causal=(t > 1 and past_kv is None)
                )
        else:
            scores = torch.matmul(q, k_att.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, -1e9) if attn_mask.dtype == torch.bool else scores + attn_mask
            elif t > 1 and past_kv is None:
                mask = torch.triu(torch.full((t, t), -1e9, device=scores.device, dtype=scores.dtype), diagonal=1)
                scores = scores + mask.view(1, 1, t, t)
            ctx_h = torch.matmul(F.softmax(scores, dim=-1), v_att)

        attn_out = self.w_o(ctx_h.transpose(1, 2).contiguous().view(b, t, d))
        x = x + residual_scale * attn_out
        f_in = self.norm2(x)
        f_out = self.ffn_down(F.silu(self.ffn_gate(f_in)) * self.ffn_up(f_in))
        x = x + residual_scale * f_out

        if return_v and use_cache and present_kv is not None:
            return x, present_kv, v_raw
        if return_v:
            return x, v_raw
        if use_cache and present_kv is not None:
            return x, present_kv
        return x


class ConsiderV4PureDenseLM(nn.Module):
    """Isolated `mini-v4`: Pure All-Neurons-Active Dense LM with 2-Pass Recurrent Core."""

    def __init__(self, config: ConsiderV4DenseConfig) -> None:
        super().__init__()
        self.config = config
        self.text_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [PureDenseBlock(config, allow_v_res=(i > 0)) for i in range(config.num_layers)]
        )
        # Learnable per-pass dense anchor blending input embedding with recurrent state
        self.loop_mix_logit = nn.Parameter(torch.tensor(-1.0))
        self.final_norm = RmsNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.text_embed.weight
        self.mtp_norm = RmsNorm(config.d_model) if config.use_mtp else None
        self.mtp_proj = nn.Linear(config.d_model * 2, config.d_model, bias=False) if config.use_mtp else None
        self.use_grad_checkpointing = False
        self._init_weights()

    def _init_weights(self) -> None:
        eff_layers = (
            self.config.num_layers
            + (self.config.core_end - self.config.core_start) * max(0, self.config.core_loops - 1)
        )
        std = 0.02
        res_std = std / math.sqrt(max(1, 2 * eff_layers))
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.w_o.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn_down.weight, mean=0.0, std=res_std)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.text_embed.weight

    @staticmethod
    def build_doc_causal_mask(input_ids: torch.Tensor, bos_id: int = 1) -> torch.Tensor:
        b, t = input_ids.shape
        doc_ids = torch.cumsum((input_ids == bos_id).long(), dim=1)
        same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
        causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=input_ids.device)).unsqueeze(0)
        return (same_doc & causal).unsqueeze(1)

    def _execution_schedule(self, num_core_loops: int | None = None) -> list[tuple[int, float, bool]]:
        """Returns `(block_idx, residual_scale, is_loop_reentry)` across all effective passes.
        Supports runtime toggling (`num_core_loops=1` fast mode vs `num_core_loops=2` deep mode)."""
        loops = max(1, int(num_core_loops if num_core_loops is not None else self.config.core_loops))
        sched: list[tuple[int, float, bool]] = []
        for i in range(0, self.config.core_start):
            sched.append((i, 1.0, False))
        for loop_idx in range(loops):
            scale = 1.0 if loop_idx == 0 else 0.7
            for i in range(self.config.core_start, self.config.core_end):
                sched.append((i, scale, loop_idx > 0 and i == self.config.core_start))
        for i in range(self.config.core_end, self.config.num_layers):
            sched.append((i, 1.0, False))
        return sched

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        mtp_next_ids: torch.Tensor | None = None,
        num_core_loops: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        emb = self.text_embed(input_ids)
        x = emb
        v0: torch.Tensor | None = None
        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None

        for step_idx, (blk_idx, r_scale, is_reentry) in enumerate(self._execution_schedule(num_core_loops)):
            if is_reentry:
                alpha = torch.sigmoid(self.loop_mix_logit).to(x.dtype)
                x = (1.0 - alpha) * x + alpha * emb
            blk = self.blocks[blk_idx]
            layer_past = past_key_values[step_idx] if past_key_values is not None else None
            ret_v = step_idx == 0
            if self.use_grad_checkpointing and self.training and not use_cache:
                res = _grad_checkpoint(
                    blk, x, attn_mask, None, False, v0, ret_v, r_scale, use_reentrant=False
                )
                if ret_v:
                    x, v0 = res
                else:
                    x = res
            else:
                res = blk(
                    x,
                    attn_mask=attn_mask,
                    past_kv=layer_past,
                    use_cache=use_cache,
                    v0=v0 if step_idx > 0 else None,
                    return_v=ret_v,
                    residual_scale=r_scale,
                )
                if ret_v and use_cache:
                    x, pkv, v0 = res
                    assert present_kvs is not None
                    present_kvs.append(pkv)
                elif ret_v:
                    x, v0 = res
                elif use_cache:
                    x, pkv = res
                    assert present_kvs is not None
                    present_kvs.append(pkv)
                else:
                    x = res

        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)
        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)

        mtp_logits = None
        if self.mtp_proj is not None and self.mtp_norm is not None and mtp_next_ids is not None:
            next_e = self.text_embed(mtp_next_ids.clamp(min=0))
            mtp_h = self.mtp_norm(self.mtp_proj(torch.cat([hidden, next_e], dim=-1)))
            mtp_logits = self.lm_head(mtp_h)
            if self.config.logit_softcap > 0.0:
                cap = self.config.logit_softcap
                mtp_logits = cap * torch.tanh(mtp_logits / cap)

        return {
            "logits": logits,
            "mtp_logits": mtp_logits,
            "hidden_states": hidden,
            "past_key_values": present_kvs,
        }


def save_v4_dense_safetensors(model: ConsiderV4PureDenseLM, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    st_path = out / "model.safetensors"
    save_file(sd, str(st_path))
    (out / "config.json").write_text(json.dumps(model.config.to_dict(), indent=2), encoding="utf-8")
    return st_path


def load_v4_dense_safetensors(in_dir: str | Path) -> ConsiderV4PureDenseLM:
    d = Path(in_dir)
    cfg = ConsiderV4DenseConfig.from_json(d / "config.json")
    model = ConsiderV4PureDenseLM(cfg)
    sd = load_file(str(d / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    real_missing = [k for k in missing if k not in allowed_missing]
    if real_missing or unexpected:
        raise RuntimeError(f"v4 checkpoint mismatch: missing={real_missing}, unexpected={unexpected}")
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.text_embed.weight
    return model
