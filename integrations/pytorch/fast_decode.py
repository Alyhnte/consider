"""Static-KV + Precomputed-RoPE + HIP/CUDA-Graph Fast Decode Engine for Consider V8/V9.

Eliminates the 3 eager-Python decode bottlenecks on Windows ROCm (RX 7900 XTX):
  1. Pre-allocated static KV cache buffers `[B, H_kv, max_seq, head_dim]` (zero `torch.cat` copies!).
  2. Precomputed RoPE cos/sin table `[max_seq, half]` indexed in-place on GPU (zero per-token alloc!).
  3. Full-step `torch.cuda.CUDAGraph` (HIP Graph) replay for single-token & 2-token MTP decode
     (replays all ~400 ops in ONE GPU launch -> eliminates Python/HIP CPU launch latency!).

Verifies bit-level / BF16 parity against standard eager decode and benchmarks tok/s live.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consider_hf.modeling_consider import ConsiderForOmniLM, load_consider_lm_safetensors
from train_slm_v2 import PyMorphBpeTokenizer


class StaticConsiderDecoder:
    """Zero-allocation static-KV + HIP-Graph decoder for `ConsiderForOmniLM` (1-loop V7/V8/V9)."""

    def __init__(
        self,
        model: ConsiderForOmniLM,
        device: torch.device,
        max_seq: int = 1024,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = model.eval()
        self.cfg = model.config
        if (
            getattr(self.cfg, "use_value_residual", False)
            or getattr(self.cfg, "use_ssmax", False)
            or getattr(self.cfg, "use_dory_elr", False)
            or int(getattr(self.cfg, "core_loops", 1)) > 1
            or (
                float(getattr(self.cfg, "rope_theta_local", 0.0)) > 0.0
                and abs(float(self.cfg.rope_theta_local) - float(self.cfg.rope_theta)) > 1e-3
            )
        ):
            raise NotImplementedError(
                "StaticConsiderDecoder (fast_decode.py) only supports legacy 1-loop V7/V8/V9 configs "
                "(missing V0 Value Residual, SSMax, split SWA rope_theta_local, and Dory K>=2). "
                "Use native `llama.cpp-consider` GGUF or `ConsiderForOmniLM.forward(use_cache=True)` for v10-final."
            )
        self.device = device
        self.dtype = dtype
        self.max_seq = int(max_seq)
        self.num_layers = len(model.blocks)
        self.head_dim = self.cfg.d_model // self.cfg.num_heads
        self.num_heads = self.cfg.num_heads
        self.num_kv_heads = self.cfg.num_kv_heads
        self.kv_groups = self.num_heads // self.num_kv_heads

        # Pre-allocate static KV caches: [1, H_kv, max_seq, head_dim] per layer
        self.k_cache = [
            torch.zeros((1, self.num_kv_heads, self.max_seq, self.head_dim), device=device, dtype=dtype)
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.zeros((1, self.num_kv_heads, self.max_seq, self.head_dim), device=device, dtype=dtype)
            for _ in range(self.num_layers)
        ]

        # Precompute full RoPE table [max_seq, half]
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            float(self.cfg.rope_theta) ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / float(self.head_dim))
        )
        pos = torch.arange(self.max_seq, device=device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.rope_cos = torch.cos(angles).to(dtype)  # [max_seq, half]
        self.rope_sin = torch.sin(angles).to(dtype)  # [max_seq, half]
        self.kv_positions = torch.arange(self.max_seq, device=device, dtype=torch.long)  # [max_seq]

        # Precompute boundary -> mixer map
        self.is_delta_res = (self.cfg.attn_res_blocks > 0) and (self.cfg.attn_res_mode == "delta")
        self.boundary_to_mixer = (
            {b_idx: m_idx for m_idx, b_idx in enumerate(model.attn_res_boundaries)}
            if self.is_delta_res
            else {}
        )

        # Static graph input/output buffers for T=1 and T=2 (MTP verification)
        self.pos_buf_1 = torch.zeros((1,), device=device, dtype=torch.long)
        self.tok_buf_1 = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.pos_buf_2 = torch.zeros((2,), device=device, dtype=torch.long)
        self.tok_buf_2 = torch.zeros((1, 2), device=device, dtype=torch.long)

        self._graph_1: torch.cuda.CUDAGraph | None = None
        self._out_logits_1: torch.Tensor | None = None
        self._out_hidden_1: torch.Tensor | None = None
        self._out_mtp_token_1: torch.Tensor | None = None

        self._graph_2: torch.cuda.CUDAGraph | None = None
        self._out_logits_2: torch.Tensor | None = None
        self._out_hidden_2: torch.Tensor | None = None
        self._out_mtp_0: torch.Tensor | None = None
        self._out_mtp_1: torch.Tensor | None = None

    def reset(self) -> None:
        for k, v in zip(self.k_cache, self.v_cache):
            k.zero_()
            v.zero_()

    def _apply_rope_static(self, x: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        # x: [1, H, T, head_dim], pos_idx: [T]
        cos = self.rope_cos.index_select(0, pos_idx).view(1, 1, pos_idx.shape[0], -1)
        sin = self.rope_sin.index_select(0, pos_idx).view(1, 1, pos_idx.shape[0], -1)
        half = self.head_dim // 2
        x_e = x[..., :half]
        x_o = x[..., half:]
        return torch.cat([x_e * cos - x_o * sin, x_e * sin + x_o * cos], dim=-1)

    def _forward_static(self, tok_ids: torch.Tensor, pos_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape forward pass over `[1, T]` tokens at GPU-resident positions `pos_idx [T]`.
        100% graph-capturable (zero Python branches on tensor values, zero allocations that vary with `pos`).
        """
        m = self.model
        t_len = tok_ids.shape[1]
        x = m.text_embed(tok_ids).to(self.dtype)
        if self.cfg.use_embed_scale:
            x = x * math.sqrt(float(self.cfg.d_model))

        # Precompute masks against static max_seq: [1, 1, T, max_seq]
        # Valid KV positions: kv_pos <= q_pos (and q_pos - kv_pos < w for SWA)
        q_pos = pos_idx.view(1, 1, t_len, 1)
        kv_pos = self.kv_positions.view(1, 1, 1, self.max_seq)
        global_ok = kv_pos <= q_pos
        sw = int(self.cfg.sliding_window)
        swa_ok = (global_ok & ((q_pos - kv_pos) < sw)) if sw > 0 else global_ok

        global_bias = torch.where(global_ok, 0.0, -1e4).to(self.dtype)
        swa_bias = torch.where(swa_ok, 0.0, -1e4).to(self.dtype)

        block_states: list[torch.Tensor] = [x] if self.is_delta_res else []
        block_start = x
        scale = 1.0 / math.sqrt(float(self.head_dim))

        for l_idx, blk in enumerate(m.blocks):
            if l_idx in self.boundary_to_mixer:
                block_states.append(x - block_start)
                x = m.attn_res_mixers[self.boundary_to_mixer[l_idx]](block_states)
                block_start = x

            if blk.reslorb_down is not None and blk.reslorb_up is not None:
                x_rms = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(self.dtype)
                x = x + blk.reslorb_up(F.silu(blk.reslorb_down(x_rms)))

            h_norm = blk.norm1(x)
            if blk.w_qkv is not None:
                qkv = blk.w_qkv(h_norm)
                ql, kl, vl = qkv.split((self.cfg.d_model, blk.kv_dim, blk.kv_dim), dim=-1)
                q = ql.view(1, t_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = kl.view(1, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = vl.view(1, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            else:
                q = blk.w_q(h_norm).view(1, t_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = blk.w_k(h_norm).view(1, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = blk.w_v(h_norm).view(1, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if blk.q_norm is not None:
                q = blk.q_norm(q)
            if blk.k_norm is not None:
                k = blk.k_norm(k)
            if not blk.is_nope:
                q = self._apply_rope_static(q, pos_idx)
                k = self._apply_rope_static(k, pos_idx)

            # In-place scatter into pre-allocated static KV cache (graph-safe!)
            k = k.to(self.dtype)
            v = v.to(self.dtype)
            q = q.to(self.dtype)
            idx_exp = pos_idx.view(1, 1, t_len, 1).expand(1, self.num_kv_heads, t_len, self.head_dim)
            self.k_cache[l_idx].scatter_(2, idx_exp, k)
            self.v_cache[l_idx].scatter_(2, idx_exp, v)

            # Grouped-query attention over static cache without expanding KV memory!
            # q: [1, H_kv, G, T, hd], k_c: [1, H_kv, 1, max_seq, hd]
            q_g = q.view(1, self.num_kv_heads, self.kv_groups, t_len, self.head_dim)
            k_c = self.k_cache[l_idx].unsqueeze(2)
            v_c = self.v_cache[l_idx].unsqueeze(2)
            scores = torch.matmul(q_g, k_c.transpose(-2, -1)) * scale  # [1, H_kv, G, T, max_seq]
            mask_b = (swa_bias if blk.sliding_window > 0 else global_bias).unsqueeze(2)
            scores = scores + mask_b

            if blk.attn_sink is not None:
                s_col = blk.attn_sink.to(self.dtype).view(1, self.num_kv_heads, self.kv_groups, 1, 1).expand(1, self.num_kv_heads, self.kv_groups, t_len, 1)
                attn = F.softmax(torch.cat([scores, s_col], dim=-1).float(), dim=-1).to(self.dtype)[..., :-1]
            else:
                attn = F.softmax(scores.float(), dim=-1).to(self.dtype)

            ctx_h = torch.matmul(attn, v_c).reshape(1, self.num_heads, t_len, self.head_dim)
            ctx = ctx_h.transpose(1, 2).contiguous().view(1, t_len, self.cfg.d_model)
            if blk.attn_gate is not None:
                ctx = ctx * torch.sigmoid(blk.attn_gate(h_norm))
            delta1 = blk.w_o(ctx)
            if blk.post_norm1 is not None:
                delta1 = blk.post_norm1(delta1)
            x = x + delta1

            if blk.reslorb_ffn_down is not None and blk.reslorb_ffn_up is not None:
                xm_rms = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(self.dtype)
                x = x + blk.reslorb_ffn_up(F.silu(blk.reslorb_ffn_down(xm_rms)))
            f_in = blk.norm2(x)
            if blk.ffn_gate_up is not None:
                g_u = blk.ffn_gate_up(f_in)
                fg, fu = g_u.chunk(2, dim=-1)
                f_out = blk.ffn_down(F.silu(fg) * fu)
            else:
                f_out = blk.ffn_down(F.silu(blk.ffn_gate(f_in)) * blk.ffn_up(f_in))
            if blk.post_norm2 is not None:
                f_out = blk.post_norm2(f_out)
            x = x + f_out

        if self.is_delta_res:
            block_states.append(x - block_start)
            x = m.attn_res_mixers[-1](block_states)

        hidden = m.final_norm(x)
        logits = m.lm_head(hidden)
        if self.cfg.logit_softcap > 0.0:
            cap = self.cfg.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits, hidden

    def _mtp_greedy_token(self, h_last: torch.Tensor, next_tok: torch.Tensor) -> torch.Tensor:
        m = self.model
        next_e = m.text_embed(next_tok).to(self.dtype)
        f_m = m.mtp_proj(torch.cat([m.mtp_h_norm(h_last), m.mtp_e_norm(next_e)], dim=-1))
        mtp_h = m.mtp_norm(f_m + m.mtp_down(F.silu(m.mtp_gate(f_m)) * m.mtp_up(f_m)))
        mtp_lg = m.lm_head(mtp_h)
        return mtp_lg[0, -1].argmax()

    @torch.no_grad()
    def capture_graphs(self) -> bool:
        """Captures HIP/CUDA Graphs for T=1 decode and T=2 MTP verify. Returns True if successful."""
        self.reset()
        self.pos_buf_1.fill_(1)
        self.tok_buf_1.fill_(1)
        self.pos_buf_2.copy_(torch.tensor([1, 2], device=self.device, dtype=torch.long))
        self.tok_buf_2.fill_(1)
        try:
            # Warmup on side stream (required by CUDA/HIP Graph capture)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    for _ in range(3):
                        lg1, h1 = self._forward_static(self.tok_buf_1, self.pos_buf_1)
                        lg2, h2 = self._forward_static(self.tok_buf_2, self.pos_buf_2)
                        if self.model.mtp_proj is not None:
                            _ = self._mtp_greedy_token(h2[:, 0:1, :], lg2[:, 0:1, :].argmax(dim=-1))
                            _ = self._mtp_greedy_token(h2[:, 1:2, :], lg2[:, 1:2, :].argmax(dim=-1))
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize()

            # Capture T=1 graph
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1):
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    self._out_logits_1, self._out_hidden_1 = self._forward_static(self.tok_buf_1, self.pos_buf_1)
                    if self.model.mtp_proj is not None:
                        t_next = self._out_logits_1[:, 0:1, :].argmax(dim=-1)
                        self._out_mtp_token_1 = self._mtp_greedy_token(self._out_hidden_1, t_next)
            self._graph_1 = g1

            # Capture T=2 MTP verify graph (also pre-drafts BOTH branch-accept & branch-reject MTP tokens inside the SAME graph!)
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2):
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    self._out_logits_2, self._out_hidden_2 = self._forward_static(self.tok_buf_2, self.pos_buf_2)
                    if self.model.mtp_proj is not None:
                        t_rej = self._out_logits_2[:, 0:1, :].argmax(dim=-1)
                        t_acc = self._out_logits_2[:, 1:2, :].argmax(dim=-1)
                        self._out_mtp_0 = self._mtp_greedy_token(self._out_hidden_2[:, 0:1, :], t_rej)
                        self._out_mtp_1 = self._mtp_greedy_token(self._out_hidden_2[:, 1:2, :], t_acc)
            self._graph_2 = g2
            torch.cuda.synchronize()
            self.reset()
            return True
        except Exception as exc:
            print(f"[StaticConsiderDecoder] HIP/CUDA Graph capture unavailable ({exc}); falling back to static-KV eager.", flush=True)
            self._graph_1 = None
            self._graph_2 = None
            self.reset()
            return False

    @torch.no_grad()
    def prefill(self, prompt_ids: list[int]) -> tuple[int, int]:
        self.reset()
        t_len = len(prompt_ids)
        inp = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
        pos = torch.arange(t_len, device=self.device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=self.dtype):
            lg, h = self._forward_static(inp, pos)
            t1 = int(lg[0, -1].argmax().item())
            d2 = int(self._mtp_greedy_token(h[:, -1:, :], torch.tensor([[t1]], device=self.device)).item()) if self.model.mtp_proj is not None else t1
        return t1, d2

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: list[int], max_new: int = 128, use_graph: bool = True) -> tuple[list[int], float]:
        t0 = time.perf_counter()
        nxt, _ = self.prefill(prompt_ids)
        gen = [nxt]
        cur_pos = len(prompt_ids)
        while len(gen) < max_new and cur_pos < self.max_seq - 2:
            self.tok_buf_1.fill_(nxt)
            self.pos_buf_1.fill_(cur_pos)
            if use_graph and self._graph_1 is not None:
                self._graph_1.replay()
                nxt = int(self._out_logits_1[0, 0].argmax().item())
            else:
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    lg, _ = self._forward_static(self.tok_buf_1, self.pos_buf_1)
                nxt = int(lg[0, 0].argmax().item())
            gen.append(nxt)
            cur_pos += 1
        torch.cuda.synchronize()
        return gen, time.perf_counter() - t0

    @torch.no_grad()
    def generate_mtp_greedy(self, prompt_ids: list[int], max_new: int = 128, use_graph: bool = True) -> tuple[list[int], float, float]:
        t0 = time.perf_counter()
        t1, d2 = self.prefill(prompt_ids)
        gen = [t1]
        cur_pos = len(prompt_ids)
        acc, tot = 0, 0
        pos_pair = torch.empty((2,), device=self.device, dtype=torch.long)
        tok_pair = torch.empty((1, 2), device=self.device, dtype=torch.long)
        while len(gen) < max_new and cur_pos < self.max_seq - 3:
            tot += 1
            tok_pair[0, 0] = t1
            tok_pair[0, 1] = d2
            pos_pair[0] = cur_pos
            pos_pair[1] = cur_pos + 1
            self.tok_buf_2.copy_(tok_pair)
            self.pos_buf_2.copy_(pos_pair)
            if use_graph and self._graph_2 is not None:
                self._graph_2.replay()
                v_t2 = int(self._out_logits_2[0, 0].argmax().item())
                if v_t2 == d2:
                    acc += 1
                    gen.append(d2)
                    if len(gen) >= max_new:
                        break
                    v_t3 = int(self._out_logits_2[0, 1].argmax().item())
                    gen.append(v_t3)
                    t1 = v_t3
                    d2 = int(self._out_mtp_1.item())
                    cur_pos += 2
                else:
                    gen.append(v_t2)
                    t1 = v_t2
                    d2 = int(self._out_mtp_0.item())
                    cur_pos += 1
            else:
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    lg2, h2 = self._forward_static(self.tok_buf_2, self.pos_buf_2)
                    v_t2 = int(lg2[0, 0].argmax().item())
                    if v_t2 == d2:
                        acc += 1
                        gen.append(d2)
                        if len(gen) >= max_new:
                            break
                        v_t3 = int(lg2[0, 1].argmax().item())
                        gen.append(v_t3)
                        t1 = v_t3
                        d2 = int(self._mtp_greedy_token(h2[:, 1:2, :], torch.tensor([[t1]], device=self.device)).item())
                        cur_pos += 2
                    else:
                        gen.append(v_t2)
                        t1 = v_t2
                        d2 = int(self._mtp_greedy_token(h2[:, 0:1, :], torch.tensor([[t1]], device=self.device)).item())
                        cur_pos += 1
        torch.cuda.synchronize()
        return gen, time.perf_counter() - t0, 100.0 * acc / max(1, tot)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"B:\consider_runs_mini\ablation\run_V8_apex_periln")
    device = torch.device("cuda")
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    tok = PyMorphBpeTokenizer(Path(r"B:\consider_runs_1b\tokenizer.json"))
    model = load_consider_lm_safetensors(ckpt).to(device=device, dtype=torch.bfloat16).eval()

    prompt = "Explain photosynthesis in simple terms:\n"
    p_ids = [tok.BOS] + tok.encode(prompt)
    max_new = 128

    # 1. Eager baseline (old path, now without .item() sync)
    t0 = time.perf_counter()
    inp = torch.tensor([p_ids], device=device, dtype=torch.long)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=inp, use_cache=True, compute_audio=False)
        pkv = out["past_key_values"]
        nxt = int(out["logits"][0, -1].argmax().item())
        eager_gen = [nxt]
        while len(eager_gen) < max_new:
            out = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=pkv, use_cache=True, compute_audio=False)
            pkv = out["past_key_values"]
            nxt = int(out["logits"][0, -1].argmax().item())
            eager_gen.append(nxt)
    torch.cuda.synchronize()
    eager_sec = time.perf_counter() - t0
    print(f"[1] Eager PyTorch (no .item() sync):      {len(eager_gen)/eager_sec:7.1f} tok/s ({eager_sec*1000/len(eager_gen):.2f} ms/tok)")

    # 2. Static KV eager
    dec = StaticConsiderDecoder(model, device=device, max_seq=512, dtype=torch.bfloat16)
    g_ok = dec.capture_graphs()
    # Warmup
    _, _ = dec.generate_greedy(p_ids, max_new=16, use_graph=False)
    st_gen, st_sec = dec.generate_greedy(p_ids, max_new=max_new, use_graph=False)
    match_st = sum(a == b for a, b in zip(eager_gen, st_gen))
    print(f"[2] Static KV (eager, zero cat):          {len(st_gen)/st_sec:7.1f} tok/s ({st_sec*1000/len(st_gen):.2f} ms/tok) | match={match_st}/{max_new}")

    # 3. Static KV + HIP Graph T=1
    if g_ok:
        _, _ = dec.generate_greedy(p_ids, max_new=16, use_graph=True)
        gr_gen, gr_sec = dec.generate_greedy(p_ids, max_new=max_new, use_graph=True)
        match_gr = sum(a == b for a, b in zip(st_gen, gr_gen))
        print(f"[3] Static KV + HIP Graph (base T=1):     {len(gr_gen)/gr_sec:7.1f} tok/s ({gr_sec*1000/len(gr_gen):.2f} ms/tok) | match_vs_static={match_gr}/{max_new}")

        # 4. Static KV + HIP Graph + MTP Speculative T=2
        _, _, _ = dec.generate_mtp_greedy(p_ids, max_new=16, use_graph=True)
        mtp_gen, mtp_sec, acc = dec.generate_mtp_greedy(p_ids, max_new=max_new, use_graph=True)
        match_mtp = sum(a == b for a, b in zip(gr_gen, mtp_gen))
        print(f"[4] Static KV + HIP Graph + MTP (T=2):    {len(mtp_gen)/mtp_sec:7.1f} tok/s ({mtp_sec*1000/len(mtp_gen):.2f} ms/tok) | accept={acc:.1f}% | exact_match={match_mtp}/{max_new}")


if __name__ == "__main__":
    main()
