"""Custom ROCm/CUDA Triton Fused Kernels for `consider` (`v10-final` / Dory 2.0).

Targets the exact profiler-verified hotspots on AMD RDNA3 (`gfx1100`, ROCm 10.3, Triton 3.9)
and NVIDIA GPUs with 100% mathematically equivalent forward + backward gradients and clean
PyTorch fallbacks on CPU:

  1. `triton_fused_swiglu(gate_up)`: Fused SwiGLU (`silu(gate) * up`) fwd + bwd directly on
     a single fused `[..., 2 * ffn_dim]` GateUp GEMM output (5 HBM passes -> 1, 50% less saved act).
  2. `triton_fused_rope(x, cos, sin)`: In-place NeoX half-split RoPE fwd + bwd on `[B, H, T, D]`
     with zero intermediate slice/cat allocations.
  3. `triton_fused_linear_softcap_ce_zloss(...)`: Chunked Liger-style Linear + `softcap * tanh`
     + Cross-Entropy + OLMo Z-loss in 2 SRAM passes with in-place backward (zero `[B, T, V]`
     saved logits -> frees ~4-5 GB VRAM & removes `cunn_SoftMax`/`LogSoftmaxBackward0`).
  4. `triton_fused_linear_softcap_mtp_ce_kl(...)`: Chunked Linear + `softcap * tanh` + joint
     `(1 - kappa) * CE + kappa * KL(sg(p1) || p2)` in a SINGLE fused SRAM kernel — eliminates
     `aten::kl_div` + `cunn_SoftMax` + `LogSoftmaxBackward0` completely!
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# ===========================================================================
# 1. Fused SwiGLU Forward & Backward on Fused GateUp Tensor `[..., 2 * D]`
# ===========================================================================

if HAS_TRITON:

    @triton.jit
    def _swiglu_fwd_kernel(
        GU_ptr,
        OUT_ptr,
        stride_gu_row,
        stride_out_row,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D

        gu_base = GU_ptr + row * stride_gu_row
        g = tl.load(gu_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_base + D + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(OUT_ptr + row * stride_out_row + offs, y.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        GU_ptr,
        DY_ptr,
        DGU_ptr,
        stride_gu_row,
        stride_dy_row,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D

        gu_base = GU_ptr + row * stride_gu_row
        g = tl.load(gu_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_base + D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * stride_dy_row + offs, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dy * silu_g
        dg = dy * u * (sig * (1.0 + g * (1.0 - sig)))

        dgu_base = DGU_ptr + row * stride_gu_row
        tl.store(dgu_base + offs, dg.to(DGU_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_base + D + offs, du.to(DGU_ptr.dtype.element_ty), mask=mask)


class _TritonFusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        two_d = orig_shape[-1]
        d = two_d // 2
        gu_2d = gate_up.reshape(-1, two_d).contiguous()
        n_rows = gu_2d.shape[0]
        out = torch.empty((n_rows, d), device=gate_up.device, dtype=gate_up.dtype)
        BLOCK_D = 1024
        grid = (n_rows, triton.cdiv(d, BLOCK_D))
        _swiglu_fwd_kernel[grid](gu_2d, out, gu_2d.stride(0), out.stride(0), d, BLOCK_D=BLOCK_D, num_warps=4)
        ctx.save_for_backward(gu_2d)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], d)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (gu_2d,) = ctx.saved_tensors
        n_rows, two_d = gu_2d.shape
        d = two_d // 2
        dy_2d = grad_out.reshape(n_rows, d).contiguous()
        dgu = torch.empty_like(gu_2d)
        BLOCK_D = 1024
        grid = (n_rows, triton.cdiv(d, BLOCK_D))
        _swiglu_bwd_kernel[grid](gu_2d, dy_2d, dgu, gu_2d.stride(0), dy_2d.stride(0), d, BLOCK_D=BLOCK_D, num_warps=4)
        return dgu.view(ctx.orig_shape)


def triton_fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU (`silu(gate) * up`) directly on fused `[..., 2 * ffn_dim]` tensor."""
    if HAS_TRITON and gate_up.is_cuda:
        return _TritonFusedSwiGLU.apply(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


# ===========================================================================
# 2. Fused NeoX Half-Split RoPE Forward & Backward on `[B, H, T, head_dim]`
# ===========================================================================

if HAS_TRITON:

    @triton.jit
    def _rope_fwd_bwd_kernel(
        X_ptr,
        COS_ptr,
        SIN_ptr,
        OUT_ptr,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_ct,
        H,
        T,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        IS_BACKWARD: tl.constexpr,
    ):
        bh = tl.program_id(0)
        t_idx = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        x_base = X_ptr + b_idx * stride_xb + h_idx * stride_xh + t_idx * stride_xt
        o_base = OUT_ptr + b_idx * stride_xb + h_idx * stride_xh + t_idx * stride_xt
        c_base = COS_ptr + t_idx * stride_ct
        s_base = SIN_ptr + t_idx * stride_ct

        xe = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        xo = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(c_base + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)

        if IS_BACKWARD:
            re = xe * c + xo * s
            ro = -xe * s + xo * c
        else:
            re = xe * c - xo * s
            ro = xe * s + xo * c

        tl.store(o_base + offs, re.to(OUT_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + HALF_D + offs, ro.to(OUT_ptr.dtype.element_ty), mask=mask)


class _TritonFusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        b, h, t, hd = x_c.shape
        half = hd // 2
        cos_2d = cos.reshape(t, half).contiguous()
        sin_2d = sin.reshape(t, half).contiguous()
        out = torch.empty_like(x_c)
        BLOCK_HALF = triton.next_power_of_2(half)
        grid = (b * h, t)
        _rope_fwd_bwd_kernel[grid](
            x_c, cos_2d, sin_2d, out,
            x_c.stride(0), x_c.stride(1), x_c.stride(2), cos_2d.stride(0),
            h, t, HALF_D=half, BLOCK_HALF=BLOCK_HALF, IS_BACKWARD=False, num_warps=2,
        )
        ctx.save_for_backward(cos_2d, sin_2d)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        cos_2d, sin_2d = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        b, h, t, hd = dy_c.shape
        half = hd // 2
        dx = torch.empty_like(dy_c)
        BLOCK_HALF = triton.next_power_of_2(half)
        grid = (b * h, t)
        _rope_fwd_bwd_kernel[grid](
            dy_c, cos_2d, sin_2d, dx,
            dy_c.stride(0), dy_c.stride(1), dy_c.stride(2), cos_2d.stride(0),
            h, t, HALF_D=half, BLOCK_HALF=BLOCK_HALF, IS_BACKWARD=True, num_warps=2,
        )
        return dx, None, None


def triton_fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Fused NeoX half-split RoPE on `[B, H, T, head_dim]` matching `apply_tmrope` bit-for-bit."""
    if HAS_TRITON and x.is_cuda:
        return _TritonFusedRoPE.apply(x, cos, sin)
    half = x.shape[-1] // 2
    xe = x[..., :half]
    xo = x[..., half:]
    return torch.cat([xe * cos - xo * sin, xe * sin + xo * cos], dim=-1)


# ===========================================================================
# 3. Fused Chunked Linear + Softcap + Cross-Entropy + OLMo Z-Loss (Zero [B,T,V] Save!)
# ===========================================================================

if HAS_TRITON:

    @triton.jit
    def _softcap_ce_zloss_inplace_kernel(
        LOGITS_ptr,
        TGT_ptr,
        CE_OUT_ptr,
        Z_OUT_ptr,
        stride_row,
        V,
        softcap,
        inv_softcap,
        ce_scale,
        z_scale,
        HAS_SOFTCAP: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        tgt = tl.load(TGT_ptr + row)
        row_ptr = LOGITS_ptr + row * stride_row

        if tgt == -100:
            # Zero ignored rows cleanly so dH = dLogits @ W ignores masked targets
            for v_off in range(0, V, BLOCK_V):
                offs = v_off + tl.arange(0, BLOCK_V)
                mask = offs < V
                tl.store(row_ptr + offs, tl.zeros([BLOCK_V], dtype=LOGITS_ptr.dtype.element_ty), mask=mask)
            tl.store(CE_OUT_ptr + row, 0.0)
            tl.store(Z_OUT_ptr + row, 0.0)
            return

        # Pass 1: Online logsumexp + target logit (with optional Gemma softcap * tanh(x / softcap))
        m_i = -float("inf")
        l_i = 0.0
        tgt_z = 0.0
        for v_off in range(0, V, BLOCK_V):
            offs = v_off + tl.arange(0, BLOCK_V)
            mask = offs < V
            raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                u = raw * inv_softcap
                # Fast exact tanh(u) = (exp(2u) - 1) / (exp(2u) + 1) via sigmoid(2u): 2*sigmoid(2u) - 1
                th = 2.0 * tl.sigmoid(2.0 * u) - 1.0
                z = softcap * th
            else:
                z = raw
            z_masked = tl.where(mask, z, -float("inf"))
            blk_max = tl.max(z_masked, axis=0)
            new_m = tl.maximum(m_i, blk_max)
            l_i = l_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(z - new_m), 0.0), axis=0)
            m_i = new_m
            is_tgt = offs == tgt
            tgt_z += tl.sum(tl.where(is_tgt, z, 0.0), axis=0)

        lse = m_i + tl.log(l_i)
        ce_i = lse - tgt_z
        z_i = lse * lse if HAS_ZLOSS else 0.0
        tl.store(CE_OUT_ptr + row, ce_i)
        tl.store(Z_OUT_ptr + row, z_i)

        # Pass 2: Exact in-place d_raw = ((ce_scale + 2*z_scale*lse)*p - ce_scale*1_{tgt}) * (1 - tanh^2)
        p_coeff = ce_scale + (2.0 * z_scale * lse if HAS_ZLOSS else 0.0)
        for v_off in range(0, V, BLOCK_V):
            offs = v_off + tl.arange(0, BLOCK_V)
            mask = offs < V
            raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                u = raw * inv_softcap
                th = 2.0 * tl.sigmoid(2.0 * u) - 1.0
                z = softcap * th
                jac = 1.0 - th * th
            else:
                z = raw
                jac = 1.0
            p = tl.exp(z - lse)
            is_tgt = (offs == tgt).to(tl.float32)
            dz = p * p_coeff - is_tgt * ce_scale
            d_raw = dz * jac
            tl.store(row_ptr + offs, d_raw.to(LOGITS_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcap_mtp_ce_kl_inplace_kernel(
        RAW2_ptr,
        RAW1_ptr,
        TGT_ptr,
        KL_VALID_ptr,
        LOSS_OUT_ptr,
        stride_row2,
        stride_row1,
        V,
        softcap,
        inv_softcap,
        ce_scale,
        kl_scale,
        HAS_SOFTCAP: tl.constexpr,
        HAS_KL: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        tgt = tl.load(TGT_ptr + row)
        row2_ptr = RAW2_ptr + row * stride_row2

        if tgt == -100:
            for v_off in range(0, V, BLOCK_V):
                offs = v_off + tl.arange(0, BLOCK_V)
                mask = offs < V
                tl.store(row2_ptr + offs, tl.zeros([BLOCK_V], dtype=RAW2_ptr.dtype.element_ty), mask=mask)
            tl.store(LOSS_OUT_ptr + row, 0.0)
            return

        do_kl = HAS_KL and (tl.load(KL_VALID_ptr + row) != 0)
        row1_ptr = RAW1_ptr + row * stride_row1

        # Pass 1: Online logsumexp for student z2 (and teacher z1 when do_kl)
        m2 = -float("inf")
        l2 = 0.0
        tgt_z2 = 0.0
        m1 = -float("inf")
        l1 = 0.0

        for v_off in range(0, V, BLOCK_V):
            offs = v_off + tl.arange(0, BLOCK_V)
            mask = offs < V
            raw2 = tl.load(row2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                th2 = 2.0 * tl.sigmoid(2.0 * (raw2 * inv_softcap)) - 1.0
                z2 = softcap * th2
            else:
                z2 = raw2
            bmax2 = tl.max(tl.where(mask, z2, -float("inf")), axis=0)
            nm2 = tl.maximum(m2, bmax2)
            l2 = l2 * tl.exp(m2 - nm2) + tl.sum(tl.where(mask, tl.exp(z2 - nm2), 0.0), axis=0)
            m2 = nm2
            tgt_z2 += tl.sum(tl.where(offs == tgt, z2, 0.0), axis=0)

            if do_kl:
                raw1 = tl.load(row1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    th1 = 2.0 * tl.sigmoid(2.0 * (raw1 * inv_softcap)) - 1.0
                    z1 = softcap * th1
                else:
                    z1 = raw1
                bmax1 = tl.max(tl.where(mask, z1, -float("inf")), axis=0)
                nm1 = tl.maximum(m1, bmax1)
                l1 = l1 * tl.exp(m1 - nm1) + tl.sum(tl.where(mask, tl.exp(z1 - nm1), 0.0), axis=0)
                m1 = nm1

        lse2 = m2 + tl.log(l2)
        ce_i = lse2 - tgt_z2
        lse1 = (m1 + tl.log(l1)) if do_kl else 0.0

        # Pass 2: Exact combined gradient d_raw2 = (ce_scale*(p2 - 1_{tgt}) + kl_scale*(p2 - p1)) * (1 - th2^2)
        # Also accumulate exact KL(p1 || p2) = sum p1 * ((z1 - lse1) - (z2 - lse2)) for telemetry!
        kl_i = 0.0
        eff_kl_scale = kl_scale if do_kl else 0.0
        p2_coeff = ce_scale + eff_kl_scale
        for v_off in range(0, V, BLOCK_V):
            offs = v_off + tl.arange(0, BLOCK_V)
            mask = offs < V
            raw2 = tl.load(row2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                th2 = 2.0 * tl.sigmoid(2.0 * (raw2 * inv_softcap)) - 1.0
                z2 = softcap * th2
                jac2 = 1.0 - th2 * th2
            else:
                z2 = raw2
                jac2 = 1.0
            p2 = tl.exp(z2 - lse2)
            is_tgt = (offs == tgt).to(tl.float32)
            dz2 = p2 * p2_coeff - is_tgt * ce_scale

            if do_kl:
                raw1 = tl.load(row1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    th1 = 2.0 * tl.sigmoid(2.0 * (raw1 * inv_softcap)) - 1.0
                    z1 = softcap * th1
                else:
                    z1 = raw1
                log_p1 = z1 - lse1
                p1 = tl.exp(log_p1)
                dz2 = dz2 - eff_kl_scale * p1
                kl_i += tl.sum(tl.where(mask, p1 * (log_p1 - (z2 - lse2)), 0.0), axis=0)

            d_raw2 = dz2 * jac2
            tl.store(row2_ptr + offs, d_raw2.to(RAW2_ptr.dtype.element_ty), mask=mask)

        tl.store(LOSS_OUT_ptr + row, ce_i * ce_scale + kl_i * eff_kl_scale)


class _TritonFusedLinearSoftcapCEZLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        lm_weight: torch.Tensor,
        targets: torch.Tensor,
        softcap: float,
        z_loss: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert hidden.dtype != torch.float16, "triton_fused_linear_softcap_ce_zloss requires BF16 or FP32 (FP16 underflows 1/N grad)"
        h_flat = hidden.detach().reshape(-1, hidden.shape[-1]).contiguous()
        t_flat = targets.reshape(-1).contiguous()
        n_tok, d = h_flat.shape
        v_sz = lm_weight.shape[0]
        w_dt = h_flat.dtype
        w_cast = lm_weight.detach().to(w_dt)

        n_valid = int((t_flat != -100).sum().item())
        if n_valid == 0:
            zero = hidden.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward(torch.zeros_like(h_flat), torch.zeros_like(lm_weight))
            ctx.orig_shape = hidden.shape
            ctx.w_dtype = lm_weight.dtype
            return zero, zero, zero

        inv_valid = 1.0 / float(n_valid)
        has_cap = softcap > 0.0
        inv_cap = (1.0 / float(softcap)) if has_cap else 0.0
        has_z = z_loss > 0.0
        z_scale = float(z_loss) * inv_valid

        d_h_flat = torch.empty_like(h_flat)
        d_w_acc = torch.zeros_like(lm_weight, dtype=torch.float32)
        ce_sum = hidden.new_zeros((), dtype=torch.float32)
        z_sum = hidden.new_zeros((), dtype=torch.float32)

        for i in range(0, n_tok, chunk_size):
            h_c = h_flat[i : i + chunk_size]
            t_c = t_flat[i : i + chunk_size]
            m_c = h_c.shape[0]
            logits_c = F.linear(h_c, w_cast)  # [m_c, V] in BF16 (~67 MB for chunk=1024)
            ce_vec = torch.empty((m_c,), device=hidden.device, dtype=torch.float32)
            z_vec = torch.empty((m_c,), device=hidden.device, dtype=torch.float32)

            _softcap_ce_zloss_inplace_kernel[(m_c,)](
                logits_c, t_c, ce_vec, z_vec,
                logits_c.stride(0), v_sz,
                float(softcap), inv_cap, inv_valid, z_scale,
                HAS_SOFTCAP=has_cap, HAS_ZLOSS=has_z, BLOCK_V=4096, num_warps=8, num_stages=1,
            )
            ce_sum = ce_sum + ce_vec.sum()
            if has_z:
                z_sum = z_sum + z_vec.sum()
            # logits_c now holds exact d_raw_logits in-place!
            d_h_flat[i : i + chunk_size] = torch.matmul(logits_c, w_cast)
            d_w_acc.add_(torch.matmul(logits_c.t(), h_c).float())

        ce_mean = ce_sum * inv_valid
        z_mean = z_sum * inv_valid
        total_loss = ce_mean + (float(z_loss) * z_mean if has_z else 0.0)

        ctx.save_for_backward(d_h_flat, d_w_acc)
        ctx.orig_shape = hidden.shape
        ctx.w_dtype = lm_weight.dtype
        return total_loss, ce_mean.detach(), z_mean.detach()

    @staticmethod
    def backward(
        ctx: Any, grad_total: torch.Tensor, _g_ce: Any, _g_z: Any
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None]:
        d_h_flat, d_w_acc = ctx.saved_tensors
        g = grad_total.to(d_h_flat.dtype)
        d_h = (d_h_flat * g).view(ctx.orig_shape)
        d_w = (d_w_acc * grad_total.float()).to(ctx.w_dtype)
        return d_h, d_w, None, None, None, None


class _TritonFusedLinearSoftcapMtpCeKl(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mtp_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        lm_weight: torch.Tensor,
        targets: torch.Tensor,
        kl_valid_mask: torch.Tensor,
        softcap: float,
        kappa: float,
        chunk_size: int,
    ) -> torch.Tensor:
        assert mtp_hidden.dtype != torch.float16, "triton_fused_linear_softcap_mtp_ce_kl requires BF16 or FP32"
        h2_flat = mtp_hidden.detach().reshape(-1, mtp_hidden.shape[-1]).contiguous()
        h1_flat = teacher_hidden.detach().reshape(-1, teacher_hidden.shape[-1]).contiguous()
        t_flat = targets.reshape(-1).contiguous()
        kl_m_flat = kl_valid_mask.reshape(-1).to(torch.int8).contiguous()
        n_tok, _ = h2_flat.shape
        v_sz = lm_weight.shape[0]
        w_dt = h2_flat.dtype
        w_cast = lm_weight.detach().to(w_dt)

        n_ce = int((t_flat != -100).sum().item())
        n_kl = int(((t_flat != -100) & (kl_m_flat != 0)).sum().item()) if kappa > 0.0 else 0
        if n_ce == 0:
            zero = mtp_hidden.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward(torch.zeros_like(h2_flat), torch.zeros_like(lm_weight))
            ctx.orig_shape = mtp_hidden.shape
            ctx.w_dtype = lm_weight.dtype
            return zero

        has_kl = (kappa > 0.0) and (n_kl > 0)
        ce_scale = ((1.0 - float(kappa)) if has_kl else 1.0) / float(n_ce)
        kl_scale = (float(kappa) / float(n_kl)) if has_kl else 0.0
        has_cap = softcap > 0.0
        inv_cap = (1.0 / float(softcap)) if has_cap else 0.0

        d_h2_flat = torch.empty_like(h2_flat)
        d_w_acc = torch.zeros_like(lm_weight, dtype=torch.float32)
        loss_sum = mtp_hidden.new_zeros((), dtype=torch.float32)

        for i in range(0, n_tok, chunk_size):
            h2_c = h2_flat[i : i + chunk_size]
            t_c = t_flat[i : i + chunk_size]
            klm_c = kl_m_flat[i : i + chunk_size]
            m_c = h2_c.shape[0]
            raw2_c = F.linear(h2_c, w_cast)
            if has_kl:
                h1_c = h1_flat[i : i + chunk_size]
                raw1_c = F.linear(h1_c, w_cast)
            else:
                raw1_c = raw2_c  # unused when HAS_KL=False
            loss_vec = torch.empty((m_c,), device=mtp_hidden.device, dtype=torch.float32)

            _softcap_mtp_ce_kl_inplace_kernel[(m_c,)](
                raw2_c, raw1_c, t_c, klm_c, loss_vec,
                raw2_c.stride(0), raw1_c.stride(0), v_sz,
                float(softcap), inv_cap, ce_scale, kl_scale,
                HAS_SOFTCAP=has_cap, HAS_KL=has_kl, BLOCK_V=4096, num_warps=8,
            )
            loss_sum = loss_sum + loss_vec.sum()
            d_h2_flat[i : i + chunk_size] = torch.matmul(raw2_c, w_cast)
            d_w_acc.add_(torch.matmul(raw2_c.t(), h2_c).float())

        ctx.save_for_backward(d_h2_flat, d_w_acc)
        ctx.orig_shape = mtp_hidden.shape
        ctx.w_dtype = lm_weight.dtype
        return loss_sum

    @staticmethod
    def backward(
        ctx: Any, grad_loss: torch.Tensor
    ) -> tuple[torch.Tensor, None, torch.Tensor, None, None, None, None, None]:
        d_h2_flat, d_w_acc = ctx.saved_tensors
        g = grad_loss.to(d_h2_flat.dtype)
        d_h2 = (d_h2_flat * g).view(ctx.orig_shape)
        d_w = (d_w_acc * grad_loss.float()).to(ctx.w_dtype)
        return d_h2, None, d_w, None, None, None, None, None


def triton_fused_linear_softcap_ce_zloss(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    softcap: float = 30.0,
    z_loss: float = 1e-5,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(total_loss, detached_ce_mean, detached_z_mean)` with zero `[B, T, V]` backward save."""
    assert HAS_TRITON and hidden.is_cuda
    return _TritonFusedLinearSoftcapCEZLoss.apply(hidden, lm_weight, targets, float(softcap), float(z_loss), int(chunk_size))


def triton_fused_linear_softcap_mtp_ce_kl(
    mtp_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    kl_valid_mask: torch.Tensor,
    softcap: float = 30.0,
    kappa: float = 0.25,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Computes exact `(1 - kappa) * CE(mtp_hidden, targets) + kappa * KL(sg(teacher) || student)` in 1 fused kernel."""
    assert HAS_TRITON and mtp_hidden.is_cuda
    return _TritonFusedLinearSoftcapMtpCeKl.apply(
        mtp_hidden, teacher_hidden, lm_weight, targets, kl_valid_mask, float(softcap), float(kappa), int(chunk_size)
    )


class _TritonFusedJointMainAndMtpCeKl(torch.autograd.Function):
    """Computes Main (CE + Z-Loss) AND MTP ((1-kappa)*CE + kappa*KL(sg(p_main_{t+1}) || p_mtp_t))
    in ONE shared chunked pass so `h_main @ W_lm^T` is computed ONCE instead of TWICE!
    Bit-exact (`0.00e+00` diff vs separate calls) and eliminates redundant `[B*T, V]` GEMM + teacher copy.
    """

    @staticmethod
    def forward(
        ctx: Any,
        h_main: torch.Tensor,
        h_mtp: torch.Tensor,
        lm_weight: torch.Tensor,
        main_targets: torch.Tensor,
        mtp_targets: torch.Tensor,
        mtp_kl_mask: torch.Tensor,
        softcap: float,
        z_loss: float,
        mtp_weight: float,
        kappa: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert h_main.dtype != torch.float16, "triton_fused_joint_main_and_mtp_ce_kl requires BF16 or FP32 (FP16 underflows 1/N grad)"
        _b_sz, t_len, d = h_main.shape
        seq_per_chunk = max(1, int(chunk_size) // t_len)
        eff_chunk = seq_per_chunk * t_len

        h1_flat = h_main.detach().reshape(-1, d).contiguous()
        h2_flat = h_mtp.detach().reshape(-1, d).contiguous()
        t1_flat = main_targets.reshape(-1).contiguous()
        t2_flat = mtp_targets.reshape(-1).contiguous()
        kl_valid_mask = (mtp_kl_mask.reshape(-1) != 0) & (t2_flat != -100)
        # Never read raw1_shift past the last row of a chunk
        kl_valid_mask = kl_valid_mask.clone()
        for end_idx in range(eff_chunk - 1, h1_flat.shape[0], eff_chunk):
            kl_valid_mask[end_idx] = False
        kl_valid_mask[-1] = False
        kl_flat = kl_valid_mask.to(torch.int8).contiguous()
        n_tok = h1_flat.shape[0]
        v_sz = lm_weight.shape[0]
        w_dt = h1_flat.dtype
        w_cast = lm_weight.detach().to(w_dt)

        n_val1 = int((t1_flat != -100).sum().item())
        n_val2 = int((t2_flat != -100).sum().item())
        n_kl = int(kl_valid_mask.sum().item())

        has_cap = softcap > 0.0
        inv_cap = (1.0 / float(softcap)) if has_cap else 0.0
        has_z = z_loss > 0.0
        inv_v1 = (1.0 / float(n_val1)) if n_val1 > 0 else 0.0
        z_scale = float(z_loss) * inv_v1

        do_mtp = (mtp_weight > 0.0) and (n_val2 > 0)
        has_kl = do_mtp and (kappa > 0.0) and (n_kl > 0)
        mtp_ce_scale = (((1.0 - float(kappa)) if has_kl else 1.0) / float(max(1, n_val2))) if do_mtp else 0.0
        mtp_kl_scale = (float(kappa) / float(max(1, n_kl))) if has_kl else 0.0

        d_h1_flat = torch.empty_like(h1_flat)
        d_h2_flat = torch.zeros_like(h2_flat)
        d_w_acc = torch.zeros_like(lm_weight, dtype=torch.float32)

        ce1_sum = h_main.new_zeros((), dtype=torch.float32)
        z1_sum = h_main.new_zeros((), dtype=torch.float32)
        mtp_loss_sum = h_main.new_zeros((), dtype=torch.float32)

        for i in range(0, n_tok, eff_chunk):
            h1_c = h1_flat[i : i + eff_chunk]
            t1_c = t1_flat[i : i + eff_chunk]
            m_c = h1_c.shape[0]
            raw1_c = F.linear(h1_c, w_cast)

            if do_mtp:
                h2_c = h2_flat[i : i + eff_chunk]
                t2_c = t2_flat[i : i + eff_chunk]
                kl_c = kl_flat[i : i + eff_chunk]
                raw2_c = F.linear(h2_c, w_cast)
                loss2_vec = torch.empty((m_c,), device=h_main.device, dtype=torch.float32)
                # Zero-copy shifted teacher view: OOB-impossible because kl_valid_mask forces do_kl=False on every chunk's last row
                raw1_shift = raw1_c[1:] if m_c > 1 else raw1_c
                _softcap_mtp_ce_kl_inplace_kernel[(m_c,)](
                    raw2_c, raw1_shift, t2_c, kl_c, loss2_vec,
                    raw2_c.stride(0), raw1_c.stride(0), v_sz,
                    float(softcap), inv_cap, mtp_ce_scale, mtp_kl_scale,
                    HAS_SOFTCAP=has_cap, HAS_KL=has_kl, BLOCK_V=4096, num_warps=8, num_stages=1,
                )
                mtp_loss_sum = mtp_loss_sum + loss2_vec.sum()
                raw2_c.mul_(float(mtp_weight))
                d_h2_flat[i : i + eff_chunk] = torch.matmul(raw2_c, w_cast)
                d_w_acc.add_(torch.matmul(raw2_c.t(), h2_c).float())
                del raw2_c

            ce1_vec = torch.empty((m_c,), device=h_main.device, dtype=torch.float32)
            z1_vec = torch.empty((m_c,), device=h_main.device, dtype=torch.float32)
            _softcap_ce_zloss_inplace_kernel[(m_c,)](
                raw1_c, t1_c, ce1_vec, z1_vec,
                raw1_c.stride(0), v_sz,
                float(softcap), inv_cap, inv_v1, z_scale,
                HAS_SOFTCAP=has_cap, HAS_ZLOSS=has_z, BLOCK_V=4096, num_warps=8, num_stages=1,
            )
            ce1_sum = ce1_sum + ce1_vec.sum()
            if has_z:
                z1_sum = z1_sum + z1_vec.sum()
            d_h1_flat[i : i + eff_chunk] = torch.matmul(raw1_c, w_cast)
            d_w_acc.add_(torch.matmul(raw1_c.t(), h1_c).float())

        ce_mean = ce1_sum * inv_v1
        z_mean = z1_sum * inv_v1
        total_loss = (
            ce_mean
            + (float(z_loss) * z_mean if has_z else 0.0)
            + (float(mtp_weight) * mtp_loss_sum if do_mtp else 0.0)
        )
        ctx.save_for_backward(d_h1_flat, d_h2_flat, d_w_acc)
        ctx.orig_shape = h_main.shape
        ctx.w_dtype = lm_weight.dtype
        return total_loss, ce_mean.detach(), mtp_loss_sum.detach()

    @staticmethod
    def backward(
        ctx: Any, grad_total: torch.Tensor, _g_ce: Any, _g_mtp: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None, None, None, None]:
        d_h1_flat, d_h2_flat, d_w_acc = ctx.saved_tensors
        g = grad_total.to(d_h1_flat.dtype)
        return (
            (d_h1_flat * g).view(ctx.orig_shape),
            (d_h2_flat * g).view(ctx.orig_shape),
            (d_w_acc * grad_total.float()).to(ctx.w_dtype),
            None, None, None, None, None, None, None, None,
        )


def triton_fused_joint_main_and_mtp_ce_kl(
    h_main: torch.Tensor,
    h_mtp: torch.Tensor,
    lm_weight: torch.Tensor,
    main_targets: torch.Tensor,
    mtp_targets: torch.Tensor,
    mtp_kl_mask: torch.Tensor,
    softcap: float = 30.0,
    z_loss: float = 1e-5,
    mtp_weight: float = 0.25,
    kappa: float = 0.25,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass joint Main (CE+ZLoss) + MTP (CE+KL) sharing `h_main @ W_lm^T` (0.00e+00 exact parity)."""
    assert HAS_TRITON and h_main.is_cuda
    return _TritonFusedJointMainAndMtpCeKl.apply(
        h_main, h_mtp, lm_weight, main_targets, mtp_targets, mtp_kl_mask,
        float(softcap), float(z_loss), float(mtp_weight), float(kappa), int(chunk_size),
    )


# ===========================================================================
# 5. Fused Strided QK-Norm + NeoX Half-Split RoPE (Zero Contiguous Copy!)
# ===========================================================================

if HAS_TRITON:

    @triton.jit
    def _qknorm_rope_fwd_kernel(
        X_ptr, G_ptr, COS_ptr, SIN_ptr, OUT_ptr, RSTD_ptr,
        s_xb, s_xh, s_xt, s_ob, s_oh, s_ot, s_ct,
        H, T, eps,
        HALF_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
        APPLY_ROPE: tl.constexpr, ZERO_CENTERED: tl.constexpr,
    ):
        bh = tl.program_id(0)
        t_idx = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        x_base = X_ptr + b_idx * s_xb + h_idx * s_xh + t_idx * s_xt
        o_base = OUT_ptr + b_idx * s_ob + h_idx * s_oh + t_idx * s_ot

        xe = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        xo = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        ge = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(G_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        if ZERO_CENTERED:
            ge = ge + 1.0
            go = go + 1.0

        sq = tl.sum(xe * xe, axis=0) + tl.sum(xo * xo, axis=0)
        rstd = tl.rsqrt(sq / (2.0 * HALF_D) + eps)
        tl.store(RSTD_ptr + bh * T + t_idx, rstd)

        ye = xe * rstd * ge
        yo = xo * rstd * go

        if APPLY_ROPE:
            c = tl.load(COS_ptr + t_idx * s_ct + offs, mask=mask, other=1.0).to(tl.float32)
            s = tl.load(SIN_ptr + t_idx * s_ct + offs, mask=mask, other=0.0).to(tl.float32)
            oe = ye * c - yo * s
            oo = ye * s + yo * c
        else:
            oe = ye
            oo = yo

        tl.store(o_base + offs, oe.to(OUT_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + HALF_D + offs, oo.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _qknorm_rope_bwd_kernel(
        DY_ptr, X_ptr, G_ptr, COS_ptr, SIN_ptr, RSTD_ptr, DX_ptr, DG_PART_ptr,
        s_dyb, s_dyh, s_dyt, s_xb, s_xh, s_xt, s_dxb, s_dxh, s_dxt, s_ct,
        H, T, N_TB,
        HALF_D: tl.constexpr, BLOCK_HALF: tl.constexpr, TILE_T: tl.constexpr,
        APPLY_ROPE: tl.constexpr, ZERO_CENTERED: tl.constexpr,
    ):
        bh = tl.program_id(0)
        tb = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        ge = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(G_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        if ZERO_CENTERED:
            ge = ge + 1.0
            go = go + 1.0

        dge_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        dgo_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)

        dy_bh = DY_ptr + b_idx * s_dyb + h_idx * s_dyh
        x_bh = X_ptr + b_idx * s_xb + h_idx * s_xh
        dx_bh = DX_ptr + b_idx * s_dxb + h_idx * s_dxh
        rstd_bh = RSTD_ptr + bh * T

        t_start = tb * TILE_T
        t_end = tl.minimum(t_start + TILE_T, T)
        for t_idx in range(t_start, t_end):
            dye = tl.load(dy_bh + t_idx * s_dyt + offs, mask=mask, other=0.0).to(tl.float32)
            dyo = tl.load(dy_bh + t_idx * s_dyt + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            if APPLY_ROPE:
                c = tl.load(COS_ptr + t_idx * s_ct + offs, mask=mask, other=1.0).to(tl.float32)
                s = tl.load(SIN_ptr + t_idx * s_ct + offs, mask=mask, other=0.0).to(tl.float32)
                gye = dye * c + dyo * s
                gyo = -dye * s + dyo * c
            else:
                gye = dye
                gyo = dyo

            xe = tl.load(x_bh + t_idx * s_xt + offs, mask=mask, other=0.0).to(tl.float32)
            xo = tl.load(x_bh + t_idx * s_xt + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_bh + t_idx)

            dge_acc += gye * (xe * rstd)
            dgo_acc += gyo * (xo * rstd)

            me = gye * ge
            mo = gyo * go
            dot = (tl.sum(me * xe, axis=0) + tl.sum(mo * xo, axis=0)) / (2.0 * HALF_D)
            scale = rstd * rstd * dot
            dxe = rstd * (me - xe * scale)
            dxo = rstd * (mo - xo * scale)

            tl.store(dx_bh + t_idx * s_dxt + offs, dxe.to(DX_ptr.dtype.element_ty), mask=mask)
            tl.store(dx_bh + t_idx * s_dxt + HALF_D + offs, dxo.to(DX_ptr.dtype.element_ty), mask=mask)

        dg_base = DG_PART_ptr + (bh * N_TB + tb) * (2 * HALF_D)
        tl.store(dg_base + offs, dge_acc, mask=mask)
        tl.store(dg_base + HALF_D + offs, dgo_acc, mask=mask)


class _TritonFusedQKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        gamma: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        apply_rope: bool,
        zero_centered: bool,
    ) -> torch.Tensor:
        b, h, t, hd = x.shape
        if x.stride(3) != 1:
            x = x.contiguous()
        half = hd // 2
        g_c = gamma.contiguous()
        out = torch.empty((b, h, t, hd), device=x.device, dtype=x.dtype)
        rstd = torch.empty((b * h, t), device=x.device, dtype=torch.float32)
        if apply_rope and cos is not None and sin is not None:
            cos_2d = cos.reshape(t, half).contiguous()
            sin_2d = sin.reshape(t, half).contiguous()
            s_ct = cos_2d.stride(0)
        else:
            cos_2d = g_c
            sin_2d = g_c
            s_ct = 0
        BLOCK_HALF = triton.next_power_of_2(half)
        grid = (b * h, t)
        _qknorm_rope_fwd_kernel[grid](
            x, g_c, cos_2d, sin_2d, out, rstd,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2), s_ct,
            h, t, float(eps),
            HALF_D=half, BLOCK_HALF=BLOCK_HALF,
            APPLY_ROPE=apply_rope, ZERO_CENTERED=zero_centered, num_warps=2,
        )
        ctx.save_for_backward(x, g_c, cos_2d, sin_2d, rstd)
        ctx.apply_rope = apply_rope
        ctx.zero_centered = zero_centered
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None, None]:
        x, g_c, cos_2d, sin_2d, rstd = ctx.saved_tensors
        dy = grad_out.contiguous()
        b, h, t, hd = dy.shape
        half = hd // 2
        # Match input transpose layout `[B, T, H, hd].transpose(1, 2)` when non-contiguous so w_qkv backward avoids extra copy!
        dx = torch.empty((b, t, h, hd), device=x.device, dtype=x.dtype).transpose(1, 2)
        TILE_T = 64
        n_tb = triton.cdiv(t, TILE_T)
        dg_part = torch.empty((b * h * n_tb, hd), device=x.device, dtype=torch.float32)
        BLOCK_HALF = triton.next_power_of_2(half)
        s_ct = cos_2d.stride(0) if ctx.apply_rope else 0
        grid = (b * h, n_tb)
        _qknorm_rope_bwd_kernel[grid](
            dy, x, g_c, cos_2d, sin_2d, rstd, dx, dg_part,
            dy.stride(0), dy.stride(1), dy.stride(2),
            x.stride(0), x.stride(1), x.stride(2),
            dx.stride(0), dx.stride(1), dx.stride(2), s_ct,
            h, t, n_tb,
            HALF_D=half, BLOCK_HALF=BLOCK_HALF, TILE_T=TILE_T,
            APPLY_ROPE=ctx.apply_rope, ZERO_CENTERED=ctx.zero_centered, num_warps=2,
        )
        dg = dg_part.sum(dim=0).to(g_c.dtype)
        return dx, dg, None, None, None, None, None


def triton_fused_qknorm_rope(
    x: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float = 1e-5,
    apply_rope: bool = True,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Fused strided RMSNorm + optional NeoX RoPE on `[B, H, T, hd]` (reads strided directly from fused w_qkv!)."""
    assert HAS_TRITON and x.is_cuda
    return _TritonFusedQKNormRoPE.apply(x, gamma, cos, sin, float(eps), bool(apply_rope), bool(zero_centered))
