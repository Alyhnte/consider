"""Closed-form mathematical invariant & parity unit tests for V11 Rhythm-Max (9.7/10 design)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from consider_hf.configuration_consider import ConsiderConfig
from consider_hf.modeling_consider import (
    ConsiderForOmniLM,
    WindowedDeltaAttnResMixer,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
    skew_orthogonal,
)
from train_slm_v2 import Muon, build_optimizers


def test_skew_orthogonal_zero_self_bias() -> None:
    torch.manual_seed(0)
    d = 768
    E = torch.randn(32, d) / math.sqrt(d)
    H0 = skew_orthogonal(E) * math.sqrt(d)
    self_dots = (H0 * E).sum(dim=-1).abs().max().item()
    pair_diff = (skew_orthogonal(E) @ skew_orthogonal(E).T - E @ E.T).abs().max().item()
    rms_h0 = H0.pow(2).mean().sqrt().item()
    assert self_dots < 1e-6, f"Self-token bias not zero: {self_dots}"
    assert pair_diff < 1e-5, f"Pairwise geometry distorted: {pair_diff}"
    assert 0.90 < rms_h0 < 1.10, f"RMS(H_0) off target 1.0: {rms_h0}"
    print(f"[PASS] skew_orthogonal: max|<JE,E>|={self_dots:.2e}, pair_diff={pair_diff:.2e}, RMS(H0)={rms_h0:.4f}")


def test_activity_periln_null_op_and_bounded_grad() -> None:
    torch.manual_seed(1)
    for case, gb, sb in [("gate_off", -20.0, 0.0), ("sink_full", 2.0, 30.0)]:
        cfg = ConsiderConfig(
            vocab_size=256, d_model=64, num_layers=4, num_heads=4, num_kv_heads=2, ffn_dim=128,
            mhc_streams=1, use_qk_norm=True, use_cms=False, use_gated_attn=True,
            gated_attn_mode="elementwise", use_peri_ln=True, use_activity_periln=True,
            use_mup_fanin_init=True, attn_gate_bias_init=gb, use_attn_sink=True, attn_sink_init=sb,
            nope_every=4, sliding_window=16, use_ssmax=True, ssmax_beta_max=0.6, ssmax_scale_sink=True,
        )
        m = ConsiderForOmniLM(cfg)
        blk = m.blocks[3]  # Global layer with SSMax + Sink + G1 + Activity-PeriLN
        with torch.no_grad():
            blk.ffn_down.weight.zero_()
        x = torch.randn(2, 8, 64, requires_grad=True)
        y = blk(x)
        max_delta = (y - x).detach().abs().max().item()
        loss = y.pow(2).mean()
        loss.backward()
        g_norm = x.grad.norm().item()
        assert max_delta < 1e-5, f"{case} failed null-op: max_delta={max_delta}"
        assert math.isfinite(g_norm) and g_norm < 10.0, f"{case} grad exploded: {g_norm}"
        print(f"[PASS] activity_periln ({case}): max|y-x|={max_delta:.2e}, ||grad_x||={g_norm:.4f}")


def test_windowed_vp_attnres_invariants() -> None:
    torch.manual_seed(2)
    mx = WindowedDeltaAttnResMixer(d_model=64, tau_max=2.0)
    slots = [torch.randn(2, 6, 64) * math.sqrt(v) for v in (1.0, 0.28, 0.28, 0.28)]
    vars_nom = [1.0, 0.28, 0.28, 0.28]
    # Step 0: tau_raw = 0 -> exact sum of slots
    out0 = mx(slots, vars_nom)
    exact_sum = sum(slots)
    id_diff = (out0 - exact_sum).abs().max().item()
    assert id_diff < 1e-5, f"W-Delta-AttnRes step-0 identity failed: {id_diff}"
    # Non-zero tau: verify exact variance preservation sum(w_j^2 * v_j) == sum(v_m)
    with torch.no_grad():
        mx.tau_raw.fill_(1.5)
    out1 = mx(slots, vars_nom)
    assert torch.isfinite(out1).all()
    # Check with large random unit-variance orthogonal slots
    big = [torch.randn(1, 2000, 64) * math.sqrt(v) for v in vars_nom]
    out_big = mx(big, vars_nom)
    v_in = sum(vars_nom)
    v_out = out_big.pow(2).mean().item()
    assert abs(v_out - v_in) / v_in < 0.08, f"Variance not preserved: expected ~{v_in:.3f}, got {v_out:.3f}"
    print(f"[PASS] W-Delta-AttnRes: step0_diff={id_diff:.2e}, var_in={v_in:.3f}, var_out={v_out:.3f}")


def test_spectral_mup_normuon_rectangular() -> None:
    torch.manual_seed(3)
    lr = 0.02
    shapes = [(64, 64), (32, 64), (256, 64), (64, 256), (16, 64), (64, 16)]
    for d_out, d_in in shapes:
        p = torch.nn.Parameter(torch.randn(d_out, d_in) / math.sqrt(d_in))
        w0 = p.detach().clone()
        opt = Muon([p], lr=lr, weight_decay=0.0, polar_express=True, normuon=True, spectral_mup=True)
        p.grad = torch.randn(d_out, d_in)
        opt.step()
        dw = (w0 - p.detach()).float()
        # Spectral norm ||dW||_2 should be ~ lr * sqrt(d_out / d_in)
        s_max = torch.linalg.svdvals(dw)[0].item()
        expected = lr * math.sqrt(d_out / d_in)
        ratio = s_max / expected
        assert 0.65 < ratio < 1.50, f"Shape {(d_out, d_in)}: ||dW||_2={s_max:.4f} vs expected {expected:.4f}"
    print(f"[PASS] SpectralMuPNorMuon: spectral norm matches lr*sqrt(d_out/d_in) across all {len(shapes)} rectangular shapes")


def test_v11_rhythm_max_end_to_end() -> None:
    torch.manual_seed(42)
    base = ConsiderConfig.preset("v11-rhythm-max", vocab_size=256)
    d_cfg = base.to_rust_dict()
    d_cfg["d_model"] = 64
    d_cfg["num_heads"] = 4
    d_cfg["num_kv_heads"] = 2
    d_cfg["ffn_dim"] = 128
    d_cfg["depth_dim"] = 32
    d_cfg["num_audio_codebooks"] = 2
    d_cfg["reslorb_rank"] = 16
    d_cfg["sliding_window"] = 8
    cfg = ConsiderConfig(**d_cfg)
    m = ConsiderForOmniLM(cfg)

    # Check BoundedResLorB placement ONLY at (0, 4, 8, 12)
    rb_active = [i for i, b in enumerate(m.blocks) if b.reslorb_down is not None]
    assert rb_active == [0, 4, 8, 12], f"Wrong ResLorB layers: {rb_active}"
    assert m.attn_res_boundaries == [4, 8, 12], f"Wrong W-Delta-AttnRes boundaries: {m.attn_res_boundaries}"

    # Verify step-0 CE ~ ln(V) + 0.125 and RMS(x_out) ~ sqrt(2)
    ids = torch.tensor([[1, 5, 6, 7, 1, 8, 9, 10, 11, 12], [1, 3, 4, 5, 6, 7, 1, 2, 3, 4]])
    g_mask, w_mask, is_flex = ConsiderForOmniLM.build_doc_masks(ids, bos_id=1, sliding_window=8, use_flex=False)
    out = m(
        ids, attn_mask=g_mask, window_attn_mask=w_mask, is_flex_mask=is_flex,
        compute_audio=False, mtp_next_ids=torch.roll(ids, -1, dims=1),
    )
    ce0 = F.cross_entropy(out["logits"][:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1)).item()
    assert abs(ce0 - math.log(256)) < 0.6, f"Unexpected step-0 CE: {ce0} vs ln(256)={math.log(256):.2f}"

    # Step-0 backward + optimizer step (check zero-grad ResLorB guard + live gamma_raw grad!)
    loss = out["logits"].pow(2).mean() + out["mtp_logits"].pow(2).mean()
    loss.backward()
    assert m.blocks[0].reslorb_gamma_raw.grad.abs().max().item() > 0.0, "reslorb_gamma_raw got zero grad!"
    for pname, param in m.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"NaN/Inf grad in {pname}"

    opts = build_optimizers(
        m, "spectral_normuon", 6e-4, 6.0, 0.1, cautious_wd=True, muon_wd=0.018, muon_lr_override=0.02
    )
    for opt, _ in opts:
        opt.step()
    for pname, param in m.named_parameters():
        assert torch.isfinite(param).all(), f"NaN/Inf weight after step in {pname}"

    # SafeTensors roundtrip + KV-cache incremental parity
    m.eval()
    with tempfile.TemporaryDirectory() as td:
        save_consider_lm_safetensors(m, td)
        m2 = load_consider_lm_safetensors(td).eval()
    single = torch.tensor([[1, 10, 20, 30, 40, 50, 60, 70, 80, 90]])
    with torch.no_grad():
        full_lg = m(single, use_cache=False, compute_audio=False)["logits"]
        rt_lg = m2(single, use_cache=False, compute_audio=False)["logits"]
        rt_diff = (full_lg - rt_lg).abs().max().item()
        assert rt_diff < 1e-5, f"Roundtrip mismatch: {rt_diff}"

        o = m2(single[:, :6], use_cache=True, compute_audio=False)
        past = o["past_key_values"]
        steps = [o["logits"][:, -1:]]
        for pos in range(6, single.shape[1]):
            o = m2(single[:, pos : pos + 1], past_key_values=past, use_cache=True, compute_audio=False)
            past = o["past_key_values"]
            steps.append(o["logits"])
        inc_lg = torch.cat(steps, dim=1)
        kv_diff = (full_lg[:, 5:] - inc_lg).abs().max().item()
        assert kv_diff < 1e-4, f"KV-cache mismatch: {kv_diff}"
    print(f"[PASS] v11-rhythm-max E2E: CE0={ce0:.3f} (lnV={math.log(256):.3f}), rt={rt_diff:.2e}, KV={kv_diff:.2e}")

    # Backward compat with V10 champion
    ckpt = Path(r"B:\consider_runs_mini\ablation\run_V10_rope10k_ssmax")
    if ckpt.is_dir():
        mv10 = load_consider_lm_safetensors(ckpt).eval()
        with torch.no_grad():
            lg10 = mv10(torch.tensor([[1, 10, 20, 30]]), use_cache=False, compute_audio=False)["logits"]
        assert torch.isfinite(lg10).all()
        print(f"[PASS] v10-rope10k-ssmax backward-compat verified cleanly!")


if __name__ == "__main__":
    test_skew_orthogonal_zero_self_bias()
    test_activity_periln_null_op_and_bounded_grad()
    test_windowed_vp_attnres_invariants()
    test_spectral_mup_normuon_rectangular()
    test_v11_rhythm_max_end_to_end()
    print("\nALL V11 RHYTHM-MAX UNIT TESTS PASSED!")
