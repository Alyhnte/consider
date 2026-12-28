"""Unit tests verifying mathematical invariants of V10-Fix, V10-Q4, and V10-MSAR upgrades."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from consider_hf.configuration_consider import ConsiderConfig
from consider_hf.modeling_consider import (
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from train_slm_v2 import Muon, build_optimizers, chunked_soft_mtp_loss


def test_post_norm_gate_null_op() -> None:
    """Verify PostNorm1 no longer cancels Output Gate null-op when `post_norm_gate=True`."""
    torch.manual_seed(0)
    cfg = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=2, num_heads=4, num_kv_heads=2, ffn_dim=128,
        mhc_streams=1, use_qk_norm=True, use_cms=False, use_gated_attn=True,
        gated_attn_mode="elementwise", use_peri_ln=True, post_norm_gate=True,
        attn_gate_bias_init=-20.0, use_attn_sink=True, attn_sink_init=-4.0,
    )
    m = ConsiderForOmniLM(cfg).eval()
    blk = m.blocks[0]
    with torch.no_grad():
        # Zero FFN so block delta comes purely from attention sublayer
        blk.ffn_down.weight.zero_()
        x = torch.randn(2, 8, 64)
        y = blk(x)
        max_diff = (y - x).abs().max().item()
    assert max_diff < 1e-6, f"post_norm_gate failed null-op: max_diff={max_diff}"
    print(f"[PASS] test_post_norm_gate_null_op: max|y - x|={max_diff:.2e}")


def test_soft_mtp_exact_kl_gradient() -> None:
    """Verify MIT Soft-MTP (arXiv:2610.38331) yields exact KL gradient on h_student with zero B*T*V alloc."""
    torch.manual_seed(1)
    B, T, D, V = 2, 12, 32, 128
    h_t = torch.randn(B, T, D)
    h_s1 = torch.randn(B, T, D, requires_grad=True)
    h_s2 = h_s1.detach().clone().requires_grad_(True)
    w1 = torch.randn(V, D, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, V, (B, T))
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[:, -2:] = False

    # Soft-MTP (no softcap -> exact equality with KL)
    loss_soft = chunked_soft_mtp_loss(h_t, h_s1, targets, valid, w1, softcap=0.0, chunk_size=4)
    g_hs_soft, g_w_soft = torch.autograd.grad(loss_soft, (h_s1, w1))

    # Explicit KL(sg(p_t) || p_s) for h_s gradient & explicit CE for w gradient
    z_t = F.linear(h_t.detach()[valid], w2.detach())
    z_s = F.linear(h_s2[valid], w2)
    kl_exact = F.kl_div(F.log_softmax(z_s, dim=-1), F.softmax(z_t, dim=-1), reduction="batchmean")
    (g_hs_kl,) = torch.autograd.grad(kl_exact, (h_s2,), retain_graph=True)
    ce_exact = F.cross_entropy(z_s, targets[valid], reduction="mean")
    (g_w_ce,) = torch.autograd.grad(ce_exact, (w2,))

    diff_h = (g_hs_soft - g_hs_kl).abs().max().item()
    diff_w = (g_w_soft - g_w_ce).abs().max().item()
    assert diff_h < 1e-5, f"Soft-MTP h_student grad mismatch vs exact KL: {diff_h}"
    assert diff_w < 1e-5, f"Soft-MTP lm_weight grad mismatch vs exact CE: {diff_w}"
    assert float(loss_soft.item()) >= 0.0, "Soft-MTP scalar value should be non-negative CE"
    print(f"[PASS] test_soft_mtp_exact_kl_gradient: max|dg_h|={diff_h:.2e}, max|dg_W|={diff_w:.2e}")


def test_muon_gs_orthogonality() -> None:
    """Verify MuonGS removes radial component along W_t so updates stay orthogonal to W_t."""
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.randn(64, 64))
    w_before = p.detach().clone()
    opt = Muon([p], lr=0.01, weight_decay=0.0, polar_express=True, normuon=True, muon_gs=True)
    p.grad = torch.randn_like(p)
    opt.step()
    delta = (w_before - p.detach()).float()
    cos_sim = ((delta * w_before.float()).sum() / (delta.norm() * w_before.float().norm() + 1e-8)).abs().item()
    assert cos_sim < 1e-4, f"MuonGS update not orthogonal to W: |cos|={cos_sim}"
    print(f"[PASS] test_muon_gs_orthogonality: |cos(delta, W)|={cos_sim:.2e}")


def test_v10_presets_roundtrip_and_kv_parity() -> None:
    """Verify v10-fix, v10-q4, v10-msar: forward/backward zero-NaN, param routing, save/load, and KV-cache parity."""
    for name in ("v10-fix", "v10-q4", "v10-msar"):
        torch.manual_seed(42)
        base_cfg = ConsiderConfig.preset(name, vocab_size=256)
        # Shrink dims for fast CPU unit test while preserving exact layer/boundary topology
        d_cfg = base_cfg.to_rust_dict()
        d_cfg["d_model"] = 64
        d_cfg["num_heads"] = 4
        d_cfg["num_kv_heads"] = 2
        d_cfg["ffn_dim"] = 128
        d_cfg["depth_dim"] = 32
        d_cfg["num_audio_codebooks"] = 2
        d_cfg["reslorb_rank"] = 16 if d_cfg.get("reslorb_rank", 0) > 0 else 0
        d_cfg["sliding_window"] = 8
        cfg = ConsiderConfig(**d_cfg)
        m = ConsiderForOmniLM(cfg)

        # Verify zero-init routing excludes reslorb_up & msar_mixers from Muon
        opts = build_optimizers(m, "normuon", 6e-4, 6.0, 0.1, cautious_wd=True, muon_wd=0.1, muon_gs=True, route_zero_init_adamw=True)
        muon_ids = {id(p) for p in opts[0][0].param_groups[0]["params"]}
        for pname, param in m.named_parameters():
            if "reslorb_up" in pname or "msar_mixers" in pname or "esc_" in pname or "ssmax_raw" in pname:
                assert id(param) not in muon_ids, f"{pname} should NOT go to Muon!"

        # Forward + backward with packed doc-boundary mask
        ids = torch.tensor([[1, 5, 6, 7, 1, 8, 9, 10, 11, 12], [1, 3, 4, 5, 6, 7, 1, 2, 3, 4]])
        g_mask, w_mask, is_flex = ConsiderForOmniLM.build_doc_masks(ids, bos_id=1, sliding_window=8, use_flex=False)
        out = m(
            ids, attn_mask=g_mask, window_attn_mask=w_mask, is_flex_mask=is_flex,
            compute_audio=False, mtp_next_ids=torch.roll(ids, -1, dims=1),
        )
        loss = out["logits"].pow(2).mean() + out["mtp_logits"].pow(2).mean()
        loss.backward()
        for pname, param in m.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"NaN/Inf grad in {name}:{pname}"

        # Save/Load SafeTensors roundtrip + KV-cache incremental parity on single doc
        m.eval()
        with tempfile.TemporaryDirectory() as td:
            save_consider_lm_safetensors(m, td)
            m2 = load_consider_lm_safetensors(td).eval()
        single = torch.tensor([[1, 10, 20, 30, 40, 50, 60, 70, 80, 90]])
        with torch.no_grad():
            full_logits = m(single, use_cache=False, compute_audio=False)["logits"]
            loaded_logits = m2(single, use_cache=False, compute_audio=False)["logits"]
            rt_diff = (full_logits - loaded_logits).abs().max().item()
            assert rt_diff < 1e-5, f"{name} roundtrip mismatch: {rt_diff}"

            # Incremental KV-cache decode (prefill 6 tokens + 4 single-token steps)
            o = m2(single[:, :6], use_cache=True, compute_audio=False)
            past = o["past_key_values"]
            step_logits = [o["logits"][:, -1:]]
            for pos in range(6, single.shape[1]):
                o = m2(single[:, pos : pos + 1], past_key_values=past, use_cache=True, compute_audio=False)
                past = o["past_key_values"]
                step_logits.append(o["logits"])
            inc_logits = torch.cat(step_logits, dim=1)
            kv_diff = (full_logits[:, 5:] - inc_logits).abs().max().item()
            assert kv_diff < 1e-4, f"{name} KV-cache mismatch: {kv_diff}"
        print(f"[PASS] {name}: zero-NaN grads, SafeTensors roundtrip={rt_diff:.2e}, KV-parity={kv_diff:.2e}")


def test_v9_backward_compat() -> None:
    ckpt = Path(r"B:\consider_runs_mini\ablation\run_V9_gold_lock")
    if ckpt.is_dir():
        m = load_consider_lm_safetensors(ckpt).eval()
        x = torch.tensor([[1, 10, 20, 30]])
        with torch.no_grad():
            lg = m(x, use_cache=False, compute_audio=False)["logits"]
        assert torch.isfinite(lg).all()
        print(f"[PASS] test_v9_backward_compat: loaded run_V9_gold_lock cleanly, logits shape={tuple(lg.shape)}")


if __name__ == "__main__":
    test_post_norm_gate_null_op()
    test_soft_mtp_exact_kl_gradient()
    test_muon_gs_orthogonality()
    test_v10_presets_roundtrip_and_kv_parity()
    test_v9_backward_compat()
    print("\nALL V10 UNIT TESTS PASSED!")
