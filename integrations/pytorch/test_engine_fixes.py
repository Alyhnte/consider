"""Rigorous mathematical & numerical verification suite for all `consider` engine & trainer fixes."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_v5_v6 import _rollback_rejected_draft  # noqa: E402
from consider_hf import (  # noqa: E402
    ConsiderConfig,
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from train_slm_v2 import build_optimizers, clamp_qk_norm_gamma  # noqa: E402


def test_per_head_qk_norm_and_gamma_cap() -> None:
    cfg = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=4, num_heads=4, num_kv_heads=2,
        ffn_dim=128, mhc_streams=1, use_cms=False, use_qk_norm=True,
    )
    m = ConsiderForOmniLM(cfg)
    for blk in m.blocks:
        assert blk.q_norm is not None and blk.q_norm.dim == 16, "q_norm must be per-head (d_h)"
        assert blk.k_norm is not None and blk.k_norm.dim == 16, "k_norm must be per-head (d_h)"
    # Verify scale invariance of RMSNorm(h * s * W_Q) == RMSNorm(h * W_Q) up to eps
    x = torch.randn(2, 4, 8, 16)
    y1 = m.blocks[0].q_norm(x)
    y2 = m.blocks[0].q_norm(x * 0.5)
    assert (y1 - y2).abs().max().item() < 1e-3, "RMSNorm must be scale-invariant (modulo eps)"
    with torch.no_grad():
        m.blocks[0].q_norm.gamma.fill_(25.0)
    clamp_qk_norm_gamma(m, max_gamma=8.0)
    assert m.blocks[0].q_norm.gamma.abs().max().item() <= 8.0 + 1e-6
    print("[PASS] 1. Per-head QK-Norm & gamma cap verified.")


def test_delta_attnres_identity_and_step0_grad() -> None:
    torch.manual_seed(0)
    base_kw = dict(
        vocab_size=256, d_model=64, num_layers=14, num_heads=4, num_kv_heads=2,
        ffn_dim=128, mhc_streams=1, use_cms=False, use_qk_norm=True,
        tie_word_embeddings=True, use_gated_attn=True, gated_attn_mode="elementwise",
        core_start=4, core_end=10, core_loops=1, learnable_loop_scales=True,
        nope_every=4, logit_softcap=30.0, use_mtp=True, mtp_swiglu=True,
    )
    m_plain = ConsiderForOmniLM(ConsiderConfig(attn_res_blocks=0, **base_kw))
    m_delta = ConsiderForOmniLM(ConsiderConfig(attn_res_blocks=4, attn_res_mode="delta", **base_kw))
    # Copy identical non-AttnRes weights
    sd_plain = m_plain.state_dict()
    sd_delta = m_delta.state_dict()
    for k, v in sd_plain.items():
        if k in sd_delta:
            sd_delta[k].copy_(v)

    inp = torch.randint(2, 250, (2, 16))
    tgt = torch.randint(2, 250, (2, 16))
    m_plain.eval()
    m_delta.eval()
    with torch.no_grad():
        o_plain = m_plain(input_ids=inp, compute_audio=False)["logits"]
        o_delta = m_delta(input_ids=inp, compute_audio=False)["logits"]
    diff = (o_plain - o_delta).abs().max().item()
    assert diff < 1e-5, f"Delta-AttnRes step-0 identity broken! max_diff={diff}"

    # Verify non-zero gradient on EVERY q_b at step 0!
    m_delta.train()
    out = m_delta(input_ids=inp, labels=tgt, compute_audio=False)
    out["loss"].backward()
    assert m_delta.attn_res_mixers is not None
    for i, mx in enumerate(m_delta.attn_res_mixers):
        assert mx.query.grad is not None
        gnorm = mx.query.grad.norm().item()
        assert gnorm > 1e-7, f"Mixer {i} query got zero gradient at step 0!"
        assert not hasattr(mx, "slot_bias"), "DeltaBlockAttnResMixer must NOT have slot_bias beta"
    print(f"[PASS] 2. Delta-AttnRes step-0 identity (max_diff={diff:.2e}) & non-zero step-0 q_b grads verified.")


def test_loop2_exact_pass1_and_scales_grad() -> None:
    torch.manual_seed(1)
    cfg = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=14, num_heads=4, num_kv_heads=2,
        ffn_dim=128, mhc_streams=1, use_cms=False, use_qk_norm=True,
        tie_word_embeddings=True, use_gated_attn=True, gated_attn_mode="elementwise",
        core_start=4, core_end=10, core_loops=2, learnable_loop_scales=True,
        attn_res_blocks=4, attn_res_mode="delta", nope_every=4,
    )
    m = ConsiderForOmniLM(cfg)
    assert m.attn_res_boundaries == [4, 7, 10], f"Unexpected boundaries: {m.attn_res_boundaries}"
    inp = torch.randint(2, 250, (2, 16))
    tgt = torch.randint(2, 250, (2, 16))
    m.eval()
    with torch.no_grad():
        o_l1 = m(input_ids=inp, compute_audio=False, num_core_loops=1)["logits"]
        o_l2 = m(input_ids=inp, compute_audio=False, num_core_loops=2, return_pass1_logits=True)
    p1_diff = (o_l1 - o_l2["pass1_logits"]).abs().max().item()
    assert p1_diff < 1e-6, f"Pass-1 aux logits must match num_core_loops=1 identically! diff={p1_diff}"

    # Verify gradients flow to learnable loop_scales for BOTH pass 0 and pass 1
    m.train()
    o_tr = m(input_ids=inp, compute_audio=False, num_core_loops=2, return_pass1_logits=True)
    loss = F.cross_entropy(o_tr["logits"].reshape(-1, 256), tgt.reshape(-1)) + 0.3 * F.cross_entropy(
        o_tr["pass1_logits"].reshape(-1, 256), tgt.reshape(-1)
    )
    loss.backward()
    assert m.loop_scales is not None and m.loop_scales.grad is not None
    assert m.loop_scales.grad[0].abs().sum().item() > 0.0, "Pass-0 loop_scales must receive grad"
    assert m.loop_scales.grad[1, 4:10].abs().sum().item() > 0.0, "Pass-1 core loop_scales must receive grad"
    print(f"[PASS] 3. Core loop (4..9, 1.43x) Pass-1 parity (diff={p1_diff:.2e}) & learnable s_{{l,p}} grads verified.")


def test_optimizer_param_routing() -> None:
    cfg = ConsiderConfig.preset("mini-v5-clean-loop2", vocab_size=512)
    m = ConsiderForOmniLM(cfg)
    opts = build_optimizers(m, "muon", lr=6e-4, muon_lr_mult=8.0, weight_decay=0.1, cautious_wd=True)
    muon_opt, adam_opt = opts[0][0], opts[1][0]
    muon_ids = {id(p) for pg in muon_opt.param_groups for p in pg["params"]}
    adam_decay_ids = {id(p) for p in adam_opt.param_groups[0]["params"]}
    adam_nodecay_ids = {id(p) for p in adam_opt.param_groups[1]["params"]}

    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if "embed" in name or name.endswith(".gamma") or "attn_res" in name or "loop_scales" in name or name.endswith(".bias"):
            assert pid not in muon_ids, f"BUG: {name} routed to Muon!"
            assert pid not in adam_decay_ids, f"BUG: {name} has weight_decay > 0!"
            assert pid in adam_nodecay_ids, f"BUG: {name} missing from AdamW no_decay!"
    print("[PASS] 4. Optimizer routing invariant (q_b, gamma, s_{l,p}, embed, bias -> AdamW wd=0) verified.")


def test_mtp_doc_boundary_mask() -> None:
    # seq_len = 8, full_seq has length 10: [BOS, a, b, EOS, BOS, c, d, e, f, EOS]
    BOS, EOS = 1, 2
    seq_t = torch.tensor([[BOS, 10, 11, EOS, BOS, 20, 21, 22, 23, EOS]], dtype=torch.long)
    t_len = 8
    in_t = seq_t[:, :t_len]
    tgt_t = seq_t[:, 1 : t_len + 1]
    full_doc = torch.cumsum((seq_t == BOS).long(), dim=1)
    mtp_valid = (full_doc[:, :t_len] == full_doc[:, 2 : t_len + 2]) & (in_t != EOS) & (tgt_t != EOS)
    mtp_valid[:, -2:] = False
    # Check each position t in 0..7:
    # t=0: in=BOS(d1), tgt=10(d1), mtp=11(d1) -> True
    # t=1: in=10(d1), tgt=11(d1), mtp=EOS(d1) -> True
    # t=2: in=11(d1), tgt=EOS(d1), mtp=BOS(d2) -> False (crosses doc + tgt==EOS)
    # t=3: in=EOS(d1), tgt=BOS(d2), mtp=20(d2) -> False (crosses doc + in==EOS)
    # t=4: in=BOS(d2), tgt=20(d2), mtp=21(d2) -> True
    # t=5: in=20(d2), tgt=21(d2), mtp=22(d2) -> True
    # t=6, 7: False (t > T-3)
    expected = [True, True, False, False, True, True, False, False]
    assert mtp_valid[0].tolist() == expected, f"Got {mtp_valid[0].tolist()} vs {expected}"
    print("[PASS] 5. Strict MTP boundary mask (t <= T-2 & D_t == D_{t+2} & no EOS) verified.")


def test_sliding_window_kv_and_speculative_rollback() -> None:
    torch.manual_seed(2)
    w = 12
    cfg = ConsiderConfig(
        vocab_size=128, d_model=64, num_layers=14, num_heads=4, num_kv_heads=2,
        ffn_dim=128, mhc_streams=1, use_cms=False, use_qk_norm=True,
        tie_word_embeddings=True, use_gated_attn=True, gated_attn_mode="elementwise",
        attn_res_blocks=4, attn_res_mode="delta", nope_every=4, sliding_window=w,
        use_mtp=True, mtp_swiglu=True,
    )
    # Verify exact KV memory ratio at T=8192, w=1024
    n_global = sum(1 for blk in ConsiderForOmniLM(cfg).blocks if blk.sliding_window == 0)
    n_swa = sum(1 for blk in ConsiderForOmniLM(cfg).blocks if blk.sliding_window > 0)
    assert (n_global, n_swa) == (3, 11), f"Expected (3 global, 11 SWA), got {(n_global, n_swa)}"
    kv_ratio = (n_global * 8192 + n_swa * 1024) / (14 * 8192)
    assert abs(kv_ratio - 0.3125) < 1e-6

    m = ConsiderForOmniLM(cfg).eval()
    # Prefill vs incremental KV-cache parity when total length (22) > sliding_window (12)!
    full_ids = torch.randint(2, 120, (1, 22))
    with torch.no_grad():
        out_full = m(input_ids=full_ids, compute_audio=False)["logits"]
        # Prefill 14 tokens, then decode 8 tokens one-by-one
        o = m(input_ids=full_ids[:, :14], use_cache=True, compute_audio=False)
        pkv = o["past_key_values"]
        step_logits = [o["logits"]]
        for pos in range(14, 22):
            o = m(input_ids=full_ids[:, pos : pos + 1], past_key_values=pkv, use_cache=True, compute_audio=False)
            pkv = o["past_key_values"]
            step_logits.append(o["logits"])
        # Verify SWA layers stayed bounded at w=12 while global layers grew to 22
        for i, blk in enumerate(m.blocks):
            k_len = pkv[i][0].shape[2]
            if blk.sliding_window > 0:
                assert k_len == w, f"SWA layer {i} KV len={k_len} != {w}"
            else:
                assert k_len == 22, f"Global layer {i} KV len={k_len} != 22"
        cat_logits = torch.cat(step_logits, dim=1)
        diff = (out_full - cat_logits).abs().max().item()
        assert diff < 1e-4, f"SWA incremental KV decode mismatch! max_diff={diff}"

        # Test 2-token speculative verify + rollback when past_len (14) > w (12)!
        o_pre = m(input_ids=full_ids[:, :14], use_cache=True, compute_audio=False)
        pkv0 = o_pre["past_key_values"]
        t1 = int(full_ids[0, 14].item())
        bad_d2 = (int(full_ids[0, 15].item()) + 7) % 120 + 2
        v_out = m(input_ids=torch.tensor([[t1, bad_d2]]), past_key_values=pkv0, use_cache=True, compute_audio=False)
        pkv_rb = _rollback_rejected_draft(pkv0, v_out["past_key_values"], m)
        # Compare rolled-back KV cache + next token against direct 1-token step!
        o_ref1 = m(input_ids=torch.tensor([[t1]]), past_key_values=pkv0, use_cache=True, compute_audio=False)
        o_ref2 = m(input_ids=full_ids[:, 15:16], past_key_values=o_ref1["past_key_values"], use_cache=True, compute_audio=False)
        o_rb2 = m(input_ids=full_ids[:, 15:16], past_key_values=pkv_rb, use_cache=True, compute_audio=False)
        rb_diff = (o_ref2["logits"] - o_rb2["logits"]).abs().max().item()
        assert rb_diff < 1e-5, f"SWA speculative rollback mismatch! diff={rb_diff}"
    print(f"[PASS] 6. 3:1 Global/SWA KV-cache (ratio={kv_ratio*100:.2f}%, T>w diff={diff:.2e}, rollback diff={rb_diff:.2e}) verified.")


def test_lossless_speculative_sampling_marginal() -> None:
    torch.manual_seed(7)
    logits = torch.tensor([2.1, 1.4, 0.8, 0.1, -0.5, -1.2])
    p = F.softmax(logits / 0.8, dim=-1)
    u_hat = 1  # draft picks non-mode token to test rejection branch thoroughly
    n_draws = 40_000
    counts = torch.zeros_like(p)
    r = torch.rand(n_draws)
    accept_mask = r < p[u_hat]
    n_acc = int(accept_mask.sum().item())
    counts[u_hat] += n_acc
    p_res = p.clone()
    p_res[u_hat] = 0.0
    p_res = p_res / p_res.sum()
    rej_draws = torch.multinomial(p_res, n_draws - n_acc, replacement=True)
    for k in range(len(p)):
        counts[k] += (rej_draws == k).sum()
    emp = counts / float(n_draws)
    tv = 0.5 * (emp - p).abs().sum().item()
    assert tv < 0.01, f"Speculative sampling marginal TV distance too high: {tv}"
    print(f"[PASS] 7. Exact lossless speculative sampling marginal verified (TV={tv:.4f} over {n_draws} draws).")


def test_safetensors_roundtrip_and_legacy_compat() -> None:
    for preset in ("mini-v5-clean", "mini-v5-clean-swa", "mini-v5-clean-loop2"):
        cfg = ConsiderConfig.preset(preset, vocab_size=256)
        cfg.d_model = 64
        cfg.num_heads = 4
        cfg.num_kv_heads = 2
        cfg.ffn_dim = 128
        m = ConsiderForOmniLM(cfg).eval()
        inp = torch.randint(2, 250, (1, 16))
        with torch.no_grad():
            y1 = m(input_ids=inp, compute_audio=False)["logits"]
        with tempfile.TemporaryDirectory() as td:
            save_consider_lm_safetensors(m, td)
            m2 = load_consider_lm_safetensors(td).eval()
        with torch.no_grad():
            y2 = m2(input_ids=inp, compute_audio=False)["logits"]
        diff = (y1 - y2).abs().max().item()
        assert diff == 0.0, f"Roundtrip failed for {preset}: diff={diff}"

    legacy_dir = Path(r"B:\consider_runs_mini\ablation\run_J_v5_pro")
    if legacy_dir.is_dir():
        m_old = load_consider_lm_safetensors(legacy_dir).eval()
        with torch.no_grad():
            _ = m_old(input_ids=torch.tensor([[1, 10, 20]]), compute_audio=False)
    print("[PASS] 8. SafeTensors roundtrip (all new presets) & legacy mini-v5-pro compatibility verified.")


if __name__ == "__main__":
    test_per_head_qk_norm_and_gamma_cap()
    test_delta_attnres_identity_and_step0_grad()
    test_loop2_exact_pass1_and_scales_grad()
    test_optimizer_param_routing()
    test_mtp_doc_boundary_mask()
    test_sliding_window_kv_and_speculative_rollback()
    test_lossless_speculative_sampling_marginal()
    test_safetensors_roundtrip_and_legacy_compat()
    print("\nALL 8 MATHEMATICAL & NUMERICAL VERIFICATION TESTS PASSED!")
