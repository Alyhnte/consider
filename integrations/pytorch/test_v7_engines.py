"""Rigorous numerical & GPU VRAM verification suite for V7 Engines (A: turbo, B: relu2, C: dory, E: dory-28l)."""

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
from train_slm_v2 import (  # noqa: E402
    build_optimizers,
    chunked_ce_zloss,
    chunked_kl_distill,
    zeropower_via_newtonschulz5,
)


def test_polar_express_and_normuon() -> None:
    torch.manual_seed(0)
    g = torch.randn(128, 64, device="cuda")
    o_pe = zeropower_via_newtonschulz5(g, steps=5, polar_express=True).float()
    sv = torch.linalg.svdvals(o_pe)
    assert sv.min().item() > 0.6 and sv.max().item() < 1.3, f"Bad Polar Express singular values: {sv.min()}..{sv.max()}"
    cfg = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=4, num_heads=4, num_kv_heads=2,
        ffn_dim=128, mhc_streams=1, use_cms=False, use_qk_norm=True,
        tie_word_embeddings=True, use_gated_attn=True, gated_attn_mode="elementwise",
        attn_res_blocks=4, attn_res_mode="delta", nope_every=4,
    )
    m = ConsiderForOmniLM(cfg).cuda()
    opts = build_optimizers(m, "normuon", lr=1e-3, muon_lr_mult=8.0, weight_decay=0.1, cautious_wd=True)
    inp = torch.randint(2, 250, (4, 32), device="cuda")
    tgt = torch.randint(2, 250, (4, 32), device="cuda")
    losses = []
    for _ in range(4):
        for o, _ in opts:
            o.zero_grad(set_to_none=True)
        loss = m(input_ids=inp, labels=tgt, compute_audio=False)["loss"]
        loss.backward()
        for o, _ in opts:
            o.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"NorMuon+PolarExpress+CWD did not decrease loss: {losses}"
    print(f"[PASS] 1. Polar Express (sv=[{sv.min():.2f},{sv.max():.2f}]) + NorMuon + Dual CWD verified ({losses[0]:.3f} -> {losses[-1]:.3f}).")


def test_chunked_ce_and_kl_bit_exact() -> None:
    torch.manual_seed(1)
    B, T, D, V = 2, 32, 64, 512
    h1 = torch.randn(B, T, D, device="cuda", requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w1 = torch.randn(V, D, device="cuda", requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, V, (B, T), device="cuda")
    tgt[0, -4:] = -100
    cap = 30.0
    z_w = 1e-5

    # Reference full CE + Z-loss
    lg_ref = cap * torch.tanh(F.linear(h1, w1) / cap)
    ce_ref = F.cross_entropy(lg_ref.reshape(-1, V), tgt.reshape(-1), ignore_index=-100)
    vm = tgt != -100
    z_ref = torch.logsumexp(lg_ref[vm], dim=-1).float().pow(2).mean()
    loss_ref = ce_ref + z_w * z_ref
    loss_ref.backward()

    # Chunked CE + Z-loss (chunk_size=13 to test uneven tail!)
    ce_ch, z_ch = chunked_ce_zloss(h2, tgt, w2, cap, z_loss=z_w, chunk_size=13)
    loss_ch = ce_ch + z_w * z_ch
    loss_ch.backward()

    assert abs(ce_ref.item() - ce_ch.item()) < 1e-5, f"CE mismatch: {ce_ref.item()} vs {ce_ch.item()}"
    assert abs(z_ref.item() - z_ch.item()) < 1e-4, f"Z mismatch: {z_ref.item()} vs {z_ch.item()}"
    assert (h1.grad - h2.grad).abs().max().item() < 1e-4, "h.grad mismatch"
    assert (w1.grad - w2.grad).abs().max().item() < 1e-4, "w.grad mismatch"

    # Reference KL vs Chunked KL
    ht = torch.randn(B, T, D, device="cuda")
    hs1 = torch.randn(B, T, D, device="cuda", requires_grad=True)
    hs2 = hs1.detach().clone().requires_grad_(True)
    w_kl1 = torch.randn(V, D, device="cuda", requires_grad=True)
    w_kl2 = w_kl1.detach().clone().requires_grad_(True)
    mask = torch.rand(B, T, device="cuda") > 0.3

    zt_ref = cap * torch.tanh(F.linear(ht.detach(), w_kl1.detach()) / cap)
    zs_ref = cap * torch.tanh(F.linear(hs1, w_kl1) / cap)
    kl_ref = F.kl_div(F.log_softmax(zs_ref[mask].float(), dim=-1), F.softmax(zt_ref[mask].float(), dim=-1), reduction="batchmean")
    kl_ref.backward()

    kl_ch = chunked_kl_distill(ht, hs2, mask, w_kl2, cap, chunk_size=11)
    kl_ch.backward()
    assert abs(kl_ref.item() - kl_ch.item()) < 1e-5, f"KL mismatch: {kl_ref.item()} vs {kl_ch.item()}"
    assert (hs1.grad - hs2.grad).abs().max().item() < 1e-4, "KL hs.grad mismatch"
    print(f"[PASS] 2. Pure-PyTorch Chunked Linear-CE & Chunked KL bit-exactness verified (diff < 1e-5).")


def test_relu2_slr_and_dory_elr_identities() -> None:
    # 1. Verify iso-parameter parity between v7-turbo (SwiGLU 2560) and v7-relu2 (ReLU^2 3840)
    p_turbo = sum(p.numel() for p in {id(p): p for p in ConsiderForOmniLM(ConsiderConfig.preset("v7-turbo")).parameters()}.values())
    p_relu2 = sum(p.numel() for p in {id(p): p for p in ConsiderForOmniLM(ConsiderConfig.preset("v7-relu2")).parameters()}.values())
    assert abs(p_turbo - p_relu2) < 10_000, f"Expected iso-param: turbo={p_turbo}, relu2={p_relu2}"

    # 2. Verify S-LR Delta-AttnRes step-0 identity + non-zero step-0 grad
    torch.manual_seed(2)
    kw = dict(
        vocab_size=256, d_model=64, num_layers=14, num_heads=4, num_kv_heads=2,
        ffn_dim=192, ffn_act="relu2", mhc_streams=1, use_cms=False, use_qk_norm=True,
        tie_word_embeddings=True, use_gated_attn=True, gated_attn_mode="elementwise",
        nope_every=4, sliding_window=16,
    )
    m_plain = ConsiderForOmniLM(ConsiderConfig(attn_res_blocks=0, **kw)).eval()
    m_slr = ConsiderForOmniLM(ConsiderConfig(attn_res_blocks=4, attn_res_mode="delta", attn_res_key_dim=16, **kw)).eval()
    sd_s = m_slr.state_dict()
    for k, v in m_plain.state_dict().items():
        if k in sd_s:
            sd_s[k].copy_(v)
    inp = torch.randint(2, 250, (2, 20))
    with torch.no_grad():
        diff_slr = (m_plain(input_ids=inp, compute_audio=False)["logits"] - m_slr(input_ids=inp, compute_audio=False)["logits"]).abs().max().item()
    assert diff_slr < 1e-5, f"S-LR Delta-AttnRes step-0 identity failed: {diff_slr}"

    # 3. Verify Dory 2.0 ELR step-0 k=1 identity & Last-Loop KV cache (constant 1x KV across k=1,2,4!)
    cfg_dory = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=14, num_heads=4, num_kv_heads=2,
        ffn_dim=128, ffn_act="swiglu", mhc_streams=1, use_cms=False, use_qk_norm=True,
        tie_word_embeddings=True, use_gated_attn=True, gated_attn_mode="elementwise",
        core_start=4, core_end=10, core_loops=2, learnable_loop_scales=True,
        use_dory_elr=True, loop_cond_dim=32, loop_adapter_rank=16, loop_max_budget=4,
        kv_cache_mode="last_loop", attn_res_blocks=4, attn_res_mode="delta",
        nope_every=4, sliding_window=12, use_mtp=True, mtp_swiglu=True,
    )
    m_dory = ConsiderForOmniLM(cfg_dory).eval()
    # Verify Core (4..9) AND Output (10..13) have loop_cond while Input (0..3) do not
    for i, blk in enumerate(m_dory.blocks):
        if i < 4:
            assert blk.loop_cond is None
        else:
            assert blk.loop_cond is not None
    inp1 = inp[:1]
    with torch.no_grad():
        o1 = m_dory(input_ids=inp1[:, :16], use_cache=True, compute_audio=False, num_core_loops=1)
        o2 = m_dory(input_ids=inp1[:, :16], use_cache=True, compute_audio=False, num_core_loops=2)
        o4 = m_dory(input_ids=inp1[:, :16], use_cache=True, compute_audio=False, num_core_loops=4)
        assert len(o1["past_key_values"]) == 14
        assert len(o2["past_key_values"]) == 14, "Last-Loop KV must stay 1x (14 layers) at k=2!"
        assert len(o4["past_key_values"]) == 14, "Last-Loop KV must stay 1x (14 layers) at k=4!"
        # Test 2-token speculative rollback with last_loop + SWA (T=16 > w=12)!
        pkv0 = o2["past_key_values"]
        t1 = int(inp1[0, 16].item())
        bad_d2 = (int(inp1[0, 17].item()) + 5) % 250 + 2
        v_out = m_dory(input_ids=torch.tensor([[t1, bad_d2]]), past_key_values=pkv0, use_cache=True, compute_audio=False, num_core_loops=2)
        pkv_rb = _rollback_rejected_draft(pkv0, v_out["past_key_values"], m_dory, runtime_loops=2)
        assert len(pkv_rb) == 14
        o_ref1 = m_dory(input_ids=torch.tensor([[t1]]), past_key_values=pkv0, use_cache=True, compute_audio=False, num_core_loops=2)
        o_ref2 = m_dory(input_ids=inp1[:, 17:18], past_key_values=o_ref1["past_key_values"], use_cache=True, compute_audio=False, num_core_loops=2)
        o_rb2 = m_dory(input_ids=inp1[:, 17:18], past_key_values=pkv_rb, use_cache=True, compute_audio=False, num_core_loops=2)
        rb_diff = (o_ref2["logits"] - o_rb2["logits"]).abs().max().item()
        assert rb_diff < 1e-4, f"Last-Loop SWA speculative rollback mismatch: {rb_diff}"

    # 4. SafeTensors roundtrip for all 4 v7 presets
    for pr in ("v7-turbo", "v7-relu2", "v7-dory", "v7-dory-28l"):
        c = ConsiderConfig.preset(pr, vocab_size=256)
        c.d_model = 64
        c.num_heads = 4
        c.num_kv_heads = 2
        c.ffn_dim = 192 if c.ffn_act == "relu2" else 128
        c.attn_res_key_dim = 16 if c.attn_res_key_dim > 0 else 0
        c.loop_cond_dim = 32
        c.loop_adapter_rank = 16
        m_a = ConsiderForOmniLM(c).eval()
        with torch.no_grad():
            ya = m_a(input_ids=inp[:, :12], compute_audio=False)["logits"]
        with tempfile.TemporaryDirectory() as td:
            save_consider_lm_safetensors(m_a, td)
            m_b = load_consider_lm_safetensors(td).eval()
        with torch.no_grad():
            yb = m_b(input_ids=inp[:, :12], compute_audio=False)["logits"]
        assert (ya - yb).abs().max().item() == 0.0, f"Roundtrip failed for {pr}"
    print(f"[PASS] 3. ReLU^2 iso-param ({p_turbo/1e6:.2f}M vs {p_relu2/1e6:.2f}M), S-LR (diff={diff_slr:.2e}), Dory ELR Last-Loop KV (1x @ k=1,2,4, rb_diff={rb_diff:.2e}) & SafeTensors roundtrips verified.")


def probe_gpu_vram_all4() -> None:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    for preset, bs, ckpt in [
        ("v7-turbo", 16, False),
        ("v7-relu2", 16, False),
        ("v7-dory", 8, False),
        ("v7-dory-28l", 8, True),
    ]:
        torch.cuda.reset_peak_memory_stats()
        cfg = ConsiderConfig.preset(preset, vocab_size=32768)
        m = ConsiderForOmniLM(cfg).cuda()
        m.use_grad_checkpointing = ckpt
        n_par = sum(p.numel() for p in {id(p): p for p in m.parameters()}.values())
        inp = torch.randint(2, 30000, (bs, 512), device="cuda")
        tgt = torch.randint(2, 30000, (bs, 512), device="cuda")
        g_m, w_m, is_f = ConsiderForOmniLM.build_doc_masks(inp, bos_id=1, sliding_window=cfg.sliding_window)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = m(
                input_ids=inp, attn_mask=g_m, window_attn_mask=w_m, is_flex_mask=is_f,
                compute_audio=False, mtp_next_ids=tgt, return_pass1_logits=(cfg.core_loops >= 2),
                return_logits=False,
            )
            lm_w = m.lm_head.weight
            ce, z = chunked_ce_zloss(o["hidden_states"], tgt, lm_w, 30.0, z_loss=1e-5, chunk_size=512)
            loss = ce + 1e-5 * z
            if o.get("pass1_hidden_states") is not None:
                p1_ce, _ = chunked_ce_zloss(o["pass1_hidden_states"], tgt, lm_w, 30.0, z_loss=0.0, chunk_size=512)
                dd_kl = chunked_kl_distill(o["hidden_states"], o["pass1_hidden_states"], tgt != -100, lm_w, 30.0, chunk_size=512)
                loss = loss + 0.3 * p1_ce + 0.25 * dd_kl
            if o.get("mtp_hidden_states") is not None:
                m_ce, _ = chunked_ce_zloss(o["mtp_hidden_states"], tgt, lm_w, 30.0, z_loss=0.0, chunk_size=512)
                loss = loss + 0.25 * m_ce
        loss.backward()
        print(f"[GPU PROBE] {preset:12s}: params={n_par/1e6:6.2f}M | bs={bs:2d} | ckpt={str(ckpt):5s} | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
        del m, o, loss
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    test_polar_express_and_normuon()
    test_chunked_ce_and_kl_bit_exact()
    test_relu2_slr_and_dory_elr_identities()
    probe_gpu_vram_all4()
    print("\nALL V7 ENGINE TESTS & GPU VRAM PROBES PASSED!")
