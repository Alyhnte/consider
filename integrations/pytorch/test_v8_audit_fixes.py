"""Comprehensive unit & mathematical-audit verification suite for V8 audit fixes:
  1. NorMuon zero-grad NaN safety (exact 0/0 guard when W_up=0 makes W_down.grad==0 at step 0)
     + explicit verification that NorMuon averages over input dim (dim=-1 on [d_out, d_in]).
  2. DoryLayerLoopConditioning live-adapter gradient test (fixes double-zero dead branch!).
  3. ResLorB exact step-0 identity (max_diff == 0.0), live step-1/step-2 grads,
     and exact parameter overhead verification (r=d/16 ~ 1%, r=d/8 ~ 2% of layer params).
  4. Delta-AttnRes block-input RMS telemetry (`last_attnres_rms`).
  5. CRITICAL KV-cache consistency test for looped models:
     parallel_forward logits vs token-by-token KV cache logits for:
       (a) `kv_cache_mode="per_loop"` -> MUST BE EXACT (diff < 1e-4)
       (b) `kv_cache_mode="last_loop"` -> measures exact train-inference skew!
     Also tests trained `v7-dory` checkpoint if present on disk.
  6. Exact lossless rejection sampling (`min(1, p/q)` vs `p(u_hat)`) TV distance + acceptance gain
     + `Risk = 1 - p(u_hat)` monotonicity with target entropy.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consider_hf.configuration_consider import ConsiderConfig
from consider_hf.modeling_consider import (
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from train_slm_v2 import Muon, build_optimizers


def test_1_normuon_zero_grad_nan_and_axis() -> None:
    print("[1/6] Testing NorMuon zero-grad NaN safety & input-dim axis...")
    # Simulate W_down [r=48, d=768] with exact zero grad at step 0 (when W_up == 0)
    w = torch.nn.Parameter(torch.randn(48, 768) * 0.02)
    w.grad = torch.zeros_like(w)
    opt = Muon([w], lr=0.02, normuon=True, polar_express=True, cautious_wd=True)
    w_before = w.detach().clone()
    opt.step()
    assert torch.isfinite(w).all(), "NorMuon produced NaN/Inf on zero gradient!"
    assert torch.equal(w.detach(), w_before), "Zero-grad NorMuon step should leave W unchanged (CWD mask=0 or orth=0)"
    # Now step 2 with non-zero gradient: verify v_row shape is [d_out, 1] = [48, 1] (averaged over d_in=768)
    w.grad = torch.randn_like(w) * 0.1
    opt.step()
    v_row = opt.state[w]["v_row"]
    assert v_row.shape == (48, 1), f"Expected v_row shape (48, 1) (per output neuron), got {v_row.shape}"
    assert torch.isfinite(w).all(), "NorMuon produced NaN/Inf on step 2!"
    print(f"      PASS (zero-grad diff=0.0, v_row.shape={tuple(v_row.shape)}, all finite)")


def test_2_dory_live_adapter_gradients() -> None:
    print("[2/6] Testing DoryLayerLoopConditioning live-adapter fix (no dead double-zero)...")
    cfg = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=6, num_heads=4, num_kv_heads=2, ffn_dim=128,
        mhc_streams=1, use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
        logit_softcap=30.0, use_mtp=False, use_gated_attn=True, gated_attn_mode="elementwise",
        core_start=2, core_end=4, core_loops=2, use_dory_elr=True,
        loop_cond_dim=32, loop_adapter_rank=16, kv_cache_mode="per_loop",
        attn_res_blocks=3, attn_res_mode="delta",
    )
    model = ConsiderForOmniLM(cfg)
    lc = model.blocks[2].loop_cond
    assert lc is not None
    # Verify adapter_gate is 0 at step 0, while up_proj and down_proj are non-zero!
    assert lc.adapter_gate.weight.abs().max().item() == 0.0
    assert lc.up_proj.weight.abs().max().item() > 0.0, "up_proj must NOT be zero-initialized!"
    assert lc.down_proj.weight.abs().max().item() > 0.0

    # Step 0 output of adapter_delta must be exact 0.0
    f_in = torch.randn(2, 8, 64)
    c_vec = model.loop_conditioner(0, 2, f_in.device, f_in.dtype)
    assert lc.adapter_delta(f_in, c_vec).abs().max().item() == 0.0, "adapter_delta must be 0 at step 0"

    # Step 1 backward: adapter_gate MUST receive non-zero gradient!
    opts = build_optimizers(model, "normuon", lr=1e-3, muon_lr_mult=8.0, weight_decay=0.1, cautious_wd=True)
    x = torch.randint(0, 256, (2, 12))
    out = model(input_ids=x, labels=x, compute_audio=False)
    out["loss"].backward()
    ag_grad1 = lc.adapter_gate.weight.grad.abs().max().item()
    assert ag_grad1 > 0.0, f"adapter_gate.grad is 0 at step 1! ({ag_grad1})"
    for opt, _ in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)

    # Step 2 backward: up_proj AND down_proj MUST now receive non-zero gradients!
    out2 = model(input_ids=x, labels=x, compute_audio=False)
    out2["loss"].backward()
    up_grad2 = lc.up_proj.weight.grad.abs().max().item()
    dn_grad2 = lc.down_proj.weight.grad.abs().max().item()
    assert up_grad2 > 0.0 and dn_grad2 > 0.0, f"Adapter stayed dead on step 2: up={up_grad2}, dn={dn_grad2}"
    print(f"      PASS (step1 adapter_gate.grad={ag_grad1:.3e}, step2 up.grad={up_grad2:.3e}, down.grad={dn_grad2:.3e})")


def test_3_reslorb_identity_grads_and_overhead() -> None:
    print("[3/6] Testing ResLorB step-0 exact identity, step-1/2 grads, NorMuon safety & param overhead...")
    base_cfg = ConsiderConfig.preset("v7-turbo", vocab_size=32768)
    r48_cfg = ConsiderConfig.preset("v8-apex-r48", vocab_size=32768)
    r96_cfg = ConsiderConfig.preset("v8-apex-r96", vocab_size=32768)
    # Count layer-only params (excluding embeddings/heads)
    def layer_params(cfg: ConsiderConfig) -> int:
        m = ConsiderForOmniLM(cfg)
        return sum(p.numel() for p in m.blocks.parameters())

    p_base = layer_params(base_cfg)
    p_r48 = layer_params(r48_cfg)
    p_r96 = layer_params(r96_cfg)
    pct_48 = 100.0 * (p_r48 - p_base) / p_base
    pct_96 = 100.0 * (p_r96 - p_base) / p_base
    print(f"      Layer params: base={p_base/1e6:.2f}M | r=48(d/16)={p_r48/1e6:.2f}M (+{pct_48:.2f}%) | r=96(d/8)={p_r96/1e6:.2f}M (+{pct_96:.2f}%)")
    assert 0.8 <= pct_48 <= 1.5, f"Unexpected r=48 overhead {pct_48:.2f}%"
    assert 1.6 <= pct_96 <= 2.6, f"Unexpected r=96 overhead {pct_96:.2f}%"

    # Small functional identity + NorMuon 2-step test + safetensors roundtrip
    torch.manual_seed(7)
    cfg0 = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=4, num_heads=4, num_kv_heads=2, ffn_dim=128,
        mhc_streams=1, use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
        logit_softcap=30.0, use_mtp=False, use_gated_attn=True, gated_attn_mode="elementwise",
        attn_res_blocks=2, attn_res_mode="delta", reslorb_rank=0,
    )
    cfg1 = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=4, num_heads=4, num_kv_heads=2, ffn_dim=128,
        mhc_streams=1, use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
        logit_softcap=30.0, use_mtp=False, use_gated_attn=True, gated_attn_mode="elementwise",
        attn_res_blocks=2, attn_res_mode="delta", reslorb_rank=8,
    )
    m0 = ConsiderForOmniLM(cfg0).eval()
    m1 = ConsiderForOmniLM(cfg1).eval()
    # Copy shared weights from m0 -> m1 (leaving reslorb_down random, reslorb_up = 0)
    sd0 = m0.state_dict()
    sd1 = m1.state_dict()
    for k, v in sd0.items():
        sd1[k].copy_(v)
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        lg0 = m0(input_ids=x, compute_audio=False)["logits"]
        lg1 = m1(input_ids=x, compute_audio=False)["logits"]
    diff0 = (lg0 - lg1).abs().max().item()
    assert diff0 == 0.0, f"ResLorB step-0 identity broken: max_diff={diff0}"
    assert len(m1.last_attnres_rms) >= 2 and all(v > 0 for v in m1.last_attnres_rms), "Missing Delta-AttnRes RMS telemetry"

    # Train 2 steps with NorMuon+PolarExpress+CWD: verify zero NaNs on step 1 (W_down.grad==0) & live step 2!
    m1.train()
    opts = build_optimizers(m1, "normuon", lr=1e-3, muon_lr_mult=8.0, weight_decay=0.1, cautious_wd=True)
    m1(input_ids=x, labels=x, compute_audio=False)["loss"].backward()
    up_g1 = m1.blocks[0].reslorb_up.weight.grad.abs().max().item()
    dn_g1 = m1.blocks[0].reslorb_down.weight.grad.abs().max().item()
    assert up_g1 > 0.0 and dn_g1 == 0.0, f"Step 1 grads unexpected: up={up_g1}, dn={dn_g1}"
    for opt, _ in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)
    for n, p in m1.named_parameters():
        assert torch.isfinite(p).all(), f"NaN after step 1 in {n}!"

    m1(input_ids=x, labels=x, compute_audio=False)["loss"].backward()
    dn_g2 = m1.blocks[0].reslorb_down.weight.grad.abs().max().item()
    assert dn_g2 > 0.0, f"reslorb_down stayed dead on step 2: {dn_g2}"
    for opt, _ in opts:
        opt.step()

    # SafeTensors roundtrip
    tmp = ROOT / "_tmp_reslorb_rt"
    save_consider_lm_safetensors(m1.eval(), tmp)
    m1_rt = load_consider_lm_safetensors(tmp).eval()
    with torch.no_grad():
        rt_diff = (m1(input_ids=x, compute_audio=False)["logits"] - m1_rt(input_ids=x, compute_audio=False)["logits"]).abs().max().item()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    assert rt_diff < 1e-5, f"SafeTensors roundtrip failed: {rt_diff}"
    print(f"      PASS (step0 diff=0.0, step1 up_g={up_g1:.3e}, step2 dn_g={dn_g2:.3e}, attnres_rms={[round(v,2) for v in m1.last_attnres_rms]}, rt_diff={rt_diff:.2e})")


def _compare_parallel_vs_kv_cache(model: ConsiderForOmniLM, ids: torch.Tensor, kv_mode: str, num_loops: int) -> tuple[float, float]:
    """Compares parallel forward logits against token-by-token KV-cached decode logits."""
    orig_mode = model.config.kv_cache_mode
    model.config.kv_cache_mode = kv_mode
    model.eval()
    with torch.no_grad():
        par_logits = model(input_ids=ids, use_cache=False, compute_audio=False, num_core_loops=num_loops)["logits"]
        # Token-by-token KV cache decode (start with 1st token, then feed 1 token at a time)
        pkv = None
        step_logits = []
        for t in range(ids.shape[1]):
            out = model(
                input_ids=ids[:, t : t + 1],
                past_key_values=pkv,
                use_cache=True,
                compute_audio=False,
                num_core_loops=num_loops,
            )
            pkv = out["past_key_values"]
            step_logits.append(out["logits"])
        seq_logits = torch.cat(step_logits, dim=1)
        diff = (par_logits.float() - seq_logits.float()).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        # Also check greedy argmax agreement rate across all positions
        agree = float((par_logits.argmax(dim=-1) == seq_logits.argmax(dim=-1)).float().mean().item()) * 100.0
    model.config.kv_cache_mode = orig_mode
    return max_diff, agree


def test_4_kv_cache_parallel_consistency() -> None:
    print("[4/6] Testing Looped KV-Cache Consistency (parallel forward vs token-by-token KV cache)...")
    torch.manual_seed(42)
    cfg = ConsiderConfig(
        vocab_size=256, d_model=64, num_layers=6, num_heads=4, num_kv_heads=2, ffn_dim=128,
        mhc_streams=1, use_qk_norm=True, tie_word_embeddings=True, use_cms=False,
        logit_softcap=30.0, use_mtp=False, use_gated_attn=True, gated_attn_mode="elementwise",
        core_start=2, core_end=4, core_loops=2, use_dory_elr=True,
        loop_cond_dim=32, loop_adapter_rank=16, kv_cache_mode="per_loop",
        attn_res_blocks=3, attn_res_mode="delta", nope_every=4, sliding_window=16,
    )
    model = ConsiderForOmniLM(cfg).eval()
    ids = torch.randint(2, 256, (1, 24))  # > sliding_window=16 to also test SWA!

    # (a) per_loop KV MUST match parallel forward EXACTLY!
    max_per, agree_per = _compare_parallel_vs_kv_cache(model, ids, "per_loop", num_loops=2)
    # (b) last_loop KV at k=1 MUST match parallel forward EXACTLY!
    max_ll_k1, agree_ll_k1 = _compare_parallel_vs_kv_cache(model, ids, "last_loop", num_loops=1)
    # (c) last_loop KV at k=2 has mathematically expected train-inference skew (pass 0 reads pass 1 KV!)
    max_ll_k2, agree_ll_k2 = _compare_parallel_vs_kv_cache(model, ids, "last_loop", num_loops=2)

    print(f"      Synthetic (T=24, SWA=16):")
    print(f"        per_loop  (k=2): max|Δlogit| = {max_per:.2e} | argmax agree = {agree_per:.1f}%")
    print(f"        last_loop (k=1): max|Δlogit| = {max_ll_k1:.2e} | argmax agree = {agree_ll_k1:.1f}%")
    print(f"        last_loop (k=2): max|Δlogit| = {max_ll_k2:.2e} | argmax agree = {agree_ll_k2:.1f}%  <-- expected skew!")
    assert max_per < 1e-4, f"per_loop KV cache MUST match parallel forward! got {max_per}"
    assert max_ll_k1 < 1e-4, f"last_loop k=1 MUST match parallel forward! got {max_ll_k1}"

    # Also test REAL trained V7-C and V7-E checkpoints if available (on CPU to not interfere with GPU)!
    for label, dirname in (
        ("REAL TRAINED V7-C (v7-dory, 167.2M, T=16)", "run_V7C_dory_14x2"),
        ("REAL TRAINED V7-E (v7-dory-28l, 285.0M, T=16)", "run_V7E_dory_28x2"),
    ):
        ckpt_dir = Path(r"B:\consider_runs_mini\ablation") / dirname
        if (ckpt_dir / "model.safetensors").is_file():
            real_m = load_consider_lm_safetensors(ckpt_dir).eval()
            real_ids = torch.tensor([[1, 145, 892, 44, 1205, 310, 55, 777, 29, 412, 88, 901, 13, 620, 77, 304]], dtype=torch.long)
            r_per, r_per_ag = _compare_parallel_vs_kv_cache(real_m, real_ids, "per_loop", num_loops=2)
            r_ll1, r_ll1_ag = _compare_parallel_vs_kv_cache(real_m, real_ids, "last_loop", num_loops=1)
            r_ll2, r_ll2_ag = _compare_parallel_vs_kv_cache(real_m, real_ids, "last_loop", num_loops=2)
            print(f"      {label}:")
            print(f"        per_loop  (k=2): max|Δlogit| = {r_per:.2e} | argmax agree = {r_per_ag:.1f}%")
            print(f"        last_loop (k=1): max|Δlogit| = {r_ll1:.2e} | argmax agree = {r_ll1_ag:.1f}%")
            print(f"        last_loop (k=2): max|Δlogit| = {r_ll2:.2e} | argmax agree = {r_ll2_ag:.1f}%  <-- MEASURED SKEW!")
            assert r_per < 1e-4, f"{label} per_loop mismatch: {r_per}"
            assert r_ll1 < 1e-4, f"{label} last_loop k=1 mismatch: {r_ll1}"
    print("      PASS")


def test_5_rejection_sampling_min_p_over_q() -> None:
    print("[5/6] Testing exact lossless rejection sampling: min(1, p/q) vs greedy p(u_hat)...")
    torch.manual_seed(0)
    # 8-token toy distribution where draft q is close to target p (realistic MTP-KL scenario)
    p = torch.tensor([0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02], dtype=torch.float64)
    q = torch.tensor([0.30, 0.28, 0.14, 0.11, 0.07, 0.05, 0.03, 0.02], dtype=torch.float64)
    n_draws = 60_000
    g = torch.Generator().manual_seed(42)

    # Mode A: Sampled draft u ~ q, accept w.p. min(1, p(u)/q(u)), residual norm([p-q]_+)
    counts_s = torch.zeros_like(p)
    acc_s = 0
    res_s = torch.clamp(p - q, min=0.0)
    res_s = res_s / res_s.sum()
    u_draws = torch.multinomial(q, n_draws, replacement=True, generator=g)
    r_draws = torch.rand(n_draws, generator=g)
    for i in range(n_draws):
        u = int(u_draws[i].item())
        if r_draws[i].item() < min(1.0, (p[u] / q[u]).item()):
            counts_s[u] += 1
            acc_s += 1
        else:
            y = int(torch.multinomial(res_s, 1, generator=g).item())
            counts_s[y] += 1
    emp_s = counts_s / n_draws
    tv_s = 0.5 * (emp_s - p).abs().sum().item()
    rate_s = acc_s / n_draws

    # Mode B: Greedy 1-hot draft u_hat = argmax(q) = 0, accept w.p. p(0) = 0.35
    rate_g = p[int(q.argmax().item())].item()
    print(f"      Sampled draft min(1,p/q): TV={tv_s:.4f} (<0.01 exact!) | accept={100*rate_s:.1f}% vs greedy-draft {100*rate_g:.1f}%")
    assert tv_s < 0.01, f"Rejection sampling distribution biased: TV={tv_s}"
    assert rate_s > rate_g + 0.40, "Expected min(1,p/q) to dramatically beat 1-hot p(u_hat) when sampling!"
    print("      PASS")


def test_6_risk_uncertainty_monotonicity() -> None:
    print("[6/6] Testing zero-cost Risk = 1 - p(u_hat) vs token entropy...")
    # Low-entropy confident distribution vs high-entropy uncertain distribution
    p_low = torch.tensor([0.92, 0.04, 0.02, 0.02])
    p_high = torch.tensor([0.30, 0.25, 0.25, 0.20])
    risk_low = 1.0 - p_low[0].item()
    risk_high = 1.0 - p_high[0].item()
    assert risk_low < 0.1 and risk_high > 0.65
    print(f"      PASS (confident risk={risk_low:.2f}, uncertain risk={risk_high:.2f})")


if __name__ == "__main__":
    test_1_normuon_zero_grad_nan_and_axis()
    test_2_dory_live_adapter_gradients()
    test_3_reslorb_identity_grads_and_overhead()
    test_4_kv_cache_parallel_consistency()
    test_5_rejection_sampling_min_p_over_q()
    test_6_risk_uncertainty_monotonicity()
    print("\nALL 6 V8 AUDIT TESTS PASSED!")
