"""Strict pre-flight tests for the 8 single-variable V10 ablation arms (causality, doc non-leakage, cache parity, isolation)."""

from __future__ import annotations

import tempfile
import torch

from consider_hf.configuration_consider import ConsiderConfig
from consider_hf.modeling_consider import (
    ConsiderForOmniLM,
    load_consider_lm_safetensors,
    save_consider_lm_safetensors,
)
from train_slm_v2 import lr_multiplier


def _shrink(name: str) -> ConsiderConfig:
    d = ConsiderConfig.preset(name, vocab_size=256).to_rust_dict()
    d["d_model"] = 64
    d["num_heads"] = 4
    d["num_kv_heads"] = 2
    d["ffn_dim"] = 128
    d["depth_dim"] = 32
    d["num_audio_codebooks"] = 2
    d["reslorb_rank"] = 16
    d["sliding_window"] = 8
    return ConsiderConfig(**d)


def test_strict_single_variable_isolation() -> None:
    """Prove every arm preset differs from v10-rope10k-ssmax in STRICTLY its one intended flag."""
    base = ConsiderConfig.preset("v10-rope10k-ssmax").to_rust_dict()
    expected_diffs = {
        "v10-arm2-wo002": {"peri_ln_fix_init"},
        "v10-arm3-canon-a": {"use_canon_a"},
        "v10-arm4-clamped-norm": {"attn_res_clamped_norm"},
        "v10-arm5-phase-4812": {"attn_res_boundaries_override"},
        "v10-arm6-activity-periln": {"use_activity_periln", "activity_periln_eps"},
        "v10-arm7-sink-coscale": {"ssmax_scale_sink"},
        "v10-arm8-valres": {"use_value_residual"},
    }
    for pname, exp_keys in expected_diffs.items():
        cur = ConsiderConfig.preset(pname).to_rust_dict()
        # Compare only keys whose value actually changed (taking default when absent in base)
        b_cfg = ConsiderConfig.preset("v10-rope10k-ssmax")
        c_cfg = ConsiderConfig.preset(pname)
        changed = {
            k for k in set(base.keys()) | set(cur.keys())
            if getattr(b_cfg, k, None) != getattr(c_cfg, k, None)
        }
        assert changed == exp_keys, f"{pname} changed unexpected fields: got {changed}, expected {exp_keys}"
    print(f"[PASS] strict_single_variable_isolation: all {len(expected_diffs)} presets differ ONLY in their exact 1 target")


def test_canon_a_causality_doc_nonleakage_and_cache() -> None:
    """Explicitly test Canon-A (k=4) with NON-ZERO weights for:
    1) Zero future-token leakage
    2) Zero cross-document leakage (both A->B and B->A across BOS=1)
    3) Bit-exact T=1 and T=2 KV-cache parity vs full parallel forward.
    """
    torch.manual_seed(7)
    cfg = _shrink("v10-arm3-canon-a")
    m = ConsiderForOmniLM(cfg).eval()
    # Set non-zero weights on ALL 4 taps (j=0,1,2,3) in ALL 14 blocks so leakage would immediately show up!
    with torch.no_grad():
        for blk in m.blocks:
            assert blk.canon_a is not None
            blk.canon_a.weight.normal_(0.0, 0.25)

    # 1. Future-token causality test (single doc)
    seq1 = torch.tensor([[1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]])
    seq1_fut = seq1.clone()
    seq1_fut[0, 8:] = torch.tensor([99, 98, 97, 96])
    with torch.no_grad():
        g1, w1, f1 = ConsiderForOmniLM.build_doc_masks(seq1, bos_id=1, sliding_window=8, use_flex=False)
        lg1 = m(seq1, attn_mask=g1, window_attn_mask=w1, is_flex_mask=f1, compute_audio=False)["logits"]
        lg1_fut = m(seq1_fut, attn_mask=g1, window_attn_mask=w1, is_flex_mask=f1, compute_audio=False)["logits"]
        fut_leak = (lg1[:, :8] - lg1_fut[:, :8]).abs().max().item()
    assert fut_leak < 1e-6, f"Canon-A future-token leakage detected: {fut_leak}"

    # 2. Cross-document non-leakage test (Doc A: 0..5, Doc B: 6..11, separated by BOS=1 at index 6)
    packed = torch.tensor([[1, 10, 11, 12, 13, 14, 1, 20, 21, 22, 23, 24]])
    packed_modA = packed.clone()
    packed_modA[0, 1:6] = torch.tensor([71, 72, 73, 74, 75])
    packed_modB = packed.clone()
    packed_modB[0, 7:12] = torch.tensor([81, 82, 83, 84, 85])
    with torch.no_grad():
        gp, wp, fp = ConsiderForOmniLM.build_doc_masks(packed, bos_id=1, sliding_window=8, use_flex=False)
        lg_p = m(packed, attn_mask=gp, window_attn_mask=wp, is_flex_mask=fp, compute_audio=False)["logits"]
        lg_mA = m(packed_modA, attn_mask=gp, window_attn_mask=wp, is_flex_mask=fp, compute_audio=False)["logits"]
        lg_mB = m(packed_modB, attn_mask=gp, window_attn_mask=wp, is_flex_mask=fp, compute_audio=False)["logits"]
        leak_A_to_B = (lg_p[:, 6:] - lg_mA[:, 6:]).abs().max().item()
        leak_B_to_A = (lg_p[:, :6] - lg_mB[:, :6]).abs().max().item()
    assert leak_A_to_B < 1e-6, f"Canon-A leaked Doc A -> Doc B: {leak_A_to_B}"
    assert leak_B_to_A < 1e-6, f"Canon-A leaked Doc B -> Doc A: {leak_B_to_A}"

    # 3. Token-by-token (T=1) AND speculative (T=2) KV-cache parity vs full parallel forward
    with torch.no_grad():
        full_lg = m(seq1, use_cache=False, compute_audio=False)["logits"]
        # T=1 step-by-step from prefill 5
        o = m(seq1[:, :5], use_cache=True, compute_audio=False)
        past = o["past_key_values"]
        t1_outs = [o["logits"][:, -1:]]
        for pos in range(5, seq1.shape[1]):
            o = m(seq1[:, pos : pos + 1], past_key_values=past, use_cache=True, compute_audio=False)
            past = o["past_key_values"]
            t1_outs.append(o["logits"])
        t1_diff = (full_lg[:, 4:] - torch.cat(t1_outs, dim=1)).abs().max().item()

        # T=2 speculative multi-token step from prefill 6
        o2 = m(seq1[:, :6], use_cache=True, compute_audio=False)
        o2_next = m(seq1[:, 6:8], past_key_values=o2["past_key_values"], use_cache=True, compute_audio=False)
        t2_diff = (full_lg[:, 6:8] - o2_next["logits"]).abs().max().item()

        # SafeTensors roundtrip
        with tempfile.TemporaryDirectory() as td:
            save_consider_lm_safetensors(m, td)
            m2 = load_consider_lm_safetensors(td).eval()
            rt_diff = (full_lg - m2(seq1, use_cache=False, compute_audio=False)["logits"]).abs().max().item()
    assert t1_diff < 1e-5, f"Canon-A T=1 cache mismatch: {t1_diff}"
    assert t2_diff < 1e-5, f"Canon-A T=2 cache mismatch: {t2_diff}"
    assert rt_diff < 1e-5, f"Canon-A roundtrip mismatch: {rt_diff}"
    print(
        f"[PASS] Canon-A (k=4): future_leak={fut_leak:.2e}, docA->B={leak_A_to_B:.2e}, "
        f"docB->A={leak_B_to_A:.2e}, T=1_cache={t1_diff:.2e}, T=2_cache={t2_diff:.2e}, rt={rt_diff:.2e}"
    )


def test_arm4_clamped_norm_and_clip_logging() -> None:
    torch.manual_seed(8)
    m = ConsiderForOmniLM(_shrink("v10-arm4-clamped-norm")).train()
    ids = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 10]])
    _ = m(ids, compute_audio=False)
    # At step 0, q_b == 0 -> exact identity -> 0% clipping!
    assert len(m.last_attnres_clip) == 4 and max(m.last_attnres_clip) == 0.0, f"Step-0 clipped: {m.last_attnres_clip}"
    # Push large q_b to trigger clipping and verify clip_frac > 0
    with torch.no_grad():
        for mx in m.attn_res_mixers:
            mx.query.normal_(0.0, 50.0)
    _ = m(ids, compute_audio=False)
    assert max(m.last_attnres_clip) > 0.0, f"Clip logging did not trigger: {m.last_attnres_clip}"
    print(f"[PASS] Arm4 clamped-norm: step0_clip=0.0%, stressed_clip={100*max(m.last_attnres_clip):.1f}%")


def test_schedules_and_all_arms_smoke() -> None:
    # Check WSD schedules at same 400 total steps
    for sched in ("wsd", "wsd_sqrt", "wsd_linear"):
        assert abs(lr_multiplier(39, 400, 40, sched) - 1.0) < 1e-6
        assert abs(lr_multiplier(319, 400, 40, sched) - 1.0) < 1e-6
        end_v = lr_multiplier(399, 400, 40, sched)
        assert 0.04 < end_v < 0.25, f"{sched} unexpected end_v={end_v}"
    for pname in (
        "v10-arm2-wo002", "v10-arm3-canon-a", "v10-arm4-clamped-norm",
        "v10-arm5-phase-4812", "v10-arm6-activity-periln", "v10-arm7-sink-coscale", "v10-arm8-valres",
    ):
        m = ConsiderForOmniLM(_shrink(pname)).train()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        out = m(ids, compute_audio=False, mtp_next_ids=torch.roll(ids, -1, dims=1))
        loss = out["logits"].pow(2).mean() + out["mtp_logits"].pow(2).mean()
        loss.backward()
        for nm, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad in {pname}:{nm}"
    print("[PASS] All 7 new arm presets + 3 WSD schedules passed zero-NaN forward/backward smoke tests")


if __name__ == "__main__":
    test_strict_single_variable_isolation()
    test_canon_a_causality_doc_nonleakage_and_cache()
    test_arm4_clamped_norm_and_clip_logging()
    test_schedules_and_all_arms_smoke()
    print("\nALL V10 8-ARM PRE-FLIGHT TESTS PASSED!")
