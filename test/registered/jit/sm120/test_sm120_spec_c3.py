# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the pennyroyal-qwen38-flash-optimized contributors
"""Group C speculative decoding (C1 M=16 readiness + C3a/C3b/C3c) unit tests.

The policy, config, and M=16 dispatch-guard tests are pure CPU (stdlib + pytest
only, no torch/CUDA required). Kernel tests run when CUDA is available.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
SPEC_DIR = REPO / "python/sglang/srt/speculative"
CONFIG_DIR = REPO / "configs/pennyroyal/adaptive"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load pure-Python Group C policy modules directly without pulling heavy sglang.__init__.
DL_POLICY = _load_module("sglang.srt.speculative.dl_policy", SPEC_DIR / "dl_policy.py")
VT_POLICY = _load_module("sglang.srt.speculative.vt_policy", SPEC_DIR / "vt_policy.py")
ADAPTIVE_CONF = _load_module(
    "sglang.srt.speculative.adaptive_confidence", SPEC_DIR / "adaptive_confidence.py"
)


# ----------------------------------------------------------------- C3a tests
def test_adaptive_confidence_step_time_configurable(monkeypatch):
    monkeypatch.setenv("SGLANG_ADAPTIVE_STEP_A", "8.25")
    monkeypatch.setenv("SGLANG_ADAPTIVE_STEP_B", "0.45")
    a, b = ADAPTIVE_CONF.configured_step_model()
    assert a == pytest.approx(8.25)
    assert b == pytest.approx(0.45)
    assert ADAPTIVE_CONF.step_time_ms(15) == pytest.approx(8.25 + 0.45 * 15)

    # Per-slot step_a / step_b overrides global env
    slot_ab = ADAPTIVE_CONF.ConfidenceStepSlot(
        initial_steps=15,
        cfg={"candidate_steps": [3, 7, 15], "step_a": 7.5, "step_b": 0.3},
    )
    assert slot_ab.step_time_ms(7) == pytest.approx(7.5 + 0.3 * 7)

    # Per-slot step_time_ms table overrides both
    slot_tbl = ADAPTIVE_CONF.ConfidenceStepSlot(
        initial_steps=7,
        cfg={
            "candidate_steps": [3, 7, 15],
            "step_time_ms": {"3": 8.4, "7": 10.1, "15": 14.8},
        },
    )
    assert slot_tbl.step_time_ms(3) == pytest.approx(8.4)
    assert slot_tbl.step_time_ms(15) == pytest.approx(14.8)


def test_adaptive_confidence_expected_and_invert_accept():
    for steps in (3, 7, 15):
        for r in (0.2, 0.5, 0.8, 0.95):
            mean = ADAPTIVE_CONF.expected_accept(r, steps)
            r_hat = ADAPTIVE_CONF.invert_accept(mean, steps)
            assert r_hat == pytest.approx(r, abs=1e-6)
    assert ADAPTIVE_CONF.expected_accept(0.9, 0) == 0.0
    assert ADAPTIVE_CONF.invert_accept(0.0, 15) == 0.0


def test_confidence_step_slot_switches_down_and_up(monkeypatch):
    monkeypatch.delenv("SGLANG_RND_DL_STEPUP", raising=False)
    monkeypatch.delenv("SGLANG_RND_DL_HOSTW", raising=False)
    monkeypatch.setenv("SGLANG_ADAPTIVE_STEP_A", "9.74")
    monkeypatch.setenv("SGLANG_ADAPTIVE_STEP_B", "0.70")

    cfg = {
        "candidate_steps": [3, 7, 15],
        "warmup_batches": 5,
        "update_interval": 2,
        "switch_grace_batches": 4,
        "switch_margin": 0.05,
        "up_margin": 0.05,
        "tail_bias": 0.85,
        "rate_alpha": 0.25,
        "weight_alpha": 0.1,
        "adjacent_only_promotion": True,
    }
    slot = ADAPTIVE_CONF.ConfidenceStepSlot(initial_steps=15, cfg=cfg)
    assert slot.current_steps == 15

    # Low acceptance at S=15 (1 draft accepted) should step down cleanly to S=3.
    switched_down = False
    for _ in range(30):
        slot.observe_confidence([0.6])
        if slot.update([1]):
            switched_down = True
            break
    assert switched_down
    assert slot.current_steps == 3

    # High confidence + full chain acceptance (3/3) at S=3 should promote adjacently 3 -> 7.
    switched_up = False
    for _ in range(40):
        slot.observe_confidence([0.9995])
        if slot.update([3]):
            switched_up = True
            break
    assert switched_up
    assert slot.current_steps == 7


def test_confidence_step_slot_stepup_round_tracking(monkeypatch):
    monkeypatch.setenv("SGLANG_RND_DL_STEPUP", "1")
    monkeypatch.delenv("SGLANG_RND_DL_HOSTW", raising=False)
    slot = ADAPTIVE_CONF.ConfidenceStepSlot(
        initial_steps=3,
        cfg={"candidate_steps": [3, 7, 15], "warmup_batches": 2, "update_interval": 1},
    )
    # Without registering an execution round, update() raises to catch protocol skew.
    with pytest.raises(RuntimeError, match="no matching execution round"):
        slot.update([3])

    slot.observe_confidence([0.99])
    slot.observe_execution_steps(selected_steps=3, execution_steps=7)
    # 6 accepted drafts from a STEPUP=7 execution are prefix-clamped to S=3.
    slot.update([6])
    assert slot._pm[3] == pytest.approx(3.0)


@pytest.mark.parametrize("filename", ["w16_c1.json", "w16_c4.json"])
def test_adaptive_w16_configs_load_into_confidence_slot(filename):
    path = CONFIG_DIR / filename
    data = json.loads(path.read_text())
    assert "1" in data
    for bs_key, entry in data.items():
        if bs_key.isdigit():
            slot = ADAPTIVE_CONF.ConfidenceStepSlot(
                initial_steps=entry["candidate_steps"][-1], cfg=entry
            )
            assert slot.current_steps in entry["candidate_steps"]


# ----------------------------------------------------------------- C3b tests
def test_dl_policy_env_parsing_and_stepup():
    assert DL_POLICY.dl_tau({}) == 0.0
    assert DL_POLICY.dl_tau({"SGLANG_RND_DL_TAU_BY_S": ""}) == 0.0
    assert DL_POLICY.dl_tau({"SGLANG_RND_DL_TAU": "0.35"}) == pytest.approx(0.35)
    by_s = {"SGLANG_RND_DL_TAU": "0.2", "SGLANG_RND_DL_TAU_BY_S": "3:0.5, 7:0.4, 15:0.3"}
    assert DL_POLICY.dl_tau(by_s, steps=3) == pytest.approx(0.5)
    assert DL_POLICY.dl_tau(by_s, steps=7) == pytest.approx(0.4)
    assert DL_POLICY.dl_tau(by_s, steps=15) == pytest.approx(0.3)
    assert DL_POLICY.dl_tau(by_s, steps=4) == pytest.approx(0.2)
    assert DL_POLICY.dl_tau(by_s) == pytest.approx(0.5)

    for bad in ("-0.1", "1.1", "nan", "inf", "abc"):
        with pytest.raises(ValueError):
            DL_POLICY.dl_tau({"SGLANG_RND_DL_TAU": bad})
    with pytest.raises(ValueError):
        DL_POLICY.dl_tau({"SGLANG_RND_DL_TAU_BY_S": "3:0.5,3:0.4"})

    # HOSTW & STEPUP gating
    assert not DL_POLICY.dl_hostw_enabled({"SGLANG_RND_DL_HOSTW": "1"})  # needs tau > 0
    env_hw = {"SGLANG_RND_DL_TAU": "0.3", "SGLANG_RND_DL_HOSTW": "on"}
    assert DL_POLICY.dl_hostw_enabled(env_hw)
    assert DL_POLICY.dl_hostw_steps(env_hw) == (3, 7, 15)
    env_hw31 = {**env_hw, "SGLANG_RND_DL_STEPUP31": "true"}
    assert DL_POLICY.dl_hostw_steps(env_hw31) == (3, 7, 15, 31)

    env_su = {"SGLANG_RND_DL_TAU": "0.3", "SGLANG_RND_DL_STEPUP": "1"}
    assert DL_POLICY.dl_stepup_steps(3, {3, 7, 15}, env_su) == 7
    assert DL_POLICY.dl_stepup_steps(7, {3, 7, 15}, env_su) == 15
    assert DL_POLICY.dl_stepup_steps(15, {3, 7, 15, 31}, env_su) == 15
    assert DL_POLICY.dl_stepup_steps(15, {3, 7, 15, 31}, {**env_su, **env_hw31}) == 31


def test_dl_policy_reference_transitions():
    # tau=0 always drafts full width
    assert DL_POLICY.reference([0.1, 0.1, 0.1], 0.0) == DL_POLICY.DraftResult(3, 3, 2)

    # c0 < tau stops immediately before any recursive draft forward!
    assert DL_POLICY.reference([0.2, 0.99, 0.99], 0.5) == DL_POLICY.DraftResult(0, 1, 0)

    # Cumulative product: 0.9 -> 0.81 -> 0.405 (< 0.5) -> L=2, generated=3, forwards=2
    res = DL_POLICY.reference([0.9, 0.9, 0.5, 0.99], 0.5)
    assert res == DL_POLICY.DraftResult(length=2, generated_positions=3, recursive_forwards=2)

    # Full chain passes: L=4, generated=4, forwards=3
    assert DL_POLICY.reference([0.95, 0.95, 0.95, 0.95], 0.5) == DL_POLICY.DraftResult(4, 4, 3)

    # NaN fails closed
    assert DL_POLICY.reference([0.9, math.nan, 0.9], 0.5) == DL_POLICY.DraftResult(1, 2, 1)


# ----------------------------------------------------------------- C3c tests
def test_vt_policy_rules_and_tail_mask():
    assert VT_POLICY.vt_tau({}) == 0.0
    # DL implies VT even when SGLANG_RND_VT_TAU is 0/unset
    assert VT_POLICY.vt_tau({"SGLANG_RND_DL_TAU": "0.4"}) == pytest.approx(0.4)
    assert VT_POLICY.vt_tau(
        {"SGLANG_RND_DL_TAU": "0.4", "SGLANG_RND_VT_TAU": "0"}
    ) == pytest.approx(0.4)
    assert VT_POLICY.vt_tau(
        {"SGLANG_RND_DL_TAU": "0.4", "SGLANG_RND_VT_TAU": "0.4"}
    ) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="must equal"):
        VT_POLICY.vt_tau({"SGLANG_RND_DL_TAU": "0.4", "SGLANG_RND_VT_TAU": "0.2"})

    # Rejects simulated acceptance when VT is active
    with pytest.raises(ValueError, match="simulated acceptance"):
        VT_POLICY.validate_environment(
            {"SGLANG_RND_VT_TAU": "0.3", "SGLANG_SIMULATE_ACC_LEN": "4"}
        )

    assert VT_POLICY.vt_grammar_enabled({}) is True
    assert VT_POLICY.vt_grammar_enabled({"SGLANG_RND_VT_GRAMMAR": "off"}) is False
    assert VT_POLICY.vt_grammar_enabled({"SGLANG_RND_VT_GRAMMAR": "on"}) is True

    # prefix_length agrees with dl_policy.reference().length
    chains = [
        [0.1, 0.9, 0.9],
        [0.9, 0.9, 0.4, 0.9],
        [0.99, 0.99, 0.99, 0.99],
        [0.9, float("nan"), 0.9],
        [0.9, -0.1, 0.9],
    ]
    for chain in chains:
        for tau in (0.0, 0.25, 0.5, 0.85):
            assert VT_POLICY.prefix_length(chain, tau) == DL_POLICY.reference(
                chain, tau
            ).length

    # Row 0 is bonus token (always active), rows 1..L active, rows > L masked
    assert VT_POLICY.verify_tail_row_mask(16, 0) == [False] + [True] * 15
    assert VT_POLICY.verify_tail_row_mask(16, 4) == [False] * 5 + [True] * 11
    assert VT_POLICY.verify_tail_row_mask(16, 15) == [False] * 16


# ----------------------------------------------------------- C1 M=16 guards
def test_m16_dispatch_guards_cover_w16():
    """Verify every extended SM120 decode/verify guard accepts M=16 (W16 = 15 drafts + 1 bonus)."""
    checks = [
        ("python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py", r"1 <= M <= 16"),
        ("python/sglang/srt/layers/moe/moe_runner/marlin.py", r"1 <= hidden_states\.shape\[0\] <= 16"),
        ("python/sglang/srt/models/qwen2_moe.py", r"1 <= hidden_states\.shape\[0\] <= 16"),
        ("python/sglang/kernels/ops/moe/moe_w4a16_gemv.py", r"2 <= m <= 16"),
        ("python/sglang/kernels/ops/attention/qsa_sparse_gqa_decode_sm120.py", r"QSA_SPARSE_GQA_DECODE_MAX_M = 16"),
        ("python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py", r"1 <= q\.shape\[0\] <= _qgqa\.QSA_SPARSE_GQA_DECODE_MAX_M"),
        ("python/sglang/srt/layers/attention/qsa/qsa_indexer.py", r"1 <= q\.shape\[0\] <= _qgqa\.QSA_SPARSE_GQA_DECODE_MAX_M"),
        ("python/sglang/srt/models/qwen4_exp.py", r"1 <= hidden_states\.shape\[0\] <= _qgqa\.QSA_SPARSE_GQA_DECODE_MAX_M"),
        ("python/sglang/kernels/ops/gemm/bf16_gemv_sm120.py", r"_MAX_M = 16"),
        ("python/sglang/kernels/jit/csrc/moe/router_gemv_topk10_sm120.cuh", r"M >= 1 && M <= 16"),
        ("python/sglang/kernels/jit/csrc/gemm/bf16_gemv_sm120.cuh", r"M >= 1 && M <= 16"),
    ]
    for rel, pattern in checks:
        text = (REPO / rel).read_text()
        assert re.search(pattern, text), f"Missing M=16 guard {pattern!r} in {rel}"


# ----------------------------------------------------------- CUDA kernel tests
def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for DL/VT Triton kernels")
def test_cuda_dl_and_vt_kernels_match_cpu_reference(monkeypatch):
    import torch

    from sglang.srt.speculative.dl_kernels import advance
    from sglang.srt.speculative.vt_kernels import (
        compute_lengths,
        length_buffer,
        mask_verify_tail_,
        verify_moe_context,
    )
    from types import SimpleNamespace

    monkeypatch.setenv("SGLANG_RND_VT_TAU", "0.5")
    monkeypatch.delenv("SGLANG_RND_DL_TAU", raising=False)
    monkeypatch.delenv("SGLANG_RND_DL_HOSTW", raising=False)

    dev = torch.device("cuda")
    conf_vals = [0.9, 0.9, 0.5, 0.99, 0.99, 0.99, 0.99, 0.99]
    conf = torch.tensor([conf_vals], dtype=torch.float32, device=dev)

    # VT prefix lengths
    vt_lens = compute_lengths(conf, len(conf_vals))
    want_len = VT_POLICY.prefix_length(conf_vals, 0.5)
    assert int(vt_lens[0].item()) == want_len

    # VT tail masking on 16 verify rows
    rows, topk = 16, 10
    ids = torch.arange(rows * topk, dtype=torch.int32, device=dev).view(rows, topk) % 512
    wts = torch.ones((rows, topk), dtype=torch.float32, device=dev)
    with verify_moe_context(SimpleNamespace(batch_size=1), rows, dev):
        mask_verify_tail_(ids, wts)
    want_mask = VT_POLICY.verify_tail_row_mask(rows, want_len)
    for r, masked in enumerate(want_mask):
        if masked:
            assert (ids[r] == -1).all()
            assert (wts[r] == 0.0).all()
        else:
            assert (ids[r] >= 0).all()
            assert (wts[r] == 1.0).all()

    # DL advance step-by-step matches dl_policy.reference
    product = torch.ones((1,), dtype=torch.float32, device=dev)
    lengths = torch.zeros((1,), dtype=torch.int32, device=dev)
    predicate = torch.zeros((1,), dtype=torch.bool, device=dev)
    forwards = torch.zeros((1,), dtype=torch.int32, device=dev)
    steps = len(conf_vals)
    advance(conf, product, lengths, predicate, forwards, 0, steps, 0.5)
    for k in range(1, steps):
        if bool(predicate.item()):
            advance(conf, product, lengths, predicate, forwards, k, steps, 0.5)
    want = DL_POLICY.reference(conf_vals, 0.5)
    assert int(lengths.item()) == want.length
    assert int(forwards.item()) == want.recursive_forwards


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for topk1 online-softmax kernel")
def test_cuda_topk1_chain_probs_matches_softmax():
    import torch

    from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess

    dev = torch.device("cuda")
    torch.manual_seed(0)
    bs, vocab, steps = 2, 49152, 15
    logits = torch.randn((bs, vocab), dtype=torch.bfloat16, device=dev)
    positions = torch.zeros((bs,), dtype=torch.int64, device=dev)
    draft_tokens = torch.zeros((bs, steps), dtype=torch.int64, device=dev)
    chain_probs = torch.zeros((bs, steps), dtype=torch.float32, device=dev)

    topk_p, topk_idx = draft_topk1_postprocess(
        logits, positions, draft_tokens=draft_tokens, draft_token_column=3, chain_probs=chain_probs
    )
    ref_probs = torch.softmax(logits.float(), dim=-1).max(dim=-1).values
    assert torch.allclose(chain_probs[:, 3], ref_probs, atol=1e-5, rtol=1e-4)
    assert torch.equal(draft_tokens[:, 3], topk_idx.flatten())
    assert torch.all(topk_p == 1.0)
    assert torch.all(positions == 1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
