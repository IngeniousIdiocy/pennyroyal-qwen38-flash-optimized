"""SM120 HyperConnection kernels (hc_count 4, hidden 2560, low rank 320).

Math, from python/sglang/srt/layers/hyperconnection.py (GatedResidual):
  t     = silu(W_down @ xn / 4)                 W_down [320, 10240] rowwise FP8
  mixed = mean_h(sigmoid(W_up @ t)[h] * xn[h])  W_up [10240, 320] rowwise FP8
  alpha = 2 * sigmoid(W_inject @ xn / 4)        W_inject [4, 10240] BF16
  out_r = residual + block_out * alpha[h]       per branch h
  out_n = per-branch Gemma RMSNorm(out_r) with the next layer's weight
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

from sm120_kernel_utils import (
    BF16_ULP,
    DEVICE,
    FP16_U,
    FP32_U,
    assert_within,
    bf16_round,
    make_rowwise_fp8_weight,
    requires_sm120,
)

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = requires_sm120

HC, HS, LOWRANK = 4, 2560, 320
D = HC * HS


@pytest.fixture(scope="module")
def hc_weights():
    gen = torch.Generator().manual_seed(2024)
    w_down, wd = make_rowwise_fp8_weight(LOWRANK, D, gen, std=0.02)
    w_up, wu = make_rowwise_fp8_weight(D, LOWRANK, gen, std=0.05)
    inject = (torch.randn((HC, D), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    norm_w = (0.1 * torch.randn(D, generator=gen)).to(torch.bfloat16).to(DEVICE)
    return dict(w_down=w_down, wd=wd, w_up=w_up, wu=wu, inject=inject, norm_w=norm_w)


def _mix_reference(xn, w, dxn=None):
    """FP32 mix and its bound; dxn is an elementwise bound on errors already in xn.

    The kernel keeps t in FP16 (rel 2^-11) and reorders the K = 10240 and
    K = 320 FP32 sums; errors pass through silu' <= 1.1 and sigmoid' <= 1/4.
    """
    x = xn.float()
    dx = torch.zeros_like(x) if dxn is None else dxn
    d = x @ w["wd"].T
    d_err = 2 * D * FP32_U * (x.abs() @ w["wd"].abs().T) + dx @ w["wd"].abs().T
    t = F.silu(d / HC)
    t_err = 1.1 * d_err / HC + FP16_U * t.abs()
    u = t @ w["wu"].T
    u_err = t_err @ w["wu"].abs().T + 2 * LOWRANK * FP32_U * (t.abs() @ w["wu"].abs().T)
    s = torch.sigmoid(u)
    s_err = 0.25 * u_err
    mixed = (s * x).unflatten(-1, (HC, HS)).mean(-2)
    mixed_err = (s_err * x.abs() + s * dx).unflatten(-1, (HC, HS)).mean(-2)
    return mixed, BF16_ULP * mixed.abs() + mixed_err


def _alpha_reference(xn, inject):
    x = xn.float()
    alpha = 2 * torch.sigmoid((x @ inject.float().T) / HC)
    # 2 * sigmoid' (<= 1/4) * reorder error / 4, plus a few FP32 ulps of fast-math exp.
    err = 0.5 * 2 * D * FP32_U * (x.abs() @ inject.float().abs().T) / HC + 16 * FP32_U * alpha
    return alpha, err


def _combine_norm_reference(block_out, residual, alpha, alpha_err, norm_w, eps=1e-6):
    """out_r rounded to BF16, then the stock GroupedGemmaRMSNorm over it."""
    from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm

    r = residual.float().unflatten(-1, (HC, HS)) + block_out.float()[:, None, :] * alpha[:, :, None]
    r = r.flatten(-2)
    r_bound = BF16_ULP * r.abs() + (block_out.float().abs()[:, None, :] * alpha_err[:, :, None]).flatten(-2) + 1e-6
    norm = GroupedGemmaRMSNorm(D, eps=eps, group_size=HS).to(device=DEVICE, dtype=torch.bfloat16)
    norm.weight.data.copy_(norm_w)
    n = norm(bf16_round(r).to(torch.bfloat16)).float()
    # One ulp of out_n, plus a 1-ulp difference in its input entering both the
    # element (2^-7) and the branch RMS (2^-7), plus a near-zero BF16/FMA floor.
    n_bound = 3 * BF16_ULP * n.abs() + 1e-6
    return r, r_bound, n, n_bound


def _xn(m, seed):
    return torch.randn((m, D), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).to(DEVICE)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8])
def test_hc_mix_and_inject(hc_weights, m, monkeypatch):
    """SGLANG_SM120_HC_MIX_CUDA: mix (and alpha) vs FP32 reference; the Triton switch-off path meets the same bound."""
    from sglang.kernels.ops.elementwise import hc_mix_sm120 as hcm
    from sglang.srt.layers.hc_mix_triton import fused_hc_mix

    w = hc_weights
    xn = _xn(m, 10 + m)
    ref, bound = _mix_reference(xn, w)
    assert hcm.hc_mix_sm120_supported(xn, w["w_down"], w["w_up"], HC, HS)
    assert_within(f"hc mix M={m}", hcm.hc_mix_sm120(xn, w["w_down"], w["w_up"], HC, HS), ref, bound)
    mixed, alpha = hcm.hc_mix_sm120_with_inject(xn, w["w_down"], w["w_up"], w["inject"], HC, HS)
    alpha_ref, alpha_err = _alpha_reference(xn, w["inject"])
    assert_within(f"hc mix+inject M={m}", mixed, ref, bound)
    assert_within(f"hc alpha M={m}", alpha, alpha_ref, alpha_err)
    monkeypatch.setattr(hcm, "_ENABLED", False)
    assert_within(f"triton fused_hc_mix M={m}", fused_hc_mix(xn, w["w_down"], w["w_up"], HC, HS), ref, bound)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16, 32])
def test_hc_combine_apply_norm(hc_weights, m):
    """SGLANG_SM120_HC_COMBINE_NORM: combine + next per-branch norm, alpha computed in-kernel or precomputed."""
    from sglang.kernels.ops.elementwise.hc_combine_apply_norm import (
        hc_combine_apply_norm,
        hc_combine_apply_norm_precomputed,
    )

    w = hc_weights
    gen = torch.Generator().manual_seed(40 + m)
    block_out = torch.randn((m, HS), generator=gen).to(torch.bfloat16).to(DEVICE)
    residual = (torch.randn((m, D), generator=gen) * 4).to(torch.bfloat16).to(DEVICE)
    normed = _xn(m, 50 + m)
    alpha, alpha_err = _alpha_reference(normed, w["inject"])
    r, r_bound, n, n_bound = _combine_norm_reference(block_out, residual, alpha, alpha_err, w["norm_w"])
    out_r, out_n = hc_combine_apply_norm(block_out, residual, normed, w["inject"], w["norm_w"], 1e-6)
    assert_within(f"combine out_r M={m}", out_r, r, r_bound)
    assert_within(f"combine out_n M={m}", out_n, n, n_bound)
    out_r, out_n = hc_combine_apply_norm_precomputed(block_out, residual, alpha, w["norm_w"], 1e-6)
    r, r_bound, n, n_bound = _combine_norm_reference(block_out, residual, alpha, torch.zeros_like(alpha), w["norm_w"])
    assert_within(f"precomputed out_r M={m}", out_r, r, r_bound)
    assert_within(f"precomputed out_n M={m}", out_n, n, n_bound)


@pytest.mark.parametrize("with_inject", [False, True])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_hc_mix_cn(hc_weights, m, with_inject):
    """SGLANG_SM120_HC_CN_MIX_FUSE (M = 1..4): combine with the previous alpha, next norm, next mix (and next alpha) in one kernel."""
    from sglang.kernels.ops.elementwise.hc_mix_sm120 import (
        hc_mix_cn_sm120,
        hc_mix_cn_sm120_supported,
        hc_mix_cn_sm120_with_inject,
    )
    from sglang.srt.environ import envs

    w = hc_weights
    gen = torch.Generator().manual_seed(77 + m)
    block_out = torch.randn((m, HS), generator=gen).to(torch.bfloat16).to(DEVICE)
    residual = (torch.randn((m, D), generator=gen) * 4).to(torch.bfloat16).to(DEVICE)
    prev_alpha = (2 * torch.sigmoid(torch.randn((m, HC), generator=gen))).float().to(DEVICE)
    with envs.SGLANG_SM120_HC_CN_MAX_M.override(1):
        assert hc_mix_cn_sm120_supported(
            block_out, residual, prev_alpha, w["norm_w"], w["w_down"], w["w_up"], HC, HS
        ) == (m == 1)
    with envs.SGLANG_SM120_HC_CN_MAX_M.override(4):
        assert hc_mix_cn_sm120_supported(
            block_out, residual, prev_alpha, w["norm_w"], w["w_down"], w["w_up"], HC, HS
        )
    r, r_bound, n, n_bound = _combine_norm_reference(block_out, residual, prev_alpha, torch.zeros_like(prev_alpha), w["norm_w"])
    n_bf16 = bf16_round(n)
    mix_ref, mix_bound = _mix_reference(n_bf16, w, dxn=n_bound)
    if with_inject:
        out, out_r, out_n, alpha = hc_mix_cn_sm120_with_inject(
            block_out, residual, prev_alpha, w["norm_w"], 1e-6, w["w_down"], w["w_up"], w["inject"], HC, HS
        )
        alpha_ref, alpha_err = _alpha_reference(n_bf16, w["inject"])
        alpha_err = alpha_err + 0.5 * (n_bound @ w["inject"].float().abs().T) / HC
        assert_within(f"cn next alpha M={m}", alpha, alpha_ref, alpha_err)
    else:
        out, out_r, out_n = hc_mix_cn_sm120(
            block_out, residual, prev_alpha, w["norm_w"], 1e-6, w["w_down"], w["w_up"], HC, HS
        )
    assert_within(f"cn out_r M={m}", out_r, r, r_bound)
    assert_within(f"cn out_n M={m}", out_n, n, n_bound)
    assert_within(f"cn mixed M={m}", out, mix_ref, mix_bound)


@pytest.mark.parametrize("m", [2, 3, 4, 8, 16])
def test_hc_mix_tc(hc_weights, m):
    """SGLANG_SM120_HC_CN_DOWN_UP_TC (standalone mix, M = 2..16): persistent TC down+up(+inject)."""
    from sglang.kernels.ops.elementwise.hc_cn_down_up_tc_sm120 import (
        hc_mix_tc,
        hc_mix_tc_supported,
        hc_mix_tc_with_inject,
    )
    from sglang.srt.environ import envs

    w = hc_weights
    xn = _xn(m, 210 + m)
    ref, bound = _mix_reference(xn, w)
    with envs.SGLANG_SM120_HC_CN_DOWN_UP_TC.override(False):
        assert not hc_mix_tc_supported(xn, w["w_down"], w["w_up"], HC, HS)
    with envs.SGLANG_SM120_HC_CN_DOWN_UP_TC.override(True):
        assert hc_mix_tc_supported(xn, w["w_down"], w["w_up"], HC, HS)
        assert not hc_mix_tc_supported(xn[:1], w["w_down"], w["w_up"], HC, HS)
    out = hc_mix_tc(xn, w["w_down"], w["w_up"], HC, HS)
    assert_within(f"hc_mix_tc M={m}", out, ref, bound)
    mixed, alpha = hc_mix_tc_with_inject(xn, w["w_down"], w["w_up"], w["inject"], HC, HS)
    alpha_ref, alpha_err = _alpha_reference(xn, w["inject"])
    assert_within(f"hc_mix_tc+inject M={m}", mixed, ref, bound)
    assert_within(f"hc_mix_tc alpha M={m}", alpha, alpha_ref, alpha_err)


@pytest.mark.parametrize("with_inject", [False, True])
@pytest.mark.parametrize("m", [2, 3, 4, 8, 16])
def test_hc_cn_down_up_tc(hc_weights, m, with_inject):
    """SGLANG_SM120_HC_CN_DOWN_UP_TC (fused CN+mix, M = 2..16): single-launch persistent TC kernel."""
    from sglang.kernels.ops.elementwise.hc_cn_down_up_tc_sm120 import (
        hc_cn_down_up_tc,
        hc_cn_down_up_tc_supported,
        hc_cn_down_up_tc_with_inject,
    )
    from sglang.srt.environ import envs

    w = hc_weights
    gen = torch.Generator().manual_seed(377 + m)
    block_out = torch.randn((m, HS), generator=gen).to(torch.bfloat16).to(DEVICE)
    residual = (torch.randn((m, D), generator=gen) * 4).to(torch.bfloat16).to(DEVICE)
    prev_alpha = (2 * torch.sigmoid(torch.randn((m, HC), generator=gen))).float().to(DEVICE)

    with envs.SGLANG_SM120_HC_CN_DOWN_UP_TC.override(False):
        assert not hc_cn_down_up_tc_supported(
            block_out, residual, prev_alpha, w["norm_w"], w["w_down"], w["w_up"], HC, HS
        )
    with envs.SGLANG_SM120_HC_CN_DOWN_UP_TC.override(True):
        assert hc_cn_down_up_tc_supported(
            block_out, residual, prev_alpha, w["norm_w"], w["w_down"], w["w_up"], HC, HS
        )
        assert not hc_cn_down_up_tc_supported(
            block_out[:1], residual[:1], prev_alpha[:1], w["norm_w"], w["w_down"], w["w_up"], HC, HS
        )

    r, r_bound, n, n_bound = _combine_norm_reference(
        block_out, residual, prev_alpha, torch.zeros_like(prev_alpha), w["norm_w"]
    )
    n_bf16 = bf16_round(n)
    mix_ref, mix_bound = _mix_reference(n_bf16, w, dxn=n_bound)

    if with_inject:
        out, out_r, out_n, alpha = hc_cn_down_up_tc_with_inject(
            block_out, residual, prev_alpha, w["norm_w"], 1e-6, w["w_down"], w["w_up"], w["inject"], HC, HS
        )
        alpha_ref, alpha_err = _alpha_reference(n_bf16, w["inject"])
        alpha_err = alpha_err + 0.5 * (n_bound @ w["inject"].float().abs().T) / HC
        assert_within(f"tc cn next alpha M={m}", alpha, alpha_ref, alpha_err)
    else:
        out, out_r, out_n = hc_cn_down_up_tc(
            block_out, residual, prev_alpha, w["norm_w"], 1e-6, w["w_down"], w["w_up"], HC, HS
        )
    assert_within(f"tc cn out_r M={m}", out_r, r, r_bound)
    assert_within(f"tc cn out_n M={m}", out_n, n, n_bound)
    assert_within(f"tc cn mixed M={m}", out, mix_ref, mix_bound)


@pytest.mark.parametrize("m", [4, 16])
def test_hc_cn_down_up_tc_cuda_graph_replay(hc_weights, m):
    """Verify monotonic uint64_t barrier is race-free & deterministic across 12+ CUDA-graph replays."""
    from sglang.kernels.ops.elementwise.hc_cn_down_up_tc_sm120 import (
        hc_cn_down_up_tc_with_inject,
        hc_mix_tc_with_inject,
        prealloc_hc_tc_scratch,
    )

    w = hc_weights
    prealloc_hc_tc_scratch(torch.device(DEVICE))

    static_bo = torch.empty((m, HS), dtype=torch.bfloat16, device=DEVICE)
    static_res = torch.empty((m, D), dtype=torch.bfloat16, device=DEVICE)
    static_alpha = torch.empty((m, HC), dtype=torch.float32, device=DEVICE)
    static_xn = torch.empty((m, D), dtype=torch.bfloat16, device=DEVICE)

    # Eager warmup to JIT-compile before graph capture.
    static_bo.zero_()
    static_res.zero_()
    static_alpha.fill_(1.0)
    static_xn.zero_()
    hc_cn_down_up_tc_with_inject(
        static_bo, static_res, static_alpha, w["norm_w"], 1e-6, w["w_down"], w["w_up"], w["inject"], HC, HS
    )
    hc_mix_tc_with_inject(static_xn, w["w_down"], w["w_up"], w["inject"], HC, HS)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cn_out, cn_out_r, cn_out_n, cn_alpha = hc_cn_down_up_tc_with_inject(
            static_bo, static_res, static_alpha, w["norm_w"], 1e-6, w["w_down"], w["w_up"], w["inject"], HC, HS
        )
        mix_out, mix_alpha = hc_mix_tc_with_inject(
            static_xn, w["w_down"], w["w_up"], w["inject"], HC, HS
        )
    torch.cuda.synchronize()

    # 12 back-to-back replays with fresh distinct inputs each iteration.
    for step in range(12):
        gen = torch.Generator().manual_seed(900 + m * 31 + step)
        bo = torch.randn((m, HS), generator=gen).to(torch.bfloat16).to(DEVICE)
        res = (torch.randn((m, D), generator=gen) * 4).to(torch.bfloat16).to(DEVICE)
        pa = (2 * torch.sigmoid(torch.randn((m, HC), generator=gen))).float().to(DEVICE)
        xn = torch.randn((m, D), generator=gen).to(torch.bfloat16).to(DEVICE)

        static_bo.copy_(bo)
        static_res.copy_(res)
        static_alpha.copy_(pa)
        static_xn.copy_(xn)
        graph.replay()
        torch.cuda.synchronize()

        if step in (0, 5, 11):
            r, r_bound, n, n_bound = _combine_norm_reference(bo, res, pa, torch.zeros_like(pa), w["norm_w"])
            n_bf16 = bf16_round(n)
            cn_mix_ref, cn_mix_bound = _mix_reference(n_bf16, w, dxn=n_bound)
            cn_alpha_ref, cn_alpha_err = _alpha_reference(n_bf16, w["inject"])
            cn_alpha_err = cn_alpha_err + 0.5 * (n_bound @ w["inject"].float().abs().T) / HC
            assert_within(f"graph step={step} cn out_r M={m}", cn_out_r, r, r_bound)
            assert_within(f"graph step={step} cn out_n M={m}", cn_out_n, n, n_bound)
            assert_within(f"graph step={step} cn mixed M={m}", cn_out, cn_mix_ref, cn_mix_bound)
            assert_within(f"graph step={step} cn alpha M={m}", cn_alpha, cn_alpha_ref, cn_alpha_err)

            m_ref, m_bound = _mix_reference(xn, w)
            ma_ref, ma_err = _alpha_reference(xn, w["inject"])
            assert_within(f"graph step={step} mix out M={m}", mix_out, m_ref, m_bound)
            assert_within(f"graph step={step} mix alpha M={m}", mix_alpha, ma_ref, ma_err)

    # Determinism check: identical inputs replay bit-identically.
    snap_cn = (cn_out.clone(), cn_out_r.clone(), cn_out_n.clone(), cn_alpha.clone())
    snap_mix = (mix_out.clone(), mix_alpha.clone())
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cn_out, snap_cn[0])
    assert torch.equal(cn_out_r, snap_cn[1])
    assert torch.equal(cn_out_n, snap_cn[2])
    assert torch.equal(cn_alpha, snap_cn[3])
    assert torch.equal(mix_out, snap_mix[0])
    assert torch.equal(mix_alpha, snap_mix[1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
