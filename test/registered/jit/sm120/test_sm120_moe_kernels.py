"""SM120 MoE kernels against their references, at the model's shapes.

Qwen3.8-Flash-Next: hidden 2560, 512 experts, top-10, expert and shared-expert
intermediate 640. Batch sizes M = 1..16 cover decode and MTP verify rows up to
W16 (S=15 + bonus).
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

from sm120_kernel_utils import (
    BF16_ULP,
    DEVICE,
    FP32_U,
    assert_within,
    bf16_round,
    dequant_mxfp8,
    dequant_nvfp4,
    make_mxfp8_weight,
    make_nvfp4_experts,
    make_rowwise_fp8_weight,
    marlin_nvfp4_moe_layer,
    random_topk,
    requires_sm120,
    stable_topk,
)

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = requires_sm120

HIDDEN, EXPERTS, TOPK, INTER = 2560, 512, 10, 640
DECODE_M = [1, 2, 3, 4, 8, 16]
DECODE_M_BF16 = [1, 2, 3, 4, 8]


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def nvfp4_moe():
    """512 NVFP4 experts: checkpoint copies for the reference, Marlin layer for the kernels."""
    gen = torch.Generator().manual_seed(1234)
    w13, s13, g13 = make_nvfp4_experts(EXPERTS, 2 * INTER, HIDDEN, gen)
    w2, s2, g2 = make_nvfp4_experts(EXPERTS, HIDDEN, INTER, gen)
    ckpt = dict(w13=w13.clone(), s13=s13.clone(), g13=g13.clone(), w2=w2.clone(), s2=s2.clone(), g2=g2.clone())
    # The model loads with the in-place repack (modelopt_quant.py).
    layer = marlin_nvfp4_moe_layer(w13, s13, g13, w2, s2, g2, reuse_input_storage=True)
    return ckpt, layer


def _expert_weights(ckpt, ids):
    flat = ids.flatten().long()
    w13 = dequant_nvfp4(ckpt["w13"][flat], ckpt["s13"][flat], ckpt["g13"][flat])
    w2 = dequant_nvfp4(ckpt["w2"][flat], ckpt["s2"][flat], ckpt["g2"][flat])
    m, k = ids.shape
    return w13.view(m, k, 2 * INTER, HIDDEN), w2.view(m, k, HIDDEN, INTER)


def _moe_reference(x, w13, w2, wts, up_first: bool):
    """FP32 MoE with the BF16 intermediate both kernel paths store.

    Returns (inter_ref, inter_bound, out_ref, out_bound). inter bound: one BF16
    ulp plus the effect of a 2K-rounding FP32 reorder of the two K = 2560 dot
    products (|silu'| <= 1.1). out bound: one BF16 ulp of the output plus
    2^-6 of the absolute routed sum A, covering a 1-ulp flip of any BF16
    intermediate (2^-7 A), the stock path's per-expert BF16 output rounding
    (2^-8 A) and FP32 reordering of the K = 640 sums (1280 * 2^-24 A).
    """
    xf = x.float()
    h = torch.einsum("mjnc,mc->mjn", w13, xf)
    habs = torch.einsum("mjnc,mc->mjn", w13.abs(), xf.abs())
    first, second = h[..., :INTER], h[..., INTER:]
    first_abs, second_abs = habs[..., :INTER], habs[..., INTER:]
    if up_first:
        up, gate, up_abs, gate_abs = first, second, first_abs, second_abs
    else:
        gate, up, gate_abs, up_abs = first, second, first_abs, second_abs
    inter_exact = F.silu(gate) * up
    inter_ref = bf16_round(inter_exact)
    eps = 2 * HIDDEN * FP32_U
    inter_bound = BF16_ULP * inter_ref.abs() + 1.1 * up.abs() * eps * gate_abs + F.silu(gate).abs() * eps * up_abs
    y = torch.einsum("mjnc,mjc->mjn", w2, inter_ref)
    out_ref = (wts.unsqueeze(-1) * y).sum(dim=1)
    a = (wts.abs().unsqueeze(-1) * torch.einsum("mjnc,mjc->mjn", w2.abs(), inter_ref.abs())).sum(dim=1)
    out_bound = BF16_ULP * out_ref.abs() + 2.0**-6 * a
    return inter_ref, inter_bound, out_ref, out_bound


def _inputs(m, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    ids, wts = random_topk(m, EXPERTS, TOPK, gen)
    return x, ids, wts


# ------------------------------------------------------------------- repack
def test_inplace_marlin_nvfp4_repack_is_byte_identical():
    """In-place repack (production load path) == out-of-place repack (stock), byte for byte."""
    gen = torch.Generator().manual_seed(7)
    w13, s13, g13 = make_nvfp4_experts(4, 2 * INTER, HIDDEN, gen)
    w2, s2, g2 = make_nvfp4_experts(4, HIDDEN, INTER, gen)
    tensors = (w13, s13, g13, w2, s2, g2)
    outplace = marlin_nvfp4_moe_layer(*(t.clone() for t in tensors), reuse_input_storage=False)
    inplace = marlin_nvfp4_moe_layer(*(t.clone() for t in tensors), reuse_input_storage=True)
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale",
                 "w13_weight_scale_2", "w2_weight_scale_2"):
        a, b = getattr(outplace, name), getattr(inplace, name)
        assert a.shape == b.shape and a.dtype == b.dtype, (name, a.shape, b.shape, a.dtype, b.dtype)
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), name


# ------------------------------------------------------- Marlin NVFP4 GEMV
@pytest.mark.parametrize("m", DECODE_M)
def test_marlin_gemv_and_stock_marlin_vs_reference(nvfp4_moe, m):
    """SGLANG_SM120_MOE_MARLIN_GEMV: W13+SiLU and W2+reduce vs FP32 reference; stock fused_marlin_moe checked against the same bound."""
    from sglang.kernels.ops.moe import moe_w4a16_gemv as mw
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    ckpt, layer = nvfp4_moe
    x, ids, wts = _inputs(m, 100 + m)
    w13, w2 = _expert_weights(ckpt, ids)
    inter_ref, inter_bound, out_ref, out_bound = _moe_reference(x, w13, w2, wts, up_first=False)

    with envs.SGLANG_SM120_MOE_MARLIN_GEMV.override(False):
        stock = fused_marlin_moe(
            hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
            w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
            gating_output=torch.empty((m, EXPERTS), device=DEVICE), topk_weights=wts,
            topk_ids=ids, global_num_experts=EXPERTS, w1_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2, num_bits=4, is_gated=True,
        )
    assert_within(f"stock fused_marlin_moe M={m}", stock, out_ref, out_bound)

    inter = torch.empty((m, TOPK, INTER), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu(x, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2, ids, inter)
    assert_within(f"gemv inter M={m}", inter, inter_ref, inter_bound)
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce(inter, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2, ids, wts, out)
    assert_within(f"gemv out M={m}", out, out_ref, out_bound)


def _tied_logits(m, seed):
    """BF16-valued router logits with an exact tie between ranks 10 and 11 in every row."""
    gen = torch.Generator().manual_seed(seed)
    logits = bf16_round(torch.randn((m, EXPERTS), generator=gen) * 2).to(DEVICE)
    order = torch.sort(logits, dim=-1, descending=True, stable=True).indices
    rows = torch.arange(m, device=DEVICE)
    logits[rows, order[:, TOPK]] = logits[rows, order[:, TOPK - 1]]
    return logits


def _topk_weights_reference(logits, ids, renormalize):
    p = torch.softmax(logits.double(), dim=-1)
    sel = torch.gather(p, -1, ids.long())
    return (sel / sel.sum(-1, keepdim=True) if renormalize else sel).float()


# fast-math __expf is within ~40 FP32 ulps on [-30, 0]; summing up to 512
# terms adds <= 512 * 2^-24; together below 4e-5 relative.
TOPK_WEIGHT_RTOL = 4e-5


def _assert_same_topk(name, ids, wts, ref_ids, ref_wts):
    for r in range(ids.shape[0]):
        got = dict(zip(ids[r].tolist(), wts[r].tolist()))
        want = dict(zip(ref_ids[r].tolist(), ref_wts[r].tolist()))
        assert set(got) == set(want), f"{name} row {r}: ids {sorted(got)} != {sorted(want)}"
        for e, w in want.items():
            assert abs(got[e] - w) <= TOPK_WEIGHT_RTOL * abs(w) + 1e-9, (name, r, e, got[e], w)


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("m", DECODE_M)
def test_marlin_gemv_w13_with_fused_topk(nvfp4_moe, m, renormalize):
    """SGLANG_SM120_FUSE_ROUTER_W13: top-10 from given logits (exact ties: lower index wins) and the W13 output."""
    from sglang.kernels.ops.moe import moe_w4a16_gemv as mw

    ckpt, layer = nvfp4_moe
    x, _, _ = _inputs(m, 200 + m)
    logits = _tied_logits(m, 300 + m)
    ref_ids = stable_topk(logits, TOPK).to(torch.int32)
    ref_wts = _topk_weights_reference(logits, ref_ids, renormalize)

    ids = torch.empty((m, TOPK), dtype=torch.int32, device=DEVICE)
    wts = torch.empty((m, TOPK), dtype=torch.float32, device=DEVICE)
    inter = torch.empty((m, TOPK, INTER), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu_with_topk(
        x, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2,
        logits, ids, wts, inter, renormalize=renormalize,
    )
    _assert_same_topk(f"fused topk M={m}", ids, wts, ref_ids, ref_wts)
    w13, w2 = _expert_weights(ckpt, ids)
    inter_ref, inter_bound, _, _ = _moe_reference(x, w13, w2, wts, up_first=False)
    assert_within(f"fused-topk inter M={m}", inter, inter_ref, inter_bound)


@pytest.mark.parametrize("m", DECODE_M)
def test_marlin_gemv_w2_shared_gate(nvfp4_moe, m):
    """SGLANG_SM120_MOE_SUM_SHARED_GATE inside W2: out = routed + sigmoid(x . g) * shared."""
    from sglang.kernels.ops.moe import moe_w4a16_gemv as mw

    ckpt, layer = nvfp4_moe
    x, ids, wts = _inputs(m, 400 + m)
    gen = torch.Generator().manual_seed(500 + m)
    shared = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    gate_w = (torch.randn(HIDDEN, generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    w13, w2 = _expert_weights(ckpt, ids)
    inter_ref, _, routed_ref, routed_bound = _moe_reference(x, w13, w2, wts, up_first=False)
    g = torch.sigmoid(x.float() @ gate_w.float())
    g_eps = 0.25 * 2 * HIDDEN * FP32_U * (x.float().abs() @ gate_w.float().abs())
    out_ref = routed_ref + g[:, None] * shared.float()
    out_bound = routed_bound + BF16_ULP * out_ref.abs() + g_eps[:, None] * shared.float().abs()

    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce_shared_gate(
        inter_ref.to(torch.bfloat16), layer.w2_weight, layer.w2_weight_scale,
        layer.w2_weight_scale_2, ids, wts, shared, x, gate_w, out,
    )
    assert_within(f"w2 shared gate M={m}", out, out_ref, out_bound)


# ------------------------------------------------------------- router GEMV
def _router_case(m, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    w = (torch.randn((EXPERTS, HIDDEN), generator=gen) * 0.02).to(torch.bfloat16)
    for a, b in ((5, 300), (17, 400), (31, 32)):  # duplicated rows give exact logit ties
        w[b] = w[a]
    w = w.to(DEVICE)
    exact = x.double() @ w.double().T
    eps = 2 * HIDDEN * FP32_U * (x.double().abs() @ w.double().abs().T)
    lo = (exact - eps).float().to(torch.bfloat16).float()
    hi = (exact + eps).float().to(torch.bfloat16).float()
    return x, w, lo, hi


@pytest.mark.parametrize("m", DECODE_M)
def test_router_gemv_logits(m):
    """Router logits are the BF16 rounding of the FP32 dot product (as stock's BF16 router GEMM)."""
    from sglang.kernels.ops.moe.router_gemv_topk10 import router_gemv_only

    x, w, lo, hi = _router_case(m, 600 + m)
    logits = router_gemv_only(x, w).clone()
    # A BF16 value between the roundings of the worst-case FP32 reorder interval.
    ok = (logits == logits.to(torch.bfloat16).float()) & (logits >= lo) & (logits <= hi)
    assert ok.all(), f"{int((~ok).sum())} logits outside the BF16 rounding of the exact dot"
    assert torch.equal(logits[:, 300], logits[:, 5]) and torch.equal(logits[:, 400], logits[:, 17])


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("mode,switches", [(4, "FUSED_TOPK on (default)"), (0, "FUSED_TOPK off, V2 on"), (1, "FUSED_TOPK off, V2 off")])
@pytest.mark.parametrize("m", DECODE_M)
def test_router_gemv_topk10(m, mode, switches, renormalize):
    """SGLANG_SM120_ROUTER_GEMV_TOPK / _FUSED_TOPK / _V2: every kernel variant returns the stable top-10 of the logits."""
    from sglang.kernels.ops.moe.router_gemv_topk10 import router_gemv_only, router_gemv_topk10

    x, w, lo, hi = _router_case(m, 700 + m)
    wts, ids = router_gemv_topk10(x, w, renormalize=renormalize, mode=mode)
    logits = router_gemv_only(x, w).clone()
    ambiguous = lo != hi
    ref_ids = stable_topk(logits, TOPK).to(torch.int32)
    ref_wts = _topk_weights_reference(logits, ref_ids, renormalize)
    for r in range(m):
        if set(ids[r].tolist()) != set(ref_ids[r].tolist()):
            # Only allowed when an element at the selection boundary is ambiguous.
            boundary = torch.sort(logits[r], descending=True).values[TOPK - 1]
            near = ambiguous[r] & ((lo[r] <= boundary) & (hi[r] >= boundary))
            assert near.any(), f"{switches} M={m} row {r}: {sorted(ids[r].tolist())} != {sorted(ref_ids[r].tolist())}"
            continue
        _assert_same_topk(f"router {switches} M={m}", ids[r : r + 1], wts[r : r + 1], ref_ids[r : r + 1], ref_wts[r : r + 1])


# ---------------------------------------------------------- BF16 MoE GEMV
@pytest.fixture(scope="module")
def bf16_moe():
    gen = torch.Generator().manual_seed(42)
    w13 = (torch.randn((EXPERTS, 2 * INTER, HIDDEN), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    w2 = (torch.randn((EXPERTS, HIDDEN, INTER), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    return w13, w2


@pytest.mark.parametrize("m", DECODE_M_BF16)
def test_bf16_moe_gemv(bf16_moe, m):
    """SGLANG_SM120_BF16_MOE_GEMV (unquantized draft experts, [up | gate] layout) vs FP32 reference."""
    from sglang.kernels.ops.moe.bf16_moe_gemv import bf16_moe_gemv, bf16_moe_gemv_supported

    w13, w2 = bf16_moe
    x, ids, wts = _inputs(m, 800 + m)
    assert bf16_moe_gemv_supported(x, w13, w2, ids, wts)
    flat = ids.flatten().long()
    w13_sel = w13[flat].float().view(m, TOPK, 2 * INTER, HIDDEN)
    w2_sel = w2[flat].float().view(m, TOPK, HIDDEN, INTER)
    _, _, out_ref, out_bound = _moe_reference(x, w13_sel, w2_sel, wts, up_first=True)
    out = bf16_moe_gemv(x, w13, w2, ids, wts)
    assert_within(f"bf16 moe gemv M={m}", out, out_ref, out_bound)


# ------------------------------------------------------- sum + shared gate
@pytest.mark.parametrize("m", DECODE_M)
def test_moe_sum_shared_gate(m):
    """SGLANG_SM120_MOE_SUM_SHARED_GATE: out = sum_k routed[:, k] + sigmoid(hidden . g) * shared."""
    from sglang.kernels.ops.moe.moe_sum_shared_gate import moe_sum_shared_gate

    gen = torch.Generator().manual_seed(900 + m)
    routed = torch.randn((m, TOPK, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    shared = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    hidden = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    gate_w = (torch.randn(HIDDEN, generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    g = torch.sigmoid(hidden.float() @ gate_w.float())
    ref = routed.float().sum(1) + g[:, None] * shared.float()
    # One output ulp, FP32 reorder of the 10-term sum, and the gate dot's
    # reorder through sigmoid' <= 1/4.
    g_eps = 0.25 * 2 * HIDDEN * FP32_U * (hidden.float().abs() @ gate_w.float().abs())
    bound = BF16_ULP * ref.abs() + 2 * TOPK * FP32_U * routed.float().abs().sum(1) + g_eps[:, None] * shared.float().abs()
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    moe_sum_shared_gate(routed, shared, hidden, gate_w, out)
    assert_within(f"sum shared gate M={m}", out, ref, bound)


# ---------------------------------------------------------------- co-launch
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_moe_colaunch(nvfp4_moe, m):
    """SGLANG_SM120_MOE_COLAUNCH: whole MoE block (router, routed NVFP4 experts, MXFP8 shared expert, gate)."""
    from sglang.kernels.ops.moe.moe_colaunch_sm120 import moe_colaunch_forward

    ckpt, layer = nvfp4_moe
    gen = torch.Generator().manual_seed(1000 + m)
    x = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    router_w = (torch.randn((EXPERTS, HIDDEN), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    gu_w, gu_s = make_mxfp8_weight(2 * INTER, HIDDEN, gen)
    dn_w, dn_s = make_mxfp8_weight(HIDDEN, INTER, gen)
    gate_w = (torch.randn(HIDDEN, generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)

    logits = bf16_round(x.float() @ router_w.float().T)
    ids = stable_topk(logits, TOPK).to(torch.int32)
    wts = _topk_weights_reference(logits, ids, True)
    w13, w2 = _expert_weights(ckpt, ids)
    _, _, routed_ref, routed_bound = _moe_reference(x, w13, w2, wts, up_first=False)

    gu = dequant_mxfp8(gu_w, gu_s) @ x.float().T
    mid = bf16_round((F.silu(gu[:INTER]) * gu[INTER:]).T)
    dn = dequant_mxfp8(dn_w, dn_s)
    sh = bf16_round(mid @ dn.T)
    g = torch.sigmoid(x.float() @ gate_w.float())
    ref = routed_ref + g[:, None] * sh
    sh_abs = mid.abs() @ dn.abs().T
    # Routed bound as above; shared path: 1-ulp flips of the BF16 mid (2^-7)
    # and of the BF16 shared output (2^-7), plus one ulp of the final output.
    bound = routed_bound + BF16_ULP * ref.abs() + g[:, None] * (BF16_ULP * sh_abs + BF16_ULP * sh.abs())

    out = moe_colaunch_forward(
        x, router_w, gu_w, gu_s, dn_w, dn_s, gate_w,
        layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2,
        layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2, renormalize=True,
    )
    assert_within(f"colaunch M={m}", out, ref, bound)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_moe_colaunch_rowwise(nvfp4_moe, m):
    """SGLANG_SM120_MOE_COLAUNCH + ROWWISE_FP8_FUSIONS: whole MoE block with row-wise FP8 shared expert (M = 1..4)."""
    from sglang.kernels.ops.gemm.sm120_online_fp8 import _SCALE_ATTR
    from sglang.kernels.ops.moe.moe_colaunch_sm120 import moe_colaunch_rowwise_forward

    ckpt, layer = nvfp4_moe
    gen = torch.Generator().manual_seed(1200 + m)
    x = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    router_w = (torch.randn((EXPERTS, HIDDEN), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    gu_param, gu_dq = make_rowwise_fp8_weight(2 * INTER, HIDDEN, gen)
    dn_param, dn_dq = make_rowwise_fp8_weight(HIDDEN, INTER, gen)
    gu_w, gu_s = gu_param.data, getattr(gu_param, _SCALE_ATTR)
    dn_w, dn_s = dn_param.data, getattr(dn_param, _SCALE_ATTR)
    gate_w = (torch.randn(HIDDEN, generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)

    logits = bf16_round(x.float() @ router_w.float().T)
    ids = stable_topk(logits, TOPK).to(torch.int32)
    wts = _topk_weights_reference(logits, ids, True)
    w13, w2 = _expert_weights(ckpt, ids)
    _, _, routed_ref, routed_bound = _moe_reference(x, w13, w2, wts, up_first=False)

    gu = gu_dq @ x.float().T
    mid = bf16_round((F.silu(gu[:INTER]) * gu[INTER:]).T)
    sh = bf16_round(mid @ dn_dq.T)
    g = torch.sigmoid(x.float() @ gate_w.float())
    ref = routed_ref + g[:, None] * sh
    sh_abs = mid.abs() @ dn_dq.abs().T
    bound = routed_bound + BF16_ULP * ref.abs() + g[:, None] * (BF16_ULP * sh_abs + BF16_ULP * sh.abs())

    out = moe_colaunch_rowwise_forward(
        x, router_w, gu_w, gu_s, dn_w, dn_s, gate_w,
        layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2,
        layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2, renormalize=True,
    )
    assert_within(f"colaunch rowwise M={m}", out, ref, bound)


# ---------------------------------------------------------- align small M
def _expert_groups(sorted_ids, expert_ids, num_post, block_size, topk_ids):
    numel = topk_ids.numel()
    flat = topk_ids.flatten().tolist()
    groups = {}
    for blk in range(int(num_post.item()) // block_size):
        e = int(expert_ids[blk])
        for t in sorted_ids[blk * block_size : (blk + 1) * block_size].tolist():
            if t < numel:
                assert flat[t] == e, f"token {t} (expert {flat[t]}) placed in a block for expert {e}"
                groups.setdefault(e, []).append(t)
    return {e: sorted(v) for e, v in groups.items()}


@pytest.mark.parametrize("block_size", [8, 16])
@pytest.mark.parametrize("m", [2, 3, 4])
def test_moe_align_small_m(m, block_size):
    """Unswitched fork kernel used by fused_marlin_moe for M = 2..8: same expert grouping as stock moe_align_block_size."""
    from sglang.kernels.ops.moe.moe_align_small_m import moe_align_small_m
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    gen = torch.Generator().manual_seed(1100 + m)
    ids, _ = random_topk(m, EXPERTS, TOPK, gen)
    ids[1, 0] = ids[0, 0]  # a shared expert across rows
    got = _expert_groups(*moe_align_small_m(ids, block_size), block_size, ids)
    want = _expert_groups(*moe_align_block_size(ids, block_size, EXPERTS), block_size, ids)
    assert got == want
    assert sorted(t for v in got.values() for t in v) == list(range(ids.numel()))


def test_moe_align_small_m_skips_negative_expert_ids():
    """align_small_m skips VT-masked -1 expert ids and never emits -1 in expert_ids."""
    from sglang.kernels.ops.moe.moe_align_small_m import moe_align_small_m

    gen = torch.Generator().manual_seed(1199)
    ids, _ = random_topk(4, EXPERTS, TOPK, gen)
    ids[2:, :] = -1
    sorted_ids, expert_ids, num_post = moe_align_small_m(ids, 8)
    num_blocks = int(num_post.item()) // 8
    assert num_blocks > 0
    assert (expert_ids[:num_blocks] >= 0).all()
    got = _expert_groups(sorted_ids, expert_ids, num_post, 8, ids)
    assert sorted(t for v in got.values() for t in v) == list(range(2 * TOPK))


# ------------------------------------------------------- VT -1 / tail skip
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_marlin_gemv_vt_row_skip_exact(nvfp4_moe, m):
    """W13, W2 (default, split-K, two-stage), and W2+shared_gate skip -1/0-weight slots with bit-exact active rows."""
    from sglang.kernels.ops.moe import moe_w4a16_gemv as mw

    _, layer = nvfp4_moe
    x, ids, wts = _inputs(m, 1200 + m)
    gen = torch.Generator().manual_seed(1300 + m)
    shared = torch.randn((m, HIDDEN), generator=gen).to(torch.bfloat16).to(DEVICE)
    gate_w = (torch.randn(HIDDEN, generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)

    # Full unmasked reference run using the exact same SM120 GEMV kernels.
    inter_full = torch.empty((m, TOPK, INTER), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu(
        x, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2, ids, inter_full
    )
    out_full = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce(
        inter_full, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2, ids, wts, out_full
    )
    out_sg_full = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce_shared_gate(
        inter_full, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
        ids, wts, shared, x, gate_w, out_sg_full,
    )

    # Mask tail rows r > active_len with (-1, 0.0) just like VT.
    active_len = m // 2
    masked_ids = ids.clone()
    masked_wts = wts.clone()
    if active_len + 1 < m:
        masked_ids[active_len + 1 :] = -1
        masked_wts[active_len + 1 :] = 0.0

    inter_vt = torch.full((m, TOPK, INTER), 7.0, dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu(
        x, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2, masked_ids, inter_vt,
        enable_vt=True,
    )
    assert torch.equal(inter_vt[: active_len + 1], inter_full[: active_len + 1])
    if active_len + 1 < m:
        assert torch.all(inter_vt[active_len + 1 :] == 0)

    for w2_mode in (-1, 4, 10):
        out_vt = torch.full((m, HIDDEN), 7.0, dtype=torch.bfloat16, device=DEVICE)
        mw.moe_w4a16_w2_reduce(
            inter_vt, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
            masked_ids, masked_wts, out_vt, mode=w2_mode, enable_vt=True,
        )
        if w2_mode == -1:
            assert torch.equal(out_vt[: active_len + 1], out_full[: active_len + 1])
        else:
            assert torch.allclose(out_vt[: active_len + 1].float(), out_full[: active_len + 1].float(), atol=5e-2, rtol=5e-2)
        if active_len + 1 < m:
            assert torch.all(out_vt[active_len + 1 :] == 0)

    # Shared-gate fused W2: active rows bit-exact, tail rows equal gate * shared_out.
    out_sg_vt = torch.full((m, HIDDEN), 7.0, dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce_shared_gate(
        inter_vt, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
        masked_ids, masked_wts, shared, x, gate_w, out_sg_vt, enable_vt=True,
    )
    assert torch.equal(out_sg_vt[: active_len + 1], out_sg_full[: active_len + 1])
    if active_len + 1 < m:
        g = torch.sigmoid(x[active_len + 1 :].float() @ gate_w.float())
        expected_tail = (g[:, None] * shared[active_len + 1 :].float()).to(torch.bfloat16)
        assert torch.allclose(out_sg_vt[active_len + 1 :].float(), expected_tail.float(), atol=2e-2, rtol=2e-2)

    # Partial-row masking (mix of -1 ids and 0.0 weights inside row 0).
    part_ids = ids[:1].clone()
    part_wts = wts[:1].clone()
    part_ids[0, 5:] = -1
    part_wts[0, 3] = 0.0
    part_wts[0, 5:] = 0.0
    inter_p = torch.full((1, TOPK, INTER), 7.0, dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu(
        x[:1], layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2, part_ids, inter_p,
        enable_vt=True,
    )
    assert torch.equal(inter_p[0, :5], inter_full[0, :5])
    assert torch.all(inter_p[0, 5:] == 0)
    out_p = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce(
        inter_p, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
        part_ids, part_wts, out_p, enable_vt=True,
    )
    # Reference: zero out slots 3 and 5..9 in wts with valid expert ids.
    ref_wts = wts[:1].clone()
    ref_wts[0, 3] = 0.0
    ref_wts[0, 5:] = 0.0
    out_p_ref = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce(
        inter_full[:1], layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
        ids[:1], ref_wts, out_p_ref,
    )
    assert torch.equal(out_p, out_p_ref)


@pytest.mark.parametrize("m,active_len", [(4, 0), (4, 2), (8, 3), (16, 5), (16, 15)])
def test_marlin_gemv_w13_with_fused_topk_vt_lens(nvfp4_moe, m, active_len):
    """Fused router-TopK + W13 with device vt_lens skips tail rows cleanly and matches active rows bit-for-bit."""
    from sglang.kernels.ops.moe import moe_w4a16_gemv as mw

    _, layer = nvfp4_moe
    x, _, _ = _inputs(m, 1400 + m)
    logits = _tied_logits(m, 1500 + m)

    ids_full = torch.empty((m, TOPK), dtype=torch.int32, device=DEVICE)
    wts_full = torch.empty((m, TOPK), dtype=torch.float32, device=DEVICE)
    inter_full = torch.empty((m, TOPK, INTER), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu_with_topk(
        x, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2,
        logits, ids_full, wts_full, inter_full, renormalize=True,
    )
    out_full = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce(
        inter_full, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
        ids_full, wts_full, out_full,
    )

    vt_lens = torch.tensor([active_len], dtype=torch.int32, device=DEVICE)
    ids_vt = torch.full((m, TOPK), 99, dtype=torch.int32, device=DEVICE)
    wts_vt = torch.full((m, TOPK), 9.0, dtype=torch.float32, device=DEVICE)
    inter_vt = torch.full((m, TOPK, INTER), 7.0, dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w13_silu_with_topk(
        x, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2,
        logits, ids_vt, wts_vt, inter_vt, renormalize=True, vt_lens=vt_lens,
    )
    out_vt = torch.full((m, HIDDEN), 7.0, dtype=torch.bfloat16, device=DEVICE)
    mw.moe_w4a16_w2_reduce(
        inter_vt, layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2,
        ids_vt, wts_vt, out_vt, enable_vt=True,
    )

    assert torch.equal(ids_vt[: active_len + 1], ids_full[: active_len + 1])
    assert torch.equal(wts_vt[: active_len + 1], wts_full[: active_len + 1])
    assert torch.equal(inter_vt[: active_len + 1], inter_full[: active_len + 1])
    assert torch.equal(out_vt[: active_len + 1], out_full[: active_len + 1])
    if active_len + 1 < m:
        assert torch.all(ids_vt[active_len + 1 :] == -1)
        assert torch.all(wts_vt[active_len + 1 :] == 0.0)
        assert torch.all(inter_vt[active_len + 1 :] == 0)
        assert torch.all(out_vt[active_len + 1 :] == 0)


@pytest.mark.parametrize("use_gemv", [True, False])
def test_fused_marlin_moe_vt_context_m16(nvfp4_moe, use_gemv):
    """fused_marlin_moe at M=16 under VT verify_moe_context is bit-exact for SM120 GEMV and within Marlin split-K bound for stock Marlin."""
    from types import SimpleNamespace

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from sglang.srt.speculative.vt_kernels import length_buffer, verify_moe_context

    ckpt, layer = nvfp4_moe
    m, active_len = 16, 4
    x, ids, wts = _inputs(m, 1600 + int(use_gemv))
    dummy_gate = torch.empty((m, EXPERTS), device=DEVICE)

    with envs.SGLANG_SM120_MOE_MARLIN_GEMV.override(use_gemv):
        ref = fused_marlin_moe(
            hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
            w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
            gating_output=dummy_gate, topk_weights=wts.clone(), topk_ids=ids.clone(),
            global_num_experts=EXPERTS, w1_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2, num_bits=4, is_gated=True,
        )
        lb = length_buffer(DEVICE)
        lb.fill_(active_len)
        fb = SimpleNamespace(batch_size=1)
        vt_ids = ids.clone()
        vt_wts = wts.clone()
        with verify_moe_context(fb, m, DEVICE):
            got = fused_marlin_moe(
                hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
                gating_output=dummy_gate, topk_weights=vt_wts, topk_ids=vt_ids,
                global_num_experts=EXPERTS, w1_global_scale=layer.w13_weight_scale_2,
                w2_global_scale=layer.w2_weight_scale_2, num_bits=4, is_gated=True,
            )

    if use_gemv:
        assert torch.equal(got[: active_len + 1], ref[: active_len + 1])
    else:
        # Stock Marlin uses split-K BF16 atomic reduction whose grid depends on active block count.
        w13_a, w2_a = _expert_weights(ckpt, ids[: active_len + 1])
        _, _, out_ref, out_bound = _moe_reference(
            x[: active_len + 1], w13_a, w2_a, wts[: active_len + 1], up_first=False
        )
        assert_within("stock fused_marlin_moe VT active rows vs FP32 ref", got[: active_len + 1], out_ref, out_bound)
        assert_within("stock fused_marlin_moe VT active rows vs unmasked", got[: active_len + 1], ref[: active_len + 1], 2 * out_bound)
        cos = F.cosine_similarity(
            got[: active_len + 1].float().reshape(-1),
            ref[: active_len + 1].float().reshape(-1),
            dim=0,
        )
        assert float(cos) > 0.9999, f"stock Marlin VT cosine similarity too low: {float(cos):.6f}"
    assert torch.all(got[active_len + 1 :] == 0)
    assert torch.all(vt_ids[active_len + 1 :] == -1)
    assert torch.all(vt_wts[active_len + 1 :] == 0.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
