"""SM120 dense GEMV kernels (BF16 and MXFP8 W8A16) and the GDN gated-norm kernel.

Shapes are Qwen3.8-Flash-Next projections: hidden 2560; GDN 16 key heads and
48 value heads of 128 (in_proj_qkvz N = 16384, in_proj_ba N = 96, out_proj
K = 6144); attention 24 heads of 256 (o_proj K = 6144); shared expert
gate_up N = 1280, down K = 640; MTP eh_proj K = 5120.

The MXFP8 GEMV is W8A16: E4M3 weights with one UE8M0 scale per 32 inputs and
BF16 activations. Its switch-off path (`w8a8_mxfp8_linear`) also quantizes
the activations, i.e. different math, so the reference here is the FP32
dequantize-and-multiply.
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
    gemv_bound,
    make_mxfp8_weight,
    make_rowwise_fp8_weight,
    requires_sm120,
)

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = requires_sm120

DECODE_M = [1, 2, 3, 4, 8]


def _x(m, k, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((m, k), generator=gen).to(torch.bfloat16).to(DEVICE)


# ---------------------------------------------------------------- BF16 GEMV
@pytest.mark.parametrize("mode,switch", [(0, "BF16_GEMV_V2 on (default)"), (-1, "BF16_GEMV_V2 off")])
@pytest.mark.parametrize("n,k", [(96, 2560), (512, 2560), (1, 2560), (2560, 5120)])
@pytest.mark.parametrize("m", DECODE_M)
def test_bf16_gemv(m, n, k, mode, switch):
    """SGLANG_SM120_BF16_GEMV vs FP32 reference; stock F.linear (the switch-off path) meets the same bound."""
    from sglang.kernels.ops.gemm.bf16_gemv_sm120 import bf16_gemv_sm120, bf16_gemv_sm120_supported

    x = _x(m, k, seed=m * 31 + n)
    gen = torch.Generator().manual_seed(n + k)
    w = (torch.randn((n, k), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    assert bf16_gemv_sm120_supported(x, w, None)
    ref = x.float() @ w.float().T
    bound = gemv_bound(ref, x.float().abs() @ w.float().abs().T, k)
    assert_within("stock F.linear", F.linear(x, w), ref, bound)
    assert_within(f"bf16 gemv {switch}", bf16_gemv_sm120(x, w, mode=mode), ref, bound)


# -------------------------------------------------------------- MXFP8 GEMV
@pytest.mark.parametrize("n,k", [(2560, 6144), (16384, 2560), (2560, 640)])
@pytest.mark.parametrize("m", DECODE_M)
def test_mxfp8_gemv(m, n, k):
    """SGLANG_SM120_MXFP8_GEMV vs FP32 dequantize-and-multiply."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import mxfp8_w8a16_gemv, mxfp8_w8a16_gemv_supported

    x = _x(m, k, seed=m + n + k)
    w, s = make_mxfp8_weight(n, k, torch.Generator().manual_seed(n * k))
    assert mxfp8_w8a16_gemv_supported(x, w, s, None)
    wd = dequant_mxfp8(w, s)
    ref = x.float() @ wd.T
    assert_within("mxfp8 gemv", mxfp8_w8a16_gemv(x, w, s), ref, gemv_bound(ref, x.float().abs() @ wd.abs().T, k))


@pytest.mark.parametrize("m", DECODE_M)
def test_mxfp8_gemv_silu(m):
    """SGLANG_SM120_MXFP8_GEMV_SILU: shared-expert gate_up [gate | up] with SiLU-and-mul."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv_silu import mxfp8_w8a16_gemv_silu

    n, k = 1280, 2560
    x = _x(m, k, seed=50 + m)
    w, s = make_mxfp8_weight(n, k, torch.Generator().manual_seed(51))
    wd = dequant_mxfp8(w, s)
    h = x.float() @ wd.T
    habs = x.float().abs() @ wd.abs().T
    gate, up = h[:, : n // 2], h[:, n // 2 :]
    ref = F.silu(gate) * up
    eps = 2 * k * FP32_U
    # One output ulp, plus a 2K-rounding reorder of both dots through
    # d(silu(g) u) = silu'(g) u dg + silu(g) du, with |silu'| <= 1.1.
    bound = BF16_ULP * ref.abs() + 1.1 * up.abs() * eps * habs[:, : n // 2] + F.silu(gate).abs() * eps * habs[:, n // 2 :]
    assert_within("mxfp8 gemv silu", mxfp8_w8a16_gemv_silu(x, w, s), ref, bound)


def _gated_rmsnorm(x, z, w, eps, sigmoid):
    """norm_before_gate RMSNorm per 128-wide head, then the SiLU or sigmoid gate."""
    xg = x.float().unflatten(-1, (-1, 128))
    y = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    gate = torch.sigmoid(z.float()) if sigmoid else F.silu(z.float())
    return (y * gate.reshape(y.shape)).flatten(-2)


def _qkvz_with_z_view(m, seed):
    """z as the strided [M, 48, 128] view into the in_proj_qkvz output, as in the model."""
    proj = _x(m, 16384, seed)
    return proj[:, 10240:].unflatten(1, (48, 128))


@pytest.mark.parametrize("sigmoid", [False, True])
def test_mxfp8_gemv_gated_norm_k6144(sigmoid):
    """SGLANG_SM120_GDN_NORM_OUT_FUSE (M = 1): out_proj(gated_rmsnorm(core_attn_out, z))."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import mxfp8_w8a16_gemv_gated_norm_k6144

    m, n, k = 1, 2560, 6144
    x = _x(m, k, seed=60)
    z = _qkvz_with_z_view(m, 61)
    norm_w = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(62))).to(torch.bfloat16).to(DEVICE)
    w, s = make_mxfp8_weight(n, k, torch.Generator().manual_seed(63))
    wd = dequant_mxfp8(w, s)
    # The fused kernel rounds the normalized activation to BF16 before the
    # k-loop, as the unfused path does; a 1-ulp flip there moves the GEMV by
    # <= 2^-7 of the absolute dot.
    a = bf16_round(_gated_rmsnorm(x, z, norm_w, 1e-6, sigmoid))
    ref = a @ wd.T
    absdot = a.abs() @ wd.abs().T
    bound = gemv_bound(ref, absdot, k) + BF16_ULP * absdot
    out = mxfp8_w8a16_gemv_gated_norm_k6144(x, z, norm_w, 1e-6, w, s, is_sigmoid=sigmoid)
    assert_within("gated norm k6144", out, ref, bound)


@pytest.mark.parametrize("gate_layout", ["2d", "heads"])
def test_mxfp8_gemv_sigmoid_mul_k6144(gate_layout):
    """SGLANG_SM120_QSA_SIGMOID_OUT_FUSE (M = 1): o_proj(attn * sigmoid(gate)), gate flat or as a strided [M, 24, 256] view."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import mxfp8_w8a16_gemv_sigmoid_mul_k6144

    m, n, k = 1, 2560, 6144
    attn = _x(m, k, seed=70)
    gate_src = _x(m, 2 * k, seed=71)
    gate = gate_src[:, k:] if gate_layout == "2d" else gate_src[:, k:].unflatten(1, (24, 256))
    w, s = make_mxfp8_weight(n, k, torch.Generator().manual_seed(72))
    wd = dequant_mxfp8(w, s)
    a = bf16_round(attn.float() * torch.sigmoid(gate.reshape(m, k).float()))
    ref = a @ wd.T
    absdot = a.abs() @ wd.abs().T
    bound = gemv_bound(ref, absdot, k) + BF16_ULP * absdot
    assert_within("sigmoid mul k6144", mxfp8_w8a16_gemv_sigmoid_mul_k6144(attn, gate, w, s), ref, bound)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_mxfp8_gemv_with_bf16_aux(m):
    """SGLANG_SM120_GDN_IN_PROJ_FOLD: in_proj_qkvz (MXFP8) and in_proj_ba (BF16) in one launch; also the b/a split variant."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        mxfp8_w8a16_gemv_with_bf16_aux,
        mxfp8_w8a16_gemv_with_bf16_aux_split,
    )

    k = 2560
    x = _x(m, k, seed=80 + m)
    w8, s8 = make_mxfp8_weight(16384, k, torch.Generator().manual_seed(81))
    wb = (torch.randn((96, k), generator=torch.Generator().manual_seed(82)) * 0.02).to(torch.bfloat16).to(DEVICE)
    wd = dequant_mxfp8(w8, s8)
    ref8 = x.float() @ wd.T
    refb = x.float() @ wb.float().T
    bound8 = gemv_bound(ref8, x.float().abs() @ wd.abs().T, k)
    boundb = gemv_bound(refb, x.float().abs() @ wb.float().abs().T, k)
    out8, outb = mxfp8_w8a16_gemv_with_bf16_aux(x, w8, s8, wb)
    assert_within("in_proj qkvz", out8, ref8, bound8)
    assert_within("in_proj ba", outb, refb, boundb)
    b = torch.empty((m, 48), dtype=torch.bfloat16, device=DEVICE)
    a = torch.empty((m, 48), dtype=torch.bfloat16, device=DEVICE)
    out8s = mxfp8_w8a16_gemv_with_bf16_aux_split(x, w8, s8, wb, b, a)
    assert_within("split qkvz", out8s, ref8, bound8)
    assert_within("split b", b, refb[:, :48], boundb[:, :48])
    assert_within("split a", a, refb[:, 48:], boundb[:, 48:])


@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sigmoid", [False, True])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16])
def test_gdn_gated_norm_pdl_d128(m, sigmoid, norm_dtype):
    """SGLANG_SM120_GDN_PDL_NORM: gated RMSNorm over 48 heads x 128 with z a strided view, vs FP32 reference."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import gdn_gated_norm_pdl_d128

    x = _x(m, 48 * 128, seed=90 + m)
    z = _qkvz_with_z_view(m, 91 + m)
    norm_w = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(92))).to(norm_dtype).to(DEVICE)
    ref = _gated_rmsnorm(x, z, norm_w, 1e-6, sigmoid)
    # One output ulp; the 128-term FP32 mean, rsqrt and exp add < 2^-16 relative.
    bound = (BF16_ULP + 2.0**-16) * ref.abs()
    out = gdn_gated_norm_pdl_d128(x, z, norm_w, 1e-6, is_sigmoid=sigmoid)
    assert_within(f"gdn gated norm M={m}", out, ref, bound)


# --------------------------------------------------------- Row-wise FP8 GEMV
def _rowwise_weight(n: int, k: int, seed: int):
    from sglang.kernels.ops.gemm.sm120_online_fp8 import _SCALE_ATTR

    w_param, wd = make_rowwise_fp8_weight(n, k, torch.Generator().manual_seed(seed))
    return w_param.data, getattr(w_param, _SCALE_ATTR), wd


ROWWISE_SHAPES = [
    # All Qwen3.8-Flash-Next dense projections + non-multiple-of-16-N edge case.
    (16384, 2560),
    (13312, 2560),
    (6144, 2560),
    (2560, 6144),
    (2560, 4096),
    (1280, 2560),
    (2560, 640),
    (640, 2560),
    (10240, 320),
    (320, 10240),
    (300, 320),
]
ROWWISE_M = [1, 2, 3, 4, 5, 8, 12, 16]


@pytest.mark.parametrize("n,k", ROWWISE_SHAPES)
@pytest.mark.parametrize("m", ROWWISE_M)
def test_rowwise_fp8_gemv(m, n, k):
    """SGLANG_SM120_ROWWISE_FP8_GEMV: all Qwen3.8 dense shapes vs FP32 reference (dispatch cap M <= 4)."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        rowwise_fp8_w8a16_gemv,
        rowwise_fp8_w8a16_gemv_supported,
    )

    x = _x(m, k, seed=1000 + m * 17 + n + k)
    w, s, wd = _rowwise_weight(n, k, seed=2000 + n * 7 + k)
    assert rowwise_fp8_w8a16_gemv_supported(x, w, s, None, check_enabled=False) == (m <= 4)
    ref = x.float() @ wd.T
    bound = gemv_bound(ref, x.float().abs() @ wd.abs().T, k)
    out = rowwise_fp8_w8a16_gemv(x, w, s)
    assert_within(f"rowwise fp8 gemv ({n},{k}) M={m}", out, ref, bound)


@pytest.mark.parametrize(
    "mode,n,k",
    [
        (1, 640, 2560),
        (1, 300, 320),
        (2, 2560, 640),
        (4, 1280, 2560),
        (5, 640, 2560),
        (6, 2560, 6144),
        (7, 2560, 4096),
        (8, 1280, 2560),
        (8, 300, 320),
        (9, 1280, 2560),
        (10, 2560, 640),
        (10, 300, 640),
        (11, 10240, 320),
        (11, 300, 320),
        (12, 320, 10240),
    ],
)
@pytest.mark.parametrize("m", [1, 4, 5, 8, 16])
def test_rowwise_fp8_gemv_modes(mode, n, k, m):
    """Exercise every row-wise FP8 GEMV kernel mode explicitly, including split-K counter reset across replays."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import rowwise_fp8_w8a16_gemv

    w, s, wd = _rowwise_weight(n, k, seed=3000 + mode * 13 + n)
    reps = 2 if mode == 12 else 1
    for rep in range(reps):
        x = _x(m, k, seed=4000 + mode * 31 + m * 7 + rep)
        ref = x.float() @ wd.T
        bound = gemv_bound(ref, x.float().abs() @ wd.abs().T, k)
        out = rowwise_fp8_w8a16_gemv(x, w, s, mode=mode)
        assert_within(f"rowwise mode={mode} ({n},{k}) M={m} rep={rep}", out, ref, bound)


@pytest.mark.parametrize("n,k", [(1280, 2560), (1280, 320), (512, 4096)])
@pytest.mark.parametrize("m", ROWWISE_M)
def test_rowwise_fp8_gemv_silu(m, n, k):
    """SGLANG_SM120_ROWWISE_FP8_GEMV_SILU (B3): fused gate_up + SiLU(gate) * up (dispatch cap M <= 8)."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv_silu import (
        rowwise_fp8_w8a16_gemv_silu,
        rowwise_fp8_w8a16_gemv_silu_supported,
    )

    x = _x(m, k, seed=5000 + m * 19 + n)
    w, s, wd = _rowwise_weight(n, k, seed=5100 + n + k)
    assert rowwise_fp8_w8a16_gemv_silu_supported(x, w, s, None, check_enabled=False) == (m <= 8)
    h = x.float() @ wd.T
    habs = x.float().abs() @ wd.abs().T
    gate, up = h[:, : n // 2], h[:, n // 2 :]
    ref = F.silu(gate) * up
    eps = 2 * k * FP32_U
    bound = (
        BF16_ULP * ref.abs()
        + 1.1 * up.abs() * eps * habs[:, : n // 2]
        + F.silu(gate).abs() * eps * habs[:, n // 2 :]
    )
    out = rowwise_fp8_w8a16_gemv_silu(x, w, s)
    assert_within(f"rowwise gemv silu ({n},{k}) M={m}", out, ref, bound)


@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sigmoid", [False, True])
@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_rowwise_fp8_gemv_gated_norm_k6144(m, sigmoid, norm_dtype):
    """SGLANG_SM120_ROWWISE_FP8_FUSIONS + GDN_NORM_OUT_FUSE: row-wise out_proj(gated_rmsnorm(x, z))."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        rowwise_fp8_w8a16_gemv_gated_norm_k6144,
    )

    n, k = 2560, 6144
    x = _x(m, k, seed=6000 + m)
    z = _qkvz_with_z_view(m, 6100 + m)
    norm_w = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(6200))).to(norm_dtype).to(DEVICE)
    w, s, wd = _rowwise_weight(n, k, seed=6300)
    a = bf16_round(_gated_rmsnorm(x, z, norm_w, 1e-6, sigmoid))
    ref = a @ wd.T
    absdot = a.abs() @ wd.abs().T
    bound = gemv_bound(ref, absdot, k) + BF16_ULP * absdot
    out = rowwise_fp8_w8a16_gemv_gated_norm_k6144(x, z, norm_w, 1e-6, w, s, is_sigmoid=sigmoid)
    assert_within(f"rowwise gated norm k6144 M={m}", out, ref, bound)


@pytest.mark.parametrize("gate_layout", ["2d", "heads"])
@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_rowwise_fp8_gemv_sigmoid_mul_k6144(m, gate_layout):
    """SGLANG_SM120_ROWWISE_FP8_FUSIONS + QSA_SIGMOID_OUT_FUSE: row-wise o_proj(attn * sigmoid(gate))."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144,
    )

    n, k = 2560, 6144
    attn = _x(m, k, seed=7000 + m)
    gate_src = _x(m, 2 * k, seed=7100 + m)
    gate = gate_src[:, k:] if gate_layout == "2d" else gate_src[:, k:].unflatten(1, (24, 256))
    w, s, wd = _rowwise_weight(n, k, seed=7200)
    a = bf16_round(attn.float() * torch.sigmoid(gate.reshape(m, k).float()))
    ref = a @ wd.T
    absdot = a.abs() @ wd.abs().T
    bound = gemv_bound(ref, absdot, k) + BF16_ULP * absdot
    out = rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144(attn, gate, w, s)
    assert_within(f"rowwise sigmoid mul k6144 {gate_layout} M={m}", out, ref, bound)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8])
def test_rowwise_fp8_gemv_with_bf16_aux(m):
    """SGLANG_SM120_ROWWISE_FP8_FUSIONS + GDN_IN_PROJ_FOLD: row-wise in_proj_qkvz + BF16 in_proj_ba (and split)."""
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        rowwise_fp8_w8a16_gemv_with_bf16_aux,
        rowwise_fp8_w8a16_gemv_with_bf16_aux_split,
    )

    k = 2560
    x = _x(m, k, seed=8000 + m)
    w8, s8, wd = _rowwise_weight(16384, k, seed=8100)
    wb = (torch.randn((96, k), generator=torch.Generator().manual_seed(8200)) * 0.02).to(torch.bfloat16).to(DEVICE)
    ref8 = x.float() @ wd.T
    refb = x.float() @ wb.float().T
    bound8 = gemv_bound(ref8, x.float().abs() @ wd.abs().T, k)
    boundb = gemv_bound(refb, x.float().abs() @ wb.float().abs().T, k)
    out8, outb = rowwise_fp8_w8a16_gemv_with_bf16_aux(x, w8, s8, wb)
    assert_within(f"rowwise in_proj qkvz M={m}", out8, ref8, bound8)
    assert_within(f"rowwise in_proj ba M={m}", outb, refb, boundb)
    b = torch.empty((m, 48), dtype=torch.bfloat16, device=DEVICE)
    a = torch.empty((m, 48), dtype=torch.bfloat16, device=DEVICE)
    out8s = rowwise_fp8_w8a16_gemv_with_bf16_aux_split(x, w8, s8, wb, b, a)
    assert_within(f"rowwise split qkvz M={m}", out8s, ref8, bound8)
    assert_within(f"rowwise split b M={m}", b, refb[:, :48], boundb[:, :48])
    assert_within(f"rowwise split a M={m}", a, refb[:, 48:], boundb[:, 48:])


def test_extract_rowwise_fp8_linear_layouts():
    """Verify both v3.1.7 row-wise FP8 layouts (Fp8LinearMethod [K,N] view and sm120_online_fp8 [N,K]) extract zero-copy."""
    import types

    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import extract_rowwise_fp8_linear

    # Layout A: CheckedOnlineRowwiseFp8LinearMethod / Fp8LinearMethod (transposed [K, N] view + weight_scale [1, N]).
    for n, k in [(1280, 2560), (2560, 2560)]:
        w_nk, s_1d, _ = _rowwise_weight(n, k, seed=9000 + n)
        mod = types.SimpleNamespace(weight=w_nk.t(), weight_scale=s_1d.view(1, n))
        pair = extract_rowwise_fp8_linear(mod)
        assert pair is not None
        got_w, got_s = pair
        assert got_w.shape == (n, k) and got_w.is_contiguous() and got_w.data_ptr() == w_nk.data_ptr()
        assert got_s.shape == (n,) and got_s.data_ptr() == s_1d.data_ptr()

    # Layout B: sm120_online_fp8 ([N, K] contiguous + _sm120_rowwise_scale [N]).
    w_param, _ = make_rowwise_fp8_weight(2560, 640, torch.Generator().manual_seed(9100))
    mod_b = types.SimpleNamespace(weight=w_param)
    pair_b = extract_rowwise_fp8_linear(mod_b)
    assert pair_b is not None
    assert pair_b[0].shape == (2560, 640) and pair_b[0].is_contiguous() and pair_b[1].shape == (2560,)

    # Negative: MXFP8 weight_scale_inv must NOT match row-wise extractor.
    wm, sm = make_mxfp8_weight(1280, 2560, torch.Generator().manual_seed(9200))
    mod_mx = types.SimpleNamespace(weight=wm, weight_scale_inv=sm)
    assert extract_rowwise_fp8_linear(mod_mx) is None


# ----------------------------------------- Unified TC GDN/QSA Out-Proj Fuse
@pytest.mark.parametrize("split_k", [6, 8])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sigmoid", [False, True])
@pytest.mark.parametrize("m", [2, 3, 4, 8, 16])
def test_rowwise_fp8_gdn_norm_out_tc(m, sigmoid, norm_dtype, split_k):
    """SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC: unified TC GDN gated RMSNorm + out_proj (strided 3D z, SPLIT_K=6/8)."""
    from sglang.kernels.ops.gemm.rowwise_fp8_out_fuse_tc import (
        rowwise_fp8_gdn_norm_out_tc,
    )

    n, k = 2560, 6144
    x = _x(m, k, seed=10000 + m * 13 + split_k)
    z = _qkvz_with_z_view(m, 10100 + m * 17 + split_k)
    assert not z.is_contiguous()
    norm_w = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(10200))).to(norm_dtype).to(DEVICE)
    w, s, wd = _rowwise_weight(n, k, seed=10300)
    a = bf16_round(_gated_rmsnorm(x, z, norm_w, 1e-6, sigmoid))
    ref = a @ wd.T
    absdot = a.abs() @ wd.abs().T
    bound = gemv_bound(ref, absdot, k) + BF16_ULP * absdot
    out = rowwise_fp8_gdn_norm_out_tc(
        x, z, norm_w, 1e-6, w, s, is_sigmoid=sigmoid, split_k=split_k
    )
    assert_within(
        f"rowwise gdn norm out tc M={m} split_k={split_k} sig={sigmoid}",
        out,
        ref,
        bound,
    )


@pytest.mark.parametrize("split_k", [6, 8])
@pytest.mark.parametrize("gate_layout", ["2d", "heads", "interleaved_heads"])
@pytest.mark.parametrize("m", [2, 3, 4, 8, 16])
def test_rowwise_fp8_qsa_sigmoid_out_tc(m, gate_layout, split_k):
    """SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC: unified TC QSA sigmoid gate + o_proj (2D/strided 3D gate, SPLIT_K=6/8)."""
    from sglang.kernels.ops.gemm.rowwise_fp8_out_fuse_tc import (
        rowwise_fp8_qsa_sigmoid_out_tc,
    )

    n, k = 2560, 6144
    attn = _x(m, k, seed=11000 + m * 19 + split_k)
    gate_src = _x(m, 2 * k, seed=11100 + m * 23 + split_k)
    if gate_layout == "2d":
        gate = gate_src[:, k:]
    elif gate_layout == "heads":
        gate = gate_src[:, k:].unflatten(1, (24, 256))
    else:
        # Interleaved [M, 24, 512] -> [M, 24, 256] view matching Qwen3.5 forward_prepare_native.
        gate = gate_src.view(m, 24, 512)[:, :, 256:]
    w, s, wd = _rowwise_weight(n, k, seed=11200)
    a = bf16_round(attn.float() * torch.sigmoid(gate.reshape(m, k).float()))
    ref = a @ wd.T
    absdot = a.abs() @ wd.abs().T
    bound = gemv_bound(ref, absdot, k) + BF16_ULP * absdot
    out = rowwise_fp8_qsa_sigmoid_out_tc(attn, gate, w, s, split_k=split_k)
    assert_within(
        f"rowwise qsa sigmoid out tc {gate_layout} M={m} split_k={split_k}",
        out,
        ref,
        bound,
    )


def test_rowwise_fp8_out_fuse_tc_edge_shapes_and_guards(monkeypatch):
    """Verify non-multiple-of-64 N, split_k=1 direct epilogue, strided z_stride_h, and M=2..16 dispatch guards."""
    import types

    from sglang.kernels.ops.gemm.rowwise_fp8_out_fuse_tc import (
        gdn_gated_norm_out_proj_tc_supported,
        qsa_sigmoid_out_proj_tc_supported,
        rowwise_fp8_gdn_norm_out_tc,
        rowwise_fp8_qsa_sigmoid_out_tc,
    )

    # Non-multiple-of-64 N with split_k=1 (direct epilogue) and split_k=2 (split-K epilogue).
    m, n, k = 5, 300, 512
    x = _x(m, k, seed=12000)
    z_src = _x(m, 4 * 256, seed=12001).view(m, 4, 256)
    z = z_src[:, :, 128:]  # non-contiguous along both dim 0 and dim 1
    norm_w = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(12002))).to(torch.bfloat16).to(DEVICE)
    w, s, wd = _rowwise_weight(n, k, seed=12003)
    a_gdn = bf16_round(_gated_rmsnorm(x, z, norm_w, 1e-6, False))
    ref_gdn = a_gdn @ wd.T
    abs_gdn = a_gdn.abs() @ wd.abs().T
    bound_gdn = gemv_bound(ref_gdn, abs_gdn, k) + BF16_ULP * abs_gdn
    for sk in (1, 2):
        out = rowwise_fp8_gdn_norm_out_tc(x, z, norm_w, 1e-6, w, s, split_k=sk)
        assert_within(f"tc gdn edge N={n} split_k={sk}", out, ref_gdn, bound_gdn)

    a_qsa = bf16_round(x.float() * torch.sigmoid(z.reshape(m, k).float()))
    ref_qsa = a_qsa @ wd.T
    abs_qsa = a_qsa.abs() @ wd.abs().T
    bound_qsa = gemv_bound(ref_qsa, abs_qsa, k) + BF16_ULP * abs_qsa
    for sk in (1, 2):
        out = rowwise_fp8_qsa_sigmoid_out_tc(x, z, w, s, split_k=sk)
        assert_within(f"tc qsa edge N={n} split_k={sk}", out, ref_qsa, bound_qsa)

    # Dispatch guards: default off, M=1 stays on v1, M=2..16 engages, M=17 rejected.
    w6, s6, _ = _rowwise_weight(2560, 6144, seed=12010)
    linear = types.SimpleNamespace(
        weight=w6.t(),
        weight_scale=s6.view(1, 2560),
        bias=None,
        input_is_parallel=True,
        reduce_results=False,
        tp_size=1,
        use_decode_attn_tp=False,
    )
    norm_mod = types.SimpleNamespace(
        weight=norm_w,
        bias=None,
        group_size=None,
        norm_before_gate=True,
        activation="swish",
        eps=1e-6,
    )
    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC", "0")
    assert gdn_gated_norm_out_proj_tc_supported(_x(4, 6144, 1), _qkvz_with_z_view(4, 2), norm_mod, linear) is None
    assert qsa_sigmoid_out_proj_tc_supported(_x(4, 6144, 1), _x(4, 6144, 2), linear) is None

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC", "1")
    assert gdn_gated_norm_out_proj_tc_supported(_x(1, 6144, 1), _qkvz_with_z_view(1, 2), norm_mod, linear) is None
    assert gdn_gated_norm_out_proj_tc_supported(_x(2, 6144, 1), _qkvz_with_z_view(2, 2), norm_mod, linear) is not None
    assert gdn_gated_norm_out_proj_tc_supported(_x(16, 6144, 1), _qkvz_with_z_view(16, 2), norm_mod, linear) is not None
    assert gdn_gated_norm_out_proj_tc_supported(_x(17, 6144, 1), _qkvz_with_z_view(17, 2), norm_mod, linear) is None

    assert qsa_sigmoid_out_proj_tc_supported(_x(1, 6144, 1), _x(1, 6144, 2), linear) is None
    assert qsa_sigmoid_out_proj_tc_supported(_x(2, 6144, 1), _x(2, 12288, 2).view(2, 24, 512)[:, :, 256:], linear) is not None
    assert qsa_sigmoid_out_proj_tc_supported(_x(16, 6144, 1), _x(16, 6144, 2), linear) is not None
    assert qsa_sigmoid_out_proj_tc_supported(_x(17, 6144, 1), _x(17, 6144, 2), linear) is None


@pytest.mark.parametrize("split_k", [6, 8])
@pytest.mark.parametrize("m", [4, 16])
def test_rowwise_fp8_out_fuse_tc_cuda_graph_replay(m, split_k):
    """10 back-to-back CUDA graph replays verifying self-resetting split-K counters for GDN + QSA TC kernels."""
    from sglang.kernels.ops.gemm.rowwise_fp8_out_fuse_tc import (
        _get_tc_splitk_scratch,
        prealloc_rowwise_fp8_out_fuse_tc_scratch,
        rowwise_fp8_gdn_norm_out_tc,
        rowwise_fp8_qsa_sigmoid_out_tc,
    )

    n, k = 2560, 6144
    prealloc_rowwise_fp8_out_fuse_tc_scratch(torch.device(DEVICE))
    norm_w = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(13000))).to(torch.bfloat16).to(DEVICE)
    w_gdn, s_gdn, wd_gdn = _rowwise_weight(n, k, seed=13001)
    w_qsa, s_qsa, wd_qsa = _rowwise_weight(n, k, seed=13002)

    x_gdn = _x(m, k, seed=13010)
    qkvz = _x(m, 16384, seed=13011)
    z_view = qkvz[:, 10240:].unflatten(1, (48, 128))
    out_gdn = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)

    x_qsa = _x(m, k, seed=13012)
    qgate = _x(m, 2 * k, seed=13013)
    gate_view = qgate.view(m, 24, 512)[:, :, 256:]
    out_qsa = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)

    # Eager warmup before CUDA graph capture.
    rowwise_fp8_gdn_norm_out_tc(x_gdn, z_view, norm_w, 1e-6, w_gdn, s_gdn, out=out_gdn, split_k=split_k)
    rowwise_fp8_qsa_sigmoid_out_tc(x_qsa, gate_view, w_qsa, s_qsa, out=out_qsa, split_k=split_k)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rowwise_fp8_gdn_norm_out_tc(x_gdn, z_view, norm_w, 1e-6, w_gdn, s_gdn, out=out_gdn, split_k=split_k)
        rowwise_fp8_qsa_sigmoid_out_tc(x_qsa, gate_view, w_qsa, s_qsa, out=out_qsa, split_k=split_k)
    torch.cuda.synchronize()

    for rep in range(10):
        x_gdn.copy_(_x(m, k, seed=13100 + rep * 7))
        qkvz.copy_(_x(m, 16384, seed=13200 + rep * 7))
        x_qsa.copy_(_x(m, k, seed=13300 + rep * 7))
        qgate.copy_(_x(m, 2 * k, seed=13400 + rep * 7))
        graph.replay()
        torch.cuda.synchronize()

        a_g = bf16_round(_gated_rmsnorm(x_gdn, z_view, norm_w, 1e-6, False))
        ref_g = a_g @ wd_gdn.T
        abs_g = a_g.abs() @ wd_gdn.abs().T
        assert_within(
            f"tc gdn graph replay {rep} M={m} sk={split_k}",
            out_gdn,
            ref_g,
            gemv_bound(ref_g, abs_g, k) + BF16_ULP * abs_g,
        )

        a_q = bf16_round(x_qsa.float() * torch.sigmoid(gate_view.reshape(m, k).float()))
        ref_q = a_q @ wd_qsa.T
        abs_q = a_q.abs() @ wd_qsa.abs().T
        assert_within(
            f"tc qsa graph replay {rep} M={m} sk={split_k}",
            out_qsa,
            ref_q,
            gemv_bound(ref_q, abs_q, k) + BF16_ULP * abs_q,
        )

    _, counters = _get_tc_splitk_scratch(torch.device(DEVICE))
    assert int(torch.count_nonzero(counters).item()) == 0


def test_triton_w8a16_tuned_m16_plans_and_accuracy(monkeypatch):
    """SGLANG_SM120_TRITON_W8A16_TUNED_M16: verify plan overrides, cache isolation, and Triton accuracy."""
    from sglang.srt.layers.quantization import w8a16_gemv as triton_w8a16

    sms = 188
    triton_w8a16.prealloc(torch.device(DEVICE))

    # Default off: donor table preserved byte-for-byte.
    monkeypatch.setenv("SGLANG_SM120_TRITON_W8A16_TUNED_M16", "0")
    assert triton_w8a16._plan(16, 640, 2560, False, 1, sms) == (32, 128, 20, True, None, 4, 3)
    assert triton_w8a16._plan(16, 1280, 2560, False, 1, sms) == (16, 64, 10, True, None, 4, 3)
    assert triton_w8a16._norm_plan(16, 2560, 6144, 128, 1, sms) == (64, 128, 4, True, None, 8, 3)
    down_off_m16 = triton_w8a16._plan(16, 2560, 640, False, 1, sms)
    m1_off = triton_w8a16._plan(1, 1280, 2560, False, 1, sms)

    # Opt-in on: physics-audited SM120 configs for M=2..16; M=1 and (2560, 640) untouched.
    monkeypatch.setenv("SGLANG_SM120_TRITON_W8A16_TUNED_M16", "1")
    for m in (4, 8, 16):
        assert triton_w8a16._plan(m, 640, 2560, False, 1, sms) == (16, 128, 5, True, None, 2, 2)
        assert triton_w8a16._plan(m, 1280, 2560, False, 1, sms) == (16, 128, 4, True, None, 2, 3)
        assert triton_w8a16._norm_plan(m, 2560, 6144, 128, 1, sms) == (64, 128, 6, True, None, 4, 3)
    assert triton_w8a16._plan(16, 2560, 640, False, 1, sms) == down_off_m16
    assert triton_w8a16._plan(1, 1280, 2560, False, 1, sms) == m1_off

    # Verify numerical accuracy of the 3 tuned Triton shapes at M=4, 8, 16.
    for n, k in ((640, 2560), (1280, 2560)):
        w, s, wd = _rowwise_weight(n, k, seed=14000 + n)
        for m in (4, 8, 16):
            x = _x(m, k, seed=14100 + n + m)
            ref = x.float() @ wd.T
            bound = gemv_bound(ref, x.float().abs() @ wd.abs().T, k)
            out = triton_w8a16.w8a16_gemv(x, w, s)
            assert_within(f"triton tuned_m16 ({n},{k}) M={m}", out, ref, bound)

    w_out, s_out, wd_out = _rowwise_weight(2560, 6144, seed=14200)
    nw = (1 + 0.1 * torch.randn(128, generator=torch.Generator().manual_seed(14201))).to(torch.bfloat16).to(DEVICE)
    for m in (4, 8, 16):
        x = _x(m, 6144, seed=14210 + m)
        z2d = _x(m, 6144, seed=14220 + m)
        a = bf16_round(_gated_rmsnorm(x, z2d.unflatten(1, (48, 128)), nw, 1e-6, False))
        ref = a @ wd_out.T
        absdot = a.abs() @ wd_out.abs().T
        bound = gemv_bound(ref, absdot, 6144) + BF16_ULP * absdot
        out = triton_w8a16.w8a16_gemv_norm_gated(x, w_out, s_out, z2d, nw, 128, 1e-6, False)
        assert_within(f"triton tuned_m16 fused_norm M={m}", out, ref, bound)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
