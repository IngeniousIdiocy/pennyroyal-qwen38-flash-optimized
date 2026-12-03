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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
