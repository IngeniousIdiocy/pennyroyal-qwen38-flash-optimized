"""Shared helpers for the SM120 kernel tests in this directory.

Tolerances are bounds, not fudge factors: each test builds an elementwise
bound from the dtype rounding and the reduction it performs, and
`assert_within` fails if any element exceeds it.
"""

import types

import pytest
import torch

# Largest relative distance between two adjacent BF16 values (one ulp): 2^-7.
# Two correct roundings of nearly equal FP32 values differ by at most this.
BF16_ULP = 2.0**-7
# Unit roundoff of one BF16 rounding (half an ulp): 2^-8.
BF16_U = 2.0**-8
FP16_U = 2.0**-11
FP32_U = 2.0**-24


def is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


requires_sm120 = pytest.mark.skipif(
    not is_sm120(), reason="needs an SM120 (RTX PRO 6000 Blackwell class) GPU"
)

DEVICE = "cuda"


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def assert_within(name: str, out: torch.Tensor, ref: torch.Tensor, bound: torch.Tensor) -> float:
    """Fail if |out - ref| > bound anywhere; return max(|out - ref| / bound)."""
    out = out.float()
    ref = ref.float()
    assert out.shape == ref.shape, (name, out.shape, ref.shape)
    assert torch.isfinite(out).all(), f"{name}: non-finite output"
    err = (out - ref).abs()
    bound = torch.broadcast_to(bound.float(), err.shape)
    ratio = err / bound.clamp_min(1e-30)
    worst = float(ratio.max())
    bad = err > bound
    if bad.any():
        idx = tuple(int(i) for i in (ratio == ratio.max()).nonzero()[0])
        raise AssertionError(
            f"{name}: {int(bad.sum())}/{err.numel()} elements exceed the bound; worst "
            f"at {idx}: out={float(out[idx]):.6g} ref={float(ref[idx]):.6g} "
            f"err={float(err[idx]):.3g} bound={float(bound[idx]):.3g}"
        )
    return worst


def gemv_bound(ref: torch.Tensor, absdot: torch.Tensor, k: int) -> torch.Tensor:
    """BF16 output of an FP32-accumulated dot product of length k.

    One BF16 ulp for the two roundings of the output, plus 2k FP32 roundings
    of the absolute-value dot product for a different summation order.
    """
    return BF16_ULP * ref.abs() + 2 * k * FP32_U * absdot


# ---------------------------------------------------------------- NVFP4 ----
# E2M1 code points; bit 3 is the sign.
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def make_nvfp4_experts(num_experts: int, rows: int, cols: int, gen: torch.Generator):
    """Synthetic ModelOpt NVFP4 expert weights in checkpoint layout.

    packed [E, rows, cols // 2] uint8 (two E2M1 codes per byte, element 2i in
    the low nibble), block scales [E, rows, cols // 16] float8_e4m3fn,
    global scales [E] float32 chosen exactly representable in BF16 (Marlin
    stores the global scale in BF16).
    """
    packed = torch.randint(0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8, generator=gen)
    scale = (torch.rand((num_experts, rows, cols // 16), generator=gen) * 440 + 8).to(
        torch.float8_e4m3fn
    )
    mant = torch.randint(0, 8, (num_experts,), generator=gen).float()
    gscale = (1.0 + mant / 8.0) * 2.0**-14
    return packed.to(DEVICE), scale.to(DEVICE), gscale.to(DEVICE)


def dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    """[..., rows, cols // 2] -> FP32 [..., rows, cols]; w = e2m1 * block_scale * global."""
    lo = packed & 0x0F
    hi = packed >> 4
    codes = torch.stack([lo, hi], dim=-1).flatten(-2).long()
    table = _E2M1.to(packed.device)
    vals = table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    vals = vals.unflatten(-1, (-1, 16)) * scale.float().unsqueeze(-1)
    return vals.flatten(-2) * gscale.view(*gscale.shape, *([1] * (vals.dim() - 2)))


def marlin_nvfp4_moe_layer(w13, w13_s, w13_gs, w2, w2_s, w2_gs, *, reuse_input_storage: bool):
    """Run the production NVFP4 -> Marlin repack on a minimal layer object."""
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )

    layer = torch.nn.Module()
    layer.quant_config = types.SimpleNamespace(group_size=16)
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = w2.shape[2] * 2
    layer.params_dtype = torch.bfloat16
    for name, value in (
        ("w13_weight", w13),
        ("w2_weight", w2),
        ("w13_weight_scale", w13_s),
        ("w2_weight_scale", w2_s),
        ("w13_weight_scale_2", w13_gs),
        ("w2_weight_scale_2", w2_gs),
    ):
        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    prepare_moe_nvfp4_layer_for_marlin(layer, reuse_input_storage=reuse_input_storage)
    return layer


# ---------------------------------------------------------------- FP8 ------
def make_mxfp8_weight(n: int, k: int, gen: torch.Generator):
    """E4M3 weight [n, k] with UE8M0 block scales [n, k // 32] (2^(s - 127))."""
    w = (torch.randn((n, k), generator=gen) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
    s = torch.randint(117, 122, (n, k // 32), dtype=torch.uint8, generator=gen)
    return w.to(DEVICE), s.to(DEVICE)


def dequant_mxfp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    scale = torch.exp2(s.float() - 127.0).repeat_interleave(32, dim=1)
    return w.float() * scale


def make_rowwise_fp8_weight(n: int, k: int, gen: torch.Generator, std: float = 0.02):
    """BF16 weight quantized by the production online rowwise-FP8 quantizer."""
    from sglang.kernels.ops.gemm.sm120_online_fp8 import _SCALE_ATTR, quantize_rowwise_fp8

    bf = (torch.randn((n, k), generator=gen) * std).to(torch.bfloat16).to(DEVICE)
    q, scale = quantize_rowwise_fp8(bf)
    param = torch.nn.Parameter(q, requires_grad=False)
    setattr(param, _SCALE_ATTR, scale)
    return param, q.float() * scale[:, None]


# ---------------------------------------------------------------- routing --
def stable_topk(values: torch.Tensor, k: int):
    """Top-k with the lower index winning ties (the kernels' documented order)."""
    # A stable descending sort keeps equal values in index order.
    return torch.sort(values, dim=-1, descending=True, stable=True).indices[..., :k]


def random_topk(m: int, num_experts: int, topk: int, gen: torch.Generator):
    ids = torch.stack([torch.randperm(num_experts, generator=gen)[:topk] for _ in range(m)])
    w = torch.rand((m, topk), generator=gen) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)
    return ids.to(torch.int32).to(DEVICE), w.float().to(DEVICE)
