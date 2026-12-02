from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = envs.SGLANG_SM120_MXFP8_GEMV_SILU.get()
_MAX_M = 8


@cache_once
def _is_sm120_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (12, 0)


@cache_once
def _jit_mxfp8_w8a16_gemv_silu_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "mxfp8_w8a16_gemv_silu_sm120_v5",
        *args,
        cuda_files=["gemm/mxfp8_w8a16_gemv_silu_sm120.cuh"],
        cuda_wrappers=[("run", f"Mxfp8W8A16GemvSiluKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def mxfp8_w8a16_gemv_silu_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
) -> bool:
    if not _ENABLED or bias is not None or weight_scale_inv is None:
        return False
    if not _is_sm120_cuda():
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False
    n_full = weight.shape[0]
    if n_full <= 0 or (n_full & 1) != 0:
        return False
    k = x.shape[-1]
    if k != weight.shape[1] or k == 0 or k % 128 != 0:
        return False
    m = x.numel() // k
    if m < 1 or m > _MAX_M:
        return False
    if (
        weight_scale_inv.numel() != n_full * (k // 32)
        or not weight_scale_inv.is_contiguous()
    ):
        return False
    return True


def mxfp8_w8a16_gemv_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    n_full = weight.shape[0]
    n_half = n_full // 2
    s_2d = weight_scale_inv.view(torch.uint8).reshape(n_full, k // 32)
    if out is None:
        out_2d = torch.empty((m, n_half), dtype=torch.bfloat16, device=x.device)
        _jit_mxfp8_w8a16_gemv_silu_module().run(x_2d, weight, s_2d, out_2d)
        return out_2d.reshape(*orig_shape[:-1], n_half)
    out_2d = out.reshape(m, n_half)
    if not out_2d.is_contiguous():
        raise ValueError("mxfp8_w8a16_gemv_silu requires contiguous out tensor")
    _jit_mxfp8_w8a16_gemv_silu_module().run(x_2d, weight, s_2d, out_2d)
    return out


# ---------------------------------------------------------------------------
# B3: Row-Wise FP8 Fused gate_up + SiLU(gate) * up GEMV (SM120)
# ---------------------------------------------------------------------------

_ROWWISE_SILU_MAX_M = 16


def rowwise_fp8_w8a16_gemv_silu_enabled() -> bool:
    return bool(envs.SGLANG_SM120_ROWWISE_FP8_GEMV_SILU.get())


@cache_once
def _jit_rowwise_fp8_w8a16_gemv_silu_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "rowwise_fp8_w8a16_gemv_silu_sm120_v1",
        *args,
        cuda_files=["gemm/mxfp8_w8a16_gemv_silu_sm120.cuh"],
        cuda_wrappers=[
            ("run_rowwise", f"RowwiseFp8W8A16GemvSiluKernel<{args}>::run_rowwise")
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def rowwise_fp8_w8a16_gemv_silu_supported(
    x: torch.Tensor,
    weight_nk: torch.Tensor,
    scale_1d: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    *,
    check_enabled: bool = True,
) -> bool:
    if check_enabled and not rowwise_fp8_w8a16_gemv_silu_enabled():
        return False
    if bias is not None or scale_1d is None:
        return False
    if not _is_sm120_cuda():
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight_nk.dtype != torch.float8_e4m3fn
        or weight_nk.dim() != 2
        or not weight_nk.is_contiguous()
        or weight_nk.device != x.device
    ):
        return False
    n_full = weight_nk.shape[0]
    if n_full <= 0 or (n_full & 1) != 0:
        return False
    k = x.shape[-1]
    if k != weight_nk.shape[1] or k <= 0 or (k % 16) != 0:
        return False
    m = x.numel() // k
    if m < 1 or m > _ROWWISE_SILU_MAX_M:
        return False
    if (
        not scale_1d.is_cuda
        or scale_1d.device != weight_nk.device
        or scale_1d.dtype != torch.float32
        or scale_1d.numel() != n_full
        or not scale_1d.is_contiguous()
    ):
        return False
    return True


def rowwise_fp8_w8a16_gemv_silu_linear_supported(
    x: torch.Tensor,
    gate_up_proj: torch.nn.Module,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if not rowwise_fp8_w8a16_gemv_silu_enabled():
        return None
    if getattr(gate_up_proj, "bias", None) is not None:
        return None
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import extract_rowwise_fp8_linear

    pair = extract_rowwise_fp8_linear(gate_up_proj)
    if pair is None:
        return None
    w_nk, s_1d = pair
    if not rowwise_fp8_w8a16_gemv_silu_supported(
        x, w_nk, s_1d, None, check_enabled=False
    ):
        return None
    return w_nk, s_1d


def rowwise_fp8_w8a16_gemv_silu(
    x: torch.Tensor,
    weight_nk: torch.Tensor,
    scale_1d: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    n_full = weight_nk.shape[0]
    n_half = n_full // 2
    s_flat = scale_1d.reshape(n_full)
    if not s_flat.is_contiguous():
        s_flat = s_flat.contiguous()
    if out is None:
        out_2d = torch.empty((m, n_half), dtype=torch.bfloat16, device=x.device)
        _jit_rowwise_fp8_w8a16_gemv_silu_module().run_rowwise(
            x_2d, weight_nk, s_flat, out_2d
        )
        return out_2d.reshape(*orig_shape[:-1], n_half)
    out_2d = out.reshape(m, n_half)
    if not out_2d.is_contiguous():
        raise ValueError("rowwise_fp8_w8a16_gemv_silu requires contiguous out tensor")
    _jit_rowwise_fp8_w8a16_gemv_silu_module().run_rowwise(
        x_2d, weight_nk, s_flat, out_2d
    )
    return out
