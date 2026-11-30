from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_MXFP8_GEMV_SILU", "1").lower() not in (
    "0",
    "false",
    "off",
)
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
