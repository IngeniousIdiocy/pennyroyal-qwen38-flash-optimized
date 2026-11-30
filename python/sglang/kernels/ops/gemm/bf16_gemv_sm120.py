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

_ENABLED = os.environ.get("SGLANG_SM120_BF16_GEMV", "1").lower() not in ("0", "false", "off")
_V2_ENABLED = os.environ.get("SGLANG_SM120_BF16_GEMV_V2", "1").lower() not in ("0", "false", "off")
_MAX_M = 8


@cache_once
def _is_sm120_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


@cache_once
def _jit_bf16_gemv_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "bf16_gemv_sm120_v8",
        *args,
        cuda_files=["gemm/bf16_gemv_sm120.cuh"],
        cuda_wrappers=[("run", f"Bf16GemvSm120Kernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def bf16_gemv_sm120_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> bool:
    if not _ENABLED or bias is not None or not _is_sm120_cuda():
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False
    k = x.shape[-1]
    if k != weight.shape[1] or k % 256 != 0:
        return False
    m = x.numel() // k
    return 1 <= m <= _MAX_M


def bf16_gemv_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    mode: int = -1,
) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    dispatch_mode = (0 if _V2_ENABLED else -1) if mode < 0 else int(mode)
    _jit_bf16_gemv_module().run(x_2d, weight, out, dispatch_mode)
    return out.reshape(*orig_shape[:-1], n)
