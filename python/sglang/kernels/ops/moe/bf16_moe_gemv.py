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

_ENABLED = os.environ.get("SGLANG_SM120_BF16_MOE_GEMV", "1").lower() not in (
    "0",
    "false",
    "off",
)
_MAX_M = 8
_INTER_BUF_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


@cache_once
def _is_sm120_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def bf16_moe_gemv_enabled() -> bool:
    return _ENABLED and _is_sm120_cuda()


@cache_once
def _jit_bf16_moe_gemv_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "bf16_moe_gemv_sm120_v5",
        *args,
        cuda_files=["moe/bf16_moe_gemv_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"Bf16MoeGemvSm120Kernel<{args}>::run"),
            ("run_w13_swiglu", f"Bf16MoeGemvSm120Kernel<{args}>::run_w13_swiglu"),
            ("run_w2_reduce", f"Bf16MoeGemvSm120Kernel<{args}>::run_w2_reduce"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _get_inter_buf(
    device: torch.device, m: int, topk: int, n_half: int
) -> torch.Tensor:
    key = (device.index or 0, m, topk, n_half)
    buf = _INTER_BUF_CACHE.get(key)
    if buf is None:
        buf = torch.empty((m, topk, n_half), dtype=torch.bfloat16, device=device)
        _INTER_BUF_CACHE[key] = buf
    return buf


def bf16_moe_gemv_supported(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    if not _ENABLED or not _is_sm120_cuda():
        return False
    if (
        not x.is_cuda
        or not w13.is_cuda
        or not w2.is_cuda
        or not topk_ids.is_cuda
        or not topk_weights.is_cuda
    ):
        return False
    if (
        x.dtype != torch.bfloat16
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
    ):
        return False
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return False
    if topk_weights.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if x.dim() != 2 or w13.dim() != 3 or w2.dim() != 3:
        return False
    if topk_ids.dim() != 2 or topk_weights.dim() != 2:
        return False
    if not (w13.is_contiguous() and w2.is_contiguous()):
        return False

    m, k = x.shape
    e, n2, k_w13 = w13.shape
    e2, n_out, n_half = w2.shape
    if not (1 <= m <= _MAX_M):
        return False
    if e != e2 or k != k_w13 or n2 != 2 * n_half:
        return False
    if k <= 0 or k % 1280 != 0:
        return False
    if n_half <= 0 or n_half % 640 != 0:
        return False
    if n_out <= 0 or n_out % 4 != 0:
        return False
    if topk_ids.shape[0] != m or topk_weights.shape != topk_ids.shape:
        return False
    return topk_ids.shape[1] >= 1


def bf16_moe_gemv_w13_swiglu(
    x: torch.Tensor,
    w13: torch.Tensor,
    topk_ids: torch.Tensor,
    inter: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()

    m = x.shape[0]
    topk = topk_ids.shape[1]
    n_half = w13.shape[1] // 2
    if inter is None:
        inter = torch.empty((m, topk, n_half), dtype=torch.bfloat16, device=x.device)
    _jit_bf16_moe_gemv_module().run_w13_swiglu(x, w13, topk_ids, inter)
    return inter


def bf16_moe_gemv_w2_reduce(
    inter: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not inter.is_contiguous():
        inter = inter.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    m = inter.shape[0]
    n_out = w2.shape[1]
    if out is None:
        out = torch.empty((m, n_out), dtype=torch.bfloat16, device=inter.device)
    _jit_bf16_moe_gemv_module().run_w2_reduce(inter, w2, topk_ids, topk_weights, out)
    return out


def bf16_moe_gemv(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SM120 BF16 MoE GEMV for M=1..4 with [Up, Gate] w13 weight layout.

    Args:
        x: [M, K] BF16 hidden states (K % 1280 == 0, e.g. 2560).
        w13: [E, 2 * N_half, K] BF16 weights where [:, :N_half, :] is up_proj
            and [:, N_half:, :] is gate_proj (e.g. [E, 1280, 2560]).
        w2: [E, N_out, N_half] BF16 down_proj weights (N_half % 640 == 0,
            N_out % 4 == 0, e.g. [E, 2560, 640]).
        topk_ids: [M, topk] int32 (or int64, cast to int32) expert indices.
        topk_weights: [M, topk] float32 routing weights.
        out: Optional preallocated [M, N_out] BF16 output tensor.

    Returns:
        [M, N_out] BF16 MoE output tensor.
    """
    if not x.is_contiguous():
        x = x.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    m = x.shape[0]
    topk = topk_ids.shape[1]
    n_half = w2.shape[2]
    n_out = w2.shape[1]
    inter = _get_inter_buf(x.device, m, topk, n_half)
    if out is None:
        out = torch.empty((m, n_out), dtype=torch.bfloat16, device=x.device)

    _jit_bf16_moe_gemv_module().run(x, w13, w2, topk_ids, topk_weights, inter, out)
    return out
