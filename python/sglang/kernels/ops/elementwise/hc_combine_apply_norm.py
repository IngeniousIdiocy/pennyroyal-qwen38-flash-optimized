from __future__ import annotations

import os
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_HC_COMBINE_NORM", "1").lower() not in ("0", "false", "off")
_partials_cache = {}


@cache_once
def _jit_hc_combine_norm_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "hc_combine_apply_norm_v4",
        *args,
        cuda_files=["elementwise/hc_combine_apply_norm.cuh"],
        cuda_wrappers=[("run", f"HcCombineNormKernel<{args}>::run"), ("run_precomputed", f"HcCombineNormKernel<{args}>::run_precomputed")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _get_partials(device: torch.device, rows: int) -> torch.Tensor:
    buf = _partials_cache.get(device)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, 32), 8, 4), dtype=torch.float32, device=device)
        _partials_cache[device] = buf
    return buf[:rows]


def hc_combine_apply_norm_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    next_norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    return (
        _ENABLED
        and hc_count == 4
        and hidden_size == 2560
        and block_output.is_cuda
        and block_output.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and normed_residual.dtype == torch.bfloat16
        and inject_weight.dtype == torch.bfloat16
        and next_norm_weight.dtype == torch.bfloat16
        and block_output.dim() == 2
        and block_output.shape[0] <= 32
        and block_output.shape[0] > 0
        and block_output.is_contiguous()
        and residual.is_contiguous()
        and normed_residual.is_contiguous()
    )


def hc_combine_apply_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows = block_output.shape[0]
    out_r = torch.empty_like(residual)
    out_n = torch.empty_like(residual)
    partials = _get_partials(residual.device, rows)
    _jit_hc_combine_norm_module().run(
        block_output, residual, normed_residual, inject_weight,
        next_norm_weight, out_r, out_n, partials, float(eps)
    )
    return out_r, out_n


def hc_combine_apply_norm_precomputed(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    alpha: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_r = torch.empty_like(residual)
    out_n = torch.empty_like(residual)
    _jit_hc_combine_norm_module().run_precomputed(
        block_output, residual, alpha, next_norm_weight, out_r, out_n, float(eps)
    )
    return out_r, out_n
