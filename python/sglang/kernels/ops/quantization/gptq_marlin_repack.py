from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Constants matching device::marlin:: in marlin.cuh
_TILE_SIZE = 16


@cache_once
def _jit_gptq_marlin_repack_module() -> Module:
    return load_jit(
        "gptq_marlin_repack",
        cuda_files=["gemm/marlin/gptq_marlin_repack.cuh"],
        cuda_wrappers=[("gptq_marlin_repack", "gptq_marlin_repack")],
    )


@debug_kernel_api
def gptq_marlin_repack(
    b_q_weight: torch.Tensor,
    perm: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    pack_factor = 32 // num_bits

    output_shape = (size_k // _TILE_SIZE, size_n * _TILE_SIZE // pack_factor)
    if out is None:
        out = torch.empty(
            output_shape,
            dtype=b_q_weight.dtype,
            device=b_q_weight.device,
        )
    elif (
        out.shape != output_shape
        or out.dtype != b_q_weight.dtype
        or out.device != b_q_weight.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "gptq_marlin_repack output must be contiguous and match "
            f"shape={output_shape}, dtype={b_q_weight.dtype}, "
            f"device={b_q_weight.device}; got shape={tuple(out.shape)}, "
            f"dtype={out.dtype}, device={out.device}, contiguous={out.is_contiguous()}"
        )

    module = _jit_gptq_marlin_repack_module()
    module.gptq_marlin_repack(b_q_weight, perm, out, size_k, size_n, num_bits)
    return out
