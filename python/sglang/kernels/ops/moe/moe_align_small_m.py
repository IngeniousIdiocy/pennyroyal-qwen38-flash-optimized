from __future__ import annotations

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


@cache_once
def _jit_align_small_m_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_align_small_m_v2",
        *args,
        cuda_files=["moe/align_small_m.cuh"],
        cuda_wrappers=[("run", f"AlignSmallMKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def moe_align_small_m(
    topk_ids: torch.Tensor, block_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, topk = topk_ids.shape
    numel = m * topk
    device = topk_ids.device
    sorted_ids = torch.empty((numel * block_size,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((numel,), dtype=torch.int32, device=device)
    num_post = torch.empty((1,), dtype=torch.int32, device=device)
    _jit_align_small_m_module().run(topk_ids, sorted_ids, expert_ids, num_post, block_size)
    return sorted_ids, expert_ids, num_post
