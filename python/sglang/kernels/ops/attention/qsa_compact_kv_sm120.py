from __future__ import annotations

from typing import TYPE_CHECKING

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

_ENABLED = envs.SGLANG_SM120_QSA_COMPACT_KV.get()


@cache_once
def _is_sm120_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (12, 0)


@cache_once
def _jit_qsa_compact_kv_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "qsa_compact_kv_v1_sm120_v2",
        *args,
        cuda_files=["attention/qsa_compact_kv_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"QsaCompactKvSm120Kernel<{args}>::run"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def qsa_compact_kv_sm120_supported(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_k: torch.Tensor,
    valid_counts: torch.Tensor,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
) -> bool:
    if not _ENABLED or not _is_sm120_cuda():
        return False
    if k_buf.element_size() not in (1, 2):
        return False
    if (k_buf.shape[2] * k_buf.element_size()) % 16 != 0:
        return False
    if not (
        k_buf.is_cuda
        and v_buf.is_cuda
        and k_buf.is_contiguous()
        and v_buf.is_contiguous()
        and out_k.is_contiguous()
        and out_v.is_contiguous()
        and req_to_token.dtype == torch.int32
        and req_indices.dtype == torch.int32
        and indices.dtype == torch.int32
        and seq_lens.dtype == torch.int32
        and cu_k.dtype == torch.int32
        and valid_counts.dtype == torch.int32
        and indices.stride(-1) == 1
        and req_to_token.stride(-1) == 1
    ):
        return False
    return True


def qsa_valid_counts_compact_kv_sm120(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_k: torch.Tensor,
    valid_counts: torch.Tensor,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    batch: int,
    topk: int,
) -> None:
    _jit_qsa_compact_kv_module().run(
        k_buf.view(torch.uint8),
        v_buf.view(torch.uint8),
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        valid_counts,
        out_k.view(torch.uint8),
        out_v.view(torch.uint8),
        int(batch),
        int(topk),
        # The kernel's row size is size(2) * elem_bytes, and the uint8 views
        # above already count bytes in size(2).
        1,
    )
