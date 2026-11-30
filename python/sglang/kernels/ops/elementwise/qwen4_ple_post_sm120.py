from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_PLE_POST_FUSE", "1").lower() not in (
    "0",
    "false",
    "off",
)


@cache_once
def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


@cache_once
def _jit_qwen4_ple_post_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "qwen4_ple_post_sm120_v2",
        *args,
        cuda_files=["elementwise/qwen4_ple_post_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"Qwen4PlePostSm120Kernel<{args}>::run"),
            ("run_with_track", f"Qwen4PlePostSm120Kernel<{args}>::run_with_track"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def can_fuse_qwen4_ple_post_sm120(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    conv_kernel_size: int,
    short_conv_dilation: int,
    track_indices: Optional[torch.Tensor] = None,
    track_mask: Optional[torch.Tensor] = None,
) -> bool:
    if not _ENABLED or not _is_sm120():
        return False
    if hc_count != 4 or hidden_size != 2560 or conv_kernel_size != 4 or short_conv_dilation != 3:
        return False
    b = key.shape[0]
    if b <= 0:
        return False
    if (
        not key.is_cuda
        or key.dtype != torch.bfloat16
        or query.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or norm_key_w.dtype != torch.bfloat16
        or norm_query_w.dtype != torch.bfloat16
        or norm_conv_w.dtype != torch.bfloat16
        or conv_w.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or state_indices.dtype != torch.int64
    ):
        return False
    if (
        key.shape != (b, 10240)
        or query.shape != (b, 10240)
        or value.shape != (b, 2560)
        or norm_key_w.shape != (10240,)
        or norm_query_w.shape != (10240,)
        or norm_conv_w.shape != (10240,)
        or conv_w.numel() != 10240 * 4
        or conv_state.dim() != 3
        or conv_state.shape[1:] != (10240, 9)
        or state_indices.shape != (b,)
    ):
        return False
    if not (
        key.is_contiguous()
        and query.is_contiguous()
        and value.is_contiguous()
        and norm_key_w.is_contiguous()
        and norm_query_w.is_contiguous()
        and norm_conv_w.is_contiguous()
        and conv_w.is_contiguous()
        and conv_state.is_contiguous()
        and state_indices.is_contiguous()
    ):
        return False
    if track_indices is not None or track_mask is not None:
        if (
            track_indices is None
            or track_mask is None
            or not track_indices.is_cuda
            or not track_mask.is_cuda
            or track_indices.dtype not in (torch.int64, torch.int32)
            or track_mask.dtype != torch.bool
            or track_indices.shape[0] < b
            or track_mask.shape[0] < b
            or not track_indices.is_contiguous()
            or not track_mask.is_contiguous()
        ):
            return False
    return True


def fused_qwen4_ple_post_sm120(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    eps: float,
    track_indices: Optional[torch.Tensor] = None,
    track_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    b = key.shape[0]
    gv_buf = torch.empty((b, 10240), dtype=torch.bfloat16, device=key.device)
    gvn_buf = torch.empty((b, 10240), dtype=torch.bfloat16, device=key.device)
    out = torch.empty((b, 10240), dtype=torch.bfloat16, device=key.device)
    conv_w_2d = conv_w.reshape(10240, 4)
    mod = _jit_qwen4_ple_post_module()
    if track_indices is not None and track_mask is not None:
        is_i32 = 1 if track_indices.dtype == torch.int32 else 0
        mod.run_with_track(
            key,
            query,
            value,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_w_2d,
            conv_state,
            state_indices,
            track_indices[:b],
            track_mask[:b],
            gv_buf,
            gvn_buf,
            out,
            float(eps),
            is_i32,
        )
    else:
        mod.run(
            key,
            query,
            value,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_w_2d,
            conv_state,
            state_indices,
            gv_buf,
            gvn_buf,
            out,
            float(eps),
        )
    return out
