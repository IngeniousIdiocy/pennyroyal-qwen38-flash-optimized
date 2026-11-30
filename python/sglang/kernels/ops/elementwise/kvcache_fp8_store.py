from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional, Union

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_FUSED_FP8_KV_STORE", "1").lower() not in (
    "0",
    "false",
    "off",
)
_DUMMY_SCALE_CACHE: dict[int, torch.Tensor] = {}

ScaleType = Optional[Union[float, int, torch.Tensor]]


@cache_once
def _is_sm120_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def kvcache_fp8_store_enabled() -> bool:
    return _ENABLED and _is_sm120_cuda()


@cache_once
def _jit_kvcache_fp8_store_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "kvcache_fp8_store_sm120_v2",
        *args,
        cuda_files=["elementwise/kvcache_fp8_store_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"StoreKVCacheFp8Sm120Kernel<{args}>::run"),
            (
                "run_tensor_scale",
                f"StoreKVCacheFp8Sm120Kernel<{args}>::run_tensor_scale",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _get_dummy_scale(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _DUMMY_SCALE_CACHE.get(idx)
    if buf is None:
        buf = torch.ones((1,), dtype=torch.float32, device=device)
        _DUMMY_SCALE_CACHE[idx] = buf
    return buf


def _is_inner_contiguous(t: torch.Tensor) -> bool:
    if t.dim() == 2:
        return t.stride(1) == 1
    if t.dim() == 3:
        return t.stride(2) == 1 and (t.shape[1] == 1 or t.stride(1) == t.shape[2])
    return False


def _as_2d_strided(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 2:
        return t
    m, h, d = t.shape
    row_dim = h * d
    s0 = t.stride(0)
    if s0 == row_dim:
        return t.view(m, row_dim)
    return t.as_strided((m, row_dim), (s0, 1), storage_offset=t.storage_offset())


def _is_supported_scale(scale: ScaleType) -> bool:
    if scale is None or isinstance(scale, (float, int)):
        return True
    if isinstance(scale, torch.Tensor):
        return scale.numel() == 1 and scale.dtype in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        )
    return False


def kvcache_fp8_store_supported(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k_scale: ScaleType = None,
    v_scale: ScaleType = None,
) -> bool:
    if not _ENABLED or not _is_sm120_cuda():
        return False
    if not (
        k.is_cuda
        and v.is_cuda
        and k_cache.is_cuda
        and v_cache.is_cuda
        and indices.is_cuda
    ):
        return False
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if k_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return False
    if v_cache.dtype != k_cache.dtype:
        return False
    if indices.dim() != 1 or indices.dtype not in (torch.int32, torch.int64):
        return False
    if not (
        _is_inner_contiguous(k)
        and _is_inner_contiguous(v)
        and _is_inner_contiguous(k_cache)
        and _is_inner_contiguous(v_cache)
    ):
        return False
    if not (_is_supported_scale(k_scale) and _is_supported_scale(v_scale)):
        return False

    m = k.shape[0]
    if v.shape[0] != m or indices.shape[0] != m:
        return False
    k_row_dim = k.shape[1] if k.dim() == 2 else k.shape[1] * k.shape[2]
    v_row_dim = v.shape[1] if v.dim() == 2 else v.shape[1] * v.shape[2]
    kc_row_dim = (
        k_cache.shape[1] if k_cache.dim() == 2 else k_cache.shape[1] * k_cache.shape[2]
    )
    vc_row_dim = (
        v_cache.shape[1] if v_cache.dim() == 2 else v_cache.shape[1] * v_cache.shape[2]
    )
    if k_row_dim != kc_row_dim or v_row_dim != vc_row_dim:
        return False
    if k_row_dim <= 0 or k_row_dim % 4 != 0 or v_row_dim <= 0 or v_row_dim % 4 != 0:
        return False
    if (
        k.stride(0) % 2 != 0
        or v.stride(0) % 2 != 0
        or k_cache.stride(0) % 2 != 0
        or v_cache.stride(0) % 2 != 0
    ):
        return False
    return True


def store_kvcache_fp8_sm120(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    k_scale: ScaleType = None,
    v_scale: ScaleType = None,
    size_limit: int = 0,
    reserved_skip_index: int = 0,
) -> None:
    """Fused BF16 -> optional scale -> FP8 E4M3fn -> scatter KV cache store.

    Replaces k.div_(k_scale) + v.div_(v_scale) + k.to(fp8) + v.to(fp8) + store_kvcache
    in a single PDL-enabled CUDA kernel. Does not mutate input k or v.

    Args:
        k: BF16 keys of shape [M, num_kv_heads, head_dim] or [M, row_dim].
        v: BF16 values of shape [M, num_kv_heads, v_head_dim] or [M, v_row_dim].
        k_cache: FP8 E4M3fn (or uint8 storage view) key cache
            of shape [pool, num_kv_heads, head_dim] or [pool, row_dim].
        v_cache: FP8 E4M3fn (or uint8 storage view) value cache
            of shape [pool, num_kv_heads, v_head_dim] or [pool, v_row_dim].
        indices: [M] int32 or int64 destination slot indices.
        k_scale: Optional scalar float/int or 1-element float tensor divisor for K.
        v_scale: Optional scalar float/int or 1-element float tensor divisor for V.
        size_limit: Valid slot upper bound [0, size_limit). Defaults to k_cache.shape[0].
        reserved_skip_index: If nonnegative, writes targeting this slot index are skipped
            (matches kvcache.cuh; pass -1 to disable skipping).
    """
    if k.shape[0] == 0:
        return

    k_2d = _as_2d_strided(k)
    v_2d = _as_2d_strided(v)
    k_cache_2d = _as_2d_strided(k_cache)
    v_cache_2d = _as_2d_strided(v_cache)

    if size_limit <= 0:
        size_limit = k_cache_2d.shape[0]

    # Resolve CPU scalar tensors cleanly without syncing CUDA tensors.
    if isinstance(k_scale, torch.Tensor) and not k_scale.is_cuda:
        k_scale = float(k_scale.item())
    if isinstance(v_scale, torch.Tensor) and not v_scale.is_cuda:
        v_scale = float(v_scale.item())

    k_is_cuda_tensor = isinstance(k_scale, torch.Tensor)
    v_is_cuda_tensor = isinstance(v_scale, torch.Tensor)

    mod = _jit_kvcache_fp8_store_module()

    if k_is_cuda_tensor or v_is_cuda_tensor:
        mask = 0
        inv_k = 1.0
        inv_v = 1.0
        if k_is_cuda_tensor:
            k_scale_t = (
                k_scale.reshape(1)
                if k_scale.dtype == torch.float32
                else k_scale.to(torch.float32).reshape(1)
            )
            mask |= 1
        else:
            k_scale_t = _get_dummy_scale(k.device)
            if k_scale is not None:
                inv_k = 1.0 / float(k_scale)

        if v_is_cuda_tensor:
            v_scale_t = (
                v_scale.reshape(1)
                if v_scale.dtype == torch.float32
                else v_scale.to(torch.float32).reshape(1)
            )
            mask |= 2
        else:
            v_scale_t = _get_dummy_scale(k.device)
            if v_scale is not None:
                inv_v = 1.0 / float(v_scale)

        mod.run_tensor_scale(
            k_2d,
            v_2d,
            k_cache_2d,
            v_cache_2d,
            indices,
            k_scale_t,
            v_scale_t,
            inv_k,
            inv_v,
            mask,
            int(size_limit),
            int(reserved_skip_index),
        )
        return

    inv_k = 1.0 if k_scale is None else (1.0 / float(k_scale))
    inv_v = 1.0 if v_scale is None else (1.0 / float(v_scale))
    apply_scale = int(inv_k != 1.0 or inv_v != 1.0)
    mod.run(
        k_2d,
        v_2d,
        k_cache_2d,
        v_cache_2d,
        indices,
        inv_k,
        inv_v,
        apply_scale,
        int(size_limit),
        int(reserved_skip_index),
    )
