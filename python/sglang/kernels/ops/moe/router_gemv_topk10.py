from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module

_ENABLED = os.environ.get("SGLANG_SM120_ROUTER_GEMV_TOPK", "1").lower() not in ("0", "false", "off")
_V2_ENABLED = os.environ.get("SGLANG_SM120_ROUTER_V2", "1").lower() not in ("0", "false", "off")
_FUSED_TOPK_ENABLED = os.environ.get("SGLANG_SM120_ROUTER_FUSED_TOPK", "1").lower() not in ("0", "false", "off")
_SCRATCH_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_COUNTER_CACHE: dict[int, torch.Tensor] = {}


def router_gemv_topk10_enabled() -> bool:
    return (
        _ENABLED
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 12
    )


@lru_cache(maxsize=2)
def _jit_router_gemv_topk10_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "router_gemv_topk10_earlypdl_v2_sm120",
        *args,
        cuda_files=["moe/router_gemv_topk10_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"RouterGemvTopk10Kernel<{args}>::run"),
            ("run_gemv_only", f"RouterGemvTopk10Kernel<{args}>::run_gemv_only"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _get_scratch(device: torch.device, M: int) -> torch.Tensor:
    key = (device.index or 0, M)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None:
        buf = torch.empty((M, 512), dtype=torch.float32, device=device)
        _SCRATCH_CACHE[key] = buf
    return buf


def _get_counter(device: torch.device) -> torch.Tensor:
    key = device.index or 0
    buf = _COUNTER_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((1,), dtype=torch.int32, device=device)
        _COUNTER_CACHE[key] = buf
    return buf


def router_gemv_topk10(
    x: torch.Tensor,
    w: torch.Tensor,
    renormalize: bool = True,
    mode: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    if mode < 0:
        if _FUSED_TOPK_ENABLED:
            mode = 4
        else:
            mode = 0 if _V2_ENABLED else 1
    out_w = torch.empty((M, 10), dtype=torch.float32, device=x.device)
    out_i = torch.empty((M, 10), dtype=torch.int32, device=x.device)
    _jit_router_gemv_topk10_module().run(
        x,
        w,
        _get_scratch(x.device, M),
        out_w,
        out_i,
        _get_counter(x.device),
        1 if renormalize else 0,
        int(mode),
    )
    return out_w, out_i


def router_gemv_only(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M = x.shape[0]
    logits_buf = _get_scratch(x.device, M)
    _jit_router_gemv_topk10_module().run_gemv_only(x, w, logits_buf)
    return logits_buf
