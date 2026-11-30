from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module

_DEFER_W2_ACTIVE = False
_W13_M1_DEFAULT_MODE = int(os.environ.get('SGLANG_SM120_MOE_W13_M1_MODE', '6'))
_W13_TOPK_M1_DEFAULT_MODE = int(os.environ.get('SGLANG_SM120_MOE_W13_TOPK_M1_MODE', '7'))
_W2_M1_DEFAULT_MODE = int(os.environ.get('SGLANG_SM120_MOE_W2_M1_MODE', '15'))
_W2_GROUPED_DEFAULT_MODE = int(os.environ.get('SGLANG_SM120_MOE_W2_GROUPED_MODE', '21'))
_W2_DEFAULT_MODE = int(os.environ.get('SGLANG_SM120_MOE_W2_MODE', '1'))
_DEFER_W2_BOX: list = [None]
_DEFER_TOPK_ACTIVE = False
_DEFER_TOPK_BOX: list = [None]
_META_BUF_CACHE: dict[int, torch.Tensor] = {}
_W2_SPLITK_BUF_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_meta_buf(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _META_BUF_CACHE.get(idx)
    if buf is None:
        buf = torch.empty((4096,), dtype=torch.uint8, device=device)
        _META_BUF_CACHE[idx] = buf
    return buf


def _get_w2_splitk_bufs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index or 0
    bufs = _W2_SPLITK_BUF_CACHE.get(idx)
    if bufs is None:
        partials = torch.empty((8, 10, 2560), dtype=torch.float32, device=device)
        done = torch.zeros((8 * 320,), dtype=torch.int32, device=device)
        bufs = (partials, done)
        _W2_SPLITK_BUF_CACHE[idx] = bufs
    return bufs


def moe_w4a16_gemv_enabled() -> bool:
    return (
        os.environ.get("SGLANG_SM120_MOE_W4A16_GEMV", "1") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 12
    )


def fuse_router_w13_enabled() -> bool:
    return (
        os.environ.get("SGLANG_SM120_FUSE_ROUTER_W13", "1").lower()
        not in ("0", "false", "off")
        and moe_w4a16_gemv_enabled()
    )


@lru_cache(maxsize=2)
def _jit_moe_w4a16_gemv_module(use_pdl: bool = True) -> Module:
    args = make_cpp_args(use_pdl)
    return load_jit(
        "moe_w4a16_marlin_gemv_v23_sm120",
        *args,
        cuda_files=["moe/moe_w4a16_marlin_gemv_sm120.cuh"],
        cuda_wrappers=[
            ("run_w13_silu", f"MoeW4A16MarlinGemvKernel<{args}>::run_w13_silu"),
            (
                "run_w13_silu_with_topk",
                f"MoeW4A16MarlinGemvKernel<{args}>::run_w13_silu_with_topk",
            ),
            ("run_w2_reduce", f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_reduce"),
            (
                "run_w2_reduce_shared_gate",
                f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_reduce_shared_gate",
            ),
            ("run_w2_splitk", f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_splitk"),
            (
                "run_w2_splitk_shared_gate",
                f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_splitk_shared_gate",
            ),
            ("run_w2_twostage", f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_twostage"),
            (
                "run_w2_twostage_shared_gate",
                f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_twostage_shared_gate",
            ),
            (
                "run_w2_grouped",
                f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_grouped",
            ),
            (
                "run_w2_grouped_shared_gate",
                f"MoeW4A16MarlinGemvKernel<{args}>::run_w2_grouped_shared_gate",
            ),
        ],
    )


def moe_w4a16_w13_silu(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gscale: torch.Tensor,
    topk_ids: torch.Tensor,
    inter_out: torch.Tensor,
    mode: int = -1,
) -> None:
    if mode < 0:
        mode = int(os.environ.get('SGLANG_SM120_MOE_W13_MULTI_MODE', '22')) if x.shape[0] > 1 else _W13_M1_DEFAULT_MODE
    _jit_moe_w4a16_gemv_module(True).run_w13_silu(
        x,
        w13,
        w13_scale.view(torch.uint8),
        w13_gscale,
        topk_ids,
        _get_meta_buf(x.device),
        inter_out,
        int(mode),
    )



def moe_w4a16_w13_silu_with_topk(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gscale: torch.Tensor,
    logits_buf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inter_out: torch.Tensor,
    renormalize: bool = True,
    mode: int = -1,
) -> None:
    if mode < 0:
        mode = int(os.environ.get('SGLANG_SM120_MOE_W13_MULTI_MODE', '24')) if x.shape[0] > 1 else _W13_TOPK_M1_DEFAULT_MODE
    _jit_moe_w4a16_gemv_module(True).run_w13_silu_with_topk(
        x,
        w13,
        w13_scale.view(torch.uint8),
        w13_gscale,
        logits_buf,
        topk_ids,
        topk_weights,
        inter_out,
        1 if renormalize else 0,
        int(mode),
    )

def moe_w4a16_w2_reduce(
    inter: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gscale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    mode: int = -1,
) -> None:
    if mode < 0:
        if inter.shape[0] == 1:
            mode = _W2_M1_DEFAULT_MODE
        elif 2 <= inter.shape[0] <= 8 and _W2_GROUPED_DEFAULT_MODE in (15, 16, 18, 19, 21, 23):
            mode = _W2_GROUPED_DEFAULT_MODE
        else:
            mode = _W2_DEFAULT_MODE
    if mode in (18, 19) and 2 <= inter.shape[0] <= 8:
        _jit_moe_w4a16_gemv_module(True).run_w2_grouped(
            inter,
            w2,
            w2_scale.view(torch.uint8),
            w2_gscale,
            topk_ids,
            topk_weights,
            _get_meta_buf(inter.device),
            out,
            int(mode),
        )
        return
    if mode in (10, 11, 12):
        partials, _ = _get_w2_splitk_bufs(inter.device)
        _jit_moe_w4a16_gemv_module(True).run_w2_twostage(
            inter,
            w2,
            w2_scale.view(torch.uint8),
            w2_gscale,
            topk_ids,
            topk_weights,
            partials,
            out,
            int(mode),
        )
        return
    if mode in (3, 4, 5):
        partials, done = _get_w2_splitk_bufs(inter.device)
        _jit_moe_w4a16_gemv_module(True).run_w2_splitk(
            inter,
            w2,
            w2_scale.view(torch.uint8),
            w2_gscale,
            topk_ids,
            topk_weights,
            partials,
            done,
            out,
            int(mode),
        )
        return
    _jit_moe_w4a16_gemv_module(True).run_w2_reduce(
        inter,
        w2,
        w2_scale.view(torch.uint8),
        w2_gscale,
        topk_ids,
        topk_weights,
        out,
        int(mode),
    )


def moe_w4a16_w2_reduce_shared_gate(
    inter: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gscale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor,
    x: torch.Tensor,
    shared_gate_w: torch.Tensor,
    out: torch.Tensor,
    mode: int = -1,
) -> None:
    if mode < 0:
        if inter.shape[0] == 1:
            mode = _W2_M1_DEFAULT_MODE
        elif 2 <= inter.shape[0] <= 8 and _W2_GROUPED_DEFAULT_MODE in (15, 16, 18, 19, 21, 23):
            mode = _W2_GROUPED_DEFAULT_MODE
        else:
            mode = _W2_DEFAULT_MODE
    if mode in (18, 19) and 2 <= inter.shape[0] <= 8:
        _jit_moe_w4a16_gemv_module(True).run_w2_grouped_shared_gate(
            inter,
            w2,
            w2_scale.view(torch.uint8),
            w2_gscale,
            topk_ids,
            topk_weights,
            shared_out,
            x,
            shared_gate_w,
            _get_meta_buf(inter.device),
            out,
            int(mode),
        )
        return
    if mode in (10, 11, 12):
        partials, _ = _get_w2_splitk_bufs(inter.device)
        _jit_moe_w4a16_gemv_module(True).run_w2_twostage_shared_gate(
            inter,
            w2,
            w2_scale.view(torch.uint8),
            w2_gscale,
            topk_ids,
            topk_weights,
            shared_out,
            x,
            shared_gate_w,
            partials,
            out,
            int(mode),
        )
        return
    if mode in (3, 4, 5):
        partials, done = _get_w2_splitk_bufs(inter.device)
        _jit_moe_w4a16_gemv_module(True).run_w2_splitk_shared_gate(
            inter,
            w2,
            w2_scale.view(torch.uint8),
            w2_gscale,
            topk_ids,
            topk_weights,
            shared_out,
            x,
            shared_gate_w,
            partials,
            done,
            out,
            int(mode),
        )
        return
    _jit_moe_w4a16_gemv_module(True).run_w2_reduce_shared_gate(
        inter,
        w2,
        w2_scale.view(torch.uint8),
        w2_gscale,
        topk_ids,
        topk_weights,
        shared_out,
        x,
        shared_gate_w,
        out,
        int(mode),
    )
