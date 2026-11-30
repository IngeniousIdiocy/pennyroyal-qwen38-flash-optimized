from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

_ZERO_ROW_STARTS_CACHE: dict[torch.device, torch.Tensor] = {}
_SPLITK_WORKSPACE_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SPLITK_ENABLED = os.environ.get("SGLANG_SM120_FAST_TOPK_SPLITK", "1").lower() not in ("0", "false", "off")
_SPLITK_SPLITS = int(os.environ.get("SGLANG_SM120_FAST_TOPK_SPLITS", "24"))
_SPLITK_MIN_COLS = int(os.environ.get("SGLANG_SM120_FAST_TOPK_MIN_COLS", "4096"))
_SPLITK_MAX_BATCH = int(os.environ.get("SGLANG_SM120_FAST_TOPK_MAX_BATCH", "16"))
_SPLITK_MAX_CAND = 16384

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk_v15",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[
            ("fast_topk", f"FastTopKKernel<{args}>::run"),
            ("fast_topk_splitk", f"FastTopKKernel<{args}>::run_splitk"),
        ],
    )


def _get_splitk_workspace(device: torch.device, batch: int, num_splits: int):
    cap_b = max(batch, 16)
    key = (device, cap_b, num_splits)
    ws = _SPLITK_WORKSPACE_CACHE.get(key)
    if ws is None:
        split_hist = torch.zeros((cap_b, 4096), dtype=torch.uint32, device=device)
        counters = torch.zeros((cap_b, 8), dtype=torch.uint32, device=device)
        cand_idx = torch.empty((cap_b, _SPLITK_MAX_CAND), dtype=torch.int32, device=device)
        ws = (split_hist, counters, cand_idx)
        _SPLITK_WORKSPACE_CACHE[key] = ws
    return ws


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    force_splitk: Optional[bool] = None,
) -> torch.Tensor:
    batch = score.shape[0]
    if row_starts is None:
        _zbuf = _ZERO_ROW_STARTS_CACHE.get(score.device)
        if _zbuf is None or _zbuf.shape[0] < batch:
            _zbuf = torch.zeros(max(batch, 64), dtype=torch.int32, device=score.device)
            _ZERO_ROW_STARTS_CACHE[score.device] = _zbuf
        row_starts = _zbuf[:batch]
    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    use_splitk = (
        force_splitk
        if force_splitk is not None
        else (_SPLITK_ENABLED and 1 <= batch <= _SPLITK_MAX_BATCH and score.shape[1] >= _SPLITK_MIN_COLS)
    )
    if use_splitk:
        split_hist, counters, cand_idx = _get_splitk_workspace(score.device, batch, _SPLITK_SPLITS)
        module.fast_topk_splitk(
            score, row_starts, indices, lengths, split_hist, counters, cand_idx, _SPLITK_SPLITS
        )
    else:
        module.fast_topk(score, row_starts, indices, lengths)
    return indices
