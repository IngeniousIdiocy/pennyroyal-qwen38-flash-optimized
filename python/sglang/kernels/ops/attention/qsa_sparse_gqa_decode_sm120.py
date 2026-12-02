from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = envs.SGLANG_SM120_QSA_SPARSE_GQA_DECODE.get()
_MAX_SPLITS = 8
QSA_SPARSE_GQA_DECODE_MAX_M = 16
_DEFER_EXPAND_ACTIVE: bool = False
_DEFER_EXPAND_BOX: list = [None]
_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_scratch(device: torch.device, batch: int):
    idx = device.index or 0
    cap = max(batch, QSA_SPARSE_GQA_DECODE_MAX_M)
    key = (idx, cap)
    bufs = _SCRATCH.get(key)
    if bufs is None:
        po = torch.empty((cap, 24, _MAX_SPLITS, 256), dtype=torch.float32, device=device)
        pm = torch.empty((cap, 24, _MAX_SPLITS), dtype=torch.float32, device=device)
        pl = torch.empty((cap, 24, _MAX_SPLITS), dtype=torch.float32, device=device)
        done = torch.zeros((cap * 24,), dtype=torch.int32, device=device)
        bufs = (po, pm, pl, done)
        _SCRATCH[key] = bufs
    return bufs


@cache_once
def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def qsa_sparse_gqa_decode_sm120_enabled() -> bool:
    return _ENABLED and _is_sm120()


@cache_once
def _jit_qsa_sparse_gqa_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "qsa_sparse_gqa_decode_v4_sm120",
        *args,
        cuda_files=["attention/qsa_sparse_gqa_decode_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"QsaSparseGqaDecodeSm120Kernel<{args}>::run"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def qsa_sparse_gqa_decode_sm120(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    query_positions: torch.Tensor | None = None,
    comp_lens: torch.Tensor | None = None,
    use_block_indices: bool = False,
    block_topk: int = 512,
    compress_ratio: int = 4,
) -> torch.Tensor:
    batch = q.shape[0]
    out = torch.empty_like(q)
    po, pm, pl, done = _get_scratch(q.device, batch)
    qp = query_positions if query_positions is not None else seq_lens
    cl = comp_lens if comp_lens is not None else seq_lens
    _jit_qsa_sparse_gqa_module().run(
        q,
        k_buf,
        v_buf,
        req_to_token,
        req_indices,
        indices,
        qp,
        seq_lens,
        cl,
        out,
        po,
        pm,
        pl,
        done,
        float(scale),
        1 if use_block_indices else 0,
        int(block_topk),
        int(compress_ratio),
    )
    return out
