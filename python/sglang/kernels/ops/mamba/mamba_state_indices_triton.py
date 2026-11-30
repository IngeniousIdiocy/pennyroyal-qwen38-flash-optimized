"""Fused replay-prep state-indices kernel for the mamba cuda-graph path."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_replay_state_indices_kernel(
    req_pool_indices_ptr,  # (total_bs,) int64 — static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32 — req_index_to_mamba_index_mapping
    out_ptr,  # (total_bs,) int32 — state_indices_list[bs - 1]
    track_src_ptr,  # (total_bs,) int64 — optional mamba_track_indices
    track_dst_ptr,  # (total_bs,) int64 — optional mamba_track_indices_buf
    valid_bs,
    total_bs,
    HAS_TRACK: tl.constexpr,
    BS_UPPER: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    idx = tl.load(mamba_map_ptr + req, mask=valid, other=0)
    out_val = tl.where(valid, idx.to(tl.int32), -1)
    tl.store(out_ptr + offs, out_val, mask=in_range)
    zeros = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros, mask=in_range & (~valid))
    if HAS_TRACK:
        tv = tl.load(track_src_ptr + offs, mask=in_range, other=0)
        tl.store(track_dst_ptr + offs, tv.to(track_dst_ptr.dtype.element_ty), mask=in_range)


def fused_replay_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    track_src: Optional[torch.Tensor] = None,
    track_dst: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill the captured replay state-indices buffer (and optional track buf) in one launch."""
    has_track = track_src is not None and track_dst is not None
    ts = track_src if has_track else req_pool_indices
    td = track_dst if has_track else req_pool_indices
    _fused_replay_state_indices_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        ts,
        td,
        valid_bs,
        total_bs,
        HAS_TRACK=has_track,
        BS_UPPER=triton.next_power_of_2(total_bs),
    )
    return out_state_indices[:total_bs]
