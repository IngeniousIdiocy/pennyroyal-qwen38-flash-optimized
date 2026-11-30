from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_FUSED_CONV_GDN", "1").lower() not in ("0", "false", "off")
_FUSE_NORM = os.environ.get("SGLANG_SM120_FUSED_CONV_GDN_NORM", "1").lower() not in ("0", "false", "off")
_NUM_V_TILES = int(os.environ.get("SGLANG_SM120_FUSED_CONV_GDN_VTILES", "4"))

_SCRATCH_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_scratch(device: torch.device):
    idx = device.index or 0
    bufs = _SCRATCH_CACHE.get(idx)
    if bufs is None:
        y_s = torch.empty((48, 128), dtype=torch.float32, device=device)
        sq_s = torch.zeros((48,), dtype=torch.float32, device=device)
        done_v = torch.zeros((48,), dtype=torch.int32, device=device)
        done_qk = torch.zeros((16,), dtype=torch.int32, device=device)
        bufs = (y_s, sq_s, done_v, done_qk)
        _SCRATCH_CACHE[idx] = bufs
    return bufs


@cache_once
def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def fused_conv_gdn_enabled() -> bool:
    return _ENABLED and _is_sm120()


@cache_once
def _jit_fused_conv1d_gdn_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "fused_conv1d_gdn_decode_v3c_sm120",
        *args,
        cuda_files=["mamba/fused_conv1d_gdn_decode_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"FusedConv1dGdnDecodeKernel<{args}>::run"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def fused_conv1d_gdn_decode_sm120(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-6,
    scale: float = 128.0 ** -0.5,
    pad_slot_id: int = -1,
    fuse_gated_norm: bool = True,
    is_sigmoid: bool = False,
    num_v_tiles: int = -1,
) -> torch.Tensor:
    if num_v_tiles < 0:
        num_v_tiles = _NUM_V_TILES
    out = torch.empty((1, 48, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
    y_s, sq_s, done_v, done_qk = _get_scratch(mixed_qkv.device)
    _jit_fused_conv1d_gdn_module().run(
        mixed_qkv,
        conv_state,
        conv_w,
        a,
        b,
        A_log,
        dt_bias,
        ssm_state,
        cache_indices,
        z,
        norm_w,
        out,
        y_s,
        sq_s,
        done_v,
        done_qk,
        float(eps),
        float(scale),
        int(pad_slot_id),
        1 if fuse_gated_norm else 0,
        1 if is_sigmoid else 0,
        int(num_v_tiles),
    )
    return out
