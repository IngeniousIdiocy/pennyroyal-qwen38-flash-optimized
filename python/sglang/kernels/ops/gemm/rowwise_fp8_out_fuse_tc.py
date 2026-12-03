"""SM120 unified multi-row streaming Tensor-Core GDN/QSA output-projection fusions.

Covers both:
  - GDN per-head GatedRMSNorm (head_dim=128, norm_before_gate=True) + row-wise FP8 out_proj
  - QSA sigmoid gate + row-wise FP8 o_proj

for decode/verify widths M = 2..16 (keeping M = 1 on the dedicated single-row
CUDA GEMV path in `mxfp8_w8a16_gemv.py`). Gated by the opt-in switch
`SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC` (default off until GPU A/B validation).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
    _is_sm120_cuda,
    extract_rowwise_fp8_linear,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_TC_MIN_M = 2
_TC_MAX_M = 16
_TC_DEFAULT_SPLIT_K = 6
# 1M floats (4 MiB) covers e.g. N=2560 (40 N-blocks) x split_k=8 x M=16 x 64 = 327,680 floats
# with >3x headroom; 1024 counters cover up to N=65,536.
_TC_SCRATCH_FLOATS = 1 << 20
_TC_SCRATCH_COUNTERS = 1024
_TC_SPLITK_SCRATCH: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def rowwise_fp8_out_fuse_tc_enabled() -> bool:
    return bool(envs.SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC.get())


def prealloc_rowwise_fp8_out_fuse_tc_scratch(device: torch.device) -> None:
    """Materialize split-K partials/counters before CUDA graph capture."""
    if device.type != "cuda" or device in _TC_SPLITK_SCRATCH:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "rowwise_fp8_out_fuse_tc split-K scratch must be preallocated before "
            f"CUDA graph capture (device={device})"
        )
    partials = torch.empty(
        _TC_SCRATCH_FLOATS,
        dtype=torch.float32,
        device=device,
    )
    counters = torch.zeros(
        _TC_SCRATCH_COUNTERS,
        dtype=torch.int32,
        device=device,
    )
    _TC_SPLITK_SCRATCH[device] = (partials, counters)


def _get_tc_splitk_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    buf = _TC_SPLITK_SCRATCH.get(device)
    if buf is None:
        prealloc_rowwise_fp8_out_fuse_tc_scratch(device)
        buf = _TC_SPLITK_SCRATCH[device]
    return buf


@cache_once
def _jit_rowwise_fp8_out_fuse_tc_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "rowwise_fp8_out_fuse_tc_sm120_v1",
        *args,
        cuda_files=["gemm/rowwise_fp8_out_fuse_tc_sm120.cuh"],
        cuda_wrappers=[
            (
                "run_gdn_norm_out",
                f"RowwiseFp8OutFuseTcKernel<{args}>::run_gdn_norm_out",
            ),
            (
                "run_qsa_sigmoid_out",
                f"RowwiseFp8OutFuseTcKernel<{args}>::run_qsa_sigmoid_out",
            ),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def gdn_gated_norm_out_proj_tc_supported(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    norm: torch.nn.Module,
    out_proj: torch.nn.Module,
    *,
    check_enabled: bool = True,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Return (w_nk, s_1d) if GDN gated-RMSNorm + out_proj can use the TC kernel (M=2..16)."""
    if check_enabled and not rowwise_fp8_out_fuse_tc_enabled():
        return None
    if not _is_sm120_cuda():
        return None
    if (
        not getattr(norm, "norm_before_gate", False)
        or getattr(norm, "bias", None) is not None
        or getattr(norm, "group_size", None) is not None
        or getattr(norm, "activation", "swish") not in ("silu", "swish", "sigmoid")
    ):
        return None
    norm_w = getattr(norm, "weight", None)
    if (
        norm_w is None
        or not norm_w.is_cuda
        or not norm_w.is_contiguous()
        or norm_w.shape != (128,)
        or norm_w.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    if (
        getattr(out_proj, "bias", None) is not None
        or not getattr(out_proj, "input_is_parallel", True)
        or (
            getattr(out_proj, "reduce_results", False)
            and getattr(out_proj, "tp_size", 1) > 1
        )
        or getattr(out_proj, "use_decode_attn_tp", False)
    ):
        return None
    pair = extract_rowwise_fp8_linear(out_proj)
    if pair is None:
        return None
    w_nk, s_1d = pair
    k = w_nk.shape[1]
    if k <= 0 or (k % 128) != 0 or (w_nk.data_ptr() % 16) != 0:
        return None
    if (
        not core_attn_out.is_cuda
        or not z.is_cuda
        or core_attn_out.device != w_nk.device
        or z.device != w_nk.device
        or norm_w.device != w_nk.device
        or core_attn_out.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or z.dim() != 3
        or z.shape[2] != 128
        or z.shape[1] * 128 != k
        or not (_TC_MIN_M <= z.shape[0] <= _TC_MAX_M)
        or z.stride(2) != 1
        or (z.stride(0) % 4) != 0
        or (z.stride(1) % 4) != 0
        or (z.data_ptr() % 8) != 0
        or not core_attn_out.is_contiguous()
        or (core_attn_out.data_ptr() % 8) != 0
        or core_attn_out.numel() != z.shape[0] * k
    ):
        return None
    return w_nk, s_1d


def rowwise_fp8_gdn_norm_out_tc(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_nk: torch.Tensor,
    s_1d: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    is_sigmoid: bool = False,
    split_k: int = _TC_DEFAULT_SPLIT_K,
) -> torch.Tensor:
    """Fused GDN gated RMSNorm (D=128) + row-wise FP8 out_proj via SM120 Tensor Cores."""
    m = z.shape[0]
    n, k = w_nk.shape
    x_2d = x.reshape(m, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    s_flat = s_1d.reshape(n)
    if not s_flat.is_contiguous():
        s_flat = s_flat.contiguous()
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    elif not out.is_contiguous() or tuple(out.shape) != (m, n):
        raise ValueError(
            f"rowwise_fp8_gdn_norm_out_tc requires contiguous [{m}, {n}] out tensor; "
            f"got {tuple(out.shape)} contiguous={out.is_contiguous()}"
        )
    partials, counters = _get_tc_splitk_scratch(x.device)
    _jit_rowwise_fp8_out_fuse_tc_module().run_gdn_norm_out(
        x_2d,
        z,
        norm_w,
        float(eps),
        w_nk,
        s_flat,
        out,
        partials,
        counters,
        bool(is_sigmoid),
        int(split_k),
    )
    return out


def qsa_sigmoid_out_proj_tc_supported(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    o_proj: torch.nn.Module,
    *,
    check_enabled: bool = True,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Return (w_nk, s_1d) if QSA sigmoid gate + o_proj can use the TC kernel (M=2..16)."""
    if check_enabled and not rowwise_fp8_out_fuse_tc_enabled():
        return None
    if not _is_sm120_cuda():
        return None
    if (
        getattr(o_proj, "bias", None) is not None
        or not getattr(o_proj, "input_is_parallel", True)
        or (
            getattr(o_proj, "reduce_results", False)
            and getattr(o_proj, "tp_size", 1) > 1
        )
        or getattr(o_proj, "use_decode_attn_tp", False)
    ):
        return None
    pair = extract_rowwise_fp8_linear(o_proj)
    if pair is None:
        return None
    w_nk, s_1d = pair
    k = w_nk.shape[1]
    if k <= 0 or (k % 128) != 0 or (w_nk.data_ptr() % 16) != 0:
        return None
    if (
        not attn_output.is_cuda
        or not gate.is_cuda
        or attn_output.device != w_nk.device
        or gate.device != w_nk.device
        or attn_output.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or attn_output.dim() != 2
        or attn_output.shape[1] != k
        or not attn_output.is_contiguous()
        or (attn_output.data_ptr() % 8) != 0
        or (gate.data_ptr() % 8) != 0
    ):
        return None
    m = attn_output.shape[0]
    if not (_TC_MIN_M <= m <= _TC_MAX_M):
        return None
    if gate.dim() == 3:
        if gate.shape[0] != m or gate.shape[1] * gate.shape[2] != k:
            return None
        if (
            gate.stride(2) != 1
            or (gate.shape[2] % 4) != 0
            or (gate.stride(0) % 4) != 0
            or (gate.stride(1) % 4) != 0
        ):
            return None
    elif gate.dim() == 2:
        if gate.shape != (m, k) or gate.stride(1) != 1 or (gate.stride(0) % 4) != 0:
            return None
    else:
        return None
    return w_nk, s_1d


def rowwise_fp8_qsa_sigmoid_out_tc(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    w_nk: torch.Tensor,
    s_1d: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    split_k: int = _TC_DEFAULT_SPLIT_K,
) -> torch.Tensor:
    """Fused QSA sigmoid gate + row-wise FP8 o_proj via SM120 Tensor Cores."""
    n, k = w_nk.shape
    x_2d = attn_output.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    s_flat = s_1d.reshape(n)
    if not s_flat.is_contiguous():
        s_flat = s_flat.contiguous()
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=attn_output.device)
    elif not out.is_contiguous() or tuple(out.shape) != (m, n):
        raise ValueError(
            f"rowwise_fp8_qsa_sigmoid_out_tc requires contiguous [{m}, {n}] out tensor; "
            f"got {tuple(out.shape)} contiguous={out.is_contiguous()}"
        )
    if gate.dim() == 3:
        head_dim = int(gate.shape[2])
        stride_m = int(gate.stride(0))
        stride_h = int(gate.stride(1))
    else:
        head_dim = int(k)
        stride_m = int(gate.stride(0))
        stride_h = int(k)
    partials, counters = _get_tc_splitk_scratch(attn_output.device)
    _jit_rowwise_fp8_out_fuse_tc_module().run_qsa_sigmoid_out(
        x_2d,
        gate,
        w_nk,
        s_flat,
        out,
        partials,
        counters,
        head_dim,
        stride_m,
        stride_h,
        int(split_k),
    )
    return out
