from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_MXFP8_GEMV", "1").lower() not in ("0", "false", "off")
_GDN_NORM_OUT_FUSE_ENABLED = os.environ.get("SGLANG_SM120_GDN_NORM_OUT_FUSE", "1").lower() not in (
    "0",
    "false",
    "off",
)
_MAX_M = 8
_GDN_FUSE_MAX_M = 1
_GDN_PDL_NORM_ENABLED = os.environ.get("SGLANG_SM120_GDN_PDL_NORM", "1").lower() not in (
    "0",
    "false",
    "off",
)
_QSA_SIGMOID_OUT_FUSE_ENABLED = os.environ.get("SGLANG_SM120_QSA_SIGMOID_OUT_FUSE", "1").lower() not in ("0", "false", "off")
_QSA_FUSE_MAX_M = 1


@cache_once
def _is_sm120_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (12, 0)


@cache_once
def _jit_mxfp8_w8a16_gemv_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "mxfp8_w8a16_gemv_sm120_v17",
        *args,
        cuda_files=["gemm/mxfp8_w8a16_gemv_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"Mxfp8W8A16GemvKernel<{args}>::run"),
            ("run_gated_norm_k6144", f"Mxfp8W8A16GemvKernel<{args}>::run_gated_norm_k6144"),
            ("run_sigmoid_mul_k6144", f"Mxfp8W8A16GemvKernel<{args}>::run_sigmoid_mul_k6144"),
            ("run_with_bf16_aux", f"Mxfp8W8A16GemvKernel<{args}>::run_with_bf16_aux"),
            ("run_with_bf16_aux_split", f"Mxfp8W8A16GemvKernel<{args}>::run_with_bf16_aux_split"),
            ("run_gdn_gated_norm_d128", f"Mxfp8W8A16GemvKernel<{args}>::run_gdn_gated_norm_d128"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def mxfp8_w8a16_gemv_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
) -> bool:
    if not _ENABLED or bias is not None or weight_scale_inv is None:
        return False
    if not _is_sm120_cuda():
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False
    k = x.shape[-1]
    if k != weight.shape[1] or k % 128 != 0:
        return False
    m = x.numel() // k
    if m < 1 or m > _MAX_M:
        return False
    n = weight.shape[0]
    if weight_scale_inv.numel() != n * (k // 32) or not weight_scale_inv.is_contiguous():
        return False
    return True


def mxfp8_w8a16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    n = weight.shape[0]
    s_2d = weight_scale_inv.view(torch.uint8).reshape(n, k // 32)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_mxfp8_w8a16_gemv_module().run(x_2d, weight, s_2d, out, 0)
    return out.reshape(*orig_shape[:-1], n)


def gdn_gated_norm_out_proj_supported(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    norm: torch.nn.Module,
    out_proj: torch.nn.Module,
) -> bool:
    if not (_ENABLED and _GDN_NORM_OUT_FUSE_ENABLED):
        return False
    if not _is_sm120_cuda():
        return False
    if (
        not getattr(norm, "norm_before_gate", False)
        or getattr(norm, "bias", None) is not None
        or getattr(norm, "group_size", None) is not None
        or getattr(norm, "activation", "swish") not in ("silu", "swish", "sigmoid")
    ):
        return False
    norm_w = getattr(norm, "weight", None)
    if (
        norm_w is None
        or not norm_w.is_cuda
        or not norm_w.is_contiguous()
        or norm_w.shape != (128,)
        or norm_w.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    if (
        getattr(out_proj, "bias", None) is not None
        or not getattr(out_proj, "input_is_parallel", True)
        or (getattr(out_proj, "reduce_results", False) and getattr(out_proj, "tp_size", 1) > 1)
        or getattr(out_proj, "use_decode_attn_tp", False)
    ):
        return False
    quant_method = getattr(out_proj, "quant_method", None)
    if not getattr(quant_method, "use_mxfp8", False):
        return False
    weight = getattr(out_proj, "weight", None)
    raw_scale = getattr(out_proj, "weight_scale_inv", None)
    if (
        weight is None
        or raw_scale is None
        or not weight.is_cuda
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
        or weight.shape[1] != 6144
        or not raw_scale.is_contiguous()
        or raw_scale.numel() != weight.shape[0] * (6144 // 32)
    ):
        return False
    if (
        not core_attn_out.is_cuda
        or not z.is_cuda
        or core_attn_out.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or z.dim() != 3
        or z.shape[1] != 48
        or z.shape[2] != 128
        or not (1 <= z.shape[0] <= _GDN_FUSE_MAX_M)
        or z.stride(2) != 1
        or (z.stride(0) % 8 != 0)
        or (z.stride(1) % 8 != 0)
        or (z.data_ptr() % 16 != 0)
        or not core_attn_out.is_contiguous()
        or core_attn_out.numel() != z.shape[0] * 6144
    ):
        return False
    return True


def mxfp8_w8a16_gemv_gated_norm_k6144(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w: torch.Tensor,
    scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    is_sigmoid: bool = False,
) -> torch.Tensor:
    m = z.shape[0]
    x_2d = x.reshape(m, 6144)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    n = w.shape[0]
    s_2d = scale.view(torch.uint8).reshape(n, 192)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_mxfp8_w8a16_gemv_module().run_gated_norm_k6144(
        x_2d, z, norm_w, float(eps), w, s_2d, out, bool(is_sigmoid)
    )
    return out


def qsa_sigmoid_out_proj_supported(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    o_proj: torch.nn.Module,
) -> bool:
    if not (_ENABLED and _QSA_SIGMOID_OUT_FUSE_ENABLED):
        return False
    if not _is_sm120_cuda():
        return False
    if (
        getattr(o_proj, "bias", None) is not None
        or not getattr(o_proj, "input_is_parallel", True)
        or (getattr(o_proj, "reduce_results", False) and getattr(o_proj, "tp_size", 1) > 1)
        or getattr(o_proj, "use_decode_attn_tp", False)
    ):
        return False
    quant_method = getattr(o_proj, "quant_method", None)
    if not getattr(quant_method, "use_mxfp8", False):
        return False
    weight = getattr(o_proj, "weight", None)
    raw_scale = getattr(o_proj, "weight_scale_inv", None)
    if (
        weight is None
        or raw_scale is None
        or not weight.is_cuda
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
        or weight.shape[1] != 6144
        or not raw_scale.is_contiguous()
        or raw_scale.numel() != weight.shape[0] * (6144 // 32)
    ):
        return False
    if (
        not attn_output.is_cuda
        or not gate.is_cuda
        or attn_output.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or attn_output.dim() != 2
        or attn_output.shape[1] != 6144
        or not attn_output.is_contiguous()
    ):
        return False
    m = attn_output.shape[0]
    if not (1 <= m <= _QSA_FUSE_MAX_M):
        return False
    if gate.dim() == 3:
        if gate.shape[0] != m or gate.shape[1] * gate.shape[2] != 6144:
            return False
        if gate.stride(-1) != 1 or gate.shape[2] % 16 != 0:
            return False
    elif gate.dim() == 2:
        if gate.shape != (m, 6144) or gate.stride(-1) != 1:
            return False
    else:
        return False
    return True


def mxfp8_w8a16_gemv_sigmoid_mul_k6144(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
) -> torch.Tensor:
    m = attn_output.shape[0]
    n = weight.shape[0]
    s_2d = weight_scale_inv.view(torch.uint8).reshape(n, 6144 // 32)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=attn_output.device)
    if gate.dim() == 3:
        head_dim = int(gate.shape[2])
        stride_m = int(gate.stride(0))
        stride_h = int(gate.stride(1))
    else:
        head_dim = 6144
        stride_m = int(gate.stride(0))
        stride_h = 6144
    _jit_mxfp8_w8a16_gemv_module().run_sigmoid_mul_k6144(
        attn_output,
        gate,
        weight,
        s_2d,
        out,
        head_dim,
        stride_m,
        stride_h,
    )
    return out


_GDN_IN_PROJ_FOLD_ENABLED = os.environ.get("SGLANG_SM120_GDN_IN_PROJ_FOLD", "1").lower() not in (
    "0",
    "false",
    "off",
)


def mxfp8_w8a16_gemv_with_bf16_aux_supported(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    s_fp8: Optional[torch.Tensor],
    w_bf16: torch.Tensor,
    bias_fp8: Optional[torch.Tensor] = None,
    bias_bf16: Optional[torch.Tensor] = None,
) -> bool:
    if not (_ENABLED and _GDN_IN_PROJ_FOLD_ENABLED):
        return False
    if bias_fp8 is not None or bias_bf16 is not None or s_fp8 is None:
        return False
    if not _is_sm120_cuda():
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or not (1 <= x.shape[0] <= 4)
        or w_fp8.dtype != torch.float8_e4m3fn
        or w_fp8.dim() != 2
        or not w_fp8.is_contiguous()
        or w_bf16.dtype != torch.bfloat16
        or w_bf16.dim() != 2
        or not w_bf16.is_contiguous()
    ):
        return False
    k = x.shape[1]
    if k != w_fp8.shape[1] or k != w_bf16.shape[1] or k % 256 != 0:
        return False
    if s_fp8.numel() != w_fp8.shape[0] * (k // 32) or not s_fp8.is_contiguous():
        return False
    return True


def mxfp8_w8a16_gemv_with_bf16_aux(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    s_fp8: torch.Tensor,
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    n_fp8 = w_fp8.shape[0]
    n_bf16 = w_bf16.shape[0]
    s_2d = s_fp8.view(torch.uint8).reshape(n_fp8, k // 32)
    out_fp8 = torch.empty((m, n_fp8), dtype=torch.bfloat16, device=x.device)
    out_bf16 = torch.empty((m, n_bf16), dtype=torch.bfloat16, device=x.device)
    _jit_mxfp8_w8a16_gemv_module().run_with_bf16_aux(
        x, w_fp8, s_2d, out_fp8, w_bf16, out_bf16
    )
    return out_fp8, out_bf16


def mxfp8_w8a16_gemv_with_bf16_aux_split(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    s_fp8: torch.Tensor,
    w_bf16: torch.Tensor,
    out_b: torch.Tensor,
    out_a: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    n_fp8 = w_fp8.shape[0]
    s_2d = s_fp8.view(torch.uint8).reshape(n_fp8, k // 32)
    out_fp8 = torch.empty((m, n_fp8), dtype=torch.bfloat16, device=x.device)
    _jit_mxfp8_w8a16_gemv_module().run_with_bf16_aux_split(
        x, w_fp8, s_2d, out_fp8, w_bf16, out_b, out_a
    )
    return out_fp8


def gdn_gated_norm_pdl_supported(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    norm: torch.nn.Module,
) -> bool:
    if not (_ENABLED and _GDN_PDL_NORM_ENABLED):
        return False
    if not _is_sm120_cuda():
        return False
    if (
        not getattr(norm, "norm_before_gate", False)
        or getattr(norm, "bias", None) is not None
        or getattr(norm, "group_size", None) is not None
        or getattr(norm, "activation", "swish") not in ("silu", "swish", "sigmoid")
    ):
        return False
    norm_w = getattr(norm, "weight", None)
    if (
        norm_w is None
        or not norm_w.is_cuda
        or not norm_w.is_contiguous()
        or norm_w.shape != (128,)
        or norm_w.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    if (
        not core_attn_out.is_cuda
        or not z.is_cuda
        or core_attn_out.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or z.dim() != 3
        or z.shape[2] != 128
        or not (1 <= z.shape[0] <= 16)
        or z.stride(2) != 1
        or (z.stride(0) % 4 != 0)
        or (z.stride(1) % 4 != 0)
        or (z.data_ptr() % 8 != 0)
        or not core_attn_out.is_contiguous()
        or core_attn_out.numel() != z.shape[0] * z.shape[1] * 128
    ):
        return False
    return True


def gdn_gated_norm_pdl_d128(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    is_sigmoid: bool = False,
) -> torch.Tensor:
    m, h = z.shape[0], z.shape[1]
    x_2d = x.reshape(m * h, 128)
    out = torch.empty((m, h * 128), dtype=torch.bfloat16, device=x.device)
    _jit_mxfp8_w8a16_gemv_module().run_gdn_gated_norm_d128(
        x_2d, z, norm_w, float(eps), out, bool(is_sigmoid)
    )
    return out
