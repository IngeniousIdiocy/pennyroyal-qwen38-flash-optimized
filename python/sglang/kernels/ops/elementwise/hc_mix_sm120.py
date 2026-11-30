from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module

_ENABLED = os.environ.get("SGLANG_SM120_HC_MIX_CUDA", "1").lower() not in ("0", "false", "off")
_CN_MIX_FUSE_ENABLED = os.environ.get("SGLANG_SM120_HC_CN_MIX_FUSE", "1").lower() not in (
    "0",
    "false",
    "off",
)
_T_BUF_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_SPLITK_PARTIALS_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_SPLITK_DONE_CACHE: dict[int, torch.Tensor] = {}
_BARRIER_CACHE: dict[int, torch.Tensor] = {}
_CN_MODE = int(os.environ.get("SGLANG_SM120_HC_MIX_CN_MODE", "17"))
_CN_MAX_M = int(os.environ.get("SGLANG_SM120_HC_CN_MAX_M", "1"))
_MULTI_MODE = int(os.environ.get("SGLANG_SM120_HC_MIX_MULTI_MODE", "44"))


def _get_barrier_buf(device: torch.device) -> torch.Tensor:
    key = device.index or 0
    buf = _BARRIER_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((2,), dtype=torch.int32, device=device)
        _BARRIER_CACHE[key] = buf
    return buf


def _get_t_buf(device: torch.device, M: int, R: int = 320) -> torch.Tensor:
    key = (device.index or 0, M)
    buf = _T_BUF_CACHE.get(key)
    if buf is None:
        buf = torch.empty((M, R), dtype=torch.float16, device=device)
        _T_BUF_CACHE[key] = buf
    return buf


def _get_splitk_bufs(device: torch.device, M: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index or 0
    pkey = (dev_idx, M)
    partials = _SPLITK_PARTIALS_CACHE.get(pkey)
    if partials is None:
        partials = torch.empty((162, 4, M, 2), dtype=torch.float32, device=device)
        _SPLITK_PARTIALS_CACHE[pkey] = partials
    done = _SPLITK_DONE_CACHE.get(dev_idx)
    if done is None:
        done = torch.zeros((162,), dtype=torch.int32, device=device)
        _SPLITK_DONE_CACHE[dev_idx] = done
    return partials, done


@lru_cache(maxsize=2)
def _jit_hc_mix_sm120_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "hc_mix_pdl_v33_sm120",
        *args,
        cuda_files=["elementwise/hc_mix_sm120.cuh"],
        cuda_wrappers=[
            ("run", f"HcMixSm120Kernel<{args}>::run"),
            ("run_with_inject", f"HcMixSm120Kernel<{args}>::run_with_inject"),
            ("run_cn", f"HcMixSm120Kernel<{args}>::run_cn"),
            ("run_cn_with_inject", f"HcMixSm120Kernel<{args}>::run_cn_with_inject"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _get_rowwise_scales(w_down: torch.Tensor, w_up: torch.Tensor):
    from sglang.srt.layers.hc_mix_triton import _rowwise_fp8_pair
    return _rowwise_fp8_pair(w_down, w_up)


def hc_mix_sm120_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    if not _ENABLED:
        return False
    if hc != 4 or hs != 2560:
        return False
    if not (hyper_input_normed.is_cuda and hyper_input_normed.dtype == torch.bfloat16):
        return False
    if not (hyper_input_normed.is_contiguous() and w_down.is_contiguous() and w_up.is_contiguous()):
        return False
    if hyper_input_normed.dim() != 2 or not (1 <= hyper_input_normed.shape[0] <= 8):
        return False
    if hyper_input_normed.shape[1] != 10240 or w_down.shape != (320, 10240) or w_up.shape != (10240, 320):
        return False
    if w_down.dtype != torch.float8_e4m3fn or w_up.dtype != torch.float8_e4m3fn:
        return False
    props = torch.cuda.get_device_properties(hyper_input_normed.device)
    if props.major != 12 or props.multi_processor_count < 164:
        return False
    return _get_rowwise_scales(w_down, w_up) is not None


def hc_mix_cn_sm120_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    prev_alpha: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    if not (_ENABLED and _CN_MIX_FUSE_ENABLED):
        return False
    if hc != 4 or hs != 2560:
        return False
    if not (
        block_output.is_cuda
        and residual.is_cuda
        and prev_alpha.is_cuda
        and norm_weight.is_cuda
        and block_output.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and prev_alpha.dtype == torch.float32
        and norm_weight.dtype == torch.bfloat16
    ):
        return False
    if not (
        block_output.is_contiguous()
        and residual.is_contiguous()
        and prev_alpha.is_contiguous()
        and norm_weight.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    ):
        return False
    if block_output.dim() != 2 or residual.dim() != 2 or prev_alpha.dim() != 2:
        return False
    M = block_output.shape[0]
    if not (1 <= M <= _CN_MAX_M):
        return False
    if (
        block_output.shape != (M, 2560)
        or residual.shape != (M, 10240)
        or prev_alpha.shape != (M, 4)
        or norm_weight.shape != (10240,)
        or w_down.shape != (320, 10240)
        or w_up.shape != (10240, 320)
        or w_down.dtype != torch.float8_e4m3fn
        or w_up.dtype != torch.float8_e4m3fn
    ):
        return False
    props = torch.cuda.get_device_properties(block_output.device)
    if props.major != 12 or props.multi_processor_count < 164:
        return False
    return _get_rowwise_scales(w_down, w_up) is not None


def hc_mix_sm120(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    mode: int = -1,
) -> torch.Tensor:
    M = hyper_input_normed.shape[0]
    if mode < 0:
        mode = _CN_MODE if M == 1 else _MULTI_MODE
    down_scale, up_scale = _get_rowwise_scales(w_down, w_up)
    out = torch.empty((M, hs), dtype=hyper_input_normed.dtype, device=hyper_input_normed.device)
    t_buf = _get_t_buf(hyper_input_normed.device, M)
    partials_buf, done_buf = _get_splitk_bufs(hyper_input_normed.device, M)
    _jit_hc_mix_sm120_module().run(
        hyper_input_normed, w_down, down_scale, w_up, up_scale, t_buf, partials_buf, done_buf, out, mode
    )
    return out


def hc_mix_sm120_with_inject(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    mode: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = hyper_input_normed.shape[0]
    if mode < 0:
        mode = _CN_MODE if M == 1 else _MULTI_MODE
    down_scale, up_scale = _get_rowwise_scales(w_down, w_up)
    out = torch.empty((M, hs), dtype=hyper_input_normed.dtype, device=hyper_input_normed.device)
    alpha_out = torch.empty((M, 4), dtype=torch.float32, device=hyper_input_normed.device)
    t_buf = _get_t_buf(hyper_input_normed.device, M)
    partials_buf, done_buf = _get_splitk_bufs(hyper_input_normed.device, M)
    _jit_hc_mix_sm120_module().run_with_inject(
        hyper_input_normed,
        w_down,
        down_scale,
        w_up,
        up_scale,
        inject_weight,
        t_buf,
        alpha_out,
        partials_buf,
        done_buf,
        out,
        mode,
    )
    return out, alpha_out


def hc_mix_cn_sm120(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    prev_alpha: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    mode: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    down_scale, up_scale = _get_rowwise_scales(w_down, w_up)
    M = block_output.shape[0]
    if mode < 0:
        mode = _CN_MODE
    out_residual = torch.empty_like(residual)
    out_normed = torch.empty_like(residual)
    out = torch.empty((M, hs), dtype=block_output.dtype, device=block_output.device)
    t_buf = _get_t_buf(block_output.device, M)
    barrier_buf = _get_barrier_buf(block_output.device)
    _jit_hc_mix_sm120_module().run_cn(
        block_output,
        residual,
        prev_alpha,
        norm_weight,
        float(eps),
        w_down,
        down_scale,
        w_up,
        up_scale,
        t_buf,
        out_residual,
        out_normed,
        out,
        barrier_buf,
        int(mode),
    )
    return out, out_residual, out_normed


def hc_mix_cn_sm120_with_inject(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    prev_alpha: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    mode: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    down_scale, up_scale = _get_rowwise_scales(w_down, w_up)
    M = block_output.shape[0]
    if mode < 0:
        mode = _CN_MODE
    out_residual = torch.empty_like(residual)
    out_normed = torch.empty_like(residual)
    out = torch.empty((M, hs), dtype=block_output.dtype, device=block_output.device)
    alpha_out = torch.empty((M, 4), dtype=torch.float32, device=block_output.device)
    t_buf = _get_t_buf(block_output.device, M)
    barrier_buf = _get_barrier_buf(block_output.device)
    _jit_hc_mix_sm120_module().run_cn_with_inject(
        block_output,
        residual,
        prev_alpha,
        norm_weight,
        float(eps),
        w_down,
        down_scale,
        w_up,
        up_scale,
        inject_weight,
        t_buf,
        alpha_out,
        out_residual,
        out_normed,
        out,
        barrier_buf,
        int(mode),
    )
    return out, out_residual, out_normed, alpha_out
