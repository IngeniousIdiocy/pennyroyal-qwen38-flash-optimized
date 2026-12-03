from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi import Module

_DEVICE_OK_CACHE: dict[int, bool] = {}
_SCRATCH_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_BARRIER_STATE_CACHE: dict[tuple[int, bool, bool], torch.Tensor] = {}


def _sm120_tc_device_ok(device: torch.device) -> bool:
    dev_idx = device.index or 0
    ok = _DEVICE_OK_CACHE.get(dev_idx)
    if ok is None:
        props = torch.cuda.get_device_properties(device)
        ok = props.major == 12 and props.multi_processor_count >= 164
        _DEVICE_OK_CACHE[dev_idx] = ok
    return ok


def _get_scratch(
    device: torch.device, fuse_cn: bool, fuse_inject: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index or 0
    shared = _SCRATCH_CACHE.get(dev_idx)
    if shared is None:
        t_buf = torch.empty((16, 320), dtype=torch.float16, device=device)
        partials_buf = torch.empty((5, 32, 16, 64), dtype=torch.float32, device=device)
        inject_partials_buf = torch.empty((4, 16, 4), dtype=torch.float32, device=device)
        shared = (t_buf, partials_buf, inject_partials_buf)
        _SCRATCH_CACHE[dev_idx] = shared

    bkey = (dev_idx, fuse_cn, fuse_inject)
    barrier_state = _BARRIER_STATE_CACHE.get(bkey)
    if barrier_state is None:
        barrier_state = torch.zeros((16,), dtype=torch.int64, device=device)
        _BARRIER_STATE_CACHE[bkey] = barrier_state
    return shared[0], shared[1], shared[2], barrier_state


def prealloc_hc_tc_scratch(device: torch.device) -> None:
    """Pre-allocate persistent L2 scratch and monotonic barrier states before CUDA-graph capture."""
    for fuse_cn in (False, True):
        for fuse_inject in (False, True):
            _get_scratch(device, fuse_cn, fuse_inject)


@lru_cache(maxsize=2)
def _jit_hc_cn_down_up_tc_sm120_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "hc_cn_down_up_tc_v1_sm120",
        *args,
        cuda_files=["elementwise/hc_cn_down_up_tc_sm120.cuh"],
        cuda_wrappers=[
            ("run_cn", f"HcCnDownUpTcKernel<{args}>::run_cn"),
            ("run_cn_with_inject", f"HcCnDownUpTcKernel<{args}>::run_cn_with_inject"),
            ("run_mix", f"HcCnDownUpTcKernel<{args}>::run_mix"),
            ("run_mix_with_inject", f"HcCnDownUpTcKernel<{args}>::run_mix_with_inject"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _get_rowwise_scales(
    w_down: torch.Tensor, w_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    from sglang.srt.layers.hc_mix_triton import _rowwise_fp8_pair

    pair = _rowwise_fp8_pair(w_down, w_up)
    if pair is None:
        return None
    down_scale, up_scale = pair
    if (
        down_scale.device != w_down.device
        or up_scale.device != w_up.device
        or down_scale.dtype != torch.float32
        or up_scale.dtype != torch.float32
        or down_scale.shape != (320,)
        or up_scale.shape != (10240,)
        or not (down_scale.is_contiguous() and up_scale.is_contiguous())
    ):
        return None
    return down_scale, up_scale


def hc_mix_tc_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    if not envs.SGLANG_SM120_HC_CN_DOWN_UP_TC.get():
        return False
    if hc != 4 or hs != 2560:
        return False
    if not (
        hyper_input_normed.is_cuda
        and w_down.is_cuda
        and w_up.is_cuda
        and w_down.device == hyper_input_normed.device
        and w_up.device == hyper_input_normed.device
        and hyper_input_normed.dtype == torch.bfloat16
        and w_down.dtype == torch.float8_e4m3fn
        and w_up.dtype == torch.float8_e4m3fn
    ):
        return False
    if not (
        hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    ):
        return False
    if hyper_input_normed.dim() != 2 or not (2 <= hyper_input_normed.shape[0] <= 16):
        return False
    if (
        hyper_input_normed.shape[1] != 10240
        or w_down.shape != (320, 10240)
        or w_up.shape != (10240, 320)
    ):
        return False
    if not _sm120_tc_device_ok(hyper_input_normed.device):
        return False
    return _get_rowwise_scales(w_down, w_up) is not None


def hc_cn_down_up_tc_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    prev_alpha: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    if not envs.SGLANG_SM120_HC_CN_DOWN_UP_TC.get():
        return False
    if hc != 4 or hs != 2560:
        return False
    if not (
        block_output.is_cuda
        and residual.is_cuda
        and prev_alpha.is_cuda
        and norm_weight.is_cuda
        and w_down.is_cuda
        and w_up.is_cuda
        and residual.device == block_output.device
        and prev_alpha.device == block_output.device
        and norm_weight.device == block_output.device
        and w_down.device == block_output.device
        and w_up.device == block_output.device
        and block_output.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and prev_alpha.dtype == torch.float32
        and norm_weight.dtype == torch.bfloat16
        and w_down.dtype == torch.float8_e4m3fn
        and w_up.dtype == torch.float8_e4m3fn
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
    if not (2 <= M <= 16):
        return False
    if (
        block_output.shape != (M, 2560)
        or residual.shape != (M, 10240)
        or prev_alpha.shape != (M, 4)
        or norm_weight.shape != (10240,)
        or w_down.shape != (320, 10240)
        or w_up.shape != (10240, 320)
    ):
        return False
    if not _sm120_tc_device_ok(block_output.device):
        return False
    return _get_rowwise_scales(w_down, w_up) is not None


def hc_mix_tc(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    scales = _get_rowwise_scales(w_down, w_up)
    assert scales is not None, "hc_mix_tc requires rowwise-FP8 w_down and w_up"
    down_scale, up_scale = scales
    M = hyper_input_normed.shape[0]
    out = torch.empty(
        (M, hs), dtype=hyper_input_normed.dtype, device=hyper_input_normed.device
    )
    t_buf, partials_buf, inject_partials_buf, barrier_state = _get_scratch(
        hyper_input_normed.device, fuse_cn=False, fuse_inject=False
    )
    _jit_hc_cn_down_up_tc_sm120_module().run_mix(
        hyper_input_normed,
        w_down,
        down_scale,
        w_up,
        up_scale,
        out,
        t_buf,
        partials_buf,
        inject_partials_buf,
        barrier_state,
    )
    return out


def hc_mix_tc_with_inject(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = _get_rowwise_scales(w_down, w_up)
    assert scales is not None, "hc_mix_tc_with_inject requires rowwise-FP8 w_down and w_up"
    down_scale, up_scale = scales
    M = hyper_input_normed.shape[0]
    out = torch.empty(
        (M, hs), dtype=hyper_input_normed.dtype, device=hyper_input_normed.device
    )
    alpha_out = torch.empty((M, 4), dtype=torch.float32, device=hyper_input_normed.device)
    t_buf, partials_buf, inject_partials_buf, barrier_state = _get_scratch(
        hyper_input_normed.device, fuse_cn=False, fuse_inject=True
    )
    _jit_hc_cn_down_up_tc_sm120_module().run_mix_with_inject(
        hyper_input_normed,
        w_down,
        down_scale,
        w_up,
        up_scale,
        inject_weight,
        alpha_out,
        out,
        t_buf,
        partials_buf,
        inject_partials_buf,
        barrier_state,
    )
    return out, alpha_out


def hc_cn_down_up_tc(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    prev_alpha: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scales = _get_rowwise_scales(w_down, w_up)
    assert scales is not None, "hc_cn_down_up_tc requires rowwise-FP8 w_down and w_up"
    down_scale, up_scale = scales
    M = block_output.shape[0]
    out_residual = torch.empty_like(residual)
    out_normed = torch.empty_like(residual)
    out = torch.empty((M, hs), dtype=block_output.dtype, device=block_output.device)
    t_buf, partials_buf, inject_partials_buf, barrier_state = _get_scratch(
        block_output.device, fuse_cn=True, fuse_inject=False
    )
    _jit_hc_cn_down_up_tc_sm120_module().run_cn(
        block_output,
        residual,
        prev_alpha,
        norm_weight,
        float(eps),
        w_down,
        down_scale,
        w_up,
        up_scale,
        out_residual,
        out_normed,
        out,
        t_buf,
        partials_buf,
        inject_partials_buf,
        barrier_state,
    )
    return out, out_residual, out_normed


def hc_cn_down_up_tc_with_inject(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scales = _get_rowwise_scales(w_down, w_up)
    assert (
        scales is not None
    ), "hc_cn_down_up_tc_with_inject requires rowwise-FP8 w_down and w_up"
    down_scale, up_scale = scales
    M = block_output.shape[0]
    out_residual = torch.empty_like(residual)
    out_normed = torch.empty_like(residual)
    out = torch.empty((M, hs), dtype=block_output.dtype, device=block_output.device)
    alpha_out = torch.empty((M, 4), dtype=torch.float32, device=block_output.device)
    t_buf, partials_buf, inject_partials_buf, barrier_state = _get_scratch(
        block_output.device, fuse_cn=True, fuse_inject=True
    )
    _jit_hc_cn_down_up_tc_sm120_module().run_cn_with_inject(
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
        alpha_out,
        out_residual,
        out_normed,
        out,
        t_buf,
        partials_buf,
        inject_partials_buf,
        barrier_state,
    )
    return out, out_residual, out_normed, alpha_out
