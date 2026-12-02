from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = envs.SGLANG_SM120_MOE_COLAUNCH.get()
_TRIGGER_KT = envs.SGLANG_SM120_MOE_COLAUNCH_TKT.get()
_PIPE_DEPTH = envs.SGLANG_SM120_MOE_COLAUNCH_W2D.get()
_HC_TRIG = envs.SGLANG_SM120_MOE_COLAUNCH_HCTRIG.get()


@cache_once
def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def moe_colaunch_sm120_enabled() -> bool:
    return bool(envs.SGLANG_SM120_MOE_COLAUNCH.get()) and _is_sm120()


def moe_colaunch_rowwise_sm120_enabled() -> bool:
    return (
        moe_colaunch_sm120_enabled()
        and bool(envs.SGLANG_SM120_ROWWISE_FP8_FUSIONS.get())
    )


@cache_once
def _jit_moe_colaunch_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl(), False)
    return load_jit(
        "moe_colaunch_v3_sm120",
        *args,
        cuda_files=["moe/moe_colaunch_sm120.cuh"],
        cuda_wrappers=[
            ("run_router_shared_up", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_router_shared_up"),
            ("run_w13tk_shared_down", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_w13tk_shared_down"),
            ("run_w2_from_logits", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_w2_from_logits"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


@cache_once
def _jit_moe_colaunch_rowwise_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl(), True)
    return load_jit(
        "moe_colaunch_rowwise_v1_sm120",
        *args,
        cuda_files=["moe/moe_colaunch_sm120.cuh"],
        cuda_wrappers=[
            ("run_router_shared_up", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_router_shared_up"),
            ("run_w13tk_shared_down", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_w13tk_shared_down"),
            ("run_w2_from_logits", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_w2_from_logits"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _moe_colaunch_forward_impl(
    mod: Module,
    x: torch.Tensor,
    router_w: torch.Tensor,
    sh_gu_w: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_w: torch.Tensor,
    sh_dn_s: torch.Tensor,
    sh_gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_s: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_s: torch.Tensor,
    w2_gs: torch.Tensor,
    renormalize: bool = True,
    trigger_kt: int = -99,
    pipe_depth: int = -99,
    hc_trigger_slot: int = -99,
) -> torch.Tensor:
    M = x.shape[0]
    dev = x.device
    logits_buf = torch.empty((M, 512), dtype=torch.float32, device=dev)
    sh_mid = torch.empty((M, 640), dtype=torch.bfloat16, device=dev)
    topk_ids = torch.empty((M, 10), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((M, 10), dtype=torch.float32, device=dev)
    inter = torch.empty((M, 10, 640), dtype=torch.bfloat16, device=dev)
    sh_out = torch.empty((M, 2560), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, 2560), dtype=torch.bfloat16, device=dev)

    tkt = _TRIGGER_KT if trigger_kt == -99 else trigger_kt
    pd = _PIPE_DEPTH if pipe_depth == -99 else pipe_depth
    hct = _HC_TRIG if hc_trigger_slot == -99 else hc_trigger_slot

    mod.run_router_shared_up(x, router_w, logits_buf, sh_gu_w, sh_gu_s, sh_mid)
    mod.run_w13tk_shared_down(
        x, w13, w13_s, w13_gs, logits_buf, topk_ids, topk_weights, inter,
        sh_mid, sh_dn_w, sh_dn_s, sh_out, 1 if renormalize else 0, tkt,
    )
    mod.run_w2_from_logits(
        inter, w2, w2_s, w2_gs, logits_buf, sh_out, x, sh_gate_w, out,
        1 if renormalize else 0, pd, hct,
    )
    return out


def moe_colaunch_forward(
    x: torch.Tensor,
    router_w: torch.Tensor,
    sh_gu_w: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_w: torch.Tensor,
    sh_dn_s: torch.Tensor,
    sh_gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_s: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_s: torch.Tensor,
    w2_gs: torch.Tensor,
    renormalize: bool = True,
    trigger_kt: int = -99,
    pipe_depth: int = -99,
    hc_trigger_slot: int = -99,
) -> torch.Tensor:
    return _moe_colaunch_forward_impl(
        _jit_moe_colaunch_module(),
        x, router_w, sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, sh_gate_w,
        w13, w13_s, w13_gs, w2, w2_s, w2_gs,
        renormalize=renormalize, trigger_kt=trigger_kt, pipe_depth=pipe_depth,
        hc_trigger_slot=hc_trigger_slot,
    )


def moe_colaunch_rowwise_forward(
    x: torch.Tensor,
    router_w: torch.Tensor,
    sh_gu_w: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_w: torch.Tensor,
    sh_dn_s: torch.Tensor,
    sh_gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_s: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_s: torch.Tensor,
    w2_gs: torch.Tensor,
    renormalize: bool = True,
    trigger_kt: int = -99,
    pipe_depth: int = -99,
    hc_trigger_slot: int = -99,
) -> torch.Tensor:
    sh_gu_s_1d = sh_gu_s.reshape(1280)
    sh_dn_s_1d = sh_dn_s.reshape(2560)
    return _moe_colaunch_forward_impl(
        _jit_moe_colaunch_rowwise_module(),
        x, router_w, sh_gu_w, sh_gu_s_1d, sh_dn_w, sh_dn_s_1d, sh_gate_w,
        w13, w13_s, w13_gs, w2, w2_s, w2_gs,
        renormalize=renormalize, trigger_kt=trigger_kt, pipe_depth=pipe_depth,
        hc_trigger_slot=hc_trigger_slot,
    )
