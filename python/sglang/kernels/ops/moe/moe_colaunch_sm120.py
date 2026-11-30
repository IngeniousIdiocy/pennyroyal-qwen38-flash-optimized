from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENABLED = os.environ.get("SGLANG_SM120_MOE_COLAUNCH", "1").lower() not in ("0", "false", "off")
_TRIGGER_KT = int(os.environ.get("SGLANG_SM120_MOE_COLAUNCH_TKT", "5"))
_PIPE_DEPTH = int(os.environ.get("SGLANG_SM120_MOE_COLAUNCH_W2D", "3"))
_HC_TRIG = int(os.environ.get("SGLANG_SM120_MOE_COLAUNCH_HCTRIG", "8"))


@cache_once
def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def moe_colaunch_sm120_enabled() -> bool:
    return _ENABLED and _is_sm120()


@cache_once
def _jit_moe_colaunch_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_colaunch_v2_sm120",
        *args,
        cuda_files=["moe/moe_colaunch_sm120.cuh"],
        cuda_wrappers=[
            ("run_router_shared_up", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_router_shared_up"),
            ("run_w13tk_shared_down", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_w13tk_shared_down"),
            ("run_w2_from_logits", f"colaunch::MoeColaunchSm120Kernel<{args}>::run_w2_from_logits"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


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

    mod = _jit_moe_colaunch_module()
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
