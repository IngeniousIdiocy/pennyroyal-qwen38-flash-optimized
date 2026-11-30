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

_ENABLED = os.environ.get("SGLANG_SM120_MOE_SUM_SHARED_GATE", "1").lower() not in ("0", "false", "off")
# Thread-local / single-thread box used during dual-stream capture/replay
_DEFER_BOX: list[Optional[torch.Tensor]] = [None]
_DEFER_ACTIVE: bool = False


@cache_once
def _jit_moe_sum_shared_gate_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_sum_shared_gate_v2",
        *args,
        cuda_files=["moe/moe_topk_sum_shared_gate.cuh"],
        cuda_wrappers=[("run", f"MoeSumSharedGateKernel<{args}>::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def moe_sum_shared_gate_enabled() -> bool:
    return _ENABLED


def moe_sum_shared_gate(
    routed: torch.Tensor,
    shared: torch.Tensor,
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    _jit_moe_sum_shared_gate_module().run(routed, shared, hidden, gate_weight, out)
    return out
