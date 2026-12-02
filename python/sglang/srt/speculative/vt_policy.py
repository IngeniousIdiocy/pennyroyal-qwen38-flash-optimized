# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
# Adapted from aiueo52/sglang-rtxpro6000 (flash-next-fast) for pennyroyal-qwen38-flash-optimized.

"""VT configuration and CPU reference; no torch/CUDA imports."""
from __future__ import annotations

import math
import os

from sglang.srt.speculative.dl_policy import _flag_enabled, _parse_tau, dl_tau


def vt_tau(environ=None, *, steps=None) -> float:
    env = os.environ if environ is None else environ
    tau = _parse_tau(env.get("SGLANG_RND_VT_TAU", "0"), "SGLANG_RND_VT_TAU")
    draft_tau = dl_tau(env, steps=steps)
    raw_by_s = env.get("SGLANG_RND_DL_TAU_BY_S", "")
    if not (isinstance(raw_by_s, str) and not raw_by_s.strip()):
        return draft_tau
    if draft_tau > 0:
        if tau > 0 and tau != draft_tau:
            raise ValueError("positive SGLANG_RND_VT_TAU must equal SGLANG_RND_DL_TAU")
        return draft_tau  # An explicit VT zero also allows DL to imply VT.
    return tau


def validate_environment(environ=None) -> float:
    env = os.environ if environ is None else environ
    tau = vt_tau(env)
    if tau == 0:
        return tau
    if float(env.get("SGLANG_SIMULATE_ACC_LEN", "-1")) > 0:
        raise ValueError("VT cannot be combined with simulated acceptance")
    return tau


def vt_grammar_enabled(environ=None) -> bool:
    """Grammar-constrained requests run on the VT path (on, the default) or are refused at admission (off)."""
    env = os.environ if environ is None else environ
    return _flag_enabled(env, "SGLANG_RND_VT_GRAMMAR", default="1")


def prefix_length(confidences, tau: float) -> int:
    """Largest prefix whose untempered top-1 probability product is >= tau."""
    tau = vt_tau({"SGLANG_RND_VT_TAU": tau})
    if tau == 0:
        return len(confidences)
    product = 1.0
    length = 0
    for k, confidence in enumerate(confidences):
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            break  # Fail closed, like the device kernel.
        product *= confidence
        if product < tau:
            break
        length = k + 1
    return length


def verify_tail_row_mask(rows: int, active_len: int) -> list[bool]:
    """CPU reference for VT tail masking: row 0 is bonus, rows 1..L are active, rows > L are masked."""
    if rows < 1:
        raise ValueError("VT verify row count must be positive")
    return [r > active_len for r in range(rows)]
