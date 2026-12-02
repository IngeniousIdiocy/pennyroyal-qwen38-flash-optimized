# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
# Adapted from aiueo52/sglang-rtxpro6000 (flash-next-fast) for pennyroyal-qwen38-flash-optimized.

"""Draft-confidence side channel and the confidence/throughput step policy (C1).

Why a side channel
------------------
The shipped adaptive controller (``adaptive_spec_params.AdaptiveStepSlot``)
picks the chain length from one number: an EMA of ``accept_lens - 1``. That
statistic is (a) purely historical and (b) not on the same scale as the
quantity the decision actually needs, which is *throughput*:

    tokens/s(S) = (1 + E[accepted | S]) / step_time(S)

This module supplies the two missing ingredients:

1. ``ConfidenceChannel`` makes the draft model's own top-1 probability
   available on the host via async pinned-memory staging.
2. ``ConfidenceStepSlot`` turns observations into a throughput comparison
   conditioned on position-0 confidence buckets, using exact downward
   prefix censoring ``min(accepted, S')`` and hazard-based upward
   extrapolation.

``STEP_A`` (verify base ms) and ``STEP_B`` (per-step ms slope) are read
dynamically from ``SGLANG_ADAPTIVE_STEP_A`` / ``SGLANG_ADAPTIVE_STEP_B``
(or overridden per slot via ``step_a``/``step_b`` or explicit ``step_time_ms``
in the adaptive JSON config) so fitted hardware curves drop straight in.
"""

from __future__ import annotations

import collections
import logging
import math
import os
from typing import TYPE_CHECKING, Optional

from sglang.srt.speculative.dl_policy import _flag_enabled, dl_hostw_enabled

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

# Default linear iteration time model: ms/iteration = STEP_A + STEP_B * S.
# Overridable at runtime via SGLANG_ADAPTIVE_STEP_A / SGLANG_ADAPTIVE_STEP_B
# or per-slot JSON config (`step_a`/`step_b` or explicit `step_time_ms`).
DEFAULT_STEP_A = 9.74
DEFAULT_STEP_B = 0.70
STEP_A = float(os.environ.get("SGLANG_ADAPTIVE_STEP_A", str(DEFAULT_STEP_A)))
STEP_B = float(os.environ.get("SGLANG_ADAPTIVE_STEP_B", str(DEFAULT_STEP_B)))


def _env_policy() -> str:
    return os.environ.get("SGLANG_ADAPTIVE_POLICY", "ema") or "ema"


def _env_trace() -> str:
    return os.environ.get("SGLANG_ADAPTIVE_TRACE", "")


def confidence_policy_enabled() -> bool:
    """The runtime policy needs the position-0 probability (eager, cheap)."""
    return _env_policy() == "confidence"


def chain_trace_enabled() -> bool:
    """Offline analysis needs every chain position (writes inside the draft graph)."""
    return bool(_env_trace())


def confidence_enabled() -> bool:
    return confidence_policy_enabled() or chain_trace_enabled()


def configured_step_model(environ=None) -> tuple[float, float]:
    """Return active ``(step_a, step_b)`` ms model parameters from env or defaults."""
    env = os.environ if environ is None else environ
    raw_a = env.get("SGLANG_ADAPTIVE_STEP_A")
    raw_b = env.get("SGLANG_ADAPTIVE_STEP_B")
    step_a = float(raw_a) if raw_a is not None and raw_a != "" else STEP_A
    step_b = float(raw_b) if raw_b is not None and raw_b != "" else STEP_B
    if not math.isfinite(step_a) or step_a <= 0:
        raise ValueError(f"SGLANG_ADAPTIVE_STEP_A must be finite and > 0, got {step_a}")
    if not math.isfinite(step_b) or step_b < 0:
        raise ValueError(f"SGLANG_ADAPTIVE_STEP_B must be finite and >= 0, got {step_b}")
    return step_a, step_b


def step_time_ms(
    steps: int, *, step_a: Optional[float] = None, step_b: Optional[float] = None
) -> float:
    a, b = configured_step_model()
    if step_a is not None:
        a = step_a
    if step_b is not None:
        b = step_b
    return a + b * steps


def top1_prob(logits: "torch.Tensor") -> "torch.Tensor":
    """softmax(logits).max(-1) without materialising the softmax."""
    import torch

    f = logits.float()
    return (f.amax(dim=-1) - torch.logsumexp(f, dim=-1)).exp()


class ConfidenceChannel:
    """Async device->host staging for draft confidences.

    Two producers, both optional:
      * ``record_position0`` -- eager, at draft-extend, one value per request.
      * ``record_chain`` -- the full ``(bs, steps)`` matrix filled during draft.

    Copies go out non-blocking on the current stream into a ring of pinned
    buffers; each slot carries an event so a reader never blocks the producer.
    """

    RING = 16

    def __init__(self, device: str, max_bs: int, max_steps: int):
        import torch

        self.device = device
        self.max_bs = max_bs
        self.max_steps = max_steps
        self._p0_host = [
            torch.empty(max_bs, dtype=torch.float32, pin_memory=True)
            for _ in range(self.RING)
        ]
        self._p0_event = [torch.cuda.Event() for _ in range(self.RING)]
        self._p0_bs = [0] * self.RING
        self._p0_write = 0
        self._p0_read = -1
        self._p0_cached: Optional[list[float]] = None

        self._chain_host = None
        self._chain_event = None
        self._chain_write = 0
        self._chain_pending: collections.deque = collections.deque()
        if chain_trace_enabled():
            self._chain_host = [
                torch.empty((max_bs, max_steps), dtype=torch.float32, pin_memory=True)
                for _ in range(self.RING)
            ]
            self._chain_event = [torch.cuda.Event() for _ in range(self.RING)]

    def record_position0(self, p0: "torch.Tensor") -> None:
        import torch

        bs = p0.shape[0]
        if bs == 0 or bs > self.max_bs or torch.cuda.is_current_stream_capturing():
            return
        slot = self._p0_write
        self._p0_host[slot][:bs].copy_(p0.view(-1), non_blocking=True)
        self._p0_event[slot].record()
        self._p0_bs[slot] = bs
        self._p0_read = slot
        self._p0_write = (slot + 1) % self.RING

    def record_chain(self, chain: "torch.Tensor", bs: int, steps: int) -> None:
        import torch

        if (
            self._chain_host is None
            or bs == 0
            or bs > self.max_bs
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        slot = self._chain_write
        self._chain_host[slot][:bs, :steps].copy_(
            chain[:bs, :steps], non_blocking=True
        )
        self._chain_event[slot].record()
        self._chain_write = (slot + 1) % self.RING
        self._chain_pending.append((slot, bs, steps))

    def latest_position0(self) -> Optional[list[float]]:
        """Newest position-0 confidences whose copy has ALREADY landed."""
        newest = self._p0_read
        if newest < 0:
            return self._p0_cached
        for k in range(self.RING):
            slot = (newest - k) % self.RING
            if self._p0_bs[slot] == 0:
                continue
            if self._p0_event[slot].query():
                self._p0_cached = self._p0_host[slot][: self._p0_bs[slot]].tolist()
                return self._p0_cached
        return self._p0_cached

    def pop_chain(self) -> Optional[tuple[list[list[float]], int]]:
        """Oldest recorded chain, paired FIFO with the verify results."""
        if not self._chain_pending:
            return None
        slot, bs, steps = self._chain_pending.popleft()
        self._chain_event[slot].synchronize()
        return self._chain_host[slot][:bs, :steps].tolist(), steps


class ChainTracer:
    """One line per verified decode step: the input to the offline simulator."""

    def __init__(self, path: str):
        self._f = open(path, "a", buffering=1)
        self._n = 0

    def write(self, steps: int, bs: int, chain, accepted: list[int]) -> None:
        import json
        import time

        self._f.write(
            json.dumps(
                {
                    "i": self._n,
                    "t": round(time.time(), 3),
                    "steps": steps,
                    "bs": bs,
                    "p": [[round(x, 5) for x in row] for row in chain]
                    if chain is not None
                    else None,
                    "a": accepted,
                }
            )
            + "\n"
        )
        self._n += 1

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def expected_accept(r: float, steps: int) -> float:
    """E[accepted drafts] for a length-*steps* chain at per-position rate *r*."""
    if steps <= 0:
        return 0.0
    r = min(max(r, 1e-4), 0.999999)
    return r * (1.0 - r**steps) / (1.0 - r)


def invert_accept(mean_accept: float, steps: int) -> float:
    """The *r* whose length-*steps* chain accepts *mean_accept* drafts."""
    if steps <= 0 or mean_accept <= 0.0:
        return 0.0
    if mean_accept >= steps - 1e-6:
        return 0.999999
    lo, hi = 0.0, 0.999999
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if expected_accept(mid, steps) < mean_accept:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class ConfidenceStepSlot:
    """Throughput-maximising step choice from directly observable statistics.

    Drop-in for ``AdaptiveStepSlot``: same ``current_steps`` / ``candidate_steps``
    / ``update()`` contract, plus ``observe_confidence()``.
    """

    BUCKETS = (0.8, 0.95, 0.99, 0.999)

    def __init__(self, initial_steps: int, cfg: dict):
        candidates = sorted(set(cfg["candidate_steps"]))
        assert candidates, "candidate_steps must have at least 1 value"
        self.candidate_steps = candidates
        self.step_a: Optional[float] = (
            float(cfg["step_a"]) if "step_a" in cfg and cfg["step_a"] is not None else None
        )
        self.step_b: Optional[float] = (
            float(cfg["step_b"]) if "step_b" in cfg and cfg["step_b"] is not None else None
        )
        if self.step_a is not None and (
            not math.isfinite(self.step_a) or self.step_a <= 0
        ):
            raise ValueError("step_a must be finite and > 0")
        if self.step_b is not None and (
            not math.isfinite(self.step_b) or self.step_b < 0
        ):
            raise ValueError("step_b must be finite and >= 0")

        self.step_time_table = None
        if "step_time_ms" in cfg:
            table = cfg["step_time_ms"]
            error = (
                "step_time_ms must map every candidate width to a positive finite time"
            )
            if not isinstance(table, dict):
                raise ValueError(error)
            times = {}
            for s, ms in table.items():
                try:
                    width = int(s)
                    time_val = float(ms)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(error) from exc
                if (
                    str(s) != str(width)
                    or isinstance(ms, bool)
                    or not isinstance(ms, (int, float))
                    or not math.isfinite(time_val)
                    or time_val <= 0
                ):
                    raise ValueError(error)
                times[width] = time_val
            if any(s not in times for s in candidates):
                raise ValueError(error)
            self.step_time_table = times

        self.current_steps = (
            initial_steps
            if initial_steps in candidates
            else candidates[len(candidates) // 2]
        )

        self.alpha = float(cfg.get("rate_alpha", 0.05))
        self.weight_alpha = float(cfg.get("weight_alpha", 0.02))
        self.update_interval = int(cfg.get("update_interval", 4))
        self.warmup_batches = int(cfg.get("warmup_batches", 15))
        self.switch_grace_batches = int(cfg.get("switch_grace_batches", 20))
        self.grace_backoff = float(cfg.get("grace_backoff", 2.0))
        self.max_grace_batches = int(cfg.get("max_grace_batches", 2000))
        self._grace = self.switch_grace_batches
        self._last_dir = 0
        self.switch_margin = float(cfg.get("switch_margin", 0.05))
        down_margin = cfg.get("down_margin")
        self.down_margin = (
            {int(s): float(v) for s, v in down_margin.items()}
            if isinstance(down_margin, dict)
            else float(down_margin) if down_margin is not None else None
        )
        margins = (
            self.down_margin.values()
            if isinstance(self.down_margin, dict)
            else [self.down_margin] if self.down_margin is not None else []
        )
        if any(not math.isfinite(v) or v < 0 for v in margins):
            raise ValueError("down_margin must contain finite non-negative values")
        self.adjacent_only_promotion = cfg.get("adjacent_only_promotion", False)
        if not isinstance(self.adjacent_only_promotion, bool):
            raise ValueError("adjacent_only_promotion must be a boolean")
        self.up_margin = float(cfg.get("up_margin", 0.30))
        tail_bias = cfg.get("tail_bias", 0.9)
        self.tail_bias = (
            {int(s): float(v) for s, v in tail_bias.items()}
            if isinstance(tail_bias, dict)
            else float(tail_bias)
        )
        self.confidence_weight = float(cfg.get("confidence_weight", 1.0))
        self.min_bucket_samples = int(cfg.get("min_bucket_samples", 20))
        self.buckets = tuple(cfg.get("buckets", self.BUCKETS))

        nb = len(self.buckets) + 1
        self._nb = nb
        cands = self.candidate_steps
        self._m = [{c: 0.0 for c in cands} for _ in range(nb)]
        self._mn = [{c: 0 for c in cands} for _ in range(nb)]
        self._sat = [{c: 0.0 for c in cands} for _ in range(nb)]
        self._satp = [{c: 0.0 for c in cands} for _ in range(nb)]
        self._satn = [{c: 0 for c in cands} for _ in range(nb)]
        self._w = [1.0 / nb] * nb
        self._pm = {c: 0.0 for c in cands}
        self._pmn = {c: 0 for c in cands}
        self._psat = {c: 0.0 for c in cands}
        self._psatp = {c: 0.0 for c in cands}
        self._psatn = {c: 0 for c in cands}

        self._batch_count = 0
        self._grace_until = 0
        self._next_bucket = nb // 2
        self._last_conf: Optional[float] = None
        self._track_rounds = (
            _flag_enabled(os.environ, "SGLANG_RND_DL_STEPUP") or dl_hostw_enabled()
        )
        self._inflight_bucket: collections.deque = collections.deque(maxlen=8)
        self._inflight_rounds: collections.deque = collections.deque()
        self._dbg = _flag_enabled(os.environ, "SGLANG_ADAPTIVE_DEBUG")

    def _bucket(self, conf: float) -> int:
        i = 0
        for edge in self.buckets:
            if conf < edge:
                return i
            i += 1
        return i

    def observe_confidence(self, confidences: list[float]) -> None:
        """Position-0 top-1 probability for the chain about to be drafted."""
        if not confidences:
            return
        conf = sum(confidences) / len(confidences)
        self._last_conf = conf
        self._next_bucket = self._bucket(conf)
        if not self._track_rounds:
            self._inflight_bucket.append(self._next_bucket)

    def observe_execution_steps(self, selected_steps: int, execution_steps: int) -> None:
        """Register one verify, even when no new confidence has arrived."""
        if self._track_rounds:
            self._inflight_rounds.append(
                (selected_steps, execution_steps, self._next_bucket)
            )

    @staticmethod
    def _ema(cur: float, n: int, x: float, a: float) -> float:
        return x if n == 0 else (1 - a) * cur + a * x

    def update(self, num_correct_drafts_per_req: list[int]) -> bool:
        S = self.current_steps
        if self._track_rounds:
            if not self._inflight_rounds:
                raise RuntimeError(
                    "C1 verify completion has no matching execution round"
                )
            selected_steps, execution_steps, b = self._inflight_rounds.popleft()
        else:
            selected_steps, execution_steps = S, S
            b = (
                self._inflight_bucket.popleft()
                if self._inflight_bucket
                else self._next_bucket
            )
        if not num_correct_drafts_per_req:
            return False
        if S > 0:
            if selected_steps == S and execution_steps > S:
                fresh = [min(n, S) for n in num_correct_drafts_per_req]
            else:
                fresh = [n for n in num_correct_drafts_per_req if n <= S]
            if fresh:
                a = self.alpha
                for c in self.candidate_steps:
                    if c > S:
                        continue
                    v = sum(min(x, c) for x in fresh) / len(fresh)
                    self._m[b][c] = self._ema(self._m[b][c], self._mn[b][c], v, a)
                    self._mn[b][c] += 1
                    self._pm[c] = self._ema(self._pm[c], self._pmn[c], v, a)
                    self._pmn[c] += 1
                sat = sum(x >= S for x in fresh) / len(fresh)
                satp = sum(x >= S - 1 for x in fresh) / len(fresh)
                self._sat[b][S] = self._ema(self._sat[b][S], self._satn[b][S], sat, a)
                self._satp[b][S] = self._ema(
                    self._satp[b][S], self._satn[b][S], satp, a
                )
                self._satn[b][S] += 1
                self._psat[S] = self._ema(self._psat[S], self._psatn[S], sat, a)
                self._psatp[S] = self._ema(self._psatp[S], self._psatn[S], satp, a)
                self._psatn[S] += 1
                aw = self.weight_alpha
                for k in range(self._nb):
                    self._w[k] = (1 - aw) * self._w[k] + (aw if k == b else 0.0)

        self._batch_count += 1
        if self._batch_count <= self.warmup_batches:
            return False
        if self._batch_count < self._grace_until:
            return False
        if (self._batch_count - self.warmup_batches) % self.update_interval != 0:
            return False
        return self._recompute()

    def _extrapolate(self, base: float, sat: float, satp: float, k: int) -> float:
        if sat <= 0.0 or k <= 0:
            return base
        r = min(0.999, sat / satp) if satp > 0 else 0.9
        tail = k if r >= 1.0 else r * (1.0 - r**k) / (1.0 - r)
        bias = (
            self.tail_bias.get(self.current_steps, 0.9)
            if isinstance(self.tail_bias, dict)
            else self.tail_bias
        )
        return base + bias * sat * tail

    def _pooled_estimate(self, c: int) -> float:
        S = self.current_steps
        if c <= S:
            return self._pm[c] if self._pmn[c] else float(max(0, c - 1))
        if not self._pmn.get(S) or not self._psatn.get(S):
            return float(max(0, S - 1))
        return self._extrapolate(self._pm[S], self._psat[S], self._psatp[S], c - S)

    def _bucket_estimate(self, b: int, c: int) -> float:
        pooled = self._pooled_estimate(c)
        S = self.current_steps
        n = self._mn[b].get(S, 0)
        if self.confidence_weight <= 0.0 or n == 0:
            return pooled
        if c <= S:
            est = self._m[b][c] if self._mn[b][c] else pooled
        elif self._satn[b].get(S):
            est = self._extrapolate(
                self._m[b][S], self._sat[b][S], self._satp[b][S], c - S
            )
        else:
            est = pooled
        w = self.confidence_weight * min(1.0, n / max(1, self.min_bucket_samples))
        return w * est + (1 - w) * pooled

    def expected_accept_for(self, steps: int) -> float:
        if self.confidence_weight <= 0.0:
            return self._pooled_estimate(steps)
        tot = sum(self._w) or 1.0
        return sum(
            (self._w[b] / tot) * self._bucket_estimate(b, steps)
            for b in range(self._nb)
            if self._w[b] > 1e-4
        )

    def step_time_ms(self, steps: int) -> float:
        """Measured time for this slot, or the configurable linear time model."""
        if self.step_time_table is not None:
            return self.step_time_table[steps]
        return step_time_ms(steps, step_a=self.step_a, step_b=self.step_b)

    def value(self, steps: int) -> float:
        return (1.0 + self.expected_accept_for(steps)) / self.step_time_ms(steps)

    def best_steps(self) -> tuple[int, float]:
        best, best_tps = self.current_steps, -1.0
        next_up = (
            next((s for s in self.candidate_steps if s > self.current_steps), None)
            if self.adjacent_only_promotion
            else None
        )
        for s in self.candidate_steps:
            if self.adjacent_only_promotion and s > self.current_steps and s != next_up:
                continue
            tps = self.value(s)
            if s == self.current_steps:
                tps *= 1.0 + self.switch_margin
            elif s > self.current_steps:
                tps /= 1.0 + self.up_margin
            elif self.down_margin is not None:
                margin = (
                    self.down_margin.get(s)
                    if isinstance(self.down_margin, dict)
                    else self.down_margin
                )
                if margin is not None:
                    tps *= (1.0 + self.switch_margin) / (1.0 + margin)
            if tps > best_tps:
                best, best_tps = s, tps
        return best, best_tps

    def _recompute(self) -> bool:
        if not self._pmn.get(self.current_steps):
            return False
        target, _ = self.best_steps()
        if self._dbg:
            logger.info(
                "[adaptive-conf] steps=%d batch=%d conf=%s w=%s E=%s tps=%s -> %d",
                self.current_steps,
                self._batch_count,
                f"{self._last_conf:.3f}" if self._last_conf is not None else "-",
                [round(x, 3) for x in self._w],
                {c: round(self.expected_accept_for(c), 2) for c in self.candidate_steps},
                {c: round(self.value(c) * 1000) for c in self.candidate_steps},
                target,
            )
        if target == self.current_steps:
            return False
        old = self.current_steps
        e_old = self.expected_accept_for(old)
        e_new = self.expected_accept_for(target)
        v_old = self.value(old) * 1000
        v_new = self.value(target) * 1000
        direction = 1 if target > old else -1
        if direction == -self._last_dir:
            self._grace = min(
                self.max_grace_batches,
                max(1.0, self._grace) * self.grace_backoff,
            )
        else:
            self._grace = float(self.switch_grace_batches)
        self._last_dir = direction
        self.current_steps = target
        self._grace_until = self._batch_count + int(self._grace)
        logger.info(
            "Adaptive spec params updated (confidence): steps %d -> %d "
            "(E@%d=%.2f -> %.0f tok/s, E@%d=%.2f -> %.0f tok/s, conf=%s)",
            old,
            target,
            old,
            e_old,
            v_old,
            target,
            e_new,
            v_new,
            f"{self._last_conf:.3f}" if self._last_conf is not None else "-",
        )
        return True
