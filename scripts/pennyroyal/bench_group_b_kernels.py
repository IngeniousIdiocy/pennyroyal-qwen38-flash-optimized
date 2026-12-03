#!/usr/bin/env python3
# Copyright 2026 the pennyroyal-qwen38-flash-optimized contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Rotating >= 4x L2 CUDA-graph replay timing methodology and GPU clock spin-up
# pattern inspired by hyperburst (Copyright aiueo52 and contributors, Apache-2.0).

"""Group B SM120 kernel microbenchmark suite (B1, B3, B6).

Measures true DRAM-resident performance via CUDA-event medians over CUDA-graph
replay with rotating working sets >= 4x L2 (default 512 MiB on RTX PRO 6000
Blackwell's 128 MiB L2):

  - roof:    D2D cudaMemcpy bandwidth roof
  - gemv:    B1 SM120 CUDA row-wise FP8 GEMV vs upstream Triton w8a16_gemv
             across all Qwen3.8-Flash-Next dense shapes at M = 1, 4, 8, 16
  - b3:      B3 fused shared-expert gate_up + SiLU vs unfused at M = 1, 4, 8, 16
  - fusions: B1 row-wise GDN_NORM_OUT_FUSE, QSA_SIGMOID_OUT_FUSE, GDN_IN_PROJ_FOLD
             vs unfused baselines at M = 1, 4
  - b6:          HC_CN_MAX_M=4 (hc_mix_cn vs unfused) and MOE_COLAUNCH_MAX_M=4
                 (moe_colaunch_rowwise vs unfused MoE) at M = 1, 2, 4
  - hc_tc:       Persistent Tensor-Core HC (`hc_cn_down_up_tc`, `hc_mix_tc`) vs
                 current 3-kernel HC (`hc_cn_apply_norm + hc_mix_sm120`) and Triton
                 at M = 2, 4, 8, 16
  - tc_out_fuse: Unified TC GDN/QSA out_proj fusion (SPLIT_K=6/8) and Triton
                 SGLANG_SM120_TRITON_W8A16_TUNED_M16 vs baselines at M = 4, 8, 16
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import torch

# Make test/registered/jit/sm120 helpers importable for Marlin NVFP4 fixture generation.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SM120_TEST_DIR = _REPO_ROOT / "test/registered/jit/sm120"


def _sm_clock_mhz() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _spin_up_gpu(device: torch.device, seconds: float = 0.5) -> None:
    """Ramp SM and memory clocks before measuring."""
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _ = a @ b
    torch.cuda.synchronize(device)
    del a, b
    torch.cuda.empty_cache()


def _num_copies(
    bytes_per_copy: int,
    working_set_bytes: int,
    min_copies: int = 24,
    max_copies: int = 256,
    max_total_bytes: int = 2 * 1024 * 1024 * 1024,
) -> int:
    if bytes_per_copy <= 0:
        return min_copies
    need = max(min_copies, math.ceil(working_set_bytes / bytes_per_copy))
    cap = max(2, max_total_bytes // bytes_per_copy)
    return max(2, min(need, max_copies, cap))


def _bench_cuda_graph(
    fn_for_slot: Callable[[int], None],
    n_slots: int,
    *,
    warmup_replays: int = 4,
    timed_replays: int = 25,
    min_seconds: float = 0.08,
    device: torch.device,
) -> tuple[float, float, float]:
    """Capture a graph executing slots 0..n_slots-1 and return (median_us, p10_us, p90_us) per call."""
    # Eager warmup before capture to JIT-compile and populate scratch caches.
    for i in range(min(2, n_slots)):
        fn_for_slot(i)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(n_slots):
            fn_for_slot(i)
    torch.cuda.synchronize(device)

    for _ in range(warmup_replays):
        graph.replay()
    torch.cuda.synchronize(device)

    # Probe one replay so tiny kernels still run enough replays for stable timing.
    s0 = torch.cuda.Event(enable_timing=True)
    e0 = torch.cuda.Event(enable_timing=True)
    s0.record()
    graph.replay()
    e0.record()
    torch.cuda.synchronize(device)
    one_ms = max(s0.elapsed_time(e0), 1e-4)
    replays_per_sample = max(1, math.ceil(2.0 / one_ms))
    n_samples = max(timed_replays, math.ceil((min_seconds * 1000.0) / (one_ms * replays_per_sample)))
    n_samples = min(n_samples, 120)

    samples_us: list[float] = []
    for _ in range(n_samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays_per_sample):
            graph.replay()
        end.record()
        torch.cuda.synchronize(device)
        elapsed_us = start.elapsed_time(end) * 1000.0
        samples_us.append(elapsed_us / (n_slots * replays_per_sample))

    del graph
    samples_us.sort()
    med = statistics.median(samples_us)
    p10 = samples_us[max(0, int(0.10 * (len(samples_us) - 1)))]
    p90 = samples_us[min(len(samples_us) - 1, int(0.90 * (len(samples_us) - 1)))]
    return med, p10, p90


def _make_rowwise_fp8(n: int, k: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.gemm.sm120_online_fp8 import quantize_rowwise_fp8

    gen = torch.Generator(device="cpu").manual_seed(seed)
    bf = (torch.randn((n, k), generator=gen) * 0.02).to(torch.bfloat16).to(device)
    return quantize_rowwise_fp8(bf)


def bench_d2d_roof(device: torch.device, working_set_bytes: int) -> float:
    size_bytes = max(256 * 1024 * 1024, working_set_bytes)
    n_elem = size_bytes // 4
    src = torch.empty(n_elem, dtype=torch.float32, device=device)
    dst = torch.empty(n_elem, dtype=torch.float32, device=device)
    src.fill_(1.0)
    med_us, p10, p90 = _bench_cuda_graph(
        lambda _: dst.copy_(src),
        n_slots=4,
        warmup_replays=3,
        timed_replays=20,
        device=device,
    )
    # D2D copy reads size_bytes and writes size_bytes.
    gbps = (2.0 * size_bytes) / (med_us * 1e-6) / 1e9
    print(f"\n[ROOF] D2D cudaMemcpy ({size_bytes / (1024**2):.0f} MiB): "
          f"{med_us:.1f} us (p10={p10:.1f}, p90={p90:.1f}) -> {gbps:.1f} GB/s")
    del src, dst
    torch.cuda.empty_cache()
    return gbps


# Qwen3.8-Flash-Next dense row-wise FP8 projections: (label, N, K, layers_per_step)
DENSE_SHAPES: list[tuple[str, int, int, int]] = [
    ("hc_mix_down", 320, 10240, 97),
    ("hc_mix_up", 10240, 320, 97),
    ("shared_gate_up", 1280, 2560, 48),
    ("shared_down", 2560, 640, 48),
    ("gdn_out/qsa_o", 2560, 6144, 48),
    ("qsa_indexer", 640, 2560, 12),
    ("gdn_in_qkvz", 16384, 2560, 36),
    ("qsa_qkv_proj", 13312, 2560, 12),
    ("proj_6144x2560", 6144, 2560, 0),
    ("proj_2560x4096", 2560, 4096, 0),
]

LM_HEAD_SHAPES: list[tuple[str, int, int, int]] = [
    ("draft_lm_head", 65536, 2560, 3),
    ("target_lm_head", 248320, 2560, 1),
]


def _valid_sweep_modes(n: int, k: int) -> list[int]:
    modes = [1, 2, 4, 8]
    if k % 512 == 0:
        modes.append(9)
    if k == 2560:
        modes.append(5)
    elif k == 6144:
        modes.append(6)
    elif k == 4096:
        modes.append(7)
    elif k == 640:
        modes.append(10)
    elif k == 320:
        modes.append(11)
    if n <= 1024 and k >= 2048:
        modes.append(12)
    return modes


def bench_gemv(
    device: torch.device,
    rows: list[int],
    working_set_bytes: int,
    roof_gbps: float,
    *,
    include_lm_head: bool = False,
    sweep_modes: bool = False,
) -> None:
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        prealloc_rowwise_fp8_gemv_scratch,
        rowwise_fp8_w8a16_gemv,
    )
    from sglang.srt.layers.quantization import w8a16_gemv as triton_w8a16

    triton_w8a16.prealloc(device)
    prealloc_rowwise_fp8_gemv_scratch(device)

    shapes = list(DENSE_SHAPES) + (list(LM_HEAD_SHAPES) if include_lm_head else [])
    print("\n" + "=" * 116)
    print("[B1 GEMV] SM120 CUDA rowwise_fp8_w8a16_gemv vs upstream Triton w8a16_gemv")
    print("=" * 116)
    hdr = (
        f"{'shape':<16} {'(N, K)':<14} {'M':>3} {'copies':>6} | "
        f"{'Triton us':>10} {'GB/s':>7} | {'CUDA us':>9} {'GB/s':>7} {'%roof':>6} | "
        f"{'speedup':>8} {'step delta':>11}"
    )
    print(hdr)
    print("-" * len(hdr))

    step_totals_triton: dict[int, float] = {m: 0.0 for m in rows}
    step_totals_cuda: dict[int, float] = {m: 0.0 for m in rows}

    for label, n, k, layers in shapes:
        w_bytes = n * k + n * 4
        n_copies = _num_copies(w_bytes, working_set_bytes)
        ws = []
        ss = []
        for i in range(n_copies):
            w, s = _make_rowwise_fp8(n, k, device, seed=100 + i)
            ws.append(w)
            ss.append(s)

        for m in rows:
            xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            outs_t = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            outs_c = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]

            bytes_moved = n * k + n * 4 + (m * k + m * n) * 2

            t_us, _, _ = _bench_cuda_graph(
                lambda i: triton_w8a16.w8a16_gemv(xs[i], ws[i], ss[i], out=outs_t[i]),
                n_copies,
                device=device,
            )
            c_us, _, _ = _bench_cuda_graph(
                lambda i: rowwise_fp8_w8a16_gemv(xs[i], ws[i], ss[i], out=outs_c[i], mode=0),
                n_copies,
                device=device,
            )

            t_gbps = bytes_moved / (t_us * 1e-6) / 1e9
            c_gbps = bytes_moved / (c_us * 1e-6) / 1e9
            pct_roof = 100.0 * c_gbps / roof_gbps if roof_gbps > 0 else 0.0
            sp = t_us / c_us
            delta_str = f"{(c_us - t_us) * layers:+8.1f} us" if layers > 0 else "        -"

            if layers > 0:
                step_totals_triton[m] += t_us * layers
                step_totals_cuda[m] += c_us * layers

            print(
                f"{label:<16} {f'({n},{k})':<14} {m:>3} {n_copies:>6} | "
                f"{t_us:>10.2f} {t_gbps:>7.0f} | {c_us:>9.2f} {c_gbps:>7.0f} {pct_roof:>5.1f}% | "
                f"{sp:>7.2f}x {delta_str:>11}"
            )

            if sweep_modes:
                best_m, best_us = 0, c_us
                mode_parts = []
                for md in _valid_sweep_modes(n, k):
                    mu, _, _ = _bench_cuda_graph(
                        lambda i, _md=md: rowwise_fp8_w8a16_gemv(
                            xs[i], ws[i], ss[i], out=outs_c[i], mode=_md
                        ),
                        n_copies,
                        timed_replays=15,
                        min_seconds=0.04,
                        device=device,
                    )
                    mode_parts.append(f"m{md}={mu:.2f}")
                    if mu < best_us:
                        best_us, best_m = mu, md
                print(f"    mode sweep (best=m{best_m} {best_us:.2f}us): " + "  ".join(mode_parts))

            del xs, outs_t, outs_c

        del ws, ss
        gc.collect()
        torch.cuda.empty_cache()

    print("-" * len(hdr))
    for m in rows:
        tt = step_totals_triton[m]
        tc = step_totals_cuda[m]
        print(
            f"[B1 GEMV LAYER-WEIGHTED SUM @ M={m}] Triton={tt:.1f} us, CUDA={tc:.1f} us, "
            f"delta={tc - tt:+.1f} us ({tt / max(tc, 1e-6):.2f}x)"
        )


def bench_b3_silu(
    device: torch.device,
    rows: list[int],
    working_set_bytes: int,
    roof_gbps: float,
) -> None:
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        prealloc_rowwise_fp8_gemv_scratch,
        rowwise_fp8_w8a16_gemv,
    )
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv_silu import rowwise_fp8_w8a16_gemv_silu
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.quantization import w8a16_gemv as triton_w8a16

    triton_w8a16.prealloc(device)
    prealloc_rowwise_fp8_gemv_scratch(device)
    act = SiluAndMul()

    n_full, n_half, k, layers = 1280, 640, 2560, 48
    n_copies = _num_copies(n_full * k + n_full * 4, working_set_bytes)
    ws, ss = [], []
    for i in range(n_copies):
        w, s = _make_rowwise_fp8(n_full, k, device, seed=500 + i)
        ws.append(w)
        ss.append(s)

    print("\n" + "=" * 116)
    print("[B3 FUSED GATE_UP + SILU] Shared expert (1280, 2560) -> 640 x 48 layers")
    print("=" * 116)
    hdr = (
        f"{'M':>3} {'copies':>6} | {'Triton+SiLU us':>14} | {'CUDA+SiLU us':>12} | "
        f"{'B3 Fused us':>11} {'GB/s':>7} {'%roof':>6} | {'vs Triton':>9} {'48L delta':>11}"
    )
    print(hdr)
    print("-" * len(hdr))

    for m in rows:
        xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        mid = [torch.empty((m, n_full), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        out = [torch.empty((m, n_half), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        bytes_moved = n_full * k + n_full * 4 + (m * k + m * n_half) * 2

        t_us, _, _ = _bench_cuda_graph(
            lambda i: act(triton_w8a16.w8a16_gemv(xs[i], ws[i], ss[i], out=mid[i])),
            n_copies,
            device=device,
        )
        c_unfused_us, _, _ = _bench_cuda_graph(
            lambda i: act(rowwise_fp8_w8a16_gemv(xs[i], ws[i], ss[i], out=mid[i], mode=0)),
            n_copies,
            device=device,
        )
        b3_us, _, _ = _bench_cuda_graph(
            lambda i: rowwise_fp8_w8a16_gemv_silu(xs[i], ws[i], ss[i], out=out[i]),
            n_copies,
            device=device,
        )
        gbps = bytes_moved / (b3_us * 1e-6) / 1e9
        pct = 100.0 * gbps / roof_gbps if roof_gbps > 0 else 0.0
        print(
            f"{m:>3} {n_copies:>6} | {t_us:>14.2f} | {c_unfused_us:>12.2f} | "
            f"{b3_us:>11.2f} {gbps:>7.0f} {pct:>5.1f}% | {t_us / b3_us:>8.2f}x {(b3_us - t_us) * layers:+8.1f} us"
        )
        del xs, mid, out

    del ws, ss
    gc.collect()
    torch.cuda.empty_cache()


def bench_fusions(
    device: torch.device,
    rows: list[int],
    working_set_bytes: int,
    roof_gbps: float,
) -> None:
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from sglang.kernels.ops.gemm.bf16_gemv_sm120 import bf16_gemv_sm120
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        gdn_gated_norm_pdl_d128,
        prealloc_rowwise_fp8_gemv_scratch,
        rowwise_fp8_w8a16_gemv_gated_norm_k6144,
        rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144,
        rowwise_fp8_w8a16_gemv_with_bf16_aux,
        rowwise_fp8_w8a16_gemv_with_bf16_aux_split,
    )
    from sglang.srt.layers.quantization import w8a16_gemv as triton_w8a16

    triton_w8a16.prealloc(device)
    prealloc_rowwise_fp8_gemv_scratch(device)
    fusion_rows = [m for m in rows if 1 <= m <= 8] or [1, 4]

    print("\n" + "=" * 116)
    print("[B1 FUSIONS] GDN_NORM_OUT_FUSE (36L), QSA_SIGMOID_OUT_FUSE (12L), GDN_IN_PROJ_FOLD (36L)")
    print("=" * 116)

    # 1) GDN_NORM_OUT_FUSE: (2560, 6144) x 36L
    n, k = 2560, 6144
    n_copies = _num_copies(n * k + n * 4, working_set_bytes)
    ws, ss, nws = [], [], []
    for i in range(n_copies):
        w, s = _make_rowwise_fp8(n, k, device, seed=700 + i)
        ws.append(w)
        ss.append(s)
        nws.append((1.0 + 0.1 * torch.randn(128, device=device)).to(torch.bfloat16))

    print("\n--- 1) GDN gated-RMSNorm + out_proj (2560, 6144) x 36 layers ---")
    for m in fusion_rows:
        xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        qkvzs = [torch.randn((m, 16384), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        z3s = [q[:, 10240:].unflatten(1, (48, 128)) for q in qkvzs]
        z2s = [q[:, 10240:] for q in qkvzs]
        outs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]

        pdl_triton_us, _, _ = _bench_cuda_graph(
            lambda i: triton_w8a16.w8a16_gemv(
                gdn_gated_norm_pdl_d128(xs[i], z3s[i], nws[i], 1e-6),
                ws[i],
                ss[i],
                out=outs[i],
            ),
            n_copies,
            device=device,
        )
        b5_triton_us, _, _ = _bench_cuda_graph(
            lambda i: triton_w8a16.w8a16_gemv_norm_gated(
                xs[i], ws[i], ss[i], z2s[i], nws[i], 128, 1e-6, False, out=outs[i]
            ),
            n_copies,
            device=device,
        )
        b1_cuda_us, _, _ = _bench_cuda_graph(
            lambda i: rowwise_fp8_w8a16_gemv_gated_norm_k6144(
                xs[i], z3s[i], nws[i], 1e-6, ws[i], ss[i], out=outs[i], is_sigmoid=False
            ),
            n_copies,
            device=device,
        )
        bytes_moved = n * k + n * 4 + (2 * m * k + m * n) * 2
        gbps = bytes_moved / (b1_cuda_us * 1e-6) / 1e9
        print(
            f"  M={m:>2}: PDL_NORM+Triton={pdl_triton_us:6.2f} us | "
            f"Triton_B5_fused={b5_triton_us:6.2f} us | "
            f"CUDA_B1_fused={b1_cuda_us:6.2f} us ({gbps:4.0f} GB/s, {100*gbps/roof_gbps:4.1f}% roof) | "
            f"36L vs PDL+Triton={(b1_cuda_us - pdl_triton_us)*36:+6.1f} us, "
            f"vs B5={(b1_cuda_us - b5_triton_us)*36:+6.1f} us"
        )
        del xs, qkvzs, z3s, z2s, outs

    # 2) QSA_SIGMOID_OUT_FUSE: (2560, 6144) x 12L
    print("\n--- 2) QSA sigmoid-gate + o_proj (2560, 6144) x 12 layers ---")
    for m in fusion_rows:
        xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        qgs = [torch.randn((m, 2 * k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
        gates = [q[:, k:].unflatten(1, (24, 256)) for q in qgs]
        outs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]

        unfused_us, _, _ = _bench_cuda_graph(
            lambda i: triton_w8a16.w8a16_gemv(
                fused_sigmoid_mul(xs[i], gates[i], inplace=False), ws[i], ss[i], out=outs[i]
            ),
            n_copies,
            device=device,
        )
        fused_us, _, _ = _bench_cuda_graph(
            lambda i: rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144(xs[i], gates[i], ws[i], ss[i]),
            n_copies,
            device=device,
        )
        bytes_moved = n * k + n * 4 + (2 * m * k + m * n) * 2
        gbps = bytes_moved / (fused_us * 1e-6) / 1e9
        print(
            f"  M={m:>2}: fused_sigmoid_mul+Triton={unfused_us:6.2f} us | "
            f"CUDA_B1_fused={fused_us:6.2f} us ({gbps:4.0f} GB/s, {100*gbps/roof_gbps:4.1f}% roof) | "
            f"12L delta={(fused_us - unfused_us)*12:+6.1f} us"
        )
        del xs, qgs, gates, outs

    del ws, ss, nws
    gc.collect()
    torch.cuda.empty_cache()

    # 3) GDN_IN_PROJ_FOLD: (16384, 2560) FP8 + (96, 2560) BF16 x 36L
    print("\n--- 3) GDN in_proj_qkvz (16384, 2560) + in_proj_ba (96, 2560) x 36 layers ---")
    n_fp8, n_bf16, k_in = 16384, 96, 2560
    bytes_copy = n_fp8 * k_in + n_fp8 * 4 + n_bf16 * k_in * 2
    n_copies_in = _num_copies(bytes_copy, working_set_bytes, min_copies=16)
    w8s, s8s, wbs = [], [], []
    for i in range(n_copies_in):
        w, s = _make_rowwise_fp8(n_fp8, k_in, device, seed=900 + i)
        w8s.append(w)
        s8s.append(s)
        wbs.append((torch.randn((n_bf16, k_in), device=device) * 0.02).to(torch.bfloat16))

    for m in fusion_rows:
        xs = [torch.randn((m, k_in), dtype=torch.bfloat16, device=device) for _ in range(n_copies_in)]
        bs = [torch.empty((m, n_bf16 // 2), dtype=torch.bfloat16, device=device) for _ in range(n_copies_in)]
        as_ = [torch.empty((m, n_bf16 // 2), dtype=torch.bfloat16, device=device) for _ in range(n_copies_in)]

        def _unfused_in(i: int) -> None:
            triton_w8a16.w8a16_gemv(xs[i], w8s[i], s8s[i])
            bf16_gemv_sm120(xs[i], wbs[i])

        unfused_us, _, _ = _bench_cuda_graph(_unfused_in, n_copies_in, device=device)
        folded_us, _, _ = _bench_cuda_graph(
            lambda i: rowwise_fp8_w8a16_gemv_with_bf16_aux(xs[i], w8s[i], s8s[i], wbs[i]),
            n_copies_in,
            device=device,
        )
        split_us, _, _ = _bench_cuda_graph(
            lambda i: rowwise_fp8_w8a16_gemv_with_bf16_aux_split(
                xs[i], w8s[i], s8s[i], wbs[i], bs[i], as_[i]
            ),
            n_copies_in,
            device=device,
        )
        print(
            f"  M={m:>2}: Triton+bf16_gemv={unfused_us:6.2f} us | "
            f"CUDA_fold={folded_us:6.2f} us ({(folded_us - unfused_us)*36:+6.1f} us/36L) | "
            f"CUDA_fold_split={split_us:6.2f} us ({(split_us - unfused_us)*36:+6.1f} us/36L)"
        )
        del xs, bs, as_

    del w8s, s8s, wbs
    gc.collect()
    torch.cuda.empty_cache()


def bench_b6(
    device: torch.device,
    working_set_bytes: int,
) -> None:
    from sglang.kernels.ops.elementwise.hc_combine_apply_norm import (
        hc_combine_apply_norm_precomputed,
    )
    from sglang.kernels.ops.elementwise.hc_mix_sm120 import (
        hc_mix_cn_sm120_with_inject,
        hc_mix_sm120_with_inject,
    )
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import (
        prealloc_rowwise_fp8_gemv_scratch,
        rowwise_fp8_w8a16_gemv,
    )
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv_silu import rowwise_fp8_w8a16_gemv_silu
    from sglang.kernels.ops.gemm.sm120_online_fp8 import _SCALE_ATTR, quantize_rowwise_fp8
    from sglang.kernels.ops.moe.moe_colaunch_sm120 import moe_colaunch_rowwise_forward
    from sglang.kernels.ops.moe.moe_w4a16_gemv import (
        moe_w4a16_w13_silu_with_topk,
        moe_w4a16_w2_reduce_shared_gate,
    )
    from sglang.kernels.ops.moe.router_gemv_topk10 import router_gemv_only
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.quantization import w8a16_gemv as triton_w8a16

    triton_w8a16.prealloc(device)
    prealloc_rowwise_fp8_gemv_scratch(device)
    act = SiluAndMul()

    print("\n" + "=" * 116)
    print("[B6] HC_CN_MAX_M=4 (97 layers) & MOE_COLAUNCH_MAX_M=4 row-wise FP8 (48 layers) at M = 1, 2, 4")
    print("=" * 116)

    # 1) HC combine-norm + mix (97 layers)
    hc, hs, lowrank = 4, 2560, 320
    d = hc * hs
    hc_bytes = (lowrank * d + d * lowrank) + (hc * d + d) * 2
    n_hc = _num_copies(hc_bytes, working_set_bytes)
    w_downs, w_ups, injects, norm_ws = [], [], [], []
    for i in range(n_hc):
        gen = torch.Generator(device="cpu").manual_seed(2000 + i)
        qd, sd = quantize_rowwise_fp8((torch.randn((lowrank, d), generator=gen) * 0.02).to(torch.bfloat16).to(device))
        qu, su = quantize_rowwise_fp8((torch.randn((d, lowrank), generator=gen) * 0.05).to(torch.bfloat16).to(device))
        pd = torch.nn.Parameter(qd, requires_grad=False)
        pu = torch.nn.Parameter(qu, requires_grad=False)
        setattr(pd, _SCALE_ATTR, sd)
        setattr(pu, _SCALE_ATTR, su)
        w_downs.append(pd)
        w_ups.append(pu)
        injects.append((torch.randn((hc, d), generator=gen) * 0.02).to(torch.bfloat16).to(device))
        norm_ws.append((0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16).to(device))

    print("\n--- 1) HC combine-norm + mix (97 layers) ---")
    for m in (1, 2, 4):
        bouts = [torch.randn((m, hs), dtype=torch.bfloat16, device=device) for _ in range(n_hc)]
        resids = [torch.randn((m, d), dtype=torch.bfloat16, device=device) for _ in range(n_hc)]
        alphas = [torch.full((m, hc), 1.0, dtype=torch.float32, device=device) for _ in range(n_hc)]

        def _hc_unfused(i: int) -> None:
            _, out_n = hc_combine_apply_norm_precomputed(
                bouts[i], resids[i], alphas[i], norm_ws[i], 1e-6
            )
            hc_mix_sm120_with_inject(out_n, w_downs[i], w_ups[i], injects[i], hc, hs)

        def _hc_fused(i: int) -> None:
            hc_mix_cn_sm120_with_inject(
                bouts[i], resids[i], alphas[i], norm_ws[i], 1e-6, w_downs[i], w_ups[i], injects[i], hc, hs
            )

        unfused_us, _, _ = _bench_cuda_graph(_hc_unfused, n_hc, device=device)
        fused_us, _, _ = _bench_cuda_graph(_hc_fused, n_hc, device=device)
        print(
            f"  M={m}: unfused(combine_norm+hc_mix)={unfused_us:6.2f} us | "
            f"hc_mix_cn={fused_us:6.2f} us | speedup={unfused_us / fused_us:.2f}x | "
            f"97L delta={(fused_us - unfused_us) * 97:+6.1f} us"
        )
        del bouts, resids, alphas

    del w_downs, w_ups, injects, norm_ws
    gc.collect()
    torch.cuda.empty_cache()

    # 2) MoE co-launch row-wise FP8 vs unfused SM120 MoE (48 layers)
    print("\n--- 2) MoE block: unfused SM120 MoE vs moe_colaunch_rowwise (48 layers) ---")
    if str(_SM120_TEST_DIR) not in sys.path:
        sys.path.insert(0, str(_SM120_TEST_DIR))
    from sm120_kernel_utils import make_nvfp4_experts, marlin_nvfp4_moe_layer

    hidden, experts, topk, inter = 2560, 512, 10, 640
    # 2 NVFP4 expert tables (~840 MiB, > 6.5x L2) exercised across 48 rotating
    # layer slots (distinct router + shared expert + activations per slot -> ~1.2 GiB
    # total working set, defeating the 128 MiB L2 cache even at 10 active experts/token).
    n_tables = 2
    n_moe_slots = 48
    layers_moe = []
    for t in range(n_tables):
        gen = torch.Generator(device="cpu").manual_seed(3000 + t)
        w13, s13, g13 = make_nvfp4_experts(experts, 2 * inter, hidden, gen)
        w2, s2, g2 = make_nvfp4_experts(experts, hidden, inter, gen)
        layers_moe.append(marlin_nvfp4_moe_layer(w13, s13, g13, w2, s2, g2, reuse_input_storage=True))

    router_ws, gu_ws, gu_ss, dn_ws, dn_ss, gate_ws = [], [], [], [], [], []
    for i in range(n_moe_slots):
        gen = torch.Generator(device="cpu").manual_seed(3500 + i)
        router_ws.append((torch.randn((experts, hidden), generator=gen) * 0.02).to(torch.bfloat16).to(device))
        gu_w, gu_s = _make_rowwise_fp8(2 * inter, hidden, device, seed=4100 + i)
        dn_w, dn_s = _make_rowwise_fp8(hidden, inter, device, seed=4200 + i)
        gu_ws.append(gu_w)
        gu_ss.append(gu_s)
        dn_ws.append(dn_w)
        dn_ss.append(dn_s)
        gate_ws.append((torch.randn(hidden, generator=gen) * 0.02).to(torch.bfloat16).to(device))

    for m in (1, 2, 4):
        xs = [torch.randn((m, hidden), dtype=torch.bfloat16, device=device) for _ in range(n_moe_slots)]
        ids_buf = torch.empty((m, topk), dtype=torch.int32, device=device)
        wts_buf = torch.empty((m, topk), dtype=torch.float32, device=device)
        inter_buf = torch.empty((m, topk, inter), dtype=torch.bfloat16, device=device)
        sh_mid_buf = torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device)
        sh_act_buf = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
        sh_out_buf = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
        out_buf = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)

        def _moe_unfused_triton_sh(i: int) -> None:
            lyr = layers_moe[i % n_tables]
            logits = router_gemv_only(xs[i], router_ws[i])
            moe_w4a16_w13_silu_with_topk(
                xs[i], lyr.w13_weight, lyr.w13_weight_scale, lyr.w13_weight_scale_2,
                logits, ids_buf, wts_buf, inter_buf, renormalize=True,
            )
            sh_a = act(triton_w8a16.w8a16_gemv(xs[i], gu_ws[i], gu_ss[i], out=sh_mid_buf))
            triton_w8a16.w8a16_gemv(sh_a, dn_ws[i], dn_ss[i], out=sh_out_buf)
            moe_w4a16_w2_reduce_shared_gate(
                inter_buf, lyr.w2_weight, lyr.w2_weight_scale, lyr.w2_weight_scale_2,
                ids_buf, wts_buf, sh_out_buf, xs[i], gate_ws[i], out_buf,
            )

        def _moe_unfused_b3_sh(i: int) -> None:
            lyr = layers_moe[i % n_tables]
            logits = router_gemv_only(xs[i], router_ws[i])
            moe_w4a16_w13_silu_with_topk(
                xs[i], lyr.w13_weight, lyr.w13_weight_scale, lyr.w13_weight_scale_2,
                logits, ids_buf, wts_buf, inter_buf, renormalize=True,
            )
            rowwise_fp8_w8a16_gemv_silu(xs[i], gu_ws[i], gu_ss[i], out=sh_act_buf)
            rowwise_fp8_w8a16_gemv(sh_act_buf, dn_ws[i], dn_ss[i], out=sh_out_buf, mode=0)
            moe_w4a16_w2_reduce_shared_gate(
                inter_buf, lyr.w2_weight, lyr.w2_weight_scale, lyr.w2_weight_scale_2,
                ids_buf, wts_buf, sh_out_buf, xs[i], gate_ws[i], out_buf,
            )

        def _moe_colaunch(i: int) -> None:
            lyr = layers_moe[i % n_tables]
            moe_colaunch_rowwise_forward(
                xs[i], router_ws[i], gu_ws[i], gu_ss[i], dn_ws[i], dn_ss[i], gate_ws[i],
                lyr.w13_weight, lyr.w13_weight_scale, lyr.w13_weight_scale_2,
                lyr.w2_weight, lyr.w2_weight_scale, lyr.w2_weight_scale_2, renormalize=True,
            )

        u_triton_us, _, _ = _bench_cuda_graph(_moe_unfused_triton_sh, n_moe_slots, device=device)
        u_b3_us, _, _ = _bench_cuda_graph(_moe_unfused_b3_sh, n_moe_slots, device=device)
        co_us, _, _ = _bench_cuda_graph(_moe_colaunch, n_moe_slots, device=device)
        print(
            f"  M={m}: unfused(Triton sh)={u_triton_us:6.2f} us | "
            f"unfused(B3+CUDA sh)={u_b3_us:6.2f} us ({(u_b3_us - u_triton_us)*48:+6.1f} us/48L) | "
            f"colaunch_rowwise={co_us:6.2f} us ({(co_us - u_triton_us)*48:+6.1f} us/48L)"
        )
        del xs, ids_buf, wts_buf, inter_buf, sh_mid_buf, sh_act_buf, sh_out_buf, out_buf

    del layers_moe, router_ws, gu_ws, gu_ss, dn_ws, dn_ss, gate_ws
    gc.collect()
    torch.cuda.empty_cache()


def bench_hc_tc(
    device: torch.device,
    working_set_bytes: int,
    roof_gbps: float,
) -> None:
    from sglang.kernels.ops.elementwise.hc_cn_down_up_tc_sm120 import (
        hc_cn_down_up_tc_with_inject,
        hc_mix_tc_with_inject,
        prealloc_hc_tc_scratch,
    )
    from sglang.kernels.ops.elementwise.hc_combine_apply_norm import (
        hc_combine_apply_norm,
        hc_combine_apply_norm_precomputed,
    )
    from sglang.kernels.ops.elementwise import hc_mix_sm120 as hcm
    from sglang.kernels.ops.gemm.sm120_online_fp8 import _SCALE_ATTR, quantize_rowwise_fp8
    from sglang.srt.layers.hc_mix_triton import fused_hc_mix

    prealloc_hc_tc_scratch(device)

    hc, hs, lowrank, layers = 4, 2560, 320, 97
    d = hc * hs
    # Weight footprint per layer: w_down + w_up + scales + inject_weight + norm_weight
    w_bytes = (lowrank * d + d * lowrank) + (lowrank + d) * 4 + (hc * d + d) * 2
    n_hc = _num_copies(w_bytes, working_set_bytes)

    w_downs, w_ups, injects, norm_ws = [], [], [], []
    for i in range(n_hc):
        gen = torch.Generator(device="cpu").manual_seed(6000 + i)
        qd, sd = quantize_rowwise_fp8(
            (torch.randn((lowrank, d), generator=gen) * 0.02).to(torch.bfloat16).to(device)
        )
        qu, su = quantize_rowwise_fp8(
            (torch.randn((d, lowrank), generator=gen) * 0.05).to(torch.bfloat16).to(device)
        )
        pd = torch.nn.Parameter(qd, requires_grad=False)
        pu = torch.nn.Parameter(qu, requires_grad=False)
        setattr(pd, _SCALE_ATTR, sd)
        setattr(pu, _SCALE_ATTR, su)
        w_downs.append(pd)
        w_ups.append(pu)
        injects.append((torch.randn((hc, d), generator=gen) * 0.02).to(torch.bfloat16).to(device))
        norm_ws.append((0.1 * torch.randn(d, generator=gen)).to(torch.bfloat16).to(device))

    print("\n" + "=" * 124)
    print(
        f"[HC_TC] Persistent Tensor-Core HC (`hc_cn_down_up_tc` & `hc_mix_tc`) vs 3-kernel CUDA / Triton "
        f"(97 calls/rd, {n_hc} rotating copies = {n_hc * w_bytes / (1024**2):.0f} MiB)"
    )
    print("=" * 124)
    hdr = (
        f"{'M':>3} | {'3-kern/Triton us':>16} {'97L us':>8} | "
        f"{'TC fused us':>11} {'GB/s':>7} {'%roof':>6} {'97L us':>8} | "
        f"{'speedup':>8} {'97L delta':>11} | {'TC mix-only us':>14}"
    )
    print(hdr)
    print("-" * len(hdr))

    for m in (2, 4, 8, 16):
        bouts = [torch.randn((m, hs), dtype=torch.bfloat16, device=device) for _ in range(n_hc)]
        resids = [torch.randn((m, d), dtype=torch.bfloat16, device=device) for _ in range(n_hc)]
        normeds = [torch.randn((m, d), dtype=torch.bfloat16, device=device) for _ in range(n_hc)]
        alphas = [torch.full((m, hc), 1.0, dtype=torch.float32, device=device) for _ in range(n_hc)]

        if m <= 8:
            def _baseline(i: int) -> None:
                _, out_n = hc_combine_apply_norm_precomputed(
                    bouts[i], resids[i], alphas[i], norm_ws[i], 1e-6
                )
                hcm.hc_mix_sm120_with_inject(out_n, w_downs[i], w_ups[i], injects[i], hc, hs)
        else:
            # At M = 16, current production falls back to hc_combine_apply_norm (with hc_cn_gate)
            # + Triton fused_hc_mix because hc_mix_sm120 caps at M <= 8.
            def _baseline(i: int) -> None:
                _, out_n = hc_combine_apply_norm(
                    bouts[i], resids[i], normeds[i], injects[i], norm_ws[i], 1e-6
                )
                fused_hc_mix(out_n, w_downs[i], w_ups[i], hc, hs)

        def _tc_fused(i: int) -> None:
            hc_cn_down_up_tc_with_inject(
                bouts[i], resids[i], alphas[i], norm_ws[i], 1e-6,
                w_downs[i], w_ups[i], injects[i], hc, hs,
            )

        def _tc_mix_only(i: int) -> None:
            hc_mix_tc_with_inject(normeds[i], w_downs[i], w_ups[i], injects[i], hc, hs)

        base_us, _, _ = _bench_cuda_graph(_baseline, n_hc, device=device)
        tc_us, _, _ = _bench_cuda_graph(_tc_fused, n_hc, device=device)
        mix_us, _, _ = _bench_cuda_graph(_tc_mix_only, n_hc, device=device)

        bytes_moved = w_bytes + (m * (hs + d + d + d + hs)) * 2 + m * hc * 8
        gbps = bytes_moved / (tc_us * 1e-6) / 1e9
        pct_roof = 100.0 * gbps / roof_gbps if roof_gbps > 0 else 0.0
        print(
            f"{m:>3} | {base_us:>16.2f} {base_us * layers:>8.1f} | "
            f"{tc_us:>11.2f} {gbps:>7.0f} {pct_roof:>5.1f}% {tc_us * layers:>8.1f} | "
            f"{base_us / tc_us:>7.2f}x {(tc_us - base_us) * layers:+8.1f} us | {mix_us:>14.2f}"
        )
        del bouts, resids, normeds, alphas

    del w_downs, w_ups, injects, norm_ws
    gc.collect()
    torch.cuda.empty_cache()


def bench_tc_out_fuse(
    device: torch.device,
    rows: list[int],
    working_set_bytes: int,
    roof_gbps: float,
) -> None:
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from sglang.kernels.ops.gemm.mxfp8_w8a16_gemv import gdn_gated_norm_pdl_d128
    from sglang.kernels.ops.gemm.rowwise_fp8_out_fuse_tc import (
        prealloc_rowwise_fp8_out_fuse_tc_scratch,
        rowwise_fp8_gdn_norm_out_tc,
        rowwise_fp8_qsa_sigmoid_out_tc,
    )
    from sglang.srt.layers.quantization import w8a16_gemv as triton_w8a16

    triton_w8a16.prealloc(device)
    prealloc_rowwise_fp8_out_fuse_tc_scratch(device)
    tc_rows = [m for m in rows if 2 <= m <= 16] or [4, 8, 16]

    print("\n" + "=" * 120)
    print(
        "[SC-GDNQSA] Triton TUNED_M16 table fix & Unified TC GDN/QSA out_proj fusion "
        "(SPLIT_K=6/8) vs baselines"
    )
    print("=" * 120)

    # 1) Triton SGLANG_SM120_TRITON_W8A16_TUNED_M16 A/B on (640, 2560) and (1280, 2560)
    print("\n--- 1) Triton SGLANG_SM120_TRITON_W8A16_TUNED_M16 (plain GEMV shapes) ---")
    prev_tuned = os.environ.get("SGLANG_SM120_TRITON_W8A16_TUNED_M16")
    try:
        for label, n, k, layers in (
            ("qsa_indexer", 640, 2560, 12),
            ("shared_gate_up", 1280, 2560, 48),
        ):
            n_copies = _num_copies(n * k + n * 4, working_set_bytes)
            ws, ss = [], []
            for i in range(n_copies):
                w, s = _make_rowwise_fp8(n, k, device, seed=5100 + n + i)
                ws.append(w)
                ss.append(s)

            for m in tc_rows:
                xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
                outs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
                bytes_moved = n * k + n * 4 + (m * k + m * n) * 2

                os.environ["SGLANG_SM120_TRITON_W8A16_TUNED_M16"] = "0"
                base_us, _, _ = _bench_cuda_graph(
                    lambda i: triton_w8a16.w8a16_gemv(xs[i], ws[i], ss[i], out=outs[i]),
                    n_copies,
                    device=device,
                )
                os.environ["SGLANG_SM120_TRITON_W8A16_TUNED_M16"] = "1"
                tuned_us, _, _ = _bench_cuda_graph(
                    lambda i: triton_w8a16.w8a16_gemv(xs[i], ws[i], ss[i], out=outs[i]),
                    n_copies,
                    device=device,
                )
                base_gbps = bytes_moved / (base_us * 1e-6) / 1e9
                tuned_gbps = bytes_moved / (tuned_us * 1e-6) / 1e9
                print(
                    f"  {label:<15} ({n},{k}) M={m:>2}: "
                    f"Triton_off={base_us:6.2f} us ({base_gbps:4.0f} GB/s) | "
                    f"TUNED_M16={tuned_us:6.2f} us ({tuned_gbps:4.0f} GB/s, {100*tuned_gbps/roof_gbps:4.1f}% roof) | "
                    f"{base_us / tuned_us:.2f}x | {layers}L delta={(tuned_us - base_us) * layers:+6.1f} us"
                )
                del xs, outs

            del ws, ss
            gc.collect()
            torch.cuda.empty_cache()

        # 2) Unified TC GDN_NORM_OUT (2560, 6144) x 36L vs PDL+Triton & Triton B5 (off/on)
        n, k = 2560, 6144
        n_copies = _num_copies(n * k + n * 4, working_set_bytes)
        ws, ss, nws = [], [], []
        for i in range(n_copies):
            w, s = _make_rowwise_fp8(n, k, device, seed=5500 + i)
            ws.append(w)
            ss.append(s)
            nws.append((1.0 + 0.1 * torch.randn(128, device=device)).to(torch.bfloat16))

        print("\n--- 2) GDN gated-RMSNorm + out_proj (2560, 6144) x 36 layers ---")
        for m in tc_rows:
            xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            qkvzs = [torch.randn((m, 16384), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            z3s = [q[:, 10240:].unflatten(1, (48, 128)) for q in qkvzs]
            z2s = [q[:, 10240:] for q in qkvzs]
            outs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            bytes_moved = n * k + n * 4 + (2 * m * k + m * n) * 2

            os.environ["SGLANG_SM120_TRITON_W8A16_TUNED_M16"] = "0"
            pdl_triton_us, _, _ = _bench_cuda_graph(
                lambda i: triton_w8a16.w8a16_gemv(
                    gdn_gated_norm_pdl_d128(xs[i], z3s[i], nws[i], 1e-6),
                    ws[i],
                    ss[i],
                    out=outs[i],
                ),
                n_copies,
                device=device,
            )
            b5_off_us, _, _ = _bench_cuda_graph(
                lambda i: triton_w8a16.w8a16_gemv_norm_gated(
                    xs[i], ws[i], ss[i], z2s[i], nws[i], 128, 1e-6, False, out=outs[i]
                ),
                n_copies,
                device=device,
            )
            os.environ["SGLANG_SM120_TRITON_W8A16_TUNED_M16"] = "1"
            b5_tuned_us, _, _ = _bench_cuda_graph(
                lambda i: triton_w8a16.w8a16_gemv_norm_gated(
                    xs[i], ws[i], ss[i], z2s[i], nws[i], 128, 1e-6, False, out=outs[i]
                ),
                n_copies,
                device=device,
            )
            tc6_us, _, _ = _bench_cuda_graph(
                lambda i: rowwise_fp8_gdn_norm_out_tc(
                    xs[i], z3s[i], nws[i], 1e-6, ws[i], ss[i], out=outs[i], is_sigmoid=False, split_k=6
                ),
                n_copies,
                device=device,
            )
            tc8_us, _, _ = _bench_cuda_graph(
                lambda i: rowwise_fp8_gdn_norm_out_tc(
                    xs[i], z3s[i], nws[i], 1e-6, ws[i], ss[i], out=outs[i], is_sigmoid=False, split_k=8
                ),
                n_copies,
                device=device,
            )
            best_tc = min(tc6_us, tc8_us)
            gbps = bytes_moved / (best_tc * 1e-6) / 1e9
            print(
                f"  M={m:>2}: PDL+Triton={pdl_triton_us:6.2f} us | "
                f"B5_off={b5_off_us:6.2f} us | B5_tuned={b5_tuned_us:6.2f} us | "
                f"TC_sk6={tc6_us:6.2f} us | TC_sk8={tc8_us:6.2f} us "
                f"(best {gbps:4.0f} GB/s, {100*gbps/roof_gbps:4.1f}% roof) | "
                f"36L vs PDL+Tr={(best_tc - pdl_triton_us)*36:+6.1f} us, "
                f"vs B5_off={(best_tc - b5_off_us)*36:+6.1f} us"
            )
            del xs, qkvzs, z3s, z2s, outs

        # 3) Unified TC QSA_SIGMOID_OUT (2560, 6144) x 12L vs fused_sigmoid_mul + Triton
        print("\n--- 3) QSA sigmoid-gate + o_proj (2560, 6144) x 12 layers ---")
        os.environ["SGLANG_SM120_TRITON_W8A16_TUNED_M16"] = "0"
        for m in tc_rows:
            xs = [torch.randn((m, k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            qgs = [torch.randn((m, 2 * k), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            gates = [q.view(m, 24, 512)[:, :, 256:] for q in qgs]
            outs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]
            bytes_moved = n * k + n * 4 + (2 * m * k + m * n) * 2

            unfused_us, _, _ = _bench_cuda_graph(
                lambda i: triton_w8a16.w8a16_gemv(
                    fused_sigmoid_mul(xs[i], gates[i], inplace=False), ws[i], ss[i], out=outs[i]
                ),
                n_copies,
                device=device,
            )
            tc6_us, _, _ = _bench_cuda_graph(
                lambda i: rowwise_fp8_qsa_sigmoid_out_tc(
                    xs[i], gates[i], ws[i], ss[i], out=outs[i], split_k=6
                ),
                n_copies,
                device=device,
            )
            tc8_us, _, _ = _bench_cuda_graph(
                lambda i: rowwise_fp8_qsa_sigmoid_out_tc(
                    xs[i], gates[i], ws[i], ss[i], out=outs[i], split_k=8
                ),
                n_copies,
                device=device,
            )
            best_tc = min(tc6_us, tc8_us)
            gbps = bytes_moved / (best_tc * 1e-6) / 1e9
            print(
                f"  M={m:>2}: sigmoid_mul+Triton={unfused_us:6.2f} us | "
                f"TC_sk6={tc6_us:6.2f} us | TC_sk8={tc8_us:6.2f} us "
                f"(best {gbps:4.0f} GB/s, {100*gbps/roof_gbps:4.1f}% roof) | "
                f"12L delta={(best_tc - unfused_us)*12:+6.1f} us"
            )
            del xs, qgs, gates, outs

        del ws, ss, nws
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        if prev_tuned is None:
            os.environ.pop("SGLANG_SM120_TRITON_W8A16_TUNED_M16", None)
        else:
            os.environ["SGLANG_SM120_TRITON_W8A16_TUNED_M16"] = prev_tuned


def main() -> None:
    parser = argparse.ArgumentParser(description="Group B SM120 kernel microbenchmark suite")
    parser.add_argument(
        "--section",
        choices=["all", "roof", "gemv", "b3", "fusions", "b6", "hc_tc", "tc_out_fuse"],
        default="all",
        help="Benchmark section to run (default: all)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16],
        help="Batch sizes M to benchmark for GEMV & B3 (default: 1 4 8 16)",
    )
    parser.add_argument(
        "--working-set-mib",
        type=int,
        default=512,
        help="Minimum rotating working set in MiB (>= 4x L2; default: 512)",
    )
    parser.add_argument(
        "--include-lm-head",
        action="store_true",
        help="Also benchmark draft (65536, 2560) and target (248320, 2560) lm_head shapes",
    )
    parser.add_argument(
        "--sweep-modes",
        action="store_true",
        help="Sweep all valid CUDA rowwise_fp8_w8a16_gemv modes per shape",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    l2_mib = getattr(props, "L2_cache_size", 0) / (1024**2)
    ws_bytes = max(args.working_set_mib * 1024 * 1024, int(4 * getattr(props, "L2_cache_size", 0)))

    print(
        f"GPU: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs, "
        f"L2={l2_mib:.0f} MiB) | working_set >= {ws_bytes / (1024**2):.0f} MiB"
    )
    _spin_up_gpu(device)
    clk = _sm_clock_mhz()
    if clk is not None:
        print(f"SM clock after spin-up: {clk} MHz")

    roof_gbps = bench_d2d_roof(device, ws_bytes)
    if args.section in ("all", "gemv"):
        bench_gemv(
            device,
            args.rows,
            ws_bytes,
            roof_gbps,
            include_lm_head=args.include_lm_head,
            sweep_modes=args.sweep_modes,
        )
    if args.section in ("all", "b3"):
        bench_b3_silu(device, args.rows, ws_bytes, roof_gbps)
    if args.section in ("all", "fusions"):
        bench_fusions(device, args.rows, ws_bytes, roof_gbps)
    if args.section in ("all", "b6"):
        bench_b6(device, ws_bytes)
    if args.section in ("all", "hc_tc"):
        bench_hc_tc(device, ws_bytes, roof_gbps)
    if args.section in ("all", "tc_out_fuse"):
        bench_tc_out_fuse(device, args.rows, ws_bytes, roof_gbps)


if __name__ == "__main__":
    main()
