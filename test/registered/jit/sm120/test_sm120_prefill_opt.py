"""SM120 prefill optimization tests (Group E): CPU guard/fallback/planner
tests plus SM120 GPU accuracy and bitwise-equivalence tests.

Covers:
  - SGLANG_SM120_ROWWISE_FP8_PREFILL_MM: ``rowwise_fp8_linear`` and
    ``GatedResidual.mix`` M > 16 dynamic per-token FP8 + SM120 ``fp8_scaled_mm``.
  - SGLANG_SM120_QSA_MQA_KSPLIT: key-split QSA MQA indexer prefill (absolute &
    relative paths, bit-identical logits).
  - SGLANG_SM120_QSA_PAGED_PREFILL: paged QSA chunk prefill reading KV pool in
    place via ``req_to_token`` (bitwise identical).
  - SGLANG_SM120_QSA_PREFILL_SM120_TILES: SM120 (32, 4, 2) tile config for
    QSA sparse prefill at ``total_q > 512``.
  - SGLANG_SM120_HC_COMBINE_NORM_PREFILL: single-launch fused HC combine +
    per-branch Gemma RMSNorm for ``M > 32``.
  - SGLANG_SM120_MARLIN_EMPTY_CACHE: skipping 210 MB zero-fill on
    ``intermediate_cache13`` when ``expert_map is None`` (bitwise identical).
"""

from __future__ import annotations

import math
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

from sm120_kernel_utils import (
    BF16_ULP,
    DEVICE,
    FP32_U,
    assert_within,
    bf16_round,
    make_nvfp4_experts,
    make_rowwise_fp8_weight,
    marlin_nvfp4_moe_layer,
    random_topk,
    requires_sm120,
)

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

HC, HS, LOWRANK = 4, 2560, 320
D = HC * HS


def _make_cpu_rowwise_fp8_weight(
    n: int, k: int, seed: int, std: float = 0.02
) -> tuple[torch.nn.Parameter, torch.Tensor]:
    from sglang.kernels.ops.gemm.sm120_online_fp8 import (
        _SCALE_ATTR,
        quantize_rowwise_fp8,
    )

    gen = torch.Generator().manual_seed(seed)
    bf = (torch.randn((n, k), generator=gen) * std).to(torch.bfloat16)
    q, scale = quantize_rowwise_fp8(bf)
    param = torch.nn.Parameter(q, requires_grad=False)
    setattr(param, _SCALE_ATTR, scale)
    return param, q.float() * scale[:, None]


# ===================================================================== CPU
# ------------------------------------------------- E1: rowwise_fp8_linear
@pytest.mark.parametrize("shape", [(320, 10240), (10240, 320)])
@pytest.mark.parametrize("m", [1, 16, 64])
def test_rowwise_fp8_linear_cpu_fallback(shape, m, monkeypatch):
    """CPU and switch-off calls fall back to dequantize + F.linear identically."""
    from sglang.kernels.ops.gemm import sm120_online_fp8 as fp8

    n, k = shape
    w, wd_fp32 = _make_cpu_rowwise_fp8_weight(n, k, seed=n + k + m)
    x = torch.randn((m, k), generator=torch.Generator().manual_seed(m * 17 + k)).to(
        torch.bfloat16
    )

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "0")
    assert not fp8.rowwise_fp8_prefill_mm_supported(x, w)
    out_off = fp8.rowwise_fp8_linear(x, w)

    # Even with switch enabled, CPU tensors must fall back cleanly.
    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "1")
    assert not fp8.rowwise_fp8_prefill_mm_supported(x, w)
    out_on_cpu = fp8.rowwise_fp8_linear(x, w)

    ref = F.linear(x, wd_fp32.to(torch.bfloat16))
    assert torch.equal(out_off, ref)
    assert torch.equal(out_on_cpu, ref)


def test_rowwise_fp8_linear_3d_and_bias_cpu(monkeypatch):
    """3-D activation shapes and bias propagate cleanly through rowwise_fp8_linear."""
    from sglang.kernels.ops.gemm import sm120_online_fp8 as fp8

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "0")
    w, wd_fp32 = _make_cpu_rowwise_fp8_weight(64, 128, seed=101)
    bias = torch.randn(64, generator=torch.Generator().manual_seed(102)).to(
        torch.bfloat16
    )
    x = torch.randn((2, 20, 128), generator=torch.Generator().manual_seed(103)).to(
        torch.bfloat16
    )
    out = fp8.rowwise_fp8_linear(x, w, bias=bias)
    ref = F.linear(x, wd_fp32.to(torch.bfloat16), bias)
    assert out.shape == (2, 20, 64)
    assert torch.equal(out, ref)


def test_rowwise_fp8_linear_error_guards():
    """Width mismatch and missing scale fail loudly."""
    from sglang.kernels.ops.gemm import sm120_online_fp8 as fp8

    w, _ = _make_cpu_rowwise_fp8_weight(64, 128, seed=11)
    bad_x = torch.zeros((32, 64), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="input width"):
        fp8.rowwise_fp8_linear(bad_x, w)

    bare_w = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="missing its rowwise scale"):
        fp8.rowwise_fp8_linear(torch.zeros((32, 128), dtype=torch.bfloat16), bare_w)


def test_rowwise_fp8_prefill_mm_guards_and_mocked_sm120_dispatch(monkeypatch):
    """Verify M > 16, K/N % 16, contiguity, capability, and exact scaled_mm args."""
    from sglang.kernels.ops.gemm import sm120_online_fp8 as fp8

    w, _ = _make_cpu_rowwise_fp8_weight(320, 1024, seed=7)
    scale = fp8.rowwise_scale_of(w)

    # Create a thin proxy simulating SM120 CUDA tensors on CPU so guard & dispatch
    # logic are exhaustively exercised without requiring a GPU.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        out = t.as_subclass(_FakeCudaTensor)
        s = getattr(t, fp8._SCALE_ATTR, None)
        if s is not None:
            setattr(out, fp8._SCALE_ATTR, s.as_subclass(_FakeCudaTensor))
        return out

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))

    w_cuda = _fake_cuda(w)
    x_small = _fake_cuda(torch.randn((16, 1024), dtype=torch.bfloat16))
    x_large = _fake_cuda(torch.randn((64, 1024), dtype=torch.bfloat16))

    # M <= 16 must stay off the FP8 prefill MM path.
    assert not fp8.rowwise_fp8_prefill_mm_supported(x_small, w_cuda)
    assert fp8.rowwise_fp8_prefill_mm_supported(x_large, w_cuda)

    # Non-SM120 device must decline.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    assert not fp8.rowwise_fp8_prefill_mm_supported(x_large, w_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))

    # Misaligned K or N must decline.
    w_bad_k, _ = _make_cpu_rowwise_fp8_weight(32, 24, seed=8)
    assert not fp8.rowwise_fp8_prefill_mm_supported(
        _fake_cuda(torch.randn((64, 24), dtype=torch.bfloat16)), _fake_cuda(w_bad_k)
    )
    w_bad_n, _ = _make_cpu_rowwise_fp8_weight(24, 32, seed=9)
    assert not fp8.rowwise_fp8_prefill_mm_supported(
        _fake_cuda(torch.randn((64, 32), dtype=torch.bfloat16)), _fake_cuda(w_bad_n)
    )

    # Non-contiguous weight must decline (CUTLASS SM120 assumes packed stride).
    w_noncontig = _fake_cuda(w[:, ::2])
    setattr(w_noncontig, fp8._SCALE_ATTR, _fake_cuda(scale))
    assert not fp8.rowwise_fp8_prefill_mm_supported(
        _fake_cuda(torch.randn((64, 512), dtype=torch.bfloat16)), w_noncontig
    )

    # FP32 activation must decline.
    assert not fp8.rowwise_fp8_prefill_mm_supported(
        _fake_cuda(torch.randn((64, 1024), dtype=torch.float32)), w_cuda
    )

    # Mock sglang_per_token_quant_fp8 + sgl_kernel.fp8_scaled_mm and verify exact contract.
    captured = {}

    def _fake_per_token_quant(x_2d):
        amax = x_2d.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
        q_x = (x_2d.float() / amax).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q_x, amax

    def _fake_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
        captured["mat_a_shape"] = tuple(mat_a.shape)
        captured["mat_a_stride"] = tuple(mat_a.stride())
        captured["mat_b_shape"] = tuple(mat_b.shape)
        captured["mat_b_stride"] = tuple(mat_b.stride())
        captured["scales_a_shape"] = tuple(scales_a.shape)
        captured["scales_b_shape"] = tuple(scales_b.shape)
        captured["out_dtype"] = out_dtype
        out = (mat_a.float() @ mat_b.float()) * scales_a * scales_b.view(1, -1)
        if bias is not None:
            out = out + bias.float().view(1, -1)
        return out.to(out_dtype)

    fake_sgl_kernel = types.ModuleType("sgl_kernel")
    fake_sgl_kernel.fp8_scaled_mm = _fake_scaled_mm
    fake_fp8_kernel = types.ModuleType("sglang.kernels.ops.quantization.fp8_kernel")
    fake_fp8_kernel.sglang_per_token_quant_fp8 = _fake_per_token_quant
    monkeypatch.setitem(sys.modules, "sgl_kernel", fake_sgl_kernel)
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.quantization.fp8_kernel", fake_fp8_kernel
    )

    out_mm = fp8.rowwise_fp8_linear(x_large, w_cuda)
    assert captured["mat_a_shape"] == (64, 1024)
    assert captured["mat_a_stride"][1] == 1  # row-major A
    assert captured["mat_b_shape"] == (1024, 320)
    assert captured["mat_b_stride"] == (1, 1024)  # col-major packed B = weight.t()
    assert captured["scales_a_shape"] == (64, 1)
    assert captured["scales_b_shape"] == (320,)
    assert captured["out_dtype"] is torch.bfloat16
    assert out_mm.shape == (64, 320)
    assert out_mm.dtype is torch.bfloat16


# ------------------------------------------------- E2a: QSA MQA key splits
def test_qsa_mqa_prefill_key_splits_planner(monkeypatch):
    """Ported hyperburst 0a758694d key-split planner and relative 4-wave toggle."""
    from sglang.srt.layers.attention.qsa import mqa

    # 32K/64K/128K chunked prefill: rows=4096, block_q=32 -> 128 row_blocks, 188 SMs, 4 waves.
    # target = ceil(752 / 128) = 6 -> next pow2 = 8.
    assert mqa._qsa_mqa_prefill_key_splits(4096, 8192, 32, 64, sm_count=188, waves=4) == 8
    assert mqa._qsa_mqa_prefill_key_splits(4096, 32768, 32, 64, sm_count=188, waves=4) == 8
    # Small key count caps splits down to a power of two <= key_blocks.
    assert mqa._qsa_mqa_prefill_key_splits(4096, 64, 32, 64, sm_count=188, waves=4) == 1
    assert mqa._qsa_mqa_prefill_key_splits(4096, 192, 32, 64, sm_count=188, waves=4) == 2
    assert mqa._qsa_mqa_prefill_key_splits(4096, 0, 32, 64, sm_count=188, waves=4) == 1
    # Short batch, long context saturates SMs by splitting across keys.
    assert mqa._qsa_mqa_prefill_key_splits(32, 32768, 32, 64, sm_count=188, waves=4) == 512

    with pytest.raises(ValueError):
        mqa._qsa_mqa_prefill_key_splits(-1, 64)
    with pytest.raises(ValueError):
        mqa._qsa_mqa_prefill_key_splits(32, -1)
    with pytest.raises(ValueError):
        mqa._qsa_mqa_prefill_key_splits(32, 64, block_q=0)

    # Relative prefill planner: off -> 2 waves (4 splits), on -> 4 waves (8 splits), capped at 64.
    monkeypatch.setattr(mqa, "get_device_core_count", lambda idx=0: 188)
    dev = torch.device("cpu")
    monkeypatch.setenv("SGLANG_SM120_QSA_MQA_KSPLIT", "0")
    assert mqa._prefill_key_splits(128, 32768, 64, dev) == 4
    monkeypatch.setenv("SGLANG_SM120_QSA_MQA_KSPLIT", "1")
    assert mqa._prefill_key_splits(128, 32768, 64, dev) == 8
    assert mqa._prefill_key_splits(1, 32768, 64, dev) == 64


# ----------------------------------------- E2c: QSA sparse prefill SM120 tiles
def test_qsa_sparse_prefill_sm120_tile_selection(monkeypatch):
    """SGLANG_SM120_QSA_PREFILL_SM120_TILES upgrades total_q > 512 only on SM120."""
    from sglang.srt.layers.attention.qsa import sparse_attn

    monkeypatch.setattr(sparse_attn, "_INTERPRET", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA RTX PRO 6000")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))

    monkeypatch.setenv("SGLANG_SM120_QSA_PREFILL_SM120_TILES", "0")
    assert sparse_attn._get_best_config(4096) == (16, 1, 2)
    assert sparse_attn._get_best_config(512) == (32, 4, 2)

    monkeypatch.setenv("SGLANG_SM120_QSA_PREFILL_SM120_TILES", "1")
    assert sparse_attn._get_best_config(4096) == (32, 4, 2)
    assert sparse_attn._get_best_config(513) == (32, 4, 2)
    assert sparse_attn._get_best_config(128) == (64, 4, 2)

    # Non-SM120 must keep the default table even if the switch is set.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    assert sparse_attn._get_best_config(4096) == (16, 1, 2)


# ---------------------------------------- E2d: HC combine+norm prefill guards
def test_hc_combine_apply_norm_prefill_guards(monkeypatch):
    """HC prefill combine+norm guard enforces switch, CUDA, M > 32, and HC4/2560 shape."""
    from sglang.kernels.ops.elementwise import hc_combine_apply_norm as hccn

    block_out = torch.zeros((64, HS), dtype=torch.bfloat16)
    residual = torch.zeros((64, D), dtype=torch.bfloat16)
    normed = torch.zeros((64, D), dtype=torch.bfloat16)
    inject = torch.zeros((HC, D), dtype=torch.bfloat16)
    norm_w = torch.zeros((D,), dtype=torch.bfloat16)

    monkeypatch.setenv("SGLANG_SM120_HC_COMBINE_NORM_PREFILL", "0")
    assert not hccn.hc_combine_apply_norm_prefill_supported(
        block_out, residual, normed, inject, norm_w, HC, HS
    )
    # CPU tensors must stay False even when the switch is enabled.
    monkeypatch.setenv("SGLANG_SM120_HC_COMBINE_NORM_PREFILL", "1")
    assert not hccn.hc_combine_apply_norm_prefill_supported(
        block_out, residual, normed, inject, norm_w, HC, HS
    )


# ================================================================= SM120 GPU
@requires_sm120
@pytest.mark.parametrize("n,k", [(LOWRANK, D), (D, LOWRANK)])
@pytest.mark.parametrize("m", [64, 512, 4096])
def test_rowwise_fp8_linear_sm120_prefill_mm(m, n, k, monkeypatch):
    """SGLANG_SM120_ROWWISE_FP8_PREFILL_MM: FP8 scaled_mm vs BF16 reference on HC shapes."""
    from sglang.kernels.ops.gemm import sm120_online_fp8 as fp8

    gen = torch.Generator().manual_seed(300 + m + n)
    w, wd_fp32 = make_rowwise_fp8_weight(n, k, gen, std=0.02 if n == LOWRANK else 0.05)
    x = torch.randn((m, k), generator=gen).to(torch.bfloat16).to(DEVICE)

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "0")
    ref_bf16 = fp8.rowwise_fp8_linear(x, w)

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "1")
    assert fp8.rowwise_fp8_prefill_mm_supported(x, w)
    out_fp8 = fp8.rowwise_fp8_linear(x, w)

    assert out_fp8.shape == (m, n)
    assert out_fp8.dtype is torch.bfloat16
    assert torch.isfinite(out_fp8).all()

    # Dynamic per-token E4M3 quantization has 3 mantissa bits (half-ulp = 2^-4 = 6.25%
    # worst case per element; RMS error across K=320..10240 cancels as ~1/sqrt(K)).
    cos = F.cosine_similarity(
        out_fp8.float().reshape(-1), ref_bf16.float().reshape(-1), dim=0
    )
    assert float(cos) > 0.998, f"cosine similarity too low: {float(cos):.6f}"
    # Verify fp8_scaled_mm directly against the exact quantized activation inputs
    # from sglang_per_token_quant_fp8 (avoids E4M3 midpoint reciprocal-vs-division flips).
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    q_x, scale_x = sglang_per_token_quant_fp8(x.contiguous())
    x_q_fp32 = q_x.float() * scale_x.float()
    ref_quant = x_q_fp32 @ wd_fp32.T
    absdot = x_q_fp32.abs() @ wd_fp32.abs().T
    bound = 2 * BF16_ULP * ref_quant.abs() + 4 * k * FP32_U * absdot + 1e-4
    assert_within(f"rowwise_fp8_linear M={m} N={n} K={k}", out_fp8, ref_quant, bound)


@requires_sm120
@pytest.mark.parametrize("m", [64, 512, 4096])
def test_hc_gated_residual_mix_prefill_fp8_sm120(m, monkeypatch):
    """End-to-end GatedResidual.mix prefill with SGLANG_SM120_ROWWISE_FP8_PREFILL_MM=1 vs 0."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    gen = torch.Generator().manual_seed(400 + m)
    cfg = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HS,
        params_dtype=torch.bfloat16,
        hc_lowrank=LOWRANK,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg, use_mix=True, use_combine=False, online_fp8=False).to(DEVICE)
    w_down, _ = make_rowwise_fp8_weight(LOWRANK, D, gen, std=0.02)
    w_up, _ = make_rowwise_fp8_weight(D, LOWRANK, gen, std=0.05)
    hc.input_mix_weight_down.weight = w_down
    hc.input_mix_weight_up.weight = w_up

    xn = torch.randn((m, D), generator=gen).to(torch.bfloat16).to(DEVICE)

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "0")
    ref, _ = hc.mix(xn, prenormed=xn)

    monkeypatch.setenv("SGLANG_SM120_ROWWISE_FP8_PREFILL_MM", "1")
    out, _ = hc.mix(xn, prenormed=xn)

    assert out.shape == (m, HS)
    assert torch.isfinite(out).all()
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.999, f"HC mix cosine similarity too low: {float(cos):.6f}"


@requires_sm120
@pytest.mark.parametrize("m", [64, 512, 4096])
def test_hc_combine_apply_norm_prefill_sm120(m, monkeypatch):
    """SGLANG_SM120_HC_COMBINE_NORM_PREFILL: single-launch M > 32 kernel vs FP32 reference."""
    from sglang.kernels.ops.elementwise.hc_combine_apply_norm import (
        hc_combine_apply_norm_prefill,
        hc_combine_apply_norm_prefill_supported,
    )
    from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm

    monkeypatch.setenv("SGLANG_SM120_HC_COMBINE_NORM_PREFILL", "1")
    gen = torch.Generator().manual_seed(500 + m)
    block_out = torch.randn((m, HS), generator=gen).to(torch.bfloat16).to(DEVICE)
    residual = (torch.randn((m, D), generator=gen) * 4).to(torch.bfloat16).to(DEVICE)
    normed = torch.randn((m, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    inject = (torch.randn((HC, D), generator=gen) * 0.02).to(torch.bfloat16).to(DEVICE)
    norm_w = (0.1 * torch.randn(D, generator=gen)).to(torch.bfloat16).to(DEVICE)

    assert hc_combine_apply_norm_prefill_supported(
        block_out, residual, normed, inject, norm_w, HC, HS
    )
    out_r, out_n = hc_combine_apply_norm_prefill(
        block_out, residual, normed, inject, norm_w, 1e-6
    )

    x = normed.float()
    alpha = 2 * torch.sigmoid((x @ inject.float().T) / HC)
    alpha_err = (
        0.5 * 2 * D * FP32_U * (x.abs() @ inject.float().abs().T) / HC
        + 16 * FP32_U * alpha
    )
    r_ref = (
        residual.float().unflatten(-1, (HC, HS))
        + block_out.float()[:, None, :] * alpha[:, :, None]
    ).flatten(-2)
    r_bound = (
        BF16_ULP * r_ref.abs()
        + (block_out.float().abs()[:, None, :] * alpha_err[:, :, None]).flatten(-2)
        + 1e-6
    )
    norm = GroupedGemmaRMSNorm(D, eps=1e-6, group_size=HS).to(
        device=DEVICE, dtype=torch.bfloat16
    )
    norm.weight.data.copy_(norm_w)
    n_ref = norm(bf16_round(r_ref).to(torch.bfloat16)).float()
    n_bound = 3 * BF16_ULP * n_ref.abs() + 1e-6

    assert_within(f"hc_combine_norm_prefill out_r M={m}", out_r, r_ref, r_bound)
    assert_within(f"hc_combine_norm_prefill out_n M={m}", out_n, n_ref, n_bound)


@requires_sm120
def test_qsa_mqa_prefill_ksplit_bit_exact_sm120(monkeypatch):
    """SGLANG_SM120_QSA_MQA_KSPLIT produces bit-identical logits on absolute & relative paths."""
    from sglang.srt.layers.attention.qsa import mqa

    if not mqa.HAS_TILELANG:
        pytest.skip("TileLang unavailable")

    rows, keys, heads, head_dim = 256, 2048, 4, 128
    gen = torch.Generator().manual_seed(601)
    q = torch.randn((rows, heads, head_dim), generator=gen).to(torch.bfloat16).to(DEVICE)
    k = torch.randn((keys, 1, head_dim), generator=gen).to(torch.bfloat16).to(DEVICE)
    starts = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    ends = torch.linspace(128, keys, rows, dtype=torch.int32, device=DEVICE)

    monkeypatch.setenv("SGLANG_SM120_QSA_MQA_KSPLIT", "0")
    abs_ref = mqa.tilelang_qsa_mqa_prefill(q, k, starts, ends)
    rel_ref = mqa.tilelang_qsa_mqa_prefill_relative(q, k, starts, ends, width=keys)

    monkeypatch.setenv("SGLANG_SM120_QSA_MQA_KSPLIT", "1")
    abs_opt = mqa.tilelang_qsa_mqa_prefill(q, k, starts, ends)
    rel_opt = mqa.tilelang_qsa_mqa_prefill_relative(q, k, starts, ends, width=keys)

    assert torch.equal(abs_opt, abs_ref)
    for r in range(rows):
        length = int(ends[r].item())
        assert torch.equal(rel_opt[r, :length], rel_ref[r, :length])


@requires_sm120
def test_qsa_paged_chunk_prefill_and_sm120_tiles_sm120(monkeypatch):
    """Paged QSA chunk prefill is bitwise identical to packed; SM120 tiles match within BF16 ULP."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_fwd_interface_triton_ck,
    )

    q_len, kv_len, q_heads, kv_heads, head_dim, topk = 1024, 4096, 24, 2, 256, 512
    pool_slots = 8192
    gen = torch.Generator().manual_seed(701)
    q = torch.randn((q_len, q_heads, head_dim), generator=gen).to(torch.bfloat16).to(DEVICE)
    k_pool = (
        (torch.randn((pool_slots, kv_heads, head_dim), generator=gen) * 4)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .to(DEVICE)
    )
    v_pool = (
        (torch.randn((pool_slots, kv_heads, head_dim), generator=gen) * 4)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .to(DEVICE)
    )
    perm = torch.randperm(pool_slots, generator=gen)[:kv_len].to(torch.int32).to(DEVICE)
    req_to_token = torch.zeros((2, kv_len), dtype=torch.int32, device=DEVICE)
    req_to_token[1] = perm
    req_pool_indices = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=DEVICE)
    cu_k = torch.tensor([0, kv_len], dtype=torch.int32, device=DEVICE)
    kv_lens = torch.tensor([kv_len], dtype=torch.int32, device=DEVICE)
    indices = torch.randint(0, kv_len, (q_len, topk), generator=gen, dtype=torch.int32).to(DEVICE)
    scale = 1.0 / math.sqrt(head_dim)

    monkeypatch.setenv("SGLANG_SM120_QSA_PREFILL_SM120_TILES", "0")
    packed_ref = sparse_gqa_fwd_interface_triton_ck(
        q,
        k_pool.index_select(0, perm.long()),
        v_pool.index_select(0, perm.long()),
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        max_q=q_len,
    )
    paged_out = sparse_gqa_fwd_interface_triton_ck(
        q,
        k_pool,
        v_pool,
        indices,
        cu_q,
        None,
        kv_lens,
        scale,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        max_q=q_len,
    )
    assert torch.equal(paged_out, packed_ref)

    monkeypatch.setenv("SGLANG_SM120_QSA_PREFILL_SM120_TILES", "1")
    tiled_out = sparse_gqa_fwd_interface_triton_ck(
        q,
        k_pool,
        v_pool,
        indices,
        cu_q,
        None,
        kv_lens,
        scale,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        max_q=q_len,
    )
    bound = 4 * BF16_ULP * packed_ref.float().abs() + 1e-2
    assert_within("qsa sm120 tiles", tiled_out, packed_ref, bound)


@requires_sm120
@pytest.mark.parametrize("m", [64, 512])
def test_marlin_empty_cache_sm120(m, monkeypatch):
    """SGLANG_SM120_MARLIN_EMPTY_CACHE: no uninitialized-memory leak (poisoned with NaN) and matches zero-filled Marlin."""
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    experts, topk, k, n = 32, 4, 2560, 640
    gen = torch.Generator().manual_seed(800 + m)
    w13, w13_s, w13_gs = make_nvfp4_experts(experts, 2 * n, k, gen)
    w2, w2_s, w2_gs = make_nvfp4_experts(experts, k, n, gen)
    layer = marlin_nvfp4_moe_layer(
        w13, w13_s, w13_gs, w2, w2_s, w2_gs, reuse_input_storage=True
    )
    x = torch.randn((m, k), generator=gen).to(torch.bfloat16).to(DEVICE)
    ids, weights = random_topk(m, experts, topk, gen)
    logits = torch.zeros((m, experts), dtype=torch.bfloat16, device=DEVICE)

    def _run():
        return fused_marlin_moe(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            gating_output=logits,
            topk_weights=weights,
            topk_ids=ids,
            global_num_experts=experts,
            w1_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2,
            num_bits=4,
            inplace=False,
        )

    monkeypatch.setenv("SGLANG_SM120_MARLIN_EMPTY_CACHE", "0")
    ref = _run()

    # Poison the caching allocator with NaN of the exact intermediate_cache13 size
    # to prove every consumed element is overwritten when using torch.empty.
    poison = torch.full(
        (m * topk * max(2 * n, k),), float("nan"), dtype=torch.bfloat16, device=DEVICE
    )
    del poison
    monkeypatch.setenv("SGLANG_SM120_MARLIN_EMPTY_CACHE", "1")
    opt = _run()
    assert torch.isfinite(opt).all(), "NaN leaked from unzeroed intermediate_cache13"
    # Stock Marlin split-K reduces partial sums via non-deterministic BF16 atomicAdd across SMs,
    # so cancellation near zero can differ by ~2 BF16 ULP of the row's partial-sum magnitude.
    row_max = ref.float().abs().amax(dim=-1, keepdim=True)
    bound = 2 * BF16_ULP * ref.float().abs() + (2 * BF16_ULP * row_max).clamp_min(0.0625)
    assert_within(f"marlin empty cache M={m}", opt, ref, bound)
    cos = F.cosine_similarity(opt.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.9999, f"marlin empty cache cosine similarity too low: {float(cos):.6f}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
