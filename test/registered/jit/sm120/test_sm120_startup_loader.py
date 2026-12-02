# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Group A startup and weight-loading optimizations.

Covers:
  - A1: resolve_safetensors_files, SGLANG_MTP_INDEX_PLAN,
    Qwen4ExpForCausalLMMTP.accepts_mtp_checkpoint_weight, SafetensorsReadStats,
    and keys_by_file across all three safetensors iterators.
  - A2.1: _WeightDirectReadHandle / _plan_weight_direct_read_shard /
    _direct_read_safetensors_weights (direct + mmap fallback), _ExpertMapIndex,
    moe_bulk_loader planning & CPU scatter, _build_swizzled_blockscale, and
    graph_capture_gc_phase / freeze_gc.
  - A2.2: SSDStreamEmbedding._ensure_ram_table_loaded with multi-threaded
    O_DIRECT pread, unaligned trailing tails, EINTR retries, and seamless
    fallback to buffered readinto on unsupported filesystems.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import gc
import importlib
import json
import mmap
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import safetensors
import safetensors.torch
import torch

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.utils import _build_swizzled_blockscale
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    freeze_gc,
    graph_capture_gc_phase,
)
from sglang.srt.model_loader import loader as loader_mod
from sglang.srt.model_loader import moe_bulk_loader as bulk_mod
from sglang.srt.model_loader import weight_utils as wu
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.qwen3_5_mtp import _is_mtp_checkpoint_weight
from sglang.srt.models.qwen4_exp import _ExpertMapIndex
from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]


def _make_sharded_checkpoint(tmp_path: Path, shards: dict[str, dict[str, torch.Tensor]]):
    """Write multi-shard safetensors files plus model.safetensors.index.json."""
    weight_map: dict[str, str] = {}
    shard_paths: list[str] = []
    for filename, tensors in sorted(shards.items()):
        path = tmp_path / filename
        safetensors.torch.save_file(tensors, str(path))
        shard_paths.append(str(path))
        for name in tensors:
            weight_map[name] = filename
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return shard_paths, weight_map


def _fake_preadv(fd: int, buffers, offset: int) -> int:
    """POSIX pread-backed stand-in for os.preadv on platforms without preadv/O_DIRECT."""
    total = 0
    for buf in buffers:
        mv = memoryview(buf).cast("B")
        data = os.pread(fd, len(mv), offset + total)
        n = len(data)
        if n == 0:
            break
        mv[:n] = data
        total += n
        if n < len(mv):
            break
    return total


@contextlib.contextmanager
def _enable_emulated_direct_io(monkeypatch):
    """Ensure os.O_DIRECT and os.preadv exist for CPU tests on macOS/tmpfs."""
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    monkeypatch.setattr(os, "preadv", _fake_preadv, raising=False)
    yield


# =====================================================================
# A1: MTP index plan & safetensors iterators
# =====================================================================


def test_accepts_mtp_checkpoint_weight_matches_qwen4_mtp_keys():
    # Bypass __init__ so this runs without distributed/model runtime context.
    mtp = object.__new__(Qwen4ExpForCausalLMMTP)
    accepted_samples = [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
        "mtp.embed_tokens.weight",
        "mtp.lm_head.weight",
    ]
    rejected_samples = [
        "mtp.layers.0.self_attn.rotary_emb.inv_freq",
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
    ]
    for name in accepted_samples:
        assert _is_mtp_checkpoint_weight(name), name
        assert mtp.accepts_mtp_checkpoint_weight(name), name
    for name in rejected_samples:
        assert not _is_mtp_checkpoint_weight(name), name
        assert not mtp.accepts_mtp_checkpoint_weight(name), name


@pytest.mark.parametrize(
    "iterator_kind", ["single", "multi_thread", "buffered_multi_thread"]
)
def test_mtp_index_plan_opens_only_matching_shards_and_is_bit_exact(
    tmp_path, monkeypatch, iterator_kind
):
    shards = {
        "model-00001-of-00005.safetensors": {
            "model.layers.0.self_attn.q_proj.weight": torch.arange(16, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randint(
                0, 255, (8, 8), dtype=torch.uint8
            ),
        },
        "model-00002-of-00005.safetensors": {
            "model.layers.1.self_attn.k_proj.weight": torch.randn(4, 4, dtype=torch.float32),
        },
        "model-00003-of-00005.safetensors": {
            "model.layers.2.self_attn.v_proj.weight": torch.randn(4, 4, dtype=torch.float32),
            "mtp.fc_embedding.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.rotary_emb.inv_freq": torch.arange(4, dtype=torch.float32),
        },
        "model-00004-of-00005.safetensors": {
            "model.embed_tokens.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        },
        "model-00005-of-00005.safetensors": {
            "mtp.fc_hidden.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.gate.weight": torch.randn(4, 8, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(16, 8, dtype=torch.bfloat16),
        },
    }
    shard_paths, _ = _make_sharded_checkpoint(tmp_path, shards)
    mtp = object.__new__(Qwen4ExpForCausalLMMTP)

    # Disable O_DIRECT here so safe_open spy tracks exact shard opens.
    monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ", "0")
    monkeypatch.setenv("SGLANG_MTP_INDEX_PLAN", "1")

    # Baseline: unfiltered load filtered in Python after reading everything.
    expected = {
        name: tensor.clone()
        for name, tensor in wu.safetensors_weights_iterator(shard_paths)
        if mtp.accepts_mtp_checkpoint_weight(name)
    }
    assert set(expected) == {
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.layers.0.mlp.gate.weight",
    }

    indexed_files, keys_by_file = wu.resolve_safetensors_files(
        shard_paths,
        str(tmp_path),
        "model.safetensors.index.json",
        weight_name_filter=mtp.accepts_mtp_checkpoint_weight,
    )
    assert len(indexed_files) == 5
    assert keys_by_file is not None
    selected_files = [p for p in indexed_files if p in keys_by_file]
    assert [os.path.basename(p) for p in selected_files] == [
        "model-00003-of-00005.safetensors",
        "model-00005-of-00005.safetensors",
    ]
    assert keys_by_file[selected_files[0]] == ["mtp.fc_embedding.weight"]
    assert keys_by_file[selected_files[1]] == [
        "mtp.fc_hidden.weight",
        "mtp.layers.0.mlp.gate.weight",
    ]

    opened: list[str] = []
    real_safe_open = safetensors.safe_open

    def spy_safe_open(path, *args, **kwargs):
        opened.append(os.path.basename(str(path)))
        return real_safe_open(path, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", spy_safe_open)
    stats = wu.SafetensorsReadStats()
    if iterator_kind == "single":
        loaded = dict(
            wu.safetensors_weights_iterator(
                selected_files, keys_by_file=keys_by_file, read_stats=stats
            )
        )
    elif iterator_kind == "multi_thread":
        loaded = dict(
            wu.multi_thread_safetensors_weights_iterator(
                selected_files,
                max_workers=2,
                keys_by_file=keys_by_file,
                read_stats=stats,
            )
        )
    else:
        loaded = dict(
            wu.buffered_multi_thread_safetensors_weights_iterator(
                selected_files,
                max_workers=2,
                keys_by_file=keys_by_file,
                read_stats=stats,
            )
        )

    assert sorted(opened) == [
        "model-00003-of-00005.safetensors",
        "model-00005-of-00005.safetensors",
    ]
    assert stats.shards_opened == 2
    assert stats.keys_read == 3
    assert set(loaded) == set(expected)
    for name, ref in expected.items():
        assert loaded[name].dtype == ref.dtype
        assert torch.equal(loaded[name], ref), name


def test_default_loader_resolve_source_respects_mtp_index_plan_switch(
    tmp_path, monkeypatch
):
    shards = {
        "model-00001-of-00003.safetensors": {
            "model.layers.0.weight": torch.zeros(4),
        },
        "model-00002-of-00003.safetensors": {
            "model.mtp.layers.0.weight": torch.ones(4),
            "model.mtp.layers.1.weight": torch.full((4,), 2.0),
        },
        "model-00003-of-00003.safetensors": {
            "model.layers.1.weight": torch.zeros(4),
        },
    }
    _make_sharded_checkpoint(tmp_path, shards)
    mtp = object.__new__(Qwen4ExpForCausalLMMTP)

    fake_model_args = SimpleNamespace(
        model_checksum=None, weight_loader_disable_mmap=False
    )
    monkeypatch.setattr(loader_mod, "get_server_args", lambda: None)
    monkeypatch.setattr(loader_mod, "get_model", lambda: fake_model_args)

    loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.SAFETENSORS, draft_model_idx=1))
    source = DefaultModelLoader.Source(
        model_or_path=str(tmp_path),
        revision=None,
        mtp_weight_name_filter=mtp.accepts_mtp_checkpoint_weight,
    )

    monkeypatch.setenv("SGLANG_MTP_INDEX_PLAN", "1")
    resolved_on = loader._resolve_source(source)
    assert [os.path.basename(p) for p in resolved_on.weight_files] == [
        "model-00002-of-00003.safetensors"
    ]
    # Only draft_model_idx=1 key survives _mtp_weight_name filtering!
    assert resolved_on.keys_by_file == {
        str(tmp_path / "model-00002-of-00003.safetensors"): ["model.mtp.layers.1.weight"]
    }

    monkeypatch.setenv("SGLANG_MTP_INDEX_PLAN", "0")
    resolved_off = loader._resolve_source(source)
    assert len(resolved_off.weight_files) == 3
    assert resolved_off.keys_by_file is None


# =====================================================================
# A2.1: Direct read safetensors, _ExpertMapIndex, BulkLoader, swizzle, GC
# =====================================================================


def test_direct_read_safetensors_plan_and_bit_exact_load(tmp_path, monkeypatch):
    # Mix dtypes, odd byte lengths (unaligned offset % itemsize != 0), empty tensor,
    # and tensors spanning multiple 4096-byte pages.
    fp8_raw = torch.randint(0, 120, (64, 32), dtype=torch.uint8).view(torch.float8_e4m3fn)
    shards = {
        "shard-00001.safetensors": {
            "a_odd_u8": torch.randint(0, 255, (13,), dtype=torch.uint8),
            "b_unaligned_f32": torch.randn(1024, dtype=torch.float32),
            "c_empty": torch.empty((0, 4), dtype=torch.bfloat16),
            "d_big_bf16": torch.randn(64, 128, dtype=torch.bfloat16),
            "e_fp8": fp8_raw,
        },
        "shard-00002.safetensors": {
            # Same dtype so safetensors serializes them in key order: x_first, y_gap_skipped, z_last.
            "x_first": torch.randint(0, 255, (4096,), dtype=torch.uint8),
            "y_gap_skipped": torch.randint(0, 255, (16384,), dtype=torch.uint8),
            "z_last": torch.randint(0, 255, (512,), dtype=torch.uint8),
        },
    }
    shard_paths, _ = _make_sharded_checkpoint(tmp_path, shards)

    # Sparse span planning must split across a >4 KiB skipped gap.
    _, _, dense_spans = wu._plan_weight_direct_read_shard(
        shard_paths[1],
        os.path.getsize(shard_paths[1]),
        ["x_first", "z_last"],
        shard=1,
        first_span=0,
        limit=1 << 20,
        sparse=False,
    )
    _, _, sparse_spans = wu._plan_weight_direct_read_shard(
        shard_paths[1],
        os.path.getsize(shard_paths[1]),
        ["x_first", "z_last"],
        shard=1,
        first_span=0,
        limit=1 << 20,
        sparse=True,
    )
    assert len(dense_spans) == 1
    assert len(sparse_spans) == 2

    # Reference via safe_open
    monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ", "0")
    ref_all = dict(wu.safetensors_weights_iterator(shard_paths))

    # Emulated O_DIRECT + preadv (exercises full threaded reader + span retirement)
    with _enable_emulated_direct_io(monkeypatch):
        monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ", "1")
        monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ_THREADS", "2")
        monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ_SPAN_MB", "1")
        monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ_BLOCK_MB", "1")
        monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ_AHEAD_GB", "1.0")

        stats = wu.SafetensorsReadStats()
        got_single = dict(
            wu.safetensors_weights_iterator(shard_paths, read_stats=stats)
        )
        assert stats.shards_opened == 2
        assert stats.keys_read == len(ref_all)
        assert list(got_single.keys()) == list(ref_all.keys())
        for k, ref in ref_all.items():
            assert got_single[k].dtype == ref.dtype
            assert got_single[k].shape == ref.shape
            assert torch.equal(
                got_single[k].reshape(-1).view(torch.uint8),
                ref.reshape(-1).view(torch.uint8),
            ), k

        # Also test buffered_multi_thread_safetensors_weights_iterator with keys_by_file
        keys_by_file = {
            shard_paths[0]: ["a_odd_u8", "b_unaligned_f32", "e_fp8"],
            shard_paths[1]: ["x_first", "z_last"],
        }
        got_subset = dict(
            wu.buffered_multi_thread_safetensors_weights_iterator(
                shard_paths, max_workers=2, keys_by_file=keys_by_file
            )
        )
        assert set(got_subset) == {
            "a_odd_u8",
            "b_unaligned_f32",
            "e_fp8",
            "x_first",
            "z_last",
        }
        for k, val in got_subset.items():
            assert torch.equal(
                val.reshape(-1).view(torch.uint8),
                ref_all[k].reshape(-1).view(torch.uint8),
            ), k


def test_direct_read_falls_back_cleanly_on_odirect_oserror(tmp_path, monkeypatch):
    shards = {
        "shard-00001.safetensors": {
            "k1": torch.randn(32, 32, dtype=torch.bfloat16),
            "k2": torch.randint(0, 255, (128,), dtype=torch.uint8),
        }
    }
    shard_paths, _ = _make_sharded_checkpoint(tmp_path, shards)
    monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ", "0")
    ref = dict(wu.safetensors_weights_iterator(shard_paths))

    real_open = os.open

    def fail_direct_open(path, flags, *args, **kwargs):
        if flags & 0x4000:
            raise OSError(errno.EINVAL, "Invalid argument (simulated tmpfs)")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "O_DIRECT", 0x4000, raising=False)
    monkeypatch.setattr(os, "preadv", _fake_preadv, raising=False)
    monkeypatch.setattr(os, "open", fail_direct_open)
    monkeypatch.setenv("SGLANG_WEIGHT_DIRECT_READ", "1")

    got = dict(wu.safetensors_weights_iterator(shard_paths))
    assert set(got) == set(ref)
    for k in ref:
        assert torch.equal(got[k], ref[k])


def test_expert_map_index_matches_linear_scan():
    num_experts = 512
    mappings = FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=num_experts,
    )
    index = _ExpertMapIndex(mappings)

    def linear_candidates(name: str):
        return [m for m in mappings if m[1] in name]

    # Sample across all 512 experts and all projections / parameter suffixes.
    for eid in (0, 1, 7, 63, 128, 255, 510, 511):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                name = f"model.layers.12.mlp.experts.{eid}.{proj}.{suffix}"
                expected = linear_candidates(name)
                found = index.find(name)
                assert found == expected[0]
                matched_from_candidates = [
                    m for m in index.candidates(name) if m[1] in name
                ]
                assert matched_from_candidates == expected

    # Non-expert names return None / empty candidates.
    for non_expert in (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.embed_tokens.weight",
    ):
        assert index.find(non_expert) is None
        assert list(index.candidates(non_expert)) == []

    # Ambiguous name containing two expert patterns must preserve full scan order.
    ambiguous = "model.layers.0.mlp.experts.9.up_proj.experts.2.gate_proj.weight"
    expected_amb = linear_candidates(ambiguous)
    assert len(expected_amb) == 2
    assert index.find(ambiguous) == expected_amb[0]
    assert [m for m in index.candidates(ambiguous) if m[1] in ambiguous] == expected_amb


@pytest.mark.parametrize("load_up_proj_first", [False, True])
def test_moe_bulk_loader_cpu_scatter_matches_weight_loader(
    tmp_path, monkeypatch, load_up_proj_first
):
    """End-to-end CPU verification of bulk plan + scatter vs direct Destination math."""
    num_experts = 4
    inter = 32
    hidden = 64
    group_size = 16

    # Build a synthetic FusedMoE-compatible stub using real FusedMoE.weight_loader
    # bound to an object created via object.__new__(FusedMoE) so type(owner) is FusedMoE.
    layer = object.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.moe_tp_size = 1
    layer.moe_ep_size = 1
    layer.moe_tp_rank = 0
    layer.moe_ep_rank = 0
    layer.num_local_experts = num_experts
    layer.num_experts = num_experts
    layer._has_fused_shared = False
    layer._expert_storage_rank = 0
    layer._num_local_routed = num_experts
    layer._num_global_routed = num_experts
    layer.scheme = None
    layer.use_triton_kernels = False
    layer.use_flashinfer_trtllm_moe = False
    layer.use_presharded_weights = False
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_fp4",
        is_checkpoint_nvfp4_serialized=True,
    )
    from sglang.srt.layers.moe import MoeRunnerBackend
    import sglang.srt.layers.moe as moe_pkg

    backend = (
        MoeRunnerBackend.FLASHINFER_CUTLASS
        if load_up_proj_first
        else MoeRunnerBackend.MARLIN
    )
    monkeypatch.setattr(moe_pkg, "get_moe_runner_backend", lambda: backend)

    quant_method = object.__new__(bulk_mod.ModelOptNvFp4FusedMoEMethod)
    quant_method.moe_runner_config = layer.moe_runner_config
    layer.quant_method = quant_method

    def make_param(shape, dtype):
        p = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        p.weight_loader = layer.weight_loader
        return p

    layer.register_parameter("w13_weight", make_param((num_experts, 2 * inter, hidden // 2), torch.uint8))
    layer.register_parameter("w2_weight", make_param((num_experts, hidden, inter // 2), torch.uint8))
    layer.register_parameter(
        "w13_weight_scale",
        make_param((num_experts, 2 * inter, hidden // group_size), torch.float8_e4m3fn),
    )
    layer.register_parameter(
        "w2_weight_scale",
        make_param((num_experts, hidden, inter // group_size), torch.float8_e4m3fn),
    )
    layer.register_parameter("w13_weight_scale_2", make_param((num_experts, 2), torch.float32))
    layer.register_parameter("w2_weight_scale_2", make_param((num_experts,), torch.float32))
    layer.register_parameter("w13_input_scale", make_param((num_experts, 2), torch.float32))
    layer.register_parameter("w2_input_scale", make_param((num_experts,), torch.float32))

    # Build a tiny wrapper module exposing _bulk_expert_weight_router.
    class FakeQwen4(torch.nn.Module):
        def __init__(self, moe_layer):
            super().__init__()
            self.config = SimpleNamespace(num_experts=num_experts, encoder_only=False)
            self.start_layer = 0
            self.end_layer = 1
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.model.layers[0].mlp = torch.nn.Module()
            self.model.layers[0].mlp.experts = moe_layer
            self.dense = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16), requires_grad=False)

        _stacked_weight_mapping = staticmethod(
            __import__(
                "sglang.srt.models.qwen4_exp", fromlist=["Qwen4ExpForConditionalGeneration"]
            ).Qwen4ExpForConditionalGeneration._stacked_weight_mapping
        )
        _expert_weight_mappings = __import__(
            "sglang.srt.models.qwen4_exp", fromlist=["Qwen4ExpForConditionalGeneration"]
        ).Qwen4ExpForConditionalGeneration._expert_weight_mappings
        _normalize_load_weight_name = staticmethod(
            __import__(
                "sglang.srt.models.qwen4_exp", fromlist=["Qwen4ExpForConditionalGeneration"]
            ).Qwen4ExpForConditionalGeneration._normalize_load_weight_name
        )
        _is_fused_expert_checkpoint_weight = staticmethod(
            __import__(
                "sglang.srt.models.qwen4_exp", fromlist=["Qwen4ExpForConditionalGeneration"]
            ).Qwen4ExpForConditionalGeneration._is_fused_expert_checkpoint_weight
        )
        _bulk_expert_weight_router = __import__(
            "sglang.srt.models.qwen4_exp", fromlist=["Qwen4ExpForConditionalGeneration"]
        ).Qwen4ExpForConditionalGeneration._bulk_expert_weight_router

    model = FakeQwen4(layer)

    # Create synthetic checkpoint tensors for all 4 experts + 1 dense tensor.
    ckpt: dict[str, torch.Tensor] = {
        "dense": torch.arange(8, dtype=torch.bfloat16),
    }
    for eid in range(num_experts):
        prefix = f"model.language_model.layers.0.mlp.experts.{eid}"
        ckpt[f"{prefix}.gate_proj.weight"] = torch.randint(0, 255, (inter, hidden // 2), dtype=torch.uint8)
        ckpt[f"{prefix}.up_proj.weight"] = torch.randint(0, 255, (inter, hidden // 2), dtype=torch.uint8)
        ckpt[f"{prefix}.down_proj.weight"] = torch.randint(0, 255, (hidden, inter // 2), dtype=torch.uint8)
        ckpt[f"{prefix}.gate_proj.weight_scale"] = torch.randint(
            0, 120, (inter, hidden // group_size), dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        ckpt[f"{prefix}.up_proj.weight_scale"] = torch.randint(
            0, 120, (inter, hidden // group_size), dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        ckpt[f"{prefix}.down_proj.weight_scale"] = torch.randint(
            0, 120, (hidden, inter // group_size), dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        ckpt[f"{prefix}.gate_proj.weight_scale_2"] = torch.tensor(0.1 + eid, dtype=torch.float32)
        ckpt[f"{prefix}.up_proj.weight_scale_2"] = torch.tensor(0.2 + eid, dtype=torch.float32)
        ckpt[f"{prefix}.down_proj.weight_scale_2"] = torch.tensor(0.3 + eid, dtype=torch.float32)
        # Note: in sorted key order, "gate_proj.input_scale" precedes "up_proj.input_scale",
        # so up_proj.input_scale is the last writer and must win!
        ckpt[f"{prefix}.gate_proj.input_scale"] = torch.tensor([1.0 + eid], dtype=torch.float32)
        ckpt[f"{prefix}.up_proj.input_scale"] = torch.tensor([2.0 + eid], dtype=torch.float32)
        ckpt[f"{prefix}.down_proj.input_scale"] = torch.tensor(3.0 + eid, dtype=torch.float32)

    shard_paths, _ = _make_sharded_checkpoint(tmp_path, {"model-00001-of-00001.safetensors": ckpt})

    with _enable_emulated_direct_io(monkeypatch):
        monkeypatch.setattr(bulk_mod, "get_parallel", lambda: SimpleNamespace(tp_size=1))
        monkeypatch.setattr(bulk_mod, "get_global_expert_location_metadata", lambda: None)
        monkeypatch.setenv("SGLANG_BULK_HEADER_SCRATCH", "1")
        monkeypatch.setenv("SGLANG_MOE_BULK_LOAD_THREADS", "2")
        monkeypatch.setenv("SGLANG_MOE_BULK_LOAD_BLOCK_MB", "1")
        monkeypatch.setenv("SGLANG_MOE_BULK_LOAD_BUFFER_MB", "16")
        monkeypatch.setenv("SGLANG_MOE_BULK_LOAD_CHECK", "2")

        resolved = DefaultModelLoader.ResolvedSource(
            source=DefaultModelLoader.Source(str(tmp_path), None),
            hf_folder=str(tmp_path),
            weight_files=tuple(shard_paths),
            use_safetensors=True,
        )
        plan = bulk_mod.make_bulk_plan(model, resolved, torch.device("cpu"))
        # Dense key remains in keys_by_file; all 48 expert tensors move to bulk plan.
        assert plan.keys_by_file[shard_paths[0]] == ["dense"]
        assert len(plan.tensors) == num_experts * 12

        # Exercise BulkLoader + _check_slices (which runs FusedMoE.weight_loader
        # directly against safetensors.safe_open and checks byte-exact equality).
        monkeypatch.setattr(
            __import__(
                "sglang.srt.layers.moe.fused_moe_triton.layer", fromlist=["_is_cpu"]
            ),
            "_is_cpu",
            False,
        )
        loader = bulk_mod.BulkLoader(plan, torch.device("cpu"))
        with loader.load():
            pass

    # Verify byte-for-byte against ground truth layout!
    for eid in range(num_experts):
        prefix = f"model.language_model.layers.0.mlp.experts.{eid}"
        gate_w = ckpt[f"{prefix}.gate_proj.weight"]
        up_w = ckpt[f"{prefix}.up_proj.weight"]
        exp_w13 = torch.cat([up_w, gate_w], dim=0) if load_up_proj_first else torch.cat([gate_w, up_w], dim=0)
        assert torch.equal(layer.w13_weight.data[eid], exp_w13)
        assert torch.equal(layer.w2_weight.data[eid], ckpt[f"{prefix}.down_proj.weight"])

        gate_s = ckpt[f"{prefix}.gate_proj.weight_scale"]
        up_s = ckpt[f"{prefix}.up_proj.weight_scale"]
        exp_s13 = torch.cat([up_s, gate_s], dim=0) if load_up_proj_first else torch.cat([gate_s, up_s], dim=0)
        assert torch.equal(
            layer.w13_weight_scale.data[eid].view(torch.uint8),
            exp_s13.view(torch.uint8),
        )
        assert torch.equal(
            layer.w2_weight_scale.data[eid].view(torch.uint8),
            ckpt[f"{prefix}.down_proj.weight_scale"].view(torch.uint8),
        )
        assert torch.equal(
            layer.w13_weight_scale_2.data[eid],
            torch.tensor([0.1 + eid, 0.2 + eid], dtype=torch.float32),
        )
        assert torch.equal(
            layer.w2_weight_scale_2.data[eid],
            torch.tensor(0.3 + eid, dtype=torch.float32),
        )
        # Last writer (up_proj.input_scale) wins and broadcasts across both slots.
        assert torch.equal(
            layer.w13_input_scale.data[eid],
            torch.tensor([2.0 + eid, 2.0 + eid], dtype=torch.float32),
        )
        assert torch.equal(
            layer.w2_input_scale.data[eid],
            torch.tensor(3.0 + eid, dtype=torch.float32),
        )


def test_build_swizzled_blockscale_bit_exact():
    for shape in ((130, 6), (3, 129, 5), (2, 256, 8)):
        raw = torch.randint(0, 120, shape, dtype=torch.uint8).view(torch.float8_e4m3fn)
        got = _build_swizzled_blockscale(raw, build_device=torch.device("cpu"))
        # Compute legacy reference inline (without .cuda())
        s = raw.unsqueeze(0) if raw.ndim == 2 else raw
        B, M, K = s.shape
        Mp = (M + 127) // 128 * 128
        Kp = (K + 3) // 4 * 4
        padded = torch.zeros((B, Mp, Kp), dtype=torch.float8_e4m3fn)
        padded[:B, :M, :K] = s
        ref = (
            padded.reshape(B, Mp // 128, 4, 32, Kp // 4, 4)
            .permute((0, 1, 4, 3, 2, 5))
            .contiguous()
        )
        ref = ref.reshape(Mp, Kp) if raw.ndim == 2 else ref.reshape(B, Mp, Kp)
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))


def test_graph_capture_gc_phase_coalesces_collections(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "collect", lambda *a, **kw: calls.append(1) or 0)
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(gc, "unfreeze", lambda: None)

    monkeypatch.setenv("SGLANG_GRAPH_GC_COLLECT", "")
    calls.clear()
    with graph_capture_gc_phase():
        for _ in range(3):
            with freeze_gc(enable_cudagraph_gc=False):
                pass
    assert len(calls) == 6

    monkeypatch.setenv("SGLANG_GRAPH_GC_COLLECT", "once")
    calls.clear()
    with graph_capture_gc_phase():
        for _ in range(3):
            with freeze_gc(enable_cudagraph_gc=False):
                pass
    # Once on first freeze_gc enter, once on graph_capture_gc_phase exit.
    assert len(calls) == 2


def test_compute_load_checksums_deterministic_and_bit_sensitive():
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4), requires_grad=False)
    m.register_buffer("odd", torch.tensor([1, 2, 3], dtype=torch.uint8))
    h1, e1, cs1, nbytes1, nex1 = loader_mod._compute_load_checksums(m, device="cpu")
    h2, e2, cs2, nbytes2, nex2 = loader_mod._compute_load_checksums(m, device="cpu")
    assert (h1, e1, cs1, nbytes1, nex1) == (h2, e2, cs2, nbytes2, nex2)
    assert nbytes1 == 16 * 4 + 3
    assert nex1 == 0
    m.odd[1] ^= 1
    h3, _, _, _, _ = loader_mod._compute_load_checksums(m, device="cpu")
    assert h3 != h1


# =====================================================================
# A2.2: SSDStreamEmbedding._ensure_ram_table_loaded (O_DIRECT + fallback)
# =====================================================================


@contextlib.contextmanager
def _import_ssd_stream_backend():
    """Import sglang_ssd_stream.backend cleanly on CPU even without compiled _io."""
    src_dir = str(REPO / "tools/ple_nvme/ssd_stream/src")
    added_path = src_dir not in sys.path
    if added_path:
        sys.path.insert(0, src_dir)

    stubbed_io = False
    saved_io = sys.modules.get("sglang_ssd_stream._io")
    saved_backend = sys.modules.get("sglang_ssd_stream.backend")
    try:
        try:
            import sglang_ssd_stream._io  # noqa: F401
        except ImportError:
            stub = types.ModuleType("sglang_ssd_stream._io")
            stub.PageReader = object
            sys.modules["sglang_ssd_stream._io"] = stub
            stubbed_io = True
            sys.modules.pop("sglang_ssd_stream.backend", None)
        backend = importlib.import_module("sglang_ssd_stream.backend")
        yield backend
    finally:
        if stubbed_io:
            sys.modules.pop("sglang_ssd_stream.backend", None)
            if saved_backend is not None:
                sys.modules["sglang_ssd_stream.backend"] = saved_backend
            if saved_io is None:
                sys.modules.pop("sglang_ssd_stream._io", None)
            else:
                sys.modules["sglang_ssd_stream._io"] = saved_io
        if added_path and src_dir in sys.path:
            sys.path.remove(src_dir)


def _make_ram_only_embedding(
    backend_mod,
    backing_path: Path,
    *,
    local_rows: int,
    row_nbytes: int,
    table_row_start: int = 0,
    tp_start: int = 0,
    direct_read: bool = True,
    read_threads: int = 4,
):
    emb = object.__new__(backend_mod.SSDStreamEmbedding)
    emb.backing_path = str(backing_path)
    emb._local_rows = local_rows
    emb._row_nbytes = row_nbytes
    emb._table_row_start = table_row_start
    emb._tp_start = tp_start
    emb._tp_end = tp_start + local_rows
    emb._ram_table_enabled = True
    emb._ram_direct_read = direct_read
    emb._ram_read_threads = read_threads
    emb._ram_hugepage = False
    emb._ram_mmap = None
    emb._ram_view = None
    emb._ram_loaded = False
    emb._ram_load_lock = __import__("threading").Lock()
    emb._reader = object()
    return emb


def test_ssd_stream_ram_table_multithreaded_direct_and_tail(tmp_path, monkeypatch):
    with _import_ssd_stream_backend() as backend_mod:
        # 160-byte rows: 512 rows = 81,920 bytes (aligned 20 pages) + 3 rows = 480-byte tail.
        # Add 256 prefix rows (= 40,960 bytes, 10 pages, 4096-aligned offset) to test TP offset!
        row_nbytes = 160
        prefix_rows = 256
        local_rows = 515  # 82,400 bytes = 81,920 aligned + 480 tail
        total_rows = prefix_rows + local_rows
        rng = np.random.default_rng(12345)
        full_table = rng.integers(0, 256, size=(total_rows, row_nbytes), dtype=np.uint8)
        backing = tmp_path / "ple_table.bin"
        backing.write_bytes(full_table.tobytes())
        expected = full_table[prefix_rows : prefix_rows + local_rows]

        # Shrink chunk size so 4 threads run in parallel on our 80 KiB test file.
        monkeypatch.setattr(backend_mod, "_RAM_DIRECT_CHUNK_BYTES", 8192)
        monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)

        # Wrap real libc.pread to inject one EINTR and count calls across threads.
        real_pread = backend_mod._get_libc_pread()
        eintr_injected = False
        pread_calls = []

        def instrumented_pread(fd, buf_ptr, count, offset):
            nonlocal eintr_injected
            pread_calls.append((count, offset))
            if not eintr_injected:
                eintr_injected = True
                ctypes.set_errno(errno.EINTR)
                return -1
            return real_pread(fd, buf_ptr, count, offset)

        monkeypatch.setattr(backend_mod, "_get_libc_pread", lambda: instrumented_pread)

        emb = _make_ram_only_embedding(
            backend_mod,
            backing,
            local_rows=local_rows,
            row_nbytes=row_nbytes,
            tp_start=prefix_rows,
            direct_read=True,
            read_threads=4,
        )
        try:
            emb._ensure_ram_table_loaded()
            assert emb._ram_loaded is True
            assert emb._reader is None
            assert eintr_injected is True
            assert len(pread_calls) >= 5  # multi-chunk + EINTR retry
            assert np.array_equal(emb._ram_view, expected)

            # Verify _gather_from_ram reads exact rows (including in-range and OOB ids).
            ids = np.array([prefix_rows, prefix_rows + 17, prefix_rows + local_rows - 1, 0], dtype=np.int64)
            out = np.empty((len(ids), row_nbytes), dtype=np.uint8)
            emb._gather_from_ram(ids, out)
            assert np.array_equal(out[0], expected[0])
            assert np.array_equal(out[1], expected[17])
            assert np.array_equal(out[2], expected[-1])
            assert np.all(out[3] == 0)
        finally:
            if emb._ram_mmap is not None:
                emb._ram_view = None
                emb._ram_mmap.close()


def test_ssd_stream_ram_table_fallbacks_and_eof(tmp_path, monkeypatch):
    with _import_ssd_stream_backend() as backend_mod:
        row_nbytes = 160
        local_rows = 131  # 20,960 bytes = 5 * 4096 + 480
        rng = np.random.default_rng(999)
        data = rng.integers(0, 256, size=(local_rows + 3, row_nbytes), dtype=np.uint8)
        backing = tmp_path / "ple_fallback.bin"
        backing.write_bytes(data.tobytes())

        # Case 1: O_DIRECT open fails with EINVAL (simulates tmpfs) -> buffered fallback.
        real_open = os.open
        sentinel_direct = 0x4000

        def fail_open(path, flags, *args, **kwargs):
            if flags & sentinel_direct:
                raise OSError(errno.EINVAL, "Invalid argument")
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "O_DIRECT", sentinel_direct, raising=False)
        monkeypatch.setattr(os, "open", fail_open)

        emb = _make_ram_only_embedding(
            backend_mod, backing, local_rows=local_rows, row_nbytes=row_nbytes
        )
        try:
            emb._ensure_ram_table_loaded()
            assert emb._ram_loaded is True
            assert np.array_equal(emb._ram_view, data[:local_rows])
        finally:
            if emb._ram_mmap is not None:
                emb._ram_view = None
                emb._ram_mmap.close()

        # Case 2: open succeeds, but pread fails with EINVAL in worker thread -> buffered fallback.
        monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
        monkeypatch.setattr(os, "open", real_open)
        monkeypatch.setattr(backend_mod, "_RAM_DIRECT_CHUNK_BYTES", 4096)

        def fail_pread(fd, buf_ptr, count, offset):
            ctypes.set_errno(errno.EINVAL)
            return -1

        monkeypatch.setattr(backend_mod, "_get_libc_pread", lambda: fail_pread)
        emb2 = _make_ram_only_embedding(
            backend_mod, backing, local_rows=local_rows, row_nbytes=row_nbytes, read_threads=4
        )
        try:
            emb2._ensure_ram_table_loaded()
            assert emb2._ram_loaded is True
            assert np.array_equal(emb2._ram_view, data[:local_rows])
        finally:
            if emb2._ram_mmap is not None:
                emb2._ram_view = None
                emb2._ram_mmap.close()

        # Case 3: unaligned file_offset (160 bytes) -> skips O_DIRECT, buffered succeeds.
        emb3 = _make_ram_only_embedding(
            backend_mod,
            backing,
            local_rows=local_rows,
            row_nbytes=row_nbytes,
            tp_start=1,  # offset = 160 bytes (not 4096-aligned)
        )
        try:
            emb3._ensure_ram_table_loaded()
            assert emb3._ram_loaded is True
            assert np.array_equal(emb3._ram_view, data[1 : 1 + local_rows])
        finally:
            if emb3._ram_mmap is not None:
                emb3._ram_view = None
                emb3._ram_mmap.close()

        # Case 4: SGLANG_SSD_STREAM_RAM_DIRECT_READ disabled -> buffered succeeds.
        emb4 = _make_ram_only_embedding(
            backend_mod,
            backing,
            local_rows=local_rows,
            row_nbytes=row_nbytes,
            direct_read=False,
        )
        try:
            emb4._ensure_ram_table_loaded()
            assert emb4._ram_loaded is True
            assert np.array_equal(emb4._ram_view, data[:local_rows])
        finally:
            if emb4._ram_mmap is not None:
                emb4._ram_view = None
                emb4._ram_mmap.close()

        # Case 5: truncated file must raise EOFError loudly, NOT fall back silently!
        truncated = tmp_path / "ple_truncated.bin"
        truncated.write_bytes(data[:10].tobytes())
        real_pread = ctypes.CDLL(None, use_errno=True).pread
        real_pread.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64)
        real_pread.restype = ctypes.c_ssize_t
        monkeypatch.setattr(backend_mod, "_get_libc_pread", lambda: real_pread)

        emb5 = _make_ram_only_embedding(
            backend_mod,
            truncated,
            local_rows=local_rows,
            row_nbytes=row_nbytes,
            read_threads=2,
        )
        with pytest.raises(EOFError, match="unexpected EOF"):
            emb5._ensure_ram_table_loaded()
        assert emb5._ram_loaded is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
