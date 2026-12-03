# Modifications relative to Penny Royal v3.1.7

This repository is a modified copy of Penny Royal v3.1.7 (tag
`pennyroyal-v3.1.7`, commit `ed41c9dd0f`). Every file added or changed since
that tag is listed below, as required by section 4(b) of the Apache License
2.0. `git diff pennyroyal-v3.1.7 -- <file>` shows the exact change.
Paths under `python/sglang/` are abbreviated to start at `kernels/` or `srt/`.

## New SM120 CUDA kernels and their Python wrappers (new files)

JIT CUDA sources under `kernels/jit/csrc/`, each loaded by the wrapper next to
it under `kernels/ops/`. Each wrapper has an on/off switch documented in
[SM120-SWITCHES.md](SM120-SWITCHES.md); off selects the v3.1.7 code path.

| Area | CUDA source | Wrapper |
|---|---|---|
| QSA sparse attention | `attention/qsa_sparse_gqa_decode_sm120.cuh`, `attention/qsa_compact_kv_sm120.cuh` | `attention/qsa_sparse_gqa_decode_sm120.py`, `attention/qsa_compact_kv_sm120.py` |
| HyperConnection | `elementwise/hc_mix_sm120.cuh`, `elementwise/hc_combine_apply_norm.cuh`, `elementwise/hc_cn_down_up_tc_sm120.cuh` | `elementwise/hc_mix_sm120.py`, `elementwise/hc_combine_apply_norm.py`, `elementwise/hc_cn_down_up_tc_sm120.py` |
| FP8 KV store | `elementwise/kvcache_fp8_store_sm120.cuh` | `elementwise/kvcache_fp8_store.py` |
| PLE post-processing | `elementwise/qwen4_ple_post_sm120.cuh` | `elementwise/qwen4_ple_post_sm120.py` |
| Dense GEMV | `gemm/bf16_gemv_sm120.cuh`, `gemm/mxfp8_w8a16_gemv_sm120.cuh` (MXFP8 & row-wise FP8 + fusions), `gemm/mxfp8_w8a16_gemv_silu_sm120.cuh` (MXFP8 & row-wise FP8 fused gate_up + SiLU), `gemm/rowwise_fp8_out_fuse_tc_sm120.cuh` (unified streaming TC GDN gated-RMSNorm + `out_proj` & QSA sigmoid + `o_proj`, M = 2..16) | `gemm/bf16_gemv_sm120.py`, `gemm/mxfp8_w8a16_gemv.py`, `gemm/mxfp8_w8a16_gemv_silu.py`, `gemm/rowwise_fp8_out_fuse_tc.py` |
| GDN decode | `mamba/fused_conv1d_gdn_decode_sm120.cuh` | `mamba/fused_conv1d_gdn_decode_sm120.py` |
| MoE | `moe/moe_w4a16_marlin_gemv_sm120.cuh`, `moe/bf16_moe_gemv_sm120.cuh`, `moe/moe_colaunch_sm120.cuh` (MXFP8 & row-wise FP8, M = 1..4), `moe/moe_topk_sum_shared_gate.cuh`, `moe/router_gemv_topk10_sm120.cuh`, `moe/align_small_m.cuh` | `moe/moe_w4a16_gemv.py`, `moe/bf16_moe_gemv.py`, `moe/moe_colaunch_sm120.py`, `moe/moe_sum_shared_gate.py`, `moe/router_gemv_topk10.py`, `moe/moe_align_small_m.py` |

## Changed upstream kernel files

- `kernels/jit/csrc/elementwise/fast_topk.cuh`, `kernels/ops/elementwise/fast_topk.py`: split-K radix top-k for long rows.
- `kernels/ops/attention/fla/layernorm_gated.py`: strided 3-D gate input, so the gate can be a view.
- `kernels/ops/attention/triton_gdn_fused_proj.py`: q/k/v/z/b/a as views of the fused projection for small batches.
- `kernels/ops/gemm/sm120_online_fp8.py`: cache eviction hints on two loads; optional dispatch of `rowwise_fp8_lm_head_logits` to the SM120 CUDA row-wise FP8 GEMV (`SGLANG_SM120_ROWWISE_FP8_GEMV`); preallocation hook for `SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC` split-K scratch; `rowwise_fp8_linear` SM120 `M > 16` dynamic FP8 `scaled_mm` path (`SGLANG_SM120_ROWWISE_FP8_PREFILL_MM`).
- `kernels/ops/mamba/mamba_state_indices_triton.py`: the replay-prep kernel also copies the optional track indices; docstring shortened.
- `kernels/ops/quantization/gptq_marlin_repack.py`: repack into caller-provided storage (in-place NVFP4 Marlin repack).
- `kernels/ops/speculative/__init__.py`: registers `sparse_verify.sparse_target_probs` and `sparse_verify.tree_speculative_sampling_target_only_sparse`.
- `kernels/ops/speculative/sparse_verify.py` (new, adapted from `aiueo52/sglang-rtxpro6000` `flash-next-fast`, Apache-2.0): Triton sparse target-only sampling verify (`_sparse_target_probs_kernel` and `_tree_sampling_target_only_sparse_kernel` with 1D token-id-ordered sort/gather draw) plus pure-PyTorch reference mirrors.
- `kernels/ops/speculative/gather_spec_extras.py`: adds a fused scatter kernel.
- `kernels/ops/speculative/topk1.py`: optional FR-Spec hot-token map and online-softmax top-1 `chain_probs` confidence output (adapted from `aiueo52/sglang-rtxpro6000`, Apache-2.0).
- `kernels/ops/speculative/reject_sampling.py`: optional device `vt_lens` prefix cap in `chain_speculative_sampling_triton` (adapted from `aiueo52/sglang-rtxpro6000`, Apache-2.0).

## Changed runtime files (integration of the kernels above)

- Attention: `srt/layers/attention/hybrid_linear_attn_backend.py`, `linear/gdn_backend.py`, `linear/kernels/gdn_flashinfer.py`, `qsa/graph_metadata.py`, `qsa/mqa.py`, `qsa/qsa_indexer.py`, `qsa/sparse_attn.py`, `qwen_sparse_attn_backend.py`: dispatch to the SM120 GDN and QSA kernels, QSA metadata inside the CUDA graph, direct b/a stash writes, strided WY input; opt-in key-split QSA MQA indexer prefill (`SGLANG_SM120_QSA_MQA_KSPLIT`, ported from `flash-next-fast` commit `0a758694d`, Copyright 2026 aiueo52 and contributors, Apache-2.0), opt-in paged QSA chunk-prefill (`SGLANG_SM120_QSA_PAGED_PREFILL`, ported from `flash-next-fast` commit `089550a57`, Copyright 2026 aiueo52 and contributors, Apache-2.0), host-passed `max_q` to eliminate per-layer `.item()` syncs, and opt-in SM120 QSA sparse prefill tiles (`SGLANG_SM120_QSA_PREFILL_SM120_TILES`).
- HyperConnection: `srt/layers/hyperconnection.py`, `srt/layers/hc_mix_triton.py`, `kernels/jit/csrc/elementwise/hc_combine_apply_norm.cuh`, `kernels/ops/elementwise/hc_combine_apply_norm.py`, `kernels/jit/csrc/elementwise/hc_cn_down_up_tc_sm120.cuh`, `kernels/ops/elementwise/hc_cn_down_up_tc_sm120.py`: dispatch to the CUDA mix and combine-norm kernels; opt-in `M = 2..16` single-launch persistent Tensor-Core combine+norm+down+up(+inject) and standalone mix kernel (`SGLANG_SM120_HC_CN_DOWN_UP_TC`); opt-in `M > 16` rowwise-FP8 `scaled_mm` mix path (`SGLANG_SM120_ROWWISE_FP8_PREFILL_MM`) and opt-in `M > 32` single-launch fused combine + per-branch RMSNorm prefill kernel (`SGLANG_SM120_HC_COMBINE_NORM_PREFILL`).
- MoE: `srt/layers/moe/fused_moe_triton/fused_marlin_moe.py`, `moe_runner/marlin.py`, `moe_runner/flashinfer_cutlass.py`: small-M Marlin-layout GEMV path, the BF16 draft-model MoE GEMV, and opt-in unzeroed `intermediate_cache13` when `expert_map is None` (`SGLANG_SM120_MARLIN_EMPTY_CACHE`).
- Quantization: `srt/layers/quantization/marlin_utils_fp4.py`, `modelopt_quant.py`: NVFP4-to-Marlin repack reuses the checkpoint storage (frees about 9.4 GB of VRAM); `fp8.py`, `unquant.py`: small-M GEMV dispatch; `w8a16_gemv.py`: opt-in SM120 M = 2..16 tile table overrides (`SGLANG_SM120_TRITON_W8A16_TUNED_M16`) for `(640, 2560)`, `(1280, 2560)`, and fused-norm `(2560, 6144)`.
- Memory and graphs: `srt/mem_cache/memory_pool.py` (fused FP8 KV store), `srt/mem_cache/qsa_kv_pool.py` (comment removed only), `srt/model_executor/cuda_graph_buffer_registry.py`, `forward_batch_info.py`, `runner/decode_cuda_graph_runner.py`, `runner_utils/buffers.py`, `srt/managers/overlap_utils.py`: fewer host-side copies around CUDA-graph replay; GPU-cached multimodal MRoPE positions (`forward_batch_info.py`).
- Models: `srt/models/qwen2_moe.py`, `qwen3_5.py`, `qwen4_exp.py`, `qwen4_exp_mtp.py`: call sites of the fast paths, MoE stream layout, QSA overlap, MTP draft-extend pruning.
- Speculative decoding: `srt/speculative/eagle_draft_cuda_graph_runner.py`, `eagle_draft_extend_cuda_graph_runner.py`, `eagle_info.py`, `eagle_utils.py` (`min_p` filtering in dense and sparse verify, opt-in sparse target-only verify dispatch behind `SGLANG_SM120_SPEC_SPARSE_VERIFY` / `SGLANG_SM120_SPEC_SPARSE_TOPK`, and VT-capped chain edges), `eagle_worker_common.py`, `eagle_worker_v2.py`, `base_spec_worker.py`, `adaptive_spec_params.py`, `adaptive_runtime_state.py`, `srt/managers/scheduler.py`, `srt/arg_groups/speculative_hook.py`, `srt/server_args.py`: fewer per-round copies and launches for top-k 1, `min_p` verify fidelity fix, opt-in sparse sampled verify, confidence step-width policy, CUDA-graph conditional draft-length stopping (DL), and verify-time MoE tail-row skip (VT).
- New speculative modules (ported/adapted from `aiueo52/sglang-rtxpro6000` `flash-next-fast`, Copyright 2026 aiueo52 and contributors, Apache-2.0): `srt/speculative/adaptive_confidence.py`, `dl_policy.py`, `dl_graph.py`, `dl_kernels.py`, `vt_policy.py`, `vt_kernels.py`, and adaptive configs `configs/pennyroyal/adaptive/w16_c1.json`, `w16_c4.json`.
- M=16 decode/verify kernel extension & VT `-1`/zero-weight/tail-row skip: `kernels/jit/csrc/moe/moe_w4a16_marlin_gemv_sm120.cuh`, `align_small_m.cuh`, `router_gemv_topk10_sm120.cuh`, `kernels/jit/csrc/gemm/bf16_gemv_sm120.cuh`, and their wrappers + `qsa_sparse_gqa_decode_sm120.py` / QSA call sites extended to M <= 16.

## Changes made for the public release (this commit)

- `srt/environ.py`: registers every switch this fork adds, adds the on/off parsers `EnvSwitch` / `EnvOptionalSwitch`, and stops startup when a renamed switch is set. The env-reading lines of the wrappers and runtime files above now go through `envs`; nothing else in them changed.
- `srt/plugins/__init__.py`: stops startup when `PENNY_PLE_BACKEND=nvme` and the NVMe PLE reader plugin did not load.
- `scripts/pennyroyal/verify_parity_suite.py` (new in this fork): documented, gate 4 reported as a smoke test, default port 8001.
- New: `scripts/pennyroyal/setup_sm120.sh`, `launch_sm120.sh` (updated with validated `opt-2026-12-02` startup/decode/prefill/sparse-verify defaults and `SPEC_MODE` selector), `bench_decode.py`, `bench_group_b_kernels.py` (rotating >= 4x L2 CUDA-graph kernel microbenchmark inspired by `hyperburst`, Apache-2.0), `gpu_power_log.sh`; `QUICKSTART.md`, `SM120-SWITCHES.md`, `NOTICE`, this file; `evidence/parity/` (stock v3.1.7 parity golden), `evidence/audit-2026-12-01/` (independent audit logs), `evidence/verify-2026-12-01/` (clean-clone verification), and `evidence/opt-2026-12-02/` (optimization campaign benchmark, roofline, parity, and pytest records).
- Changed: `BUILD.md` (quickstart pointer, `wheel_stub` step), `NVME-PLE.md` and `configs/pennyroyal/ple-backend.sh` (reader version), `scripts/pennyroyal/check_ple_nvme.py` (expected reader version), `PROVENANCE.md` (section on this fork), `README.md`.

## NVMe PLE reader (`tools/ple_nvme/`)

Penny Royal v3.1.7 shipped `sglang-ssd-stream` 0.2.0+pennyroyal2. This fork
ships 0.2.0+pennyroyal2.sm120opt1:

- `ssd_stream/src/sglang_ssd_stream/backend.py`, `qwen4.py`: optional host-RAM PLE table (with multi-threaded `O_DIRECT` `pread` loading and buffered fallback), spin-poll staging, CUDA-graph overlap of PLE staging, draft-prefix prefetch; switches read through `envs`.
- `ssd_stream/src/sglang_ssd_stream/config.py`: `ram_table_enabled()`, the automatic RAM-table decision (MemAvailable and cgroup v2 headroom).
- New: `ssd_stream/src/sglang_ssd_stream/cuda_signal.py` (host-mapped ready signal), `qwen4_lookup.py` (PLE row lookup).
- Version bump: `ssd_stream/Cargo.toml`, `ssd_stream/pyproject.toml`, `ssd_stream/src/sglang_ssd_stream/__init__.py`, `ssd_stream/tests/test_pennyroyal.py`; tests for the RAM-table decision in `ssd_stream/tests/test_config.py`.
- `README.md`, `ssd_stream/NOTICE`: describe these changes.

## Startup and weight-loading optimizations (Group A)

Ported from `aiueo52/sglang-rtxpro6000` (`flash-next-fast`, commit `b3048f436`, Apache License 2.0) and extended for `sglang-ssd-stream`:

- New: `srt/model_loader/moe_bulk_loader.py` (`BulkPlan`, `BulkLoader`, Triton byte-scatter loader for serialized ModelOpt NVFP4 MoE expert parameters over `O_DIRECT` extents); `test/registered/jit/sm120/test_sm120_startup_loader.py` (CPU unit tests).
- `srt/model_loader/weight_utils.py`: `resolve_safetensors_files` with `weight_name_filter`, `keys_by_file` + `SafetensorsReadStats` across the safetensors iterators, and `_WeightDirectReadHandle` / `_direct_read_safetensors_weights` (`O_DIRECT` + `preadv` reader with mmap fallback).
- `srt/model_loader/loader.py`: `Source.mtp_weight_name_filter`, `ResolvedSource.keys_by_file`, `_resolve_source`, MTP CUDA pre/post-release, `_prepare_bulk_load`, `load_model` bulk-load wiring, and optional `SGLANG_LOAD_CHECKSUM` verification.
- `srt/models/qwen3_5_mtp.py`, `srt/models/qwen4_exp_mtp.py`: `_is_mtp_checkpoint_weight` and `Qwen4ExpForCausalLMMTP.accepts_mtp_checkpoint_weight`.
- `srt/models/qwen4_exp.py`: `_ExpertMapIndex` (`SGLANG_EXPERT_MAP_INDEX`) and `_bulk_expert_weight_router` for `Qwen4ExpForConditionalGeneration`.
- `srt/layers/quantization/utils.py`: on-device `swizzle_blockscale` (`SGLANG_SWIZZLE_ON_DEVICE`).
- `srt/model_executor/model_runner.py`: load-begin `gc.freeze()` (`SGLANG_LOAD_GC_FREEZE`).
- `srt/model_executor/runner/base_cuda_graph_runner.py`, `srt/managers/scheduler.py`: `graph_capture_gc_phase()` coalescing explicit GC across startup CUDA graph captures (`SGLANG_GRAPH_GC_COLLECT=once`).
- `srt/environ.py`, `SM120-SWITCHES.md`: registered and documented all startup and `SSD_STREAM_RAM_DIRECT_READ` / `SSD_STREAM_RAM_READ_THREADS` switches.
- `test/registered/unit/model_loader/test_prefetch_checkpoints.py`: updated mock target from `_prepare_weights` to `_resolve_source`.
