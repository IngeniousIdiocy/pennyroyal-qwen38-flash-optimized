# SM120 runtime switches

Every environment variable this fork adds on top of Penny Royal v3.1.7. They are
registered in `python/sglang/srt/environ.py` (section "SM120 decode fast
paths"), except `SGLANG_SSD_STREAM_RAM_TABLE`, which the NVMe PLE reader
resolves itself.

**One rule for on/off switches.** The name says what the feature is.
`1`, `true`, `yes`, `on` enable it; `0`, `false`, `no`, `off` disable it (case
does not matter). Any other value is ignored with a warning and the default
applies. Every fast path also checks its own shape, dtype and device support at
the call site, so "on" means "used where supported".

With every variable unset, the kernels and paths that run are the same as at
commit `0ae003570`. The one intended difference is `SGLANG_SSD_STREAM_RAM_TABLE`,
whose default changed from on to `auto` (see below).

## Renamed in this commit

The old spellings parsed values inconsistently (for example
`SGLANG_SM120_MOE_W4A16_GEMV=true` disabled the kernel). They are not
forwarded: if an old name is set, startup stops with an error that names the new
one. Values `0` and `1` keep their meaning under the new names.

| Old name (at `0ae003570`) | Old parsing | New name | Default |
|---|---|---|---|
| `SGLANG_SM120_MOE_W4A16_GEMV` | on only for `1` | `SGLANG_SM120_MOE_MARLIN_GEMV` | on |
| `SGLANG_SM120_ZERO_COPY_QKVZBA` | on only for `1` | `SGLANG_SM120_GDN_QKVZBA_VIEWS` | on |
| `SGLANG_SM120_GDN_WY_STRIDED_QKV` | on only for `1` | `SGLANG_SM120_GDN_WY_STRIDED_INPUT` | on |
| `SGLANG_SM120_MOE_CRITICAL_PDL_STREAM` | on only for `1` | `SGLANG_SM120_MOE_SHARED_EXPERT_ALT_STREAM` | on |
| `SGLANG_SM120_MTP_PRUNE_DRAFT_EXTEND` | off only for `0` | `SGLANG_SM120_MTP_DRAFT_EXTEND_PRUNING` | on |
| `SGLANG_SM120_QSA_IN_GRAPH_META` | off only for `0` | `SGLANG_SM120_QSA_GRAPH_METADATA` | on |
| `SGLANG_SM120_MOE_SINGLE_STREAM` | on only for `1` | `SGLANG_SM120_MOE_SINGLE_PDL_STREAM` | off (opt-in) |
| `SGLANG_SM120_GDN_FUSE_NORM` | on only for `1` | `SGLANG_SM120_GDN_FUSED_GATED_NORM` | off (opt-in) |
| `SGLANG_SSD_STREAM_FAST_GRAPH_SIGNAL` | off only for `0` | `SGLANG_SSD_STREAM_GRAPH_READY_SIGNAL` | on |
| `SGLANG_SSD_STREAM_GRAPH_OVERLAP` | on only for `1` | `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP` | off (opt-in) |
| `SGLANG_SSD_STREAM_RAM_HUGEPAGE` | off only for `0` | `SGLANG_SSD_STREAM_RAM_TABLE_HUGEPAGES` | on |
| `SGLANG_SSD_STREAM_STAGE_A_PREFIX` | off only for `0` | `SGLANG_SSD_STREAM_DRAFT_PREFIX_PREFETCH` | automatic |
| `SGLANG_SSD_STREAM_SPIN_POLL` | on only for `1` | `SGLANG_SSD_STREAM_STAGING_SPIN_POLL` | automatic |

The other switches kept their names. They already accepted `0`/`false`/`off`
as off; the only spelling whose meaning changed is `no` (and `n`), which used
to leave them on and now turns them off.

## Off by default (opt-in)

The following switches are off in `environ.py` unless set:

- Decode/staging opt-ins carried from `0ae003570`:
  `SGLANG_SM120_MOE_SINGLE_PDL_STREAM`, `SGLANG_SM120_GDN_FUSED_GATED_NORM` and
  `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP`.
- Row-wise FP8 decode GEMV & fusion opt-ins:
  `SGLANG_SM120_ROWWISE_FP8_GEMV`, `SGLANG_SM120_ROWWISE_FP8_FUSIONS`,
  `SGLANG_SM120_ROWWISE_FP8_GEMV_SILU`, `SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC`,
  and `SGLANG_SM120_TRITON_W8A16_TUNED_M16`.
- Sparse sampled verify opt-ins:
  `SGLANG_SM120_SPEC_SPARSE_VERIFY` and `SGLANG_SM120_SPEC_SPARSE_TOPK`.
- Prefill opt-ins:
  `SGLANG_SM120_ROWWISE_FP8_PREFILL_MM`, `SGLANG_SM120_QSA_MQA_KSPLIT`,
  `SGLANG_SM120_QSA_PAGED_PREFILL`, `SGLANG_SM120_QSA_PREFILL_SM120_TILES`,
  `SGLANG_SM120_HC_COMBINE_NORM_PREFILL`, and `SGLANG_SM120_MARLIN_EMPTY_CACHE`.
- Persistent Tensor-Core HyperConnection opt-in:
  `SGLANG_SM120_HC_CN_DOWN_UP_TC`.

**Validated `launch_sm120.sh` defaults (`opt-2026-12-02`).** Code defaults in
`environ.py` stay conservative (all 89 fork switches match the tables below),
while `scripts/pennyroyal/launch_sm120.sh` enables the GPU-validated,
parity-passing optimization stack from
[evidence/opt-2026-12-02/](evidence/opt-2026-12-02/README.md) (every setting is
overridable via the caller's environment):

- Fast startup (Group A): `SGLANG_MTP_INDEX_PLAN=1`,
  `SGLANG_SSD_STREAM_RAM_DIRECT_READ=1`, `SGLANG_WEIGHT_DIRECT_READ=1`,
  `SGLANG_MOE_BULK_LOAD=1`, `SGLANG_EXPERT_MAP_INDEX=1`,
  `SGLANG_BULK_HEADER_SCRATCH=1`, `SGLANG_LOAD_GC_FREEZE=1`,
  `SGLANG_GRAPH_GC_COLLECT=once`.
- Decode kernels & draft quant (Group B + Second-Crack #1 + B4):
  `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP=1`, `SGLANG_SM120_HC_CN_DOWN_UP_TC=1`,
  `SGLANG_SM120_GDN_PDL_NORM=0`, `SGLANG_SM120_ROWWISE_FP8_GEMV=1`,
  `SGLANG_SM120_ROWWISE_FP8_GEMV_SILU=1`, `SGLANG_SM120_ROWWISE_FP8_FUSIONS=1`,
  `SGLANG_SM120_MOE_COLAUNCH_MAX_M=1`, and
  `--speculative-draft-model-quantization modelopt_fp4`.
- Sparse sampled verify (Group D1): `SGLANG_SM120_SPEC_SPARSE_VERIFY=1`,
  `SGLANG_SM120_SPEC_SPARSE_TOPK=1`.
- Cold prefill (Group E): `SGLANG_SM120_ROWWISE_FP8_PREFILL_MM=1`,
  `SGLANG_SM120_QSA_MQA_KSPLIT=1`, `SGLANG_SM120_QSA_PAGED_PREFILL=1`,
  `SGLANG_SM120_QSA_PREFILL_SM120_TILES=1`,
  `SGLANG_SM120_HC_COMBINE_NORM_PREFILL=1`, `SGLANG_SM120_MARLIN_EMPTY_CACHE=1`.
- Speculative mode (`SPEC_MODE`, default `adaptive`): selects Confidence
  adaptive widths `[3, 7, 15]` (`SGLANG_ADAPTIVE_POLICY=confidence`,
  `SGLANG_ADAPTIVE_STEP_A=6.404`, `SGLANG_ADAPTIVE_STEP_B=0.706`,
  `configs/pennyroyal/adaptive/w16_c1.json`); `SPEC_MODE=adaptive_dl` adds
  `SGLANG_RND_DL_TAU_BY_S=3:0,7:0.15,15:0.35` and `SGLANG_RND_DL_STEPUP=0`;
  `w4` and `w8` select fixed verify widths 4 and 8.
- **Measured-off / kept disabled:** `SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC` and
  `SGLANG_SM120_TRITON_W8A16_TUNED_M16` stay off (measured slower than
  `SGLANG_SM120_GDN_PDL_NORM=0` / stock Triton across M = 4..16),
  `SGLANG_SM120_MOE_COLAUNCH_MAX_M` stays `1` (measured slower at `4` due to
  lost dual-stream overlap with Marlin MoE), and `SGLANG_RND_DL_STEPUP` /
  `SGLANG_RND_DL_HOSTW` stay off.

## Kernel fast paths

"Off" means the call site uses the code path that Penny Royal v3.1.7 uses. One
exception: with `MOE_MARLIN_GEMV` off, the Marlin fused MoE still aligns M = 2..8
batches with this fork's `moe_align_small_m` kernel, which has no switch.

The last two columns are what torch-profiler captures of a greedy code request
showed on 2026-12-01 (the RAM table on in both). "Runs in MTP verify": 40 decode
steps of `launch_sm120.sh` at its defaults. With NEXTN MTP every target forward
is a verify of 4 tokens for one request (M = 4); only the one-layer MTP draft
model runs at M = 1. "Runs in serial decode": 60 decode steps of the same launch
with the speculative-decoding flags removed, so every target forward is one
token (M = 1); records in
[evidence/verify-2026-12-01/healthy-window](evidence/verify-2026-12-01/healthy-window/README.md).

Serial decode reaches four of the paths that MTP verify never takes: the fused
Conv1D + GDN decode, `PLE_POST_FUSE`, `HC_CN_MIX_FUSE` in every layer, and the
M = 1 Marlin GEMV variants. `MOE_COLAUNCH`, `FUSED_CONV_GDN_NORM` and the MXFP8
family stay unreached there too. In serial decode, turning off `MOE_COLAUNCH`,
`FUSED_CONV_GDN`, `PLE_POST_FUSE` and `HC_CN_MIX_FUSE` lowered greedy decode from
206.1 tok/s (204.3–207.0) to 199.5 (198.3–200.5) on code and from 206.5
(205.6–207.2) to 198.7 (198.2–200.0) on prose, n = 9 each: 4.85 against
5.01–5.03 ms per token. The M = 1 Marlin GEMV variants have no switch of their
own (`MOE_MARLIN_GEMV` turns off the GEMV at every M), so they were on in both.

The `no` rows in the MTP column are fast paths that the measured configuration
never takes. A launch with eight of them off (`MOE_COLAUNCH`, `GDN_NORM_OUT_FUSE`,
`QSA_SIGMOID_OUT_FUSE`, `GDN_IN_PROJ_FOLD`, `MXFP8_GEMV_SILU`,
`FUSED_CONV_GDN`, `PLE_POST_FUSE`, `QSA_COMPACT_KV`) and also
`MOE_SUM_SHARED_GATE` measured 417.8 tok/s (397.6–425.9) at 8.48 ms per round
on greedy code, against 412.8 (398.1–432.9) at 8.57 at defaults, n = 9 each,
acceptance 3.55 in both. Their kernels are still tested in isolation (see
[Kernel tests](#kernel-tests)).

| Variable | Default | When on | When off (fallback) | Read at | Runs in MTP verify (measured config) | Runs in serial decode (speculation off, M = 1) |
|---|---|---|---|---|---|---|
| `SGLANG_SM120_MOE_MARLIN_GEMV` | on | SM120 GEMV for the NVFP4 Marlin-layout MoE experts at small M (decode and verify), including the W2 split-K reduce | Marlin fused MoE (`fused_marlin_moe`) | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:50` | yes: W13 and W2, 48 launches each per round | yes: W13 with top-k (M = 1 mode 7) and W2 (M = 1 mode 15), 48 each per step |
| `SGLANG_SM120_FUSE_ROUTER_W13` | on (also needs `MOE_MARLIN_GEMV`) | router output feeds the W13 GEMV in one launch | separate router and W13 launches | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:58` | yes: the W13 launch takes the router logits | yes |
| `SGLANG_SM120_MOE_COLAUNCH` | on | router + shared-expert up, then W13 + shared-expert down, co-launched in single grids for M in {1, 2, 3, 4} (MXFP8; row-wise FP8 also requires `ROWWISE_FP8_FUSIONS`) | separate MoE and shared-expert launches | `python/sglang/kernels/ops/moe/moe_colaunch_sm120.py:25` | no at defaults: verify is M = 4, above `MOE_COLAUNCH_MAX_M` = 1, and row-wise FP8 co-launch is gated by `ROWWISE_FP8_FUSIONS` | no at defaults: online FP8 is rowwise (`ROWWISE_FP8_FUSIONS` off); set `ROWWISE_FP8_FUSIONS=1` (and `MOE_COLAUNCH_MAX_M=4` for verify) to engage |
| `SGLANG_SM120_MOE_SUM_SHARED_GATE` | on | fused sum of routed output and gated shared-expert output | unfused sum and gate | `python/sglang/kernels/ops/moe/moe_sum_shared_gate.py:18` | yes, as the shared gate fused into the W2 launch; the standalone sum kernel does not run | yes, fused into the W2 launch as in verify |
| `SGLANG_SM120_MOE_SHARED_EXPERT_ALT_STREAM` | on | shared expert runs on the alternate stream so the routed-expert chain stays on the main stream | shared expert on the main stream | `python/sglang/srt/models/qwen2_moe.py:865` | not visible in a kernel trace (stream placement only) | not visible in a kernel trace |
| `SGLANG_SM120_MOE_SINGLE_PDL_STREAM` | off | opt-in: shared expert, router, W13 and W2 on one PDL stream for M <= 4 | two-stream path above | `python/sglang/srt/models/qwen2_moe.py:808` | no (off) | no (off) |
| `SGLANG_SM120_ROUTER_GEMV_TOPK` | on | SM120 router GEMV with top-10 selection | upstream router GEMM + top-k | `python/sglang/kernels/ops/moe/router_gemv_topk10.py:14` | yes: 48 router launches per round, 3 in the draft layer | yes: 48 router launches per step (GEMV only; top-k is taken in the W13 launch) |
| `SGLANG_SM120_ROUTER_FUSED_TOPK` | on | router kernel variant with top-k fused in (mode 4) | variant chosen by `ROUTER_V2` | `python/sglang/kernels/ops/moe/router_gemv_topk10.py:16` | yes, in the M = 1 draft layer | no: the target router runs GEMV-only for the fused W13 launch, and there is no draft layer |
| `SGLANG_SM120_ROUTER_V2` | on | router kernel variant 0 when fused top-k is off | variant 1 | `python/sglang/kernels/ops/moe/router_gemv_topk10.py:15` | no effect at defaults (only picks the variant when `ROUTER_FUSED_TOPK` is off) | no effect at defaults |
| `SGLANG_SM120_BF16_MOE_GEMV` | on | BF16 MoE GEMV for the unquantized draft-model experts | FlashInfer CUTLASS fused MoE | `python/sglang/kernels/ops/moe/bf16_moe_gemv.py:18` | yes: the MTP draft layer's BF16 experts, 3 rounds of W13 and W2 | no: no draft model; the target experts are NVFP4 |
| `SGLANG_SM120_BF16_GEMV` | on | BF16 GEMV for small-M unquantized linears | upstream BF16 GEMM | `python/sglang/kernels/ops/gemm/bf16_gemv_sm120.py:18` | yes: GDN `in_proj_ba` (36 per round) and 2 other small linears | yes: 36 GDN `in_proj_ba` per step and 2 other small linears |
| `SGLANG_SM120_BF16_GEMV_V2` | on | BF16 GEMV dispatch mode 0 | dispatch mode -1 | `python/sglang/kernels/ops/gemm/bf16_gemv_sm120.py:19` | yes (mode 0 kernels) | yes |
| `SGLANG_SM120_MXFP8_GEMV` | on | W8A16 GEMV for small-M linears with MXFP8 weights (one scale per 32 values); also gates the MXFP8 paths of the three fusions below | upstream rowwise-FP8 GEMM | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:18` | the GEMV itself no: the online-FP8 linears are rowwise and run upstream's `w8a16_gemv`; the switch still gates `GDN_PDL_NORM` | no, same reason as under MTP: the dense linears are rowwise FP8 and run `_w8a16_gemv_kernel` (42 % of GPU time) |
| `SGLANG_SM120_ROWWISE_FP8_GEMV` | off | opt-in: SM120 CUDA W8A16 GEMV for row-wise FP8 dense linears and `lm_head` at M = 1..4 | upstream Triton `_w8a16_gemv_kernel` | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:34` | no (off) | no (off) |
| `SGLANG_SM120_ROWWISE_FP8_FUSIONS` | off | opt-in: enables row-wise FP8 mode for `GDN_NORM_OUT_FUSE`, `QSA_SIGMOID_OUT_FUSE`, `GDN_IN_PROJ_FOLD` and `MOE_COLAUNCH` | MXFP8-only fusion paths (idle on row-wise online FP8) | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:38` | no (off) | no (off) |
| `SGLANG_SM120_ROWWISE_FP8_GEMV_SILU` | off | opt-in: fused row-wise FP8 `gate_up + SiLU(gate) * up` GEMV for shared-expert MLP at M = 1..8 | separate `gate_up` GEMV then `SiluAndMul` | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv_silu.py:110` | no (off) | no (off) |
| `SGLANG_SM120_ROWWISE_FP8_OUT_FUSE_TC` | off | opt-in: unified SM120 streaming Tensor-Core kernel fusing GDN per-head gated RMSNorm + `out_proj` and QSA sigmoid gate + `o_proj` for row-wise FP8 at M = 2..16 (`BLOCK_N=64`, `K_chunk=128`, `SPLIT_K=6/8`; keeps M = 1 on v1) | separate norm/gate + Triton `w8a16_gemv` (or v1 `GDN_NORM_OUT_FUSE` / `QSA_SIGMOID_OUT_FUSE`) | `python/sglang/kernels/ops/gemm/rowwise_fp8_out_fuse_tc.py:44` | no (off) | no (off; M = 2..16 only) |
| `SGLANG_SM120_TRITON_W8A16_TUNED_M16` | off | opt-in: SM120-tuned Triton `w8a16_gemv` M = 2..16 tile table overrides for `(640, 2560)` QSA indexer, `(1280, 2560)` shared-expert `gate_up`, and fused-norm `(2560, 6144)` (`(2560, 640)` unchanged) | donor `_BY_SHAPE` / `_BY_SHAPE_M16` / `_FUSED_NORM_BY_SHAPE` tables | `python/sglang/srt/layers/quantization/w8a16_gemv.py:536` | no (off) | no (off; M = 2..16 only) |
| `SGLANG_SM120_GDN_NORM_OUT_FUSE` | on | GDN gated norm fused into the out_proj GEMV (MXFP8; row-wise FP8 up to `GDN_NORM_OUT_FUSE_MAX_M` when `ROWWISE_FP8_FUSIONS` is on) | separate norm and GEMV | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:19`, `:639` | no at defaults (needs MXFP8 or `ROWWISE_FP8_FUSIONS=1`) | no at defaults (needs MXFP8 or `ROWWISE_FP8_FUSIONS=1`) |
| `SGLANG_SM120_GDN_PDL_NORM` | on | GDN gated norm as a PDL kernel ahead of the GEMV | unfused norm (or v3.1.7 Triton `_norm_out_proj_fused`) | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:496` | yes: 36 per round | yes: 36 per step |
| `SGLANG_SM120_QSA_SIGMOID_OUT_FUSE` | on | QSA sigmoid gate fused into the o_proj GEMV (MXFP8; row-wise FP8 up to `QSA_SIGMOID_OUT_FUSE_MAX_M` when `ROWWISE_FP8_FUSIONS` is on) | separate gate and GEMV | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:24`, `:728` | no at defaults (needs MXFP8 or `ROWWISE_FP8_FUSIONS=1`) | no at defaults (needs MXFP8 or `ROWWISE_FP8_FUSIONS=1`) |
| `SGLANG_SM120_GDN_IN_PROJ_FOLD` | on | GDN in_proj GEMV writes its BF16 auxiliary output in the same launch (MXFP8; row-wise FP8 for M <= 4 when `ROWWISE_FP8_FUSIONS` is on) | separate launches | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:416`, `:823` | no at defaults (needs MXFP8 or `ROWWISE_FP8_FUSIONS=1`) | no at defaults (needs MXFP8 or `ROWWISE_FP8_FUSIONS=1`) |
| `SGLANG_SM120_MXFP8_GEMV_SILU` | on | W8A16 GEMV with fused SiLU-and-mul (shared-expert up projection, MXFP8 weights) | GEMM then SiLU-and-mul | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv_silu.py:18` | no: needs MXFP8 weights | no: needs MXFP8 weights |
| `SGLANG_SM120_FUSED_CONV_GDN` | on | fused causal Conv1D + GDN recurrent decode kernel | upstream conv then GDN decode | `python/sglang/kernels/ops/mamba/fused_conv1d_gdn_decode_sm120.py:13` | no: plain-decode (one token per request) path; MTP verify runs the conv update and FlashInfer's GDN kernel | yes: 36 per step, 2.1 % of GPU time |
| `SGLANG_SM120_FUSED_CONV_GDN_NORM` | on | the fused kernel above also applies the gated norm | norm applied separately | `python/sglang/kernels/ops/mamba/fused_conv1d_gdn_decode_sm120.py:14` | no (part of `FUSED_CONV_GDN`) | no: the fused kernel runs without the norm (`kFuseGatedNorm` false) and the norm runs separately; the model passes the norm inputs only with `GDN_FUSED_GATED_NORM` on and an MXFP8 `out_proj` (`python/sglang/srt/models/qwen3_5.py:954`) |
| `SGLANG_SM120_GDN_FUSED_GATED_NORM` | off | opt-in: gated RMSNorm fused into the GDN attention call at decode (M = 1, FP8 out_proj) | norm after attention | `python/sglang/srt/models/qwen3_5.py:954` | no (off) | no (off) |
| `SGLANG_SM120_GDN_DIRECT_BA_STASH` | on | target-verify writes b/a straight into persistent FlashInfer recovery stash views | stash filled by a copy | `python/sglang/srt/layers/attention/linear/gdn_backend.py:649` | not visible in a kernel trace (removes a copy) | not used (target-verify only) |
| `SGLANG_SM120_GDN_WY_STRIDED_INPUT` | on | FlashInfer GDN WY output-only kernel reads strided QKV without a contiguous copy | contiguous copy first | `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py:474` | not visible in a kernel trace (removes a copy) | not used (the WY kernel is the verify kernel) |
| `SGLANG_SM120_GDN_QKVZBA_VIEWS` | on | for batch <= 4, q/k/v/z/b/a are views into the fused projection output | upstream Triton split kernel | `python/sglang/kernels/ops/attention/triton_gdn_fused_proj.py:298` | yes: the Triton split kernel does not run in decode | yes: the Triton split kernel runs only in prefill |
| `SGLANG_SM120_HC_MIX_CUDA` | on | CUDA HyperConnection mix kernel; also gates `HC_CN_MIX_FUSE` | Triton HyperConnection mix | `python/sglang/kernels/ops/elementwise/hc_mix_sm120.py:14` | yes | yes |
| `SGLANG_SM120_HC_CN_MIX_FUSE` | on | combine-norm fused with the next mix | separate launches | `python/sglang/kernels/ops/elementwise/hc_mix_sm120.py:15` | yes, in the M = 1 draft layer only (`HC_CN_MAX_M` = 1) | yes: in every layer (`hc_mix_cn` kernels, 7.6 % of GPU time) |
| `SGLANG_SM120_HC_CN_DOWN_UP_TC` | off | opt-in: single-launch persistent Tensor-Core (`mma.sync.m16n8k16`) HyperConnection fused combine+norm+down+up(+inject) and standalone mix for M = 2..16 | `hc_mix_sm120` (M = 2..8) or Triton `hc_mix_triton` / `hc_norm_mix2` (M = 9..16) | `python/sglang/kernels/ops/elementwise/hc_cn_down_up_tc_sm120.py:99`, `:138` | no (off) | no (off; M = 2..16 only) |
| `SGLANG_SM120_HC_COMBINE_NORM` | on | fused HyperConnection combine + apply + norm | upstream combine and norm | `python/sglang/kernels/ops/elementwise/hc_combine_apply_norm.py:18` | yes | yes: 95 launches in 59 steps; the other combine-norms are fused into the `hc_mix_cn` kernels |
| `SGLANG_SM120_HC_COMBINE_NORM_PREFILL` | off | opt-in: single-launch fused HyperConnection combine + per-branch Gemma RMSNorm for prefill (`M > 32`), avoiding the 84 MB `out_residual` HBM re-read per layer | separate `hc_combine` and `grouped_gemma_rmsnorm` launches | `python/sglang/kernels/ops/elementwise/hc_combine_apply_norm.py:118` | no (off; prefill `M > 32` only) | no (off; prefill `M > 32` only) |
| `SGLANG_SM120_MARLIN_EMPTY_CACHE` | off | opt-in: allocate Marlin MoE `intermediate_cache13` with `torch.empty` instead of `torch.zeros` when `expert_map is None` (EP=1, unmasked top-k routing; skips ~210 MB zero-fill per layer at `M = 4096`) | `torch.zeros` allocation for `intermediate_cache13` | `python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py:397` | no (off; `M <= 8` uses `MOE_MARLIN_GEMV`) | no (off) |
| `SGLANG_SM120_PLE_POST_FUSE` | on | fused PLE post-processing (Qwen4 per-layer embedding) | upstream PLE post path | `python/sglang/kernels/ops/elementwise/qwen4_ple_post_sm120.py:13` | no: needs one token per request; verify has four | yes: both stages, once per step |
| `SGLANG_SM120_FUSED_FP8_KV_STORE` | on | FP8 quantization fused with the paged KV-cache scatter | quantize, then store | `python/sglang/kernels/ops/elementwise/kvcache_fp8_store.py:18` | yes | yes: 12 per step |
| `SGLANG_SM120_QSA_SPARSE_GQA_DECODE` | on | SM120 QSA sparse GQA decode kernel | upstream QSA sparse attention | `python/sglang/kernels/ops/attention/qsa_sparse_gqa_decode_sm120.py:13` | yes: verify and draft | yes: 12 per step |
| `SGLANG_SM120_QSA_COMPACT_KV` | on | compact KV gather for QSA | upstream gather | `python/sglang/kernels/ops/attention/qsa_compact_kv_sm120.py:18` | no: only the TRT-LLM attention path uses it, and sparse GQA decode takes up to 16 query rows | no |
| `SGLANG_SM120_QSA_GRAPH_METADATA` | on | QSA forward metadata built inside the CUDA graph at batch size 1 | metadata built on the host before replay | `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:1190`, `:2473` | yes: the in-graph metadata kernels run | yes |
| `SGLANG_SM120_QSA_HI_PRI_STREAM` | on | QSA indexer runs on a high-priority stream when it overlaps the main chain | the model's ordinary alternate stream | `python/sglang/srt/models/qwen4_exp.py:2053` | not visible in a kernel trace (stream placement only) | not visible in a kernel trace |
| `SGLANG_SM120_QSA_MQA_KSPLIT` | off | opt-in: key-split QSA MQA indexer prefill targeting 4 CTAs/SM on both absolute (`_tilelang_qsa_mqa_prefill_ksplit_kernel`, ported from `flash-next-fast` `0a758694d`) and relative prefill paths (bit-identical logits) | single-grid absolute prefill and 2-wave relative prefill | `python/sglang/srt/layers/attention/qsa/mqa.py:507`, `:550` | no (off; prefill only) | no (off; prefill only) |
| `SGLANG_SM120_QSA_OVERLAP_KV_STORE` | on | K/V store issued on the main stream while the indexer runs (decode, verify) | KV stored inside attention | `python/sglang/srt/models/qwen4_exp.py:2078` | not visible in a kernel trace (stream placement only) | not visible in a kernel trace |
| `SGLANG_SM120_QSA_PAGED_PREFILL` | off | opt-in: paged QSA chunk-prefill reads the KV pool in place via `req_to_token` (ported from `flash-next-fast` `089550a57`), eliminating per-layer `req_pool_indices.tolist()` syncs and full-context K/V `index_select` copies (bitwise identical output) | packed full-context K/V `index_select` copy before `_sparse_gqa_chunk_prefill` | `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:1912` | no (off; chunked prefill only) | no (off; chunked prefill only) |
| `SGLANG_SM120_QSA_PREFILL_SM120_TILES` | off | opt-in: SM120 `(BLOCK_N=32, num_warps=4, num_stages=2)` tile config for QSA sparse prefill at `total_q > 512` | L20/H20 fallback `(BLOCK_N=16, num_warps=1, num_stages=2)` | `python/sglang/srt/layers/attention/qsa/sparse_attn.py:38` | no (off; prefill `total_q > 512` only) | no (off; prefill `total_q > 512` only) |
| `SGLANG_SM120_ROWWISE_FP8_PREFILL_MM` | off | opt-in: dynamic per-token FP8 activation quant + CUTLASS SM120 `fp8_scaled_mm` for `M > 16` rowwise-FP8 linears (used by HyperConnection `mix_down` and `mix_up`), eliminating transient FP8->FP32->BF16 weight dequantization and BF16 GEMM | dequantize rowwise-FP8 weights to BF16 and run `F.linear` | `python/sglang/kernels/ops/gemm/sm120_online_fp8.py:311` | no (off; prefill `M > 16` only) | no (off; prefill `M > 16` only) |
| `SGLANG_SM120_FAST_TOPK_SPLITK` | on | split-K radix top-k for long rows (QSA index selection) | single-pass top-k | `python/sglang/kernels/ops/elementwise/fast_topk.py:11` | yes: 13 per round | yes: 12 per step |
| `SGLANG_SM120_MTP_DRAFT_EXTEND_PRUNING` | on | MTP draft-extend runs only the last accepted token per request (TP1, one MTP layer); changes draft proposals, not the verified target output | draft-extend over all draft positions | `python/sglang/srt/models/qwen4_exp_mtp.py:307` | not visible in a kernel trace (changes how many draft tokens run) | not applicable (no MTP) |
| `SGLANG_SM120_SPEC_SPARSE_VERIFY` | off | opt-in: target-only sampling verify over the top-KP logits (`KP = max(16, next_pow2(max_top_k + 8))`) when every request in the batch has `1 <= top_k <= 248`, avoiding full-vocabulary softmax/renorm/final-draw passes (adapted from `aiueo52/sglang-rtxpro6000`) | dense full-vocabulary target-only verify in `eagle_sample` | `python/sglang/srt/speculative/eagle_utils.py:683` | no (off; sampled MTP verify only, greedy unchanged) | not applicable (no MTP) |
| `SGLANG_SM120_SPEC_SPARSE_TOPK` | off | opt-in: use FlashInfer radix `top_k` (`sorted=True, deterministic=True`) inside sparse verify instead of `torch.topk` (requires `SGLANG_SM120_SPEC_SPARSE_VERIFY` and FlashInfer) | `torch.topk` inside `sparse_target_probs` | `python/sglang/srt/speculative/eagle_utils.py:830` | no (off; requires `SPEC_SPARSE_VERIFY`) | not applicable (no MTP) |

## Tuning values (integers)

Kernel parameters, not switches. Only the defaults were measured.

| Variable | Default | Meaning | Read at |
|---|---|---|---|
| `SGLANG_SM120_FAST_TOPK_SPLITS` | 24 | number of split-K partitions | `python/sglang/kernels/ops/elementwise/fast_topk.py:12` |
| `SGLANG_SM120_FAST_TOPK_MIN_COLS` | 4096 | split-K is used for rows at least this long | `python/sglang/kernels/ops/elementwise/fast_topk.py:13` |
| `SGLANG_SM120_FAST_TOPK_MAX_BATCH` | 16 | split-K is used up to this batch size | `python/sglang/kernels/ops/elementwise/fast_topk.py:14` |
| `SGLANG_SM120_FUSED_CONV_GDN_VTILES` | 4 | V tiles per block in the fused Conv1D + GDN kernel | `python/sglang/kernels/ops/mamba/fused_conv1d_gdn_decode_sm120.py:15` |
| `SGLANG_SM120_GDN_NORM_OUT_FUSE_MAX_M` | 1 | largest M (clamped at 8) for row-wise FP8 `GDN_NORM_OUT_FUSE` (default 1: CUDA wins at M=1; Triton `_norm_out_proj_fused` wins at M=2..8 when `GDN_PDL_NORM=0`) | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:676` |
| `SGLANG_SM120_HC_MIX_CN_MODE` | 17 | HyperConnection combine-norm kernel variant | `python/sglang/kernels/ops/elementwise/hc_mix_sm120.py:20` |
| `SGLANG_SM120_HC_CN_MAX_M` | 1 | largest M (clamped at 8; verified for 1..4) for the fused combine-norm path (microbench: wins at M=1 `-138 us` and M=2 `-25 us`, regresses at M=4 `+109 us`, so optimal cap is 2, not 4) | `python/sglang/kernels/ops/elementwise/hc_mix_sm120.py:143` |
| `SGLANG_SM120_HC_MIX_MULTI_MODE` | 44 | HyperConnection multi-token mix kernel variant | `python/sglang/kernels/ops/elementwise/hc_mix_sm120.py:22` |
| `SGLANG_SM120_MOE_COLAUNCH_MAX_M` | 1 | largest M (clamped at 4; verified for 1..4) for the co-launched MoE path | `python/sglang/srt/models/qwen2_moe.py:740` |
| `SGLANG_SM120_MOE_COLAUNCH_TKT` | 5 | co-launch trigger point (K tiles) | `python/sglang/kernels/ops/moe/moe_colaunch_sm120.py:14` |
| `SGLANG_SM120_MOE_COLAUNCH_W2D` | 3 | co-launch W2 pipeline depth | `python/sglang/kernels/ops/moe/moe_colaunch_sm120.py:15` |
| `SGLANG_SM120_MOE_COLAUNCH_HCTRIG` | 8 | co-launch HyperConnection trigger point | `python/sglang/kernels/ops/moe/moe_colaunch_sm120.py:16` |
| `SGLANG_SM120_MOE_W13_M1_MODE` | 6 | Marlin GEMV W13 kernel variant at M = 1 | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:15` |
| `SGLANG_SM120_MOE_W13_TOPK_M1_MODE` | 7 | Marlin GEMV W13-with-top-k kernel variant at M = 1 | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:16` |
| `SGLANG_SM120_MOE_W13_MULTI_MODE` | unset (22 for W13, 24 for W13 with top-k) | Marlin GEMV W13 kernel variant at M > 1 | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:17` |
| `SGLANG_SM120_MOE_W2_M1_MODE` | 15 | Marlin GEMV W2 kernel variant at M = 1 | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:18` |
| `SGLANG_SM120_MOE_W2_GROUPED_MODE` | 21 | Marlin GEMV W2 kernel variant at M = 2..16 (modes 15, 16, 21, 23; dedup modes 18, 19 at M = 2..8) | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:19` |
| `SGLANG_SM120_MOE_W2_MODE` | 1 | Marlin GEMV W2 kernel variant otherwise | `python/sglang/kernels/ops/moe/moe_w4a16_gemv.py:20` |
| `SGLANG_SM120_QSA_SIGMOID_OUT_FUSE_MAX_M` | 1 | largest M (clamped at 8) for row-wise FP8 `QSA_SIGMOID_OUT_FUSE` (default 1: CUDA wins at M=1, regresses at M=4) | `python/sglang/kernels/ops/gemm/mxfp8_w8a16_gemv.py:761` |

## NVMe PLE reader (`tools/ple_nvme/ssd_stream`)

| Variable | Default | Values and effect | Read at |
|---|---|---|---|
| `SGLANG_SSD_STREAM_RAM_TABLE` | `auto` | `1`: copy the 47.68 GiB PLE table into host RAM during startup and gather rows from RAM. `0`: stream rows from NVMe. `auto` or unset: RAM when available memory (the smaller of `/proc/meminfo` MemAvailable and the headroom under any cgroup v2 `memory.max`/`memory.high`) is at least the table size plus 8 GiB, NVMe otherwise; one log line states the choice and the numbers. Any other value stops startup. Measured cost of NVMe streaming: 0–5 % decode speed. At `0ae003570` the default was on. | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/config.py:315` (used at `backend.py:201`, `qwen4.py:91`) |
| `SGLANG_SSD_STREAM_RAM_DIRECT_READ` | on | load the host-RAM PLE table via multi-threaded `O_DIRECT` `pread` directly into the page-aligned anonymous mapping, falling back seamlessly to buffered `readinto` on unsupported filesystems or unaligned offsets | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/backend.py` |
| `SGLANG_SSD_STREAM_RAM_READ_THREADS` | 4 | worker thread count for `O_DIRECT` `pread` loading of the host-RAM PLE table (capped by `max(1, aligned_bytes // 16 MiB)`) | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/backend.py` |
| `SGLANG_SSD_STREAM_RAM_TABLE_HUGEPAGES` | on | advise transparent huge pages for the RAM table | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/backend.py:202` |
| `SGLANG_SSD_STREAM_STAGING_SPIN_POLL` | automatic | spin on the row-ID copy event before blocking; unset: on when the RAM table is on | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/backend.py:203` |
| `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP` | off | opt-in: PLE row staging overlaps CUDA-graph replay through a host-mapped signal and a worker thread | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/backend.py:212` |
| `SGLANG_SSD_STREAM_GRAPH_READY_SIGNAL` | on | graph stream waits on a host-mapped ready signal instead of an event | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/qwen4.py:82` |
| `SGLANG_SSD_STREAM_DRAFT_PREFIX_PREFETCH` | automatic | prefetch the PLE rows of the first two verify tokens before the draft graph; unset: on when the RAM table is off | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/qwen4.py:89` |
| `SGLANG_SSD_STREAM_LOG_EVERY` | 0 | log reader telemetry every N gathers (0 = never) | `tools/ple_nvme/ssd_stream/src/sglang_ssd_stream/backend.py:257` |

## Startup and weight loading

Bit-exact startup and checkpoint-loading switches ported from `aiueo52/sglang-rtxpro6000` (Apache-2.0). `SGLANG_MTP_INDEX_PLAN` is on by default; the remaining A2 switches are off by default in `environ.py` so each can be A/B validated independently before enabling in launchers.

| Variable | Default | Effect | Read at |
|---|---|---|---|
| `SGLANG_MTP_INDEX_PLAN` | on | plan MTP draft checkpoint reads from `model.safetensors.index.json` so only shards and keys accepted by the draft model (`accepts_mtp_checkpoint_weight`) are opened, with CUDA GC/cache pre-release before draft allocation | `python/sglang/srt/model_loader/loader.py` |
| `SGLANG_WEIGHT_DIRECT_READ` | off | read safetensors shards in background threads with `O_DIRECT` + `preadv` into bounded spans, falling back to `safe_open` (mmap) if `O_DIRECT` is unsupported or fails | `python/sglang/srt/model_loader/weight_utils.py`, `loader.py` |
| `SGLANG_WEIGHT_DIRECT_READ_THREADS` | 4 | worker threads for `O_DIRECT` safetensors weight reads | `python/sglang/srt/model_loader/weight_utils.py` |
| `SGLANG_WEIGHT_DIRECT_READ_SPAN_MB` | 256 | maximum span size (MiB) coalesced per `O_DIRECT` read buffer | `python/sglang/srt/model_loader/weight_utils.py` |
| `SGLANG_WEIGHT_DIRECT_READ_AHEAD_GB` | `8.0` | read-ahead memory budget (GiB) for in-flight `O_DIRECT` spans | `python/sglang/srt/model_loader/weight_utils.py` |
| `SGLANG_WEIGHT_DIRECT_READ_BLOCK_MB` | 32 | per-`preadv` I/O block size (MiB) for `O_DIRECT` weight reads | `python/sglang/srt/model_loader/weight_utils.py` |
| `SGLANG_MOE_BULK_LOAD` | off | load serialized ModelOpt NVFP4 MoE expert parameters directly via `O_DIRECT` extents and a GPU Triton byte-scatter kernel overlapped with dense weight loading | `python/sglang/srt/model_loader/loader.py`, `moe_bulk_loader.py` |
| `SGLANG_MOE_BULK_LOAD_THREADS` | 4 | `O_DIRECT` reader threads for the bulk MoE loader | `python/sglang/srt/model_loader/moe_bulk_loader.py` |
| `SGLANG_MOE_BULK_LOAD_BLOCK_MB` | 32 | maximum extent size (MiB) for bulk MoE `O_DIRECT` reads | `python/sglang/srt/model_loader/moe_bulk_loader.py` |
| `SGLANG_MOE_BULK_LOAD_BUFFER_MB` | 1024 | total pinned-buffer budget (MiB) for bulk MoE staging slots | `python/sglang/srt/model_loader/moe_bulk_loader.py` |
| `SGLANG_MOE_BULK_LOAD_CHECK` | 0 | if > 0, sample this many experts per layer after bulk load and verify byte-exact equality against `safe_open` + `weight_loader` | `python/sglang/srt/model_loader/moe_bulk_loader.py` |
| `SGLANG_BULK_HEADER_SCRATCH` | off | reuse one page-aligned anonymous mmap buffer across all shard header reads during bulk planning | `python/sglang/srt/model_loader/moe_bulk_loader.py` |
| `SGLANG_EXPERT_MAP_INDEX` | off | replace linear scan over `expert_params_mapping` with an O(1) regex/dict index (`_ExpertMapIndex`) in `Qwen4ExpForConditionalGeneration.load_weights` | `python/sglang/srt/models/qwen4_exp.py` |
| `SGLANG_SWIZZLE_ON_DEVICE` | off | perform NVFP4 `swizzle_blockscale` padding/permutation on the input tensor's CUDA device instead of round-tripping through CPU | `python/sglang/srt/layers/quantization/utils.py` |
| `SGLANG_LOAD_GC_FREEZE` | off | freeze live objects (`gc.freeze()`) at target load begin and pause cyclic GC while building the bulk MoE plan | `python/sglang/srt/model_executor/model_runner.py`, `loader.py` |
| `SGLANG_GRAPH_GC_COLLECT` | `""` | set to `once` to coalesce explicit `gc.collect()` passes across startup CUDA graph captures (`graph_capture_gc_phase`) | `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py`, `scheduler.py` |
| `SGLANG_LOAD_CHECKSUM` | off | log deterministic position-weighted 64-bit checksums of all loaded GPU parameters and buffers (for load-path bit-exactness verification) | `python/sglang/srt/model_loader/loader.py` |
| `SGLANG_LOAD_CHECKSUM_FILE` | `""` | optional file path to append per-tensor load checksums when `SGLANG_LOAD_CHECKSUM=1` | `python/sglang/srt/model_loader/loader.py` |

## Speculative decoding (confidence, DL, VT)

Opt-in speculative width and tail-skipping controls ported from `aiueo52/sglang-rtxpro6000` (`flash-next-fast`, Apache-2.0) and wired into this fork's SM120 Marlin GEMV MoE kernels. All feature gates default off until GPU A/B validated. Both DL-stopped padding-tail skipping and standalone confidence-prefix VT (`SGLANG_RND_VT_TAU > 0`) are **100% target-distribution-exact**: they truncate the verified draft chain to prefix length `L` determined solely from draft confidences before target verify, mask only rows `r > L` (`topk_ids = -1`, `topk_weights = 0.0`), and cap verify acceptance at `L` so active rows `0..L` are bit-exact and no active-row experts are dropped.

| Variable | Default | Values and effect | Read at |
|---|---|---|---|
| `SGLANG_ADAPTIVE_POLICY` | `"ema"` | Adaptive step-width policy: `"ema"` (default) or `"confidence"` (C3a throughput/confidence-bucket policy `ConfidenceStepSlot`) | `python/sglang/srt/speculative/adaptive_confidence.py:55` |
| `SGLANG_ADAPTIVE_STEP_A` | 9.74 | Intercept `STEP_A` (ms) in linear iteration time model `STEP_A + STEP_B * S` for `ConfidenceStepSlot` (overridable per slot via config `step_a` or `step_time_ms`) | `python/sglang/srt/speculative/adaptive_confidence.py:50` |
| `SGLANG_ADAPTIVE_STEP_B` | 0.70 | Per-step slope `STEP_B` (ms) in linear iteration time model `STEP_A + STEP_B * S` for `ConfidenceStepSlot` (overridable per slot via config `step_b` or `step_time_ms`) | `python/sglang/srt/speculative/adaptive_confidence.py:51` |
| `SGLANG_ADAPTIVE_TRACE` | empty | File path prefix for JSONL per-step draft-confidence/acceptance chain trace (empty = disabled) | `python/sglang/srt/speculative/adaptive_confidence.py:59` |
| `SGLANG_ADAPTIVE_DEBUG` | off | Verbose per-decision logging in `ConfidenceStepSlot` | `python/sglang/srt/speculative/adaptive_confidence.py:394` |
| `SGLANG_RND_DL_TAU` | 0.0 | Cumulative draft confidence threshold `tau` in `[0, 1]` for DL in-graph CUDA-graph IF draft stopping (`0.0` = disabled; positive value also enables exact VT padding-tail MoE skip) | `python/sglang/srt/speculative/dl_policy.py:44` |
| `SGLANG_RND_DL_TAU_BY_S` | empty | Optional comma-separated `S:tau` per-width DL thresholds (e.g. `3:0.45,7:0.40,15:0.35`; unset/empty = disabled) | `python/sglang/srt/speculative/dl_policy.py:49` |
| `SGLANG_RND_DL_STEPUP` | off | Opt-in: remap `bs=1` DL execution width one tier wider (`3 -> 7`, `7 -> 15`, `15 -> 31` with `STEPUP31`) while keeping the C1 estimator unbiased | `python/sglang/srt/speculative/dl_policy.py:85` |
| `SGLANG_RND_DL_HOSTW` | off | Opt-in: reserve host-selectable verify widths `(3, 7, 15)` when DL is active | `python/sglang/srt/speculative/dl_policy.py:67` |
| `SGLANG_RND_DL_STEPUP31` | off | Opt-in: include width `31` in DL HOSTW / STEPUP states | `python/sglang/srt/speculative/dl_policy.py:73` |
| `SGLANG_RND_VT_TAU` | 0.0 | Standalone verify-time confidence-prefix threshold `tau` in `[0, 1]` for exact MoE tail-row skip (`0.0` = disabled unless implied by `SGLANG_RND_DL_TAU > 0`) | `python/sglang/srt/speculative/vt_policy.py:16` |
| `SGLANG_RND_VT_GRAMMAR` | on | When VT is active: `on` runs grammar-constrained requests on the VT-capped tree path; `off` refuses grammar-constrained requests at admission | `python/sglang/srt/speculative/vt_policy.py:39` |

## Related variables this fork relies on but did not add

- `PENNY_PLE_BACKEND=nvme` (upstream launcher variable) selects the NVMe reader.
  This fork stops startup if it is set and the `ssd_stream` plugin did not load
  (`python/sglang/srt/plugins/__init__.py`).
- `SGLANG_SM120_ONLINE_MXFP8` (upstream) enables the online FP8 path the
  `MXFP8_GEMV` switches build on; the measured launch sets it to `true`.
- `FLASHINFER_GDN_WY_STRIDED_QKV` is set to `1` with `setdefault` when
  `gdn_flashinfer.py` is imported (`python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py:17`).

## Kernel tests

`test/registered/jit/sm120/` compares each fast kernel with the path it
replaces, or with plain PyTorch where that path is not callable on its own, at
the model's shapes, M = 1..4 and one larger M. Tolerances are bitwise where the
kernel only moves data, otherwise derived from the dtype and the reduction
order; each one is justified next to it. Run command and time:
[QUICKSTART.md](QUICKSTART.md#running-the-kernel-tests). The GPU tests skip
without an SM120 GPU.

| File | Switches | Reference |
|---|---|---|
| `test_sm120_switches.py` (CPU) | all | spellings, defaults against this page, renamed names stop startup, this page and `environ.py` list the same names |
| `test_sm120_moe_kernels.py` | `MOE_MARLIN_GEMV`, `FUSE_ROUTER_W13`, `MOE_SUM_SHARED_GATE`, `ROUTER_GEMV_TOPK`, `ROUTER_FUSED_TOPK`, `ROUTER_V2`, `BF16_MOE_GEMV`, `MOE_COLAUNCH` (MXFP8 & row-wise FP8, M = 1..4); in-place Marlin repack; `moe_align_small_m` | FP32 MoE math (stock `fused_marlin_moe` meets the same bound); in-place repack byte-identical to out-of-place; stable top-10; stock `moe_align_block_size` grouping |
| `test_sm120_gemv_kernels.py` | `BF16_GEMV`, `BF16_GEMV_V2`, `MXFP8_GEMV`, `MXFP8_GEMV_SILU`, `ROWWISE_FP8_GEMV`, `ROWWISE_FP8_GEMV_SILU`, `ROWWISE_FP8_FUSIONS`, `ROWWISE_FP8_OUT_FUSE_TC`, `TRITON_W8A16_TUNED_M16`, `GDN_NORM_OUT_FUSE`, `QSA_SIGMOID_OUT_FUSE`, `GDN_IN_PROJ_FOLD`, `GDN_PDL_NORM` | FP32 dequantize-and-multiply (stock `F.linear` meets the same bound); 10x CUDA-graph replay counter-reset verification |
| `test_sm120_attention_kernels.py` | `FUSED_FP8_KV_STORE`, `QSA_COMPACT_KV`, `QSA_SPARSE_GQA_DECODE`, `FAST_TOPK_SPLITK`, `GDN_QKVZBA_VIEWS` | stock quantize-and-scatter, stock Triton gather (bitwise); FP32 sparse attention (stock `qsa_sparse_attention` meets the same bound); single-pass top-k; Triton split |
| `test_sm120_hc_kernels.py` | `HC_MIX_CUDA`, `HC_CN_MIX_FUSE` (M = 1..4), `HC_COMBINE_NORM`, `HC_CN_DOWN_UP_TC` (M = 2..16 + CUDA-graph replay) | FP32 HyperConnection math (the Triton mix meets the same bound); stock grouped RMSNorm |
| `test_sm120_gdn_ple_kernels.py` | `FUSED_CONV_GDN`, `FUSED_CONV_GDN_NORM`, `PLE_POST_FUSE` | FP64 gated delta rule (stock conv state, bitwise); the model's unfused PLE path |
| `test_sm120_sparse_verify.py` (CPU + SM120 GPU) | `SPEC_SPARSE_VERIFY`, `SPEC_SPARSE_TOPK`, plus `min_p` verify fix | dense target-only verify (`F.softmax` + `top_k`/`top_p`/`min_p` renorm + `tree_speculative_sampling_target_only`) and non-speculative `Sampler`; fallback triggers, equal-coin paths, and acceptance-rate statistics |
| `test_sm120_spec_c3.py` | `ADAPTIVE_POLICY`, `ADAPTIVE_STEP_A`, `ADAPTIVE_STEP_B`, `RND_DL_*`, `RND_VT_*`, M = 16 guards | `ConfidenceStepSlot`, `dl_policy`, `vt_policy`, M = 16 dispatch guards (CPU); `dl_kernels`/`vt_kernels` (CUDA) |
| `test_sm120_prefill_opt.py` | `ROWWISE_FP8_PREFILL_MM`, `QSA_MQA_KSPLIT`, `QSA_PAGED_PREFILL`, `QSA_PREFILL_SM120_TILES`, `HC_COMBINE_NORM_PREFILL`, `MARLIN_EMPTY_CACHE` | CPU guard/fallback/planner checks + SM120 GPU accuracy/bitwise checks against BF16 dequant `F.linear`, stock HC combine+norm, single-pass QSA MQA, packed QSA chunk prefill, and zero-filled Marlin MoE |

Switches that change stream placement, copies or scheduling rather than a
kernel are covered only by the end-to-end parity suite
(`scripts/pennyroyal/verify_parity_suite.py`): `MOE_SHARED_EXPERT_ALT_STREAM`,
`MOE_SINGLE_PDL_STREAM`, `GDN_DIRECT_BA_STASH`, `GDN_WY_STRIDED_INPUT`,
`GDN_FUSED_GATED_NORM`, `QSA_GRAPH_METADATA`, `QSA_HI_PRI_STREAM`,
`QSA_OVERLAP_KV_STORE` and `MTP_DRAFT_EXTEND_PRUNING`, except the two that are
off by default (`MOE_SINGLE_PDL_STREAM`, `GDN_FUSED_GATED_NORM`), which nothing
covers. The `SSD_STREAM_*`
switches are covered by the reader's own tests in
`tools/ple_nvme/ssd_stream/tests`.
