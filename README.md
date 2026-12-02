# Qwen3.8-Flash-Next SM120 kernels for the RTX PRO 6000 Blackwell

This is an unofficial fork of [Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000) v3.1.7 (commit `ed41c9dd0f`) by jpezzulli, which is itself built on [SGLang](https://github.com/sgl-project/sglang). It is not affiliated with or endorsed by either project. It adds custom sm_120 CUDA kernels for decode, the NVFP4 mixture-of-experts layers and the QSA sparse attention, and it repacks the NVFP4 expert weights into the Marlin layout in place instead of keeping a second copy. The aim is faster single-request decode of Qwen3.8-Flash-Next on one 96 GB card.

Use it if you run Qwen3.8-Flash-Next on one RTX PRO 6000, mostly one request at a time, and want faster decode. Stay with stock Penny Royal if you rely on its HiCache/NIXL conversation persistence, 524K context, the prebuilt container, two GPUs, the 27B or DFlash2 profiles, or its release qualification: this fork inherits that code but has not tested it with the new kernels. Stock's default profile also leaves a larger KV pool (see [Memory](#memory)).

To run it, go to [Quickstart](#quickstart); [QUICKSTART.md](QUICKSTART.md) is the full guide, from a bare machine to a working chat.

## Measured results

On a healthy machine, greedy coding runs at 429–431 tok/s with 8.22–8.24 ms per verify round (three sets of n=9 in one session), 30.9% faster than stock Penny Royal v3.1.7 run with the same flags in the same session; an independent audit earlier that day measured 438.8 tok/s at 8.04 ms.

Conditions: night of 2026-12-01, after a Windows reboot (booted 21:06). One RTX PRO 6000 Blackwell Workstation Edition at its 600 W limit, Windows driver 621.14, WSL2 guest with 62.8 GiB and no swap, CUDA 13.3. Mean draw 466 W (494 W max) on greedy code before production was stopped for the stock runs, 515 W (545 W max) during the text matrix below, which was run after the restore; the clock-event mask showed 0x400 in every bench, as it does at idle, and the software power cap only in some samples of the 100K prefill. "Ours" is production on that machine running the public commit `0ae003570`, which has the same kernels as this branch; the branch's own default launch was verified earlier the same evening, in the slow state described below ([evidence/verify-2026-12-01/](evidence/verify-2026-12-01/README.md)). One request at a time (C=1), fixed W4 speculation (NEXTN, 3 draft steps, 4 verify tokens) with the checkpoint's own MTP head, `RadixArk/Qwen3.8-Flash-Next-NVFP4` with the NVMe PLE overlay, PLE table in host RAM. Nine fresh prompts (3 code, 3 reasoning, 3 prose), 1,500 new tokens each, prefix cache flushed before every request. Each cell: median tok/s of 9 runs (3 prompts × 3) with the range, then ms per verify round · accepted tokens per round. Records: [healthy-window/](evidence/verify-2026-12-01/healthy-window/README.md).

| Workload | Greedy | Sampled | Default chat client |
| --- | ---: | ---: | ---: |
| Code, thinking off | 429.01 (413.98–446.06)<br>8.238 · 3.538 | 392.35 (378.02–433.59)<br>8.492 · 3.330 | 375.64 (336.54–391.87)<br>8.468 · 3.178 |
| Reasoning, thinking on | 327.78 (310.26–405.20)<br>8.297 · 2.708 | 253.27 (231.90–347.31)<br>8.582 · 2.168 | 351.46 (309.86–420.70)<br>8.494 · 2.970 |
| Prose, thinking off | 270.21 (255.29–282.24)<br>8.151 · 2.190 | 236.70 (232.45–246.01)<br>8.416 · 1.984 | 229.41 (226.37–242.81)<br>8.455 · 1.946 |

Greedy is temperature 0. Sampled is temperature 1.0, top_p 0.95, top_k 20. "Default chat client" is `/v1/chat/completions` with no sampling parameters, so the server defaults apply, including thinking on at medium effort; for the code and prose prompts most of those tokens are reasoning text. That column is the closest to what a chat client shows.

### Against stock Penny Royal v3.1.7

Same session, same client, prompts and sampling. Stock is v3.1.7 at `ed41c9dd0f` with this fork's flags (fixed W4, FR-Spec map, `--moe-runner-backend marlin`); it has no RAM-table mode and streams the PLE table from NVMe, which the afternoon audit measured at 0–5% of round time on this build (see [Host RAM](#host-ram)). n=9 per text row, from production before the stop. For the image rows, ours was measured on production after the restore and stock inside the window, n=3 each.

| Row | Ours, tok/s · ms/round | Stock, tok/s · ms/round | Ours vs stock |
| --- | ---: | ---: | ---: |
| Greedy code | 430.48 (416.21–437.40) · 8.228 | 328.91 (313.86–343.46) · 10.812 | +30.9% |
| Sampled code | 392.19 (375.95–421.60) · 8.492 | 301.22 (277.37–310.97) · 11.059 | +30.2% |
| Greedy prose | 271.92 (251.71–278.98) · 8.158 | 202.04 (193.39–208.95) · 10.953 | +34.6% |
| Sampled prose | 238.00 (231.34–242.52) · 8.414 | 179.39 (174.41–186.61) · 11.153 | +32.7% |
| Two images, turn 1 | 243.03 (230.40–253.99) · 8.539 | 157.64 (154.83–167.57) · 12.799 | +54.2% |
| Two images, turn 2 (image prefix cached) | 225.54 (224.32–242.08) · 8.720 | 151.85 (140.52–158.35) · 14.416 | +48.5% |

Accepted tokens per round, ours against stock: 3.563 / 3.571 greedy code, 3.333 / 3.333 sampled code, 2.225 / 2.217 greedy prose, 2.003 / 2.001 sampled prose, 2.069 / 2.147 and 1.969 / 2.103 on the two image turns. The gain is round time, 23–26% shorter on text. The image rows are two PNG screenshots (512×320 and 512×384) and 1,024 tokens per turn at the server's default sampling. Stock forced onto Marlin is not stock's default configuration; the afternoon audit below also compares upstream's own profile.

### Afternoon audit (independent clean clone)

Earlier the same day an independent audit built a clean clone at `0ae003570` and measured greedy code at 438.8 tok/s (408.5–460.9, n=9) at 8.04 ms per round (503 W mean draw). Against stock with the same flags in that session it measured +34.9% greedy code, +40.4% greedy prose, +38.5% sampled code and +33.5% sampled prose, with rounds of 7.9–8.5 ms against 10.8–11.2 ms at the same acceptance. It also ran stock in upstream's own speculation and MoE profile (`configs/pennyroyal/serve-flash-next.sh`: adaptive speculation, W8 at C=1, no Marlin), measured only in that session: stock's rounds took 14.4–14.9 ms but accepted 5.42 tokens per round on greedy code against this fork's 3.53, so this fork was +21.7% on greedy code, +74% on greedy prose, +24.3% on sampled code and +68% on sampled prose. That run did not replicate HiCache/NIXL, 524K context with YaRN, upstream's chat template or RAM-resident PLE. Full tables: [evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md).

### The slow state

On the evening of 2026-12-01, before the reboot, the same kernels measured 407.7–417.8 tok/s at 8.46–8.61 ms per round on greedy code in nine sets, on this branch and on production's public commit alike, and 100K prefill was much slower (see [Long context](#long-context)). A fresh WSL guest did not change it; a Windows reboot did. That Windows session had been up for 25 days and had logged 40 GPU driver exceptions from a kernel-test bug (in a code path the shipped configuration does not use, since fixed) between the last fast and the first slow measurement; which of those caused it is not known. If greedy decode is 3–5% slower than expected and prefill much slower, a Windows reboot restored it here. Records: the follow-up sections of [evidence/verify-2026-12-01/](evidence/verify-2026-12-01/README.md).

## Serial decode (speculation off)

Without MTP every target forward is one token (M=1), and four fast paths engage that the MTP verify (M=4) never takes: the fused Conv1D + GDN decode (2.08% of GPU time), the PLE post-processing fusion (0.06%), the HyperConnection combine-norm + mix fusion in every layer (7.60%), and the M=1 Marlin GEMV variants for W13 with top-k (10.36%) and W2 (7.28%). Upstream's Triton row-wise FP8 GEMV is 41.96% of GPU time here, against 35.56% under MTP. Same healthy session, greedy, n=9:

| | Code | Prose |
| --- | ---: | ---: |
| Defaults, speculation off | 206.12 (204.33–207.03) · 4.852 ms/token | 206.45 (205.60–207.16) · 4.844 ms/token |
| Same, M=1 group off (conv+GDN, PLE post, HC combine-norm+mix, co-launch) | 199.46 (198.32–200.47) · 5.014 | 198.74 (198.19–200.02) · 5.032 |

The M=1 group buys 3.34% on code and 3.88% on prose. Co-launch is not reached in either row, and the M=1 Marlin variants have no switch of their own and were on in both. MTP is the recommended configuration and about twice as fast; under it the fused Conv1D + GDN, PLE post and M=1 Marlin paths are idle, and the combine-norm + mix fusion runs only in the one-layer draft model.

## Memory

Context 262,144 tokens, `--mem-fraction-static 0.981`, FP8 KV cache:

| Build | Target weights | Draft | KV pool |
| --- | ---: | ---: | ---: |
| This branch, RAM table on (every such launch) | 69.97 GB | 7.32 GB | 924,992 tokens |
| This branch, RAM table off | 70.73 GB | 7.09 GB | 884,672 tokens |
| Production's tree (`0ae003570`, older reader, table forced on), healthy session | 70.50–70.54 GB | 7.09–7.11 GB | 899,200–900,480 tokens |
| Stock v3.1.7, upstream's profile (default MoE backend), audit | 71.28 GB | 3.74 GB | 1,101,312 tokens |
| Stock v3.1.7 forced onto Marlin, audit | 79.82 GB | 7.06 GB | 204,800 tokens |

Production's tree reported 70.73–70.79 GB on earlier boots, and stock forced onto Marlin reported 79.63 GB and 219,328 tokens in the healthy session. A branch launch with an unlimited locked-memory limit still gave 69.97 GB, so that limit is not the cause; which part of the reader or RAM-table path accounts for the 0.53–0.76 GB difference is still open.

The fast MoE kernels read the Marlin weight layout. Stock can run Marlin, but then it keeps both the checkpoint-format expert weights and the Marlin copies, and only about 200K tokens of KV fit. Repacking in place is what makes the Marlin backend affordable on one card. It is not a KV-capacity win over stock as shipped: this build's pool is 16–20% smaller than stock's default.

## Long context

Healthy session, on production after the restore: two haystacks of real, non-repeating text from this repository (99,071 and 98,869 tokens), ten needles each at depths from 5% to 95%, each asked separately on the cached prefix. Needle recall 20 of 20; cold prefill 12,435 and 13,098 tok/s (n=2, one session); decoding 1,024 greedy tokens on the cached prefix of the first haystack (runs 2 and 3 of 3), code 360.80 (357.63–363.96) at 8.606 ms per round and prose 257.42 (256.17–258.67) at 8.438 ms, n=2. Prefill was far lower in the slow state (4,617 and 5,544 tok/s, same benchmark) and in the afternoon audit (6,595 and 7,679 tok/s on 97,878 and 98,449 tokens, its own harness), so prefill is the number most sensitive to machine state. Stock was not measured at 100K.

## Accuracy and parity

The parity suite (`scripts/pennyroyal/verify_parity_suite.py`) feeds fixed reference text through the model (teacher-forced) and compares the log-probabilities with a golden file recorded from stock v3.1.7 (`ed41c9dd0f`) under the same flags ([evidence/parity/](evidence/parity/README.md)). The cross-build verdict was PASS with 0 failures on the audit's clean build and again on the branch's clean clone. On the audit's build: |ΔNLL| 0.00071, 0.00031 and 0.00098 on prompts of 1,315, 10,910 and 68,390 tokens, mean |Δlogprob| 0.021–0.024 and p99 0.47–0.52, within thresholds set from the run-to-run noise of an earlier stock build (v2.5.1) against itself. The suite also prints greedy exact-token-match counts, which aren't quoted here: one near-tie token flips the rest of the greedy text, so the count swings between runs of the same build and says nothing about parity. The QSA length-boundary and needle check, the multi-turn cache check and the static kernel check pass. The code-generation smoke test, one sampled HTML game, is not a parity gate, and it currently fails: in both runs the 6,144-token output hit the length limit before a `<script>` block.

This is parity with stock at the same settings, not with the original BF16 model. Weight formats in the measured configuration:

- Routed experts of the target model: the checkpoint's NVFP4, run through this fork's Marlin-layout GEMV kernels.
- Experts of the MTP draft layer: BF16.
- The transformer projections the checkpoint keeps in BF16, the HyperConnection mix weights and the LM head: row-wise FP8 (one FP32 scale per output row), converted at load by upstream's online FP8 code (`SGLANG_SM120_ONLINE_MXFP8=true`, which stock used too). These GEMVs still run upstream's Triton kernel, the largest single kernel: 35.56% of GPU time under MTP, 41.96% in serial decode.
- GDN `in_proj_ba` and two other small linears: BF16.
- KV cache: FP8 (E4M3).

The fused kernels change accumulation order, so output is not bit-identical to stock. No task-level quality evaluation (GSM8K, KLD against BF16, tool-call suites) has been run on this build yet.

## Images

Image input works through the same server path as upstream, and this fork keeps the multimodal rotary position offset on the GPU during decode (`forward_batch_info.py`). In the two-image, two-turn conversation above it decoded 54.2% faster than stock on turn 1 and 48.5% faster on turn 2, n=3 each, with ours measured on production after the restore and stock inside the window.

## Host RAM

The per-layer embeddings (PLE) are a 47.68 GiB table that this build can hold in host RAM or stream from NVMe. `SGLANG_SSD_STREAM_RAM_TABLE` decides which. Unset or `auto`, the table goes into RAM only when available memory, the smaller of MemAvailable and the headroom under any cgroup v2 memory limit, is at least the table size plus 8 GiB; otherwise it streams from NVMe. Either way the server logs one line with the choice and the numbers. `1` or `0` forces RAM or NVMe, and any other value stops startup. A run capped at 44 GiB chose NVMe, logged why, and served normally.

In the afternoon audit's 64 GB VM (62 GiB visible, no swap) the in-RAM table loaded in 87.8 s during startup, the server process peaked at 50.45 GiB, and the lowest available memory during the run was 6.97 GiB, with no swapping and no decode stalls. Streaming from NVMe cost 0–5% there:

| Afternoon audit | Table in RAM | Table on NVMe |
| --- | ---: | ---: |
| Greedy code | 438.8 tok/s · 8.04 ms (9 runs) | 444.9 tok/s · 8.19 ms (6 runs) |
| Greedy prose | 281.4 · 7.87 | 269.5 · 8.28 |
| Sampled code | 406.9 · 8.53 | 407.0 · 8.51 |
| Sampled prose | 239.2 · 8.45 | 239.6 · 8.38 |

The build compiles FlashInfer kernels and needs more than 5 GiB of free RAM, so on a 64 GB host don't build while a server with the in-RAM table is running.

## Quickstart

You need an RTX PRO 6000 Blackwell, Linux x86-64 or WSL2 (only WSL2 has been measured), the CUDA 13.3 toolkit, GCC/G++ 15, Rust and uv, and local NVMe space for the checkpoint plus a ~48 GiB PLE overlay. This is a native build only: upstream's container image runs stock Penny Royal, not this code. [QUICKSTART.md](QUICKSTART.md) has the machine checks, client setup (Open WebUI, Claude Code) and troubleshooting. In short:

```bash
git clone https://github.com/IngeniousIdiocy/pennyroyal-qwen38-flash-optimized.git
cd pennyroyal-qwen38-flash-optimized
bash scripts/pennyroyal/setup_sm120.sh     # .venv, editable build, FlashInfer kernels, NVMe PLE reader
.venv/bin/hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --local-dir /path/to/Qwen3.8-Flash-Next-NVFP4
.venv/bin/python scripts/pennyroyal/prepare_ple_nvme.py \
  --source /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --output /path/on/local-nvme/flash-next-ple
MODEL_DIR=/path/on/local-nvme/flash-next-ple bash scripts/pennyroyal/launch_sm120.sh
# in a second terminal, once the log shows "The server is fired up":
curl -s http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-PennyRoyal","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

The setup took 16.4 minutes on the evening clean clone (about 18 in the afternoon audit), most of it compiling FlashInfer. The first start compiles more kernels and captures CUDA graphs, 11–13 minutes; later starts take 5–8 minutes. The server speaks the OpenAI API under `/v1` and the Anthropic Messages API at `/v1/messages`.

`launch_sm120.sh` starts the configuration measured on this page. You can override `HOST` (default `127.0.0.1`; a client in a Docker container needs `0.0.0.0`, which exposes the server to your network), `PORT` (`8001`), `CONTEXT_LENGTH` (`262144`), `CACHE_DIR` (`.cache` in the repository), `SERVED_MODEL_NAME`, `SOURCE_MODEL_DIR` (the original checkpoint; when set, the overlay is checked against it before startup) and `SGLANG_SSD_STREAM_RAM_TABLE`; extra arguments go to the server. What it sets:

- Speculation and MoE: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` with `--speculative-token-map configs/pennyroyal/frspec/flash-next-64k.pt` (FR-Spec, from upstream); `--moe-runner-backend marlin`, which the fast MoE kernels need, and `--speculative-moe-runner-backend flashinfer_cutlass` for the draft layer.
- Memory and linear attention: `--quantization modelopt_fp4 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.981 --max-running-requests 4 --max-mamba-cache-size 24 --page-size 64 --chunked-prefill-size 4096`; `--linear-attn-decode-backend flashinfer --linear-attn-prefill-backend flashinfer --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype bfloat16 --mamba-track-interval 64 --gdn-mtp-cache-mode none`.
- Chat: `--reasoning-parser qwen3 --tool-call-parser qwen3_coder` and thinking on at medium effort unless a request turns it off (`--default-chat-template-kwargs '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}'`).
- Environment: `SGLANG_PLUGINS=ssd_stream PENNY_PLE_BACKEND=nvme` (the NVMe PLE reader, found first on `PYTHONPATH` in `.ple-nvme`), `SGLANG_SM120_ONLINE_MXFP8=true`, `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP=1`, `SGLANG_MAMBA_CONV_DTYPE=bfloat16`, `SGLANG_MM_PREPROCESS_DEVICE=cpu`, and it unsets `PYTORCH_CUDA_ALLOC_CONF` (expandable segments break on WSL2).

Every fast path has a switch; off means the call site runs Penny Royal v3.1.7's code. `1`, `true`, `yes` or `on` enables a switch and `0`, `false`, `no` or `off` disables it; setting a pre-rename name stops startup and prints the new one. The ones you are most likely to want:

| Variable | Default | What it controls |
| --- | --- | --- |
| `SGLANG_SSD_STREAM_RAM_TABLE` | `auto` | PLE table in host RAM or streamed from NVMe (`1` / `0` / `auto`) |
| `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP` | off (the launcher sets `1`) | PLE row staging overlapped with CUDA graph replay |
| `SGLANG_SM120_MOE_MARLIN_GEMV` | on | GEMV for the NVFP4 Marlin-layout experts at small batch |
| `SGLANG_SM120_ROUTER_GEMV_TOPK` | on | router GEMV with top-10 selection |
| `SGLANG_SM120_HC_MIX_CUDA` | on | CUDA HyperConnection mix |
| `SGLANG_SM120_QSA_SPARSE_GQA_DECODE` | on | QSA sparse GQA decode |
| `SGLANG_SM120_FAST_TOPK_SPLITK` | on | split-K top-k for QSA index selection |
| `SGLANG_SM120_FUSED_FP8_KV_STORE` | on | FP8 quantization fused with the paged KV store |

[SM120-SWITCHES.md](SM120-SWITCHES.md) lists all of them, their fallbacks, and which ones run under MTP and in serial decode.

## What's inside

With NEXTN MTP, every target forward is a verify of 4 tokens for one request (M=4); only the one-layer MTP draft model runs at M=1. Torch-profiler captures show these of the fork's paths running under MTP (per-switch detail for both modes in [SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-fast-paths); kernels in `python/sglang/kernels/jit/csrc/`; `git diff pennyroyal-v3.1.7..HEAD` shows every change):

- **MoE:** the NVFP4 Marlin-layout GEMV for W13 and W2 (`moe/moe_w4a16_marlin_gemv_sm120.cuh`), with the router output fed into the W13 launch and the shared-expert gate fused into W2; the router GEMV with top-10 selection (`moe/router_gemv_topk10_sm120.cuh`), with top-k fused into the router in the draft layer; a BF16 MoE GEMV for the draft layer's experts (`moe/bf16_moe_gemv_sm120.cuh`).
- **Dense and GDN:** a BF16 GEMV for `in_proj_ba` and two small linears (`gemm/bf16_gemv_sm120.cuh`); the GDN gated norm as a PDL kernel; q/k/v/z/b/a taken as views of the fused projection, and two copies removed around FlashInfer's GDN kernels.
- **HyperConnections:** the CUDA mix (`elementwise/hc_mix_sm120.cuh`) and fused combine-apply-norm (`elementwise/hc_combine_apply_norm.cuh`); in the draft layer, also the combine-norm + mix fusion.
- **QSA and KV:** sparse GQA decode for verify and draft (`attention/qsa_sparse_gqa_decode_sm120.cuh`), split-K top-k in upstream's `elementwise/fast_topk.cuh`, QSA metadata built inside the CUDA graph, and the fused FP8 KV store (`elementwise/kvcache_fp8_store_sm120.cuh`).
- **MTP:** draft-extend runs only the last accepted token.
- **Memory:** the in-place Marlin repack (`marlin_utils_fp4.py`, `gptq_marlin_repack.py`, `modelopt_quant.py`).
- **NVMe PLE reader** (`tools/ple_nvme/ssd_stream/`, Garner McCloud's reader as shipped by upstream, modified here): the optional in-RAM table and PLE staging overlapped with CUDA graph replay.

Serial decode adds the paths listed under [Serial decode](#serial-decode-speculation-off): the fused Conv1D + GDN decode (`mamba/fused_conv1d_gdn_decode_sm120.cuh`), the PLE post-processing fusion (`elementwise/qwen4_ple_post_sm120.cuh`), the HyperConnection combine-norm + mix fusion in every layer, and the M=1 Marlin variants.

The tree also contains kernels that neither mode reaches. The MoE co-launch and the MXFP8 GEMV family with the fusions built on it (`gemm/mxfp8_w8a16_gemv_sm120.cuh`, `gemm/mxfp8_w8a16_gemv_silu_sm120.cuh`) expect the MXFP8 scale layout, while v3.1.7's online conversion produces row-wise FP8 with the scale kept on the weight; the QSA compact-KV gather (`attention/qsa_compact_kv_sm120.cuh`) is used only by an attention path (TRT-LLM) this configuration does not take. Under MTP, a launch with those switches and the serial-only ones off measured 417.8 tok/s (397.6–425.9) at 8.48 ms against 412.8 at 8.57 at defaults, n=9 each, both in the slow state. They contribute nothing to the numbers on this page.

**Kernel tests.** 416 tests under `test/registered/jit/sm120/` pass on the card, 156 of them CPU-only switch tests. Each kernel that can be isolated is checked against the path it replaces or against an FP32/FP64 reference, bitwise where the kernel only moves data, and the in-place repack is byte-identical to the out-of-place one. They found and fixed one real bug, in a BF16-KV code path that the shipped FP8-KV configuration does not use. Switches that only change stream placement, copies or scheduling are covered only by the end-to-end parity suite, and the two off by default by nothing. Nothing runs in CI; the tests are run locally on the card, about 5 minutes the first time and under a minute after (commands in [QUICKSTART.md](QUICKSTART.md#running-the-kernel-tests), coverage in [SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-tests)).

Not covered yet: HiCache/NIXL, 524K context with YaRN, two GPUs, DFlash2 and the 27B profile have not been tested with these kernels; nothing above one concurrent request was measured; and only one card has been measured, a Workstation Edition at 600 W under WSL2, so native Linux, Max-Q cards and lower power limits are untested.

## How this compares to other single-card stacks

Each row is that project's own published number under its own conditions, read from its README or linked results on 2026-12-01. They are not directly comparable: prompts, sampling, thinking, checkpoints, drafters and power limits all differ, and nobody here ran a common benchmark. BetterBench 0.6.0, which some of these projects use, is not on PyPI and was not run on this build. This fork was measured at a 600 W limit; several of the others ran at 300–450 W.

| Project | Approach | Published C=1 numbers | Conditions | Checked |
| --- | --- | --- | --- | --- |
| This fork | Penny Royal 3.1.7 + sm_120 kernels, fixed W4, checkpoint MTP head | 429.01–438.8 tok/s greedy code, 392.19–406.9 sampled code, 236.70–239.2 sampled prose (healthy session and afternoon audit); 8.04–8.24 ms/round | Workstation, 600 W limit (466–515 W mean draw in the healthy session, 503 W in the audit); 9 own prompts; temperature 0 and 1.0/0.95/20 | 2026-12-01 |
| [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) (stock Penny Royal) | SGLang, native MTP + FR-Spec, W8 at C=1, HiCache/NIXL | 197.87 tok/s mean single request; 252.83 mean on a real agentic coding workflow | temperature 0.8, top-p 0.95, top-k 40, min-p 0.05, xhigh reasoning, 524K context, its own NVFP4 conversion; mean of SGLang decode intervals incl. reasoning; measured October 21 on the 3.1 source `fe5f02c` and shown in the 3.1.7 README; power not stated for these screens | 2026-12-01 |
| [aiueo52/hyperburst-rtxpro6000](https://github.com/aiueo52/hyperburst-rtxpro6000) | SGLang fork on Penny Royal, adaptive draft width, reduced draft vocabulary, optional public H4 MTP head | BetterBench 0.6.0: 399.1 tok/s (production build) and 391.8 (public fork) with the checkpoint's head; 445.6 with the public H4 head | Max-Q, 300–325 W; BetterBench's own prompts; one server start per row | 2026-12-01 |
| [SSHdotCodes/qwen-3.8-flash-next-pro6000](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000) | SGLang 0.5.21, W4A16 Marlin experts, INT8 dense, custom decode kernels, W4 | 303.8 tok/s, 125.2 verify steps/s | temperature 1.0, top_p 0.95, top_k 20, xhigh, 4,096 tokens incl. reasoning; RedHatAI checkpoint; 580 W card limit per its earlier reports | 2026-12-01 |
| [lkarlslund/quench6k](https://github.com/lkarlslund/quench6k) | From-scratch Rust + sm_120a CUDA server, adaptive up to 6 MTP drafts, images and video | 223–338 tok/s (282 overall) on real served prompts; 530–573 on a repeating synthetic corpus | 600 W; real prompts sampled at temperature 0.6 and 1.0, top_p 0.95, top_k 20, 600-token answers | 2026-12-01 |
| [Cerynitius/vllm-inference-qwen38-flash](https://github.com/Cerynitius/vllm-inference-qwen38-flash) | vLLM 0.30.0, separate DFlash2 drafter + GPU n-gram extender (7 to 27 tokens), sm_120a kernels | 418.8 tok/s code from scratch, 411.5 math, 222.7 chat, 640 code edit with context | Workstation, 400 W; temperature 1.0, official sampling parameters, 3 prompts × 3 runs | 2026-12-01 |
| [local-inference-lab/rtx6kpro](https://github.com/local-inference-lab/rtx6kpro) | vLLM image (Karmic Kraken), MTP3, CPU PLE | 173.2 tok/s, 81.78 verifier steps/s; archived 600 W stock-clock run: 172.8 tok/s, 239.8 Sieve coding median | 173.2: Max-Q, VRAM +6000, 325 W. All: temperature 1, top-p 0.95, top-k 20 (xhigh on the 600 W rows) | 2026-12-01 |

Where others are ahead: hyperburst publishes 391.8–399.4 tok/s at C=1 (its normal and hyperpro editions) with the checkpoint's own head on a 300–325 W Max-Q, a similar range to this fork's numbers at 600 W on different prompts, so it gets more tokens per watt, and more again with its public H4 head; its wider drafts reach 655 tok/s greedy on code edits with the stock head (its per-genre table), a workload this fork hasn't measured and fixed W4 doesn't target. Cerynitius publishes 418.8 tok/s sampled code at 400 W, against 392.19–406.9 here at 600 W on different prompts, and 640 tok/s on code edits from its drafter. SSHdotCodes runs the same W4 shape at about the same round time as this fork and publishes KLD against BF16 and GSM8K results, which this fork does not have yet. Stock Penny Royal's default profile keeps a larger KV pool, and quench6k serves eight slots with images and video.

## Reproduce it

[evidence/verify-2026-12-01/healthy-window/](evidence/verify-2026-12-01/healthy-window/README.md) (healthy session), [evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md) (afternoon audit) and [evidence/verify-2026-12-01/](evidence/verify-2026-12-01/README.md) (evening clean clone and the slow state) hold the raw outputs behind every number on this page, the conditions, the server logs and the profiler tables. To measure your own card against a running server:

```bash
# decode at C=1: 3 code, 3 reasoning, 3 prose prompts (--sampling greedy | sampled | default)
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite text --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_text.json
# ~99K-token haystacks: cold prefill, cached decode, needle recall
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite longctx --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_longctx.json
# two-image, two-turn conversation
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite mm --out results/bench_mm.json
# power, clocks and throttle reasons beside a run, every 500 ms (Ctrl-C to stop)
bash scripts/pennyroyal/gpu_power_log.sh results/power.csv 500
# parity against the shipped stock v3.1.7 golden (the smoke test needs node on PATH)
.venv/bin/python scripts/pennyroyal/verify_parity_suite.py \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --source-dir . --label mine \
  --golden evidence/parity/stock_penny317_golden.json --out results/parity.json
```

Greedy and sampled text and long-context runs need `--model-dir` for the tokenizer. Both clients default to `http://127.0.0.1:8001` (`--base-url` to change it). If you run it, I'd like to see the results: open an issue with your card variant, power limit, OS, sampling settings and the raw output.

## How this was built

The kernels and docs were written with heavy use of AI coding agents (Codex and Claude), directed and tested by me. The numbers on this page were re-measured on 2026-12-01 on the public code, from clean clones and from the public commit in production, and claims from the first version of this README that did not reproduce were removed.

## Credits and license

Thanks to jpezzulli and the Penny Royal contributors for the runtime this is built on, its Flash-Next SM120 integration, and most of the documentation in this tree (base: [Penny Royal v3.1.7](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.7), `ed41c9dd0f`); to [SGLang](https://github.com/sgl-project/sglang) and the authors of the Flash-Next model support it carries; to Garner McCloud for the [sglang-ssd-stream](https://github.com/garnermccloud/sglang-ssd-stream) NVMe PLE reader in `tools/ple_nvme/ssd_stream/`; to [Marlin](https://github.com/IST-DASLab/marlin) (IST-DASLab, by way of vLLM and SGLang) for the weight layout the MoE kernels read; and to [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

The code is Apache-2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) and [MODIFICATIONS.md](MODIFICATIONS.md) record what this fork changed. Model checkpoints and third-party components keep their own licenses.

## Upstream documentation

The other documents in this tree are upstream's documentation for stock Penny Royal. They describe upstream's defaults (W8 at C=1, 524K context, HiCache/NIXL, RAM PLE, the container), which differ from this fork; where they differ, [QUICKSTART.md](QUICKSTART.md) and [SM120-SWITCHES.md](SM120-SWITCHES.md) apply here.

[UPSTREAM-README.md](UPSTREAM-README.md) (upstream's README, unmodified) · [BUILD.md](BUILD.md) · [RUN.md](RUN.md) · [CONFIGURATION.md](CONFIGURATION.md) · [LIMITATIONS.md](LIMITATIONS.md) · [NVME-PLE.md](NVME-PLE.md) · [FP8.md](FP8.md) · [BACKENDS.md](BACKENDS.md) · [MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md) · [RESULTS.md](RESULTS.md) · [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md) · [PROVENANCE.md](PROVENANCE.md) · [CHANGES.md](CHANGES.md)
