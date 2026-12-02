# Qwen3.8-Flash-Next SM120 kernels for the RTX PRO 6000 Blackwell

This is an unofficial fork of [Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000) v3.1.7 (commit `ed41c9dd0f`) by jpezzulli, which is itself built on [SGLang](https://github.com/sgl-project/sglang). It is not affiliated with or endorsed by either project. It adds custom sm_120 CUDA kernels for decode, the NVFP4 mixture-of-experts layers and the QSA sparse attention, and it repacks the NVFP4 expert weights into the Marlin layout in place instead of keeping a second copy. The aim is faster single-request decode of Qwen3.8-Flash-Next on one 96 GB card.

Use it if you run Qwen3.8-Flash-Next on one RTX PRO 6000, mostly one request at a time, and want faster decode. Stay with stock Penny Royal if you rely on its HiCache/NIXL conversation persistence, 524K context, the prebuilt container, two GPUs, the 27B or DFlash2 profiles, or its release qualification: this fork inherits that code but has not tested it with the new kernels. Stock's default profile also leaves a larger KV pool (see [Memory](#memory)).

## Measured results

Greedy coding measures about 430–440 tok/s at 8.0–8.25 ms per verify round on a healthy machine. On the evening of 2026-12-01 the same kernels measured about 6% slower (about 412 tok/s at 8.5–8.6 ms). Production on that machine, running the afternoon's commit, showed the same slow figure (411.8 tok/s, 393.9–433.1, n=9, at 8.50 ms), so it was not the code. A fresh WSL guest did not change it (410.8 and 410.1 tok/s at 8.64 and 8.60 ms, n=9 each); a Windows reboot brought it back (428.6 and 430.0 tok/s at 8.22 and 8.25 ms, n=9 each). The slow state was therefore on the Windows side. That Windows session had been up for 25 days and had logged 40 GPU driver exceptions from one of this repository's kernel tests (a bug in a code path the shipped configuration does not use, since fixed) between the last fast and the first slow measurement; we have not shown which of the two was the cause. The evening columns in the tables below were measured in the slow state. Records: [`evidence/verify-2026-12-01/`](evidence/verify-2026-12-01/README.md).

Both sessions were on 2026-12-01: one RTX PRO 6000 Blackwell Workstation Edition at its 600 W limit (mean draw during decode 503 W in the afternoon and 489 W in the evening, with no power or thermal throttling), Windows driver 621.14, WSL2 with a 64 GB VM and no swap, CUDA 13.3. The afternoon session was an independent audit of a clean clone at commit `0ae003570`; the evening session was a clean clone of the current branch at `c74d83e27`, built with `setup_sm120.sh` and started with `launch_sm120.sh` at its defaults. Both: one request at a time (C=1), fixed W4 speculation (NEXTN, 3 draft steps, 4 verify tokens) with the checkpoint's own MTP head, `RadixArk/Qwen3.8-Flash-Next-NVFP4` with the NVMe PLE overlay, PLE table in host RAM. Nine fresh prompts (3 code, 3 reasoning, 3 prose), 1,500 new tokens each, prefix cache flushed before every request. Cells are the median of 9 runs (3 prompts × 3) with the range, then ms per verify round · tokens committed per round.

| Workload | Mode | Afternoon, `0ae003570` | Evening, `c74d83e27` |
| --- | --- | ---: | ---: |
| Code, thinking off | greedy | 438.8 (408.5–460.9)<br>8.04 · 3.53 | 412.8 (398.1–432.9)<br>8.57 · 3.55 |
| | sampled | 406.9 (378.4–416.6)<br>8.53 · 3.33 | 382.7 (336.6–398.7)<br>8.81 · 3.39 |
| | default chat client | 373.4 (347.2–383.7) | 351.5 (327.7–380.5) |
| Reasoning, thinking on | greedy | 333.0 (285.5–395.0)<br>8.22 · 2.69 | 309.6 (285.8–390.9)<br>8.66 · 2.67 |
| | sampled | 259.0 (237.8–392.2)<br>8.62 · 2.22 | 250.0 (228.9–344.7)<br>8.94 · 2.22 |
| | default chat client | 342.1 (298.5–414.7) | 328.0 (311.0–401.5) |
| Prose, thinking off | greedy | 281.4 (261.7–300.7)<br>7.87 · 2.21 | 256.5 (243.9–276.0)<br>8.50 · 2.18 |
| | sampled | 239.2 (233.5–251.8)<br>8.45 · 2.03 | 231.6 (221.4–240.8)<br>8.76 · 2.02 |
| | default chat client | 238.4 (220.0–248.0) | 225.2 (217.4–233.0) |

Greedy is temperature 0. Sampled is temperature 1.0, top_p 0.95, top_k 20. "Default chat client" is `/v1/chat/completions` with no sampling parameters, so the server defaults apply, including thinking on at medium effort; for the code and prose prompts most of those tokens are reasoning text. That row is the closest to what a chat client shows. Tokens per round match between the sessions; the difference is round time.

### Against stock Penny Royal v3.1.7

Stock was measured in the afternoon session only, back to back with this fork, on the same prompts: stock v3.1.7 at `ed41c9dd0f`, run two ways. Cells as above; stock with this fork's flags is 6 runs per cell (3 prompts × 2).

| | Greedy code | Greedy prose | Sampled code | Sampled prose |
| --- | ---: | ---: | ---: | ---: |
| This fork, afternoon | 438.8 (408.5–460.9)<br>8.04 · 3.53 | 281.4 (261.7–300.7)<br>7.87 · 2.21 | 406.9 (378.4–416.6)<br>8.53 · 3.33 | 239.2 (233.5–251.8)<br>8.45 · 2.03 |
| Stock, same fixed-W4 and Marlin flags | 325.2 (301.5–341.3)<br>10.76 · 3.56 | 200.4 (190.1–212.6)<br>11.12 · 2.21 | 293.8 (287.8–329.5)<br>11.11 · 3.38 | 179.2 (173.4–189.4)<br>11.17 · 2.01 |
| This fork vs stock, same flags | +34.9% | +40.4% | +38.5% | +33.5% |
| Stock, upstream's speculation and MoE profile | 360.6 (340.8–385.2)<br>14.86 · 5.42 | 161.7 (150.0–174.0)<br>14.40 · 2.33 | 327.3 (299.9–357.8)<br>accepts 4.88 | 142.2 (137.3–145.0)<br>accepts 2.09 |
| This fork vs stock, upstream profile | +21.7% | +74% | +24.3% | +68% |

With the same flags, both builds accept about the same number of tokens per round (3.53 against 3.56 on code, 2.21 against 2.21 on prose), so the gain is round time: 10.8–11.2 ms on stock, 7.9–8.5 ms for this fork in that session. In that comparison stock is forced onto the Marlin MoE backend, which it does not use by default, and it streams the PLE table from NVMe while this build held it in RAM; with the table on NVMe this build's numbers barely move (see [Host RAM](#host-ram)).

Upstream's own Flash-Next profile (`configs/pennyroyal/serve-flash-next.sh`: adaptive speculation, W8 at C=1, no Marlin) takes longer per round, 14.4–14.9 ms, but accepts more tokens on code, so the gap is smaller on code and larger on prose. That run did not replicate the rest of upstream's setup: HiCache/NIXL, 524K context with YaRN, upstream's chat template, or RAM-resident PLE. Upstream's published numbers use other prompts and sampling; they are in the [comparison table](#how-this-compares-to-other-single-card-stacks).

## Memory

Context 262,144 tokens, `--mem-fraction-static 0.981`, FP8 KV cache. This fork's figures are from the evening session and depend on where the PLE table lives:

| Build | Target weights | Draft | KV pool |
| --- | ---: | ---: | ---: |
| This fork, RAM table on | 69.97 GB | 7.32 GB | 924,992 tokens |
| This fork, RAM table off | 70.73 GB | 7.09 GB | 884,672 tokens |
| Stock v3.1.7, upstream's profile (default MoE backend) | 71.28 GB | 3.74 GB | 1,101,312 tokens |
| Stock v3.1.7 forced onto Marlin | 79.82 GB | 7.06 GB | 204,800 tokens |

The afternoon session's RAM-table-on run reported the RAM-off figures (70.73 GB, 884,672 tokens); why it differed is not yet known. <!-- RECONCILE: 0.76 GB weight difference -->

The fast MoE kernels read the Marlin weight layout. Stock can run Marlin, but then it keeps both the checkpoint-format expert weights and the Marlin copies, and only about 200K tokens of KV fit. Repacking in place is what makes the Marlin backend affordable on one card. It is not a KV-capacity win over stock as shipped: this build's pool is 16–20% smaller than stock's default.

## Long context

About 100K tokens of real, non-repeating text from this repository, ten needles at depths from 5% to 95% per haystack, each asked separately on the cached prefix. Cold prefill measured about 4.5–7.7K tok/s across the two sessions.

| | Afternoon (audit script) | Evening (`bench_decode.py`) |
| --- | --- | --- |
| Haystacks | 97,878 and 98,449 tokens | 99,071 and 98,869 tokens |
| Needle recall | 20 of 20 | 20 of 20 |
| Cold prefill | 6,595 and 7,679 tok/s | 4,617 and 5,544 tok/s |
| Cached decode, 1,024 greedy tokens | code 366.8 (361.5–372.1), prose 252.1 (242.8–261.4), n=2 | code 358.8 (338.9–372.3), prose 242.5 (234.9–246.1), n=3 |

In the afternoon, a 100,189-token synthetic prefix also prefilled at 4,548 tok/s. Stock was not measured at 100K.

## Accuracy and parity

The parity suite (`scripts/pennyroyal/verify_parity_suite.py`) feeds fixed reference text through the model (teacher-forced) and compares the log-probabilities with a golden file recorded from stock v3.1.7 (`ed41c9dd0f`) under the same flags ([evidence/parity/](evidence/parity/README.md)). The cross-build verdict was PASS with 0 failures in both sessions. In the afternoon: |ΔNLL| 0.00071, 0.00031 and 0.00098 on prompts of 1,315, 10,910 and 68,390 tokens, mean |Δlogprob| 0.021–0.024 and p99 0.47–0.52, within thresholds set from the run-to-run noise of an earlier stock build (v2.5.1) against itself. The suite also prints greedy exact-token-match counts, which aren't quoted here: one near-tie token flips the rest of the greedy text, so the count swings between runs of the same build and says nothing about parity. The QSA length-boundary and needle check, the multi-turn cache check and the static kernel check pass. The code-generation smoke test, one sampled HTML game, is not a parity gate, and it currently fails: in both sessions the 6,144-token output hit the length limit before a `<script>` block.

This is parity with stock at the same settings, not with the original BF16 model. Weight formats in the measured configuration:

- Routed experts of the target model: the checkpoint's NVFP4, run through this fork's Marlin-layout GEMV kernels.
- Experts of the MTP draft layer: BF16.
- The transformer projections the checkpoint keeps in BF16, the HyperConnection mix weights and the LM head: row-wise FP8 (one FP32 scale per output row), converted at load by upstream's online FP8 code (`SGLANG_SM120_ONLINE_MXFP8=true`, which stock used too). These GEMVs still run upstream's Triton kernel, the largest single kernel at about 36% of GPU time.
- GDN `in_proj_ba` and two other small linears: BF16.
- KV cache: FP8 (E4M3).

The fused kernels change accumulation order, so output is not bit-identical to stock. No task-level quality evaluation (GSM8K, KLD against BF16, tool-call suites) has been run on this build yet.

## Images

Image input works through the same server path as upstream, and this fork keeps the multimodal rotary position offset on the GPU during decode (`forward_batch_info.py`). In the evening session, a conversation with two PNG screenshots (512×320 and 512×384) and 1,024 tokens per turn, at the server's default sampling, decoded at 239.4 tok/s (236.6–239.4) on turn 1 and 233.9 (211.8–246.0) on turn 2 with the image prefix cached, n=3. Stock was not measured, so there is no speed-up claim for images.

## Host RAM

The per-layer embeddings (PLE) are a 47.68 GiB table that this build can hold in host RAM or stream from NVMe. `SGLANG_SSD_STREAM_RAM_TABLE` decides which. Unset or `auto`, the table goes into RAM only when available memory, the smaller of MemAvailable and the headroom under any cgroup v2 memory limit, is at least the table size plus 8 GiB; otherwise it streams from NVMe. Either way the server logs one line with the choice and the numbers. `1` or `0` forces RAM or NVMe, and any other value stops startup. In the evening, a run capped at 44 GiB chose NVMe, logged why, and served normally.

In the afternoon session's 64 GB VM (62 GiB visible, no swap) the in-RAM table loaded in 87.8 s during startup, the server process peaked at 50.45 GiB, and the lowest available memory during the run was 6.97 GiB, with no swapping and no decode stalls. Streaming from NVMe costs 0–5%:

| | Table in RAM | Table on NVMe |
| --- | ---: | ---: |
| Greedy code, afternoon | 438.8 tok/s · 8.04 ms (9 runs) | 444.9 tok/s · 8.19 ms (6 runs) |
| Greedy prose, afternoon | 281.4 · 7.87 | 269.5 · 8.28 |
| Sampled code, afternoon | 406.9 · 8.53 | 407.0 · 8.51 |
| Sampled prose, afternoon | 239.2 · 8.45 | 239.6 · 8.38 |
| Greedy code, evening (9 runs each) | 412.8 · 8.57 | 410.3 (398.8–428.8) · 8.61 |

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

The setup took 16.4 minutes in the evening session (about 18 in the afternoon audit), most of it compiling FlashInfer. The first start compiles more kernels and captures CUDA graphs, 11–13 minutes; later starts take 5–8 minutes. The server speaks the OpenAI API under `/v1` and the Anthropic Messages API at `/v1/messages`.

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

[SM120-SWITCHES.md](SM120-SWITCHES.md) lists all of them, their fallbacks, and which ones run in the measured decode.

## What's inside

With NEXTN MTP, every target forward is a verify of 4 tokens for one request (M=4); only the one-layer MTP draft model runs at M=1. A torch-profiler capture of a greedy code request in the evening session shows these of the fork's paths running (per-switch detail in [SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-fast-paths); kernels in `python/sglang/kernels/jit/csrc/`; `git diff pennyroyal-v3.1.7..HEAD` shows every change):

- **MoE:** the NVFP4 Marlin-layout GEMV for W13 and W2 (`moe/moe_w4a16_marlin_gemv_sm120.cuh`), with the router output fed into the W13 launch and the shared-expert gate fused into W2; the router GEMV with top-10 selection (`moe/router_gemv_topk10_sm120.cuh`); a BF16 MoE GEMV for the draft layer's experts (`moe/bf16_moe_gemv_sm120.cuh`).
- **Dense and GDN:** a BF16 GEMV for `in_proj_ba` and two small linears (`gemm/bf16_gemv_sm120.cuh`); the GDN gated norm as a PDL kernel; q/k/v/z/b/a taken as views of the fused projection, and two copies removed around FlashInfer's GDN kernels.
- **HyperConnections:** the CUDA mix (`elementwise/hc_mix_sm120.cuh`) and fused combine-apply-norm (`elementwise/hc_combine_apply_norm.cuh`).
- **QSA and KV:** sparse GQA decode for verify and draft (`attention/qsa_sparse_gqa_decode_sm120.cuh`), split-K top-k in upstream's `elementwise/fast_topk.cuh`, QSA metadata built inside the CUDA graph, and the fused FP8 KV store (`elementwise/kvcache_fp8_store_sm120.cuh`).
- **MTP:** draft-extend runs only the last accepted token.
- **Memory:** the in-place Marlin repack (`marlin_utils_fp4.py`, `gptq_marlin_repack.py`, `modelopt_quant.py`).
- **NVMe PLE reader** (`tools/ple_nvme/ssd_stream/`, Garner McCloud's reader as shipped by upstream, modified here): the optional in-RAM table and PLE staging overlapped with CUDA graph replay.

The tree also contains kernels that the shipped NVFP4 configuration never reaches: the MXFP8 GEMV family and the fusions built on it, the MoE co-launch, the fused Conv1D + GDN decode, the PLE post-processing fusion and the QSA compact-KV gather. Turning their switches off changed nothing measurable (417.8 tok/s, 397.6–425.9, at 8.48 ms against 412.8 at 8.57 at defaults, n=9 each), and they contribute nothing to the numbers on this page.

**Kernel tests.** 416 tests under `test/registered/jit/sm120/` pass on the card, 156 of them CPU-only switch tests. Each kernel that can be isolated is checked against the path it replaces or against an FP32/FP64 reference, bitwise where the kernel only moves data, and the in-place repack is byte-identical to the out-of-place one. They found and fixed one real bug, in a BF16-KV code path that the shipped FP8-KV configuration does not use. Switches that only change stream placement, copies or scheduling are covered only by the end-to-end parity suite, and the two off by default by nothing. Nothing runs in CI; the tests are run locally on the card, about 5 minutes the first time and under a minute after (commands in [QUICKSTART.md](QUICKSTART.md#running-the-kernel-tests), coverage in [SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-tests)).

Not covered yet: HiCache/NIXL, 524K context with YaRN, two GPUs, DFlash2 and the 27B profile have not been tested with these kernels; nothing above one concurrent request was measured; and only one card has been measured, a Workstation Edition at 600 W under WSL2, so native Linux, Max-Q cards and lower power limits are untested.

## How this compares to other single-card stacks

Each row is that project's own published number under its own conditions, read from its README or linked results on 2026-12-01. They are not directly comparable: prompts, sampling, thinking, checkpoints, drafters and power limits all differ, and nobody here ran a common benchmark. BetterBench 0.6.0, which some of these projects use, is not on PyPI and was not run on this build. This fork was measured at a 600 W limit; several of the others ran at 300–450 W.

| Project | Approach | Published C=1 numbers | Conditions | Checked |
| --- | --- | --- | --- | --- |
| This fork | Penny Royal 3.1.7 + sm_120 kernels, fixed W4, checkpoint MTP head | 412.8–438.8 tok/s greedy code, 382.7–406.9 sampled code, 231.6–239.2 sampled prose (two sessions); 8.04–8.57 ms/round | Workstation, 600 W limit (489–503 W mean draw); 9 own prompts; temperature 0 and 1.0/0.95/20 | 2026-12-01 |
| [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) (stock Penny Royal) | SGLang, native MTP + FR-Spec, W8 at C=1, HiCache/NIXL | 197.87 tok/s mean single request; 252.83 mean on a real agentic coding workflow | temperature 0.8, top-p 0.95, top-k 40, min-p 0.05, xhigh reasoning, 524K context, its own NVFP4 conversion; mean of SGLang decode intervals incl. reasoning; measured October 21 on the 3.1 source `fe5f02c` and shown in the 3.1.7 README; power not stated for these screens | 2026-12-01 |
| [aiueo52/hyperburst-rtxpro6000](https://github.com/aiueo52/hyperburst-rtxpro6000) | SGLang fork on Penny Royal, adaptive draft width, reduced draft vocabulary, optional public H4 MTP head | BetterBench 0.6.0: 399.1 tok/s (production build) and 391.8 (public fork) with the checkpoint's head; 445.6 with the public H4 head | Max-Q, 300–325 W; BetterBench's own prompts; one server start per row | 2026-12-01 |
| [SSHdotCodes/qwen-3.8-flash-next-pro6000](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000) | SGLang 0.5.21, W4A16 Marlin experts, INT8 dense, custom decode kernels, W4 | 303.8 tok/s, 125.2 verify steps/s | temperature 1.0, top_p 0.95, top_k 20, xhigh, 4,096 tokens incl. reasoning; RedHatAI checkpoint; 580 W card limit per its earlier reports | 2026-12-01 |
| [lkarlslund/quench6k](https://github.com/lkarlslund/quench6k) | From-scratch Rust + sm_120a CUDA server, adaptive up to 6 MTP drafts, images and video | 223–338 tok/s (282 overall) on real served prompts; 530–573 on a repeating synthetic corpus | 600 W; real prompts sampled at temperature 0.6 and 1.0, top_p 0.95, top_k 20, 600-token answers | 2026-12-01 |
| [Cerynitius/vllm-inference-qwen38-flash](https://github.com/Cerynitius/vllm-inference-qwen38-flash) | vLLM 0.30.0, separate DFlash2 drafter + GPU n-gram extender (7 to 27 tokens), sm_120a kernels | 418.8 tok/s code from scratch, 411.5 math, 222.7 chat, 640 code edit with context | Workstation, 400 W; temperature 1.0, official sampling parameters, 3 prompts × 3 runs | 2026-12-01 |
| [local-inference-lab/rtx6kpro](https://github.com/local-inference-lab/rtx6kpro) | vLLM image (Karmic Kraken), MTP3, CPU PLE | 173.2 tok/s, 81.78 verifier steps/s; archived 600 W stock-clock run: 172.8 tok/s, 239.8 Sieve coding median | 173.2: Max-Q, VRAM +6000, 325 W. All: temperature 1, top-p 0.95, top-k 20 (xhigh on the 600 W rows) | 2026-12-01 |

Where others are ahead: hyperburst publishes 391.8–399.4 tok/s at C=1 (its normal and hyperpro editions) with the checkpoint's own head on a 300–325 W Max-Q, a similar range to this fork's numbers at 600 W on different prompts, so it gets more tokens per watt, and more again with its public H4 head; its wider drafts reach 655 tok/s greedy on code edits with the stock head (its per-genre table), a workload this fork hasn't measured and fixed W4 doesn't target. Cerynitius publishes 418.8 tok/s sampled code at 400 W, against 382.7–406.9 here at 600 W on different prompts, and 640 tok/s on code edits from its drafter. SSHdotCodes runs the same W4 shape at about the same round time as this fork and publishes KLD against BF16 and GSM8K results, which this fork does not have yet. Stock Penny Royal's default profile keeps a larger KV pool, and quench6k serves eight slots with images and video.

## Reproduce it

[evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md) (afternoon) and [evidence/verify-2026-12-01/](evidence/verify-2026-12-01/README.md) (evening) hold the raw outputs behind every number on this page, the conditions, the server logs and the profiler table. To measure your own card against a running server:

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

The kernels and docs were written with heavy use of AI coding agents (Codex and Claude), directed and tested by me. The numbers on this page were re-measured on 2026-12-01 from clean clones of the public repository, and claims from the first version of this README that did not reproduce were removed.

## Credits and license

Thanks to jpezzulli and the Penny Royal contributors for the runtime this is built on, its Flash-Next SM120 integration, and most of the documentation in this tree (base: [Penny Royal v3.1.7](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.7), `ed41c9dd0f`); to [SGLang](https://github.com/sgl-project/sglang) and the authors of the Flash-Next model support it carries; to Garner McCloud for the [sglang-ssd-stream](https://github.com/garnermccloud/sglang-ssd-stream) NVMe PLE reader in `tools/ple_nvme/ssd_stream/`; to [Marlin](https://github.com/IST-DASLab/marlin) (IST-DASLab, by way of vLLM and SGLang) for the weight layout the MoE kernels read; and to [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

The code is Apache-2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) and [MODIFICATIONS.md](MODIFICATIONS.md) record what this fork changed. Model checkpoints and third-party components keep their own licenses.

## Upstream documentation

The other documents in this tree are upstream's documentation for stock Penny Royal. They describe upstream's defaults (W8 at C=1, 524K context, HiCache/NIXL, RAM PLE, the container), which differ from this fork; where they differ, [QUICKSTART.md](QUICKSTART.md) and [SM120-SWITCHES.md](SM120-SWITCHES.md) apply here.

[UPSTREAM-README.md](UPSTREAM-README.md) (upstream's README, unmodified) · [BUILD.md](BUILD.md) · [RUN.md](RUN.md) · [CONFIGURATION.md](CONFIGURATION.md) · [LIMITATIONS.md](LIMITATIONS.md) · [NVME-PLE.md](NVME-PLE.md) · [FP8.md](FP8.md) · [BACKENDS.md](BACKENDS.md) · [MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md) · [RESULTS.md](RESULTS.md) · [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md) · [PROVENANCE.md](PROVENANCE.md) · [CHANGES.md](CHANGES.md)
