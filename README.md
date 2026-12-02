# Qwen3.8-Flash-Next SM120 kernels for the RTX PRO 6000 Blackwell

Custom sm_120 CUDA kernels that make Qwen3.8-Flash-Next decode 30–35% faster than stock Penny Royal v3.1.7 on one RTX PRO 6000 Blackwell, with the same checkpoint, the same MTP head and logprob parity with stock.

An unofficial fork of [Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000) v3.1.7 by jpezzulli, built on [SGLang](https://github.com/sgl-project/sglang); not affiliated with either project.

## At a glance

- **429–439 tok/s** greedy coding and **392–407 tok/s** sampled, at **8.04–8.24 ms** per verify round. Stock with the same flags runs at 329 tok/s and 10.8 ms: this build is **+30.9% on code and +34.6% on prose** (greedy, same session).
- **Images:** a two-image conversation decodes **54% faster** than stock on turn 1 and **48.5% faster** on the cached turn 2.
- **100K context:** **360.8 tok/s** decode on a cached ~99K-token prompt, **20/20** needle recall, **12–13K tok/s** cold prefill.
- **Accuracy:** logprob parity with stock v3.1.7, **PASS** on two clean builds, |ΔNLL| **≤ 0.004** on prompts up to 68K tokens. Nothing is pruned or approximated relative to stock: no expert pruning, no approximate MoE path.
- **Memory:** the Marlin MoE backend in **about 70 GB instead of about 80**. An in-place repack leaves room for an **885K–925K-token** FP8 KV pool, against 205K–219K for stock on the same Marlin backend, about 4×.
- **Runs on a 64 GB host:** the 47.68 GiB PLE table goes into RAM when it fits and streams from NVMe when it does not, automatically.
- **One setup script**, OpenAI and Anthropic APIs, **416 kernel tests**.
- Measured under **WSL2 on Windows**, which puts a GPU paravirtualization layer between the server and the card. Native Linux has no such layer and is expected to do at least as well; native-Linux results are welcome.

## Quickstart

You need an RTX PRO 6000 Blackwell, Linux x86-64 or WSL2, the CUDA 13.3 toolkit, GCC/G++ 15, Rust and uv, and local NVMe space for the checkpoint plus a ~48 GiB PLE overlay. [QUICKSTART.md](QUICKSTART.md) has machine checks, client setup (Open WebUI, Claude Code) and troubleshooting.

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

Setup takes 16–18 minutes, the first start 11–13 minutes, later starts 5–8. The server speaks the OpenAI API under `/v1` and the Anthropic Messages API at `/v1/messages`.

## Benchmarks

Conditions: 2026-12-01; one RTX PRO 6000 Blackwell Workstation Edition at its 600 W limit, driver 621.14, WSL2, CUDA 13.3; this build at public commit `0ae003570` (same kernels as this branch); one request at a time; fixed W4 speculation (NEXTN, 3 draft steps, 4 verify tokens) with the checkpoint's MTP head; `RadixArk/Qwen3.8-Flash-Next-NVFP4`, PLE table in host RAM. Nine prompts (3 code, 3 reasoning, 3 prose), 1,500 new tokens each, prefix cache flushed before every request. Each cell: median tok/s of 9 runs with the range, then ms per verify round · accepted tokens per round. Records: [evidence/verify-2026-12-01/healthy-window/](evidence/verify-2026-12-01/healthy-window/README.md).

| Workload | Greedy | Sampled | Default chat client |
| --- | ---: | ---: | ---: |
| Code, thinking off | 429.01 (413.98–446.06)<br>8.238 · 3.538 | 392.35 (378.02–433.59)<br>8.492 · 3.330 | 375.64 (336.54–391.87)<br>8.468 · 3.178 |
| Reasoning, thinking on | 327.78 (310.26–405.20)<br>8.297 · 2.708 | 253.27 (231.90–347.31)<br>8.582 · 2.168 | 351.46 (309.86–420.70)<br>8.494 · 2.970 |
| Prose, thinking off | 270.21 (255.29–282.24)<br>8.151 · 2.190 | 236.70 (232.45–246.01)<br>8.416 · 1.984 | 229.41 (226.37–242.81)<br>8.455 · 1.946 |

Greedy is temperature 0; sampled is temperature 1.0, top_p 0.95, top_k 20. "Default chat client" sends no sampling parameters, so the server defaults apply, including thinking at medium effort; it is the closest to what a chat client shows.

### Against stock Penny Royal v3.1.7

Same session, client, prompts and sampling. Stock is v3.1.7 at `ed41c9dd0f` with this build's flags (fixed W4, FR-Spec map, Marlin MoE backend). Text rows n=9, image rows n=3 (two PNG screenshots, 1,024 tokens per turn, server default sampling).

| Row | This build, tok/s · ms/round | Stock, tok/s · ms/round | Speed-up |
| --- | ---: | ---: | ---: |
| Greedy code | 430.48 (416.21–437.40) · 8.228 | 328.91 (313.86–343.46) · 10.812 | +30.9% |
| Sampled code | 392.19 (375.95–421.60) · 8.492 | 301.22 (277.37–310.97) · 11.059 | +30.2% |
| Greedy prose | 271.92 (251.71–278.98) · 8.158 | 202.04 (193.39–208.95) · 10.953 | +34.6% |
| Sampled prose | 238.00 (231.34–242.52) · 8.414 | 179.39 (174.41–186.61) · 11.153 | +32.7% |
| Two images, turn 1 | 243.03 (230.40–253.99) · 8.539 | 157.64 (154.83–167.57) · 12.799 | +54.2% |
| Two images, turn 2 (cached) | 225.54 (224.32–242.08) · 8.720 | 151.85 (140.52–158.35) · 14.416 | +48.5% |

Both builds accept the same tokens per round (3.563 against 3.571 on greedy code); the gain is a 23–26% shorter round. An independent audit of a clean clone measured 438.8 tok/s at 8.04 ms on greedy code and +33.5% to +40.4% against stock with the same flags. Against stock's own Flash-Next profile (adaptive speculation, W8 at C=1, no Marlin), the audit measured this build +21.7% on greedy code and +74% on greedy prose ([evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md)).

### Long context and serial decode

| Test | Result |
| --- | --- |
| Needle recall, 99,071- and 98,869-token haystacks, 10 needles each | 20 of 20 |
| Cold prefill, same haystacks | 12,435 and 13,098 tok/s |
| Decode on the cached ~99K prefix, 1,024 greedy tokens (n=2) | code 360.80 tok/s at 8.606 ms, prose 257.42 at 8.438 ms |
| Speculation off, greedy, n=9 | code 206.12 tok/s (4.852 ms/token), prose 206.45 (4.844) |

With speculation off every forward is one token, and four M=1 kernels engage (fused Conv1D + GDN, PLE post-processing, HyperConnection combine-norm + mix, and the M=1 Marlin GEMV variants). Turning the switchable ones off drops serial decode to 199.46 and 198.74 tok/s, so they add 3.3–3.9%. MTP, the default, is about twice as fast.

## What's inside

Kernels live in `python/sglang/kernels/jit/csrc/`; [SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-fast-paths) shows which run under MTP and in serial decode, and `git diff pennyroyal-v3.1.7..HEAD` shows every change. Under MTP each target forward verifies 4 tokens (M=4) and the one-layer draft model runs at M=1:

- **MoE:** a GEMV for NVFP4 experts in the Marlin layout, W13 and W2 (`moe/moe_w4a16_marlin_gemv_sm120.cuh`), with the router output fed straight into the W13 launch and the shared-expert gate fused into W2; a router GEMV with top-10 selection (`moe/router_gemv_topk10_sm120.cuh`); a BF16 MoE GEMV for the draft layer's experts (`moe/bf16_moe_gemv_sm120.cuh`).
- **Dense and GDN:** a BF16 GEMV for `in_proj_ba` and two small linears (`gemm/bf16_gemv_sm120.cuh`); the GDN gated norm as a PDL kernel; q/k/v/z/b/a as views of the fused projection, with two copies removed around FlashInfer's GDN kernels.
- **HyperConnections:** a CUDA mix (`elementwise/hc_mix_sm120.cuh`) and a fused combine-apply-norm (`elementwise/hc_combine_apply_norm.cuh`); combine-norm fused with the next mix at M=1.
- **QSA attention and KV:** sparse GQA decode for verify and draft (`attention/qsa_sparse_gqa_decode_sm120.cuh`), split-K top-k (`elementwise/fast_topk.cuh`), QSA metadata built inside the CUDA graph, and FP8 quantization fused with the paged KV store (`elementwise/kvcache_fp8_store_sm120.cuh`).
- **MTP:** draft-extend runs only the last accepted token.
- **Memory:** the in-place Marlin repack (`marlin_utils_fp4.py`, `gptq_marlin_repack.py`, `modelopt_quant.py`).
- **NVMe PLE reader** (`tools/ple_nvme/ssd_stream/`, Garner McCloud's reader as shipped by upstream, extended here): the optional in-RAM table and PLE staging overlapped with CUDA graph replay.
- **Serial decode:** fused Conv1D + GDN decode (`mamba/fused_conv1d_gdn_decode_sm120.cuh`), PLE post-processing fusion (`elementwise/qwen4_ple_post_sm120.cuh`), the combine-norm + mix fusion in every layer, and M=1 Marlin GEMV variants.

The MXFP8 GEMV family (`gemm/mxfp8_w8a16_gemv_sm120.cuh` and its fusions) and the MoE co-launch target MXFP8-format dense weights and are not used with this checkpoint's row-wise FP8 path; the QSA compact-KV gather serves the TRT-LLM attention path.

Every fast path has a switch, and off runs Penny Royal v3.1.7's code at that call site. 416 tests under `test/registered/jit/sm120/` check each isolable kernel against the path it replaces or an FP32/FP64 reference, bitwise where a kernel only moves data; they run locally in about 5 minutes the first time and under a minute after ([commands](QUICKSTART.md#running-the-kernel-tests), [coverage](SM120-SWITCHES.md#kernel-tests)).

## Accuracy

The parity suite feeds fixed reference text through the model and compares log-probabilities with a golden file from stock v3.1.7 under the same flags. Verdict: PASS, 0 failures, on clean builds of the public commit and of this branch. |ΔNLL| was 0.00071, 0.00031 and 0.00098 on the public commit and 0.00025, 0.00066 and 0.00390 on this branch, on prompts of 1,315, 10,910 and 68,390 tokens, all within thresholds set from stock's own run-to-run noise. Details: [evidence/parity/](evidence/parity/README.md).

Weight formats: routed experts in the checkpoint's NVFP4; draft-layer experts in BF16; the dense projections, HyperConnection mix weights and LM head in row-wise FP8, converted at load as in stock; a few small linears in BF16; FP8 (E4M3) KV cache. Fused kernels change accumulation order, so output is not bit-identical; parity is with stock, not with the BF16 model.

## Memory and host RAM

At 262,144 context and `--mem-fraction-static 0.981`, this build loads 69.97–70.73 GB of target weights and keeps an FP8 KV pool of 884,672–924,992 tokens. Stock forced onto the same Marlin backend keeps both the checkpoint-format and Marlin expert weights, 79.63–79.82 GB, and fits 204,800–219,328 tokens. Repacking in place is what makes the fast Marlin kernels affordable on one card.

The per-layer embeddings are a 47.68 GiB table. With `SGLANG_SSD_STREAM_RAM_TABLE` unset or `auto`, it goes into host RAM when available memory (including any cgroup limit) exceeds the table by 8 GiB, and streams from NVMe otherwise; `1` or `0` forces either. In a 64 GB WSL2 VM the table loaded in 87.8 s, the server peaked at 50.45 GiB, and the host never swapped. Streaming from NVMe instead costs 0–5%.

## Configuration

`launch_sm120.sh` starts the configuration measured here: NEXTN with 3 steps and 4 draft tokens, the FR-Spec token map, the Marlin MoE backend, FP8 KV, 262,144 context, and thinking at medium effort unless a request turns it off. Override `HOST` (default `127.0.0.1`; `0.0.0.0` exposes the server to your network), `PORT` (`8001`), `CONTEXT_LENGTH`, `CACHE_DIR`, `SERVED_MODEL_NAME`, `SOURCE_MODEL_DIR` (checks the overlay against the original checkpoint) and `SGLANG_SSD_STREAM_RAM_TABLE`; extra arguments go to the server. Switches accept `1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off`. The most useful:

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

All switches and their fallbacks: [SM120-SWITCHES.md](SM120-SWITCHES.md).

## How it compares

Each row is that project's own published number under its own conditions, read from its README or linked results on 2026-12-01. Prompts, sampling, thinking, checkpoints, drafters and power limits all differ, and no common benchmark was run, so these are not head-to-head results.

| Project | Approach | Published C=1 numbers | Conditions | Checked |
| --- | --- | --- | --- | --- |
| This fork | Penny Royal 3.1.7 + sm_120 kernels, fixed W4, checkpoint MTP head | 429.01–438.8 tok/s greedy code, 392.19–406.9 sampled code, 236.70–239.2 sampled prose; 8.04–8.24 ms/round | Workstation, 600 W limit; 9 own prompts; temperature 0 and 1.0/0.95/20 | 2026-12-01 |
| [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) (stock Penny Royal) | SGLang, native MTP + FR-Spec, W8 at C=1, HiCache/NIXL | 197.87 tok/s mean single request; 252.83 mean on a real agentic coding workflow | temperature 0.8, top-p 0.95, top-k 40, min-p 0.05, xhigh reasoning, 524K context, its own NVFP4 conversion; mean of SGLang decode intervals incl. reasoning; measured October 21 on the 3.1 source `fe5f02c` and shown in the 3.1.7 README; power not stated for these screens | 2026-12-01 |
| [aiueo52/hyperburst-rtxpro6000](https://github.com/aiueo52/hyperburst-rtxpro6000) | SGLang fork on Penny Royal, adaptive draft width, reduced draft vocabulary, optional public H4 MTP head | BetterBench 0.6.0: 399.1 tok/s (production build) and 391.8 (public fork) with the checkpoint's head; 445.6 with the public H4 head | Max-Q, 300–325 W; BetterBench's own prompts; one server start per row | 2026-12-01 |
| [SSHdotCodes/qwen-3.8-flash-next-pro6000](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000) | SGLang 0.5.21, W4A16 Marlin experts, INT8 dense, custom decode kernels, W4 | 303.8 tok/s, 125.2 verify steps/s | temperature 1.0, top_p 0.95, top_k 20, xhigh, 4,096 tokens incl. reasoning; RedHatAI checkpoint; 580 W card limit per its earlier reports | 2026-12-01 |
| [lkarlslund/quench6k](https://github.com/lkarlslund/quench6k) | From-scratch Rust + sm_120a CUDA server, adaptive up to 6 MTP drafts, images and video | 223–338 tok/s (282 overall) on real served prompts; 530–573 on a repeating synthetic corpus | 600 W; real prompts sampled at temperature 0.6 and 1.0, top_p 0.95, top_k 20, 600-token answers | 2026-12-01 |
| [Cerynitius/vllm-inference-qwen38-flash](https://github.com/Cerynitius/vllm-inference-qwen38-flash) | vLLM 0.30.0, separate DFlash2 drafter + GPU n-gram extender (7 to 27 tokens), sm_120a kernels | 418.8 tok/s code from scratch, 411.5 math, 222.7 chat, 640 code edit with context | Workstation, 400 W; temperature 1.0, official sampling parameters, 3 prompts × 3 runs | 2026-12-01 |
| [local-inference-lab/rtx6kpro](https://github.com/local-inference-lab/rtx6kpro) | vLLM image (Karmic Kraken), MTP3, CPU PLE | 173.2 tok/s, 81.78 verifier steps/s; archived 600 W stock-clock run: 172.8 tok/s, 239.8 Sieve coding median | 173.2: Max-Q, VRAM +6000, 325 W. All: temperature 1, top-p 0.95, top-k 20 (xhigh on the 600 W rows) | 2026-12-01 |

Power limits differ (this fork at 600 W, several others at 300–450 W), so compare tokens per watt with care.

## Notes and limitations

- One card measured: an RTX PRO 6000 Workstation Edition at 600 W under WSL2.
- HiCache/NIXL, 524K context, two GPUs, and the DFlash2 and 27B profiles are inherited from upstream and untested with these kernels. The prebuilt container runs stock Penny Royal, not this code.
- Stock's default (non-Marlin) profile keeps a larger KV pool, 1,101,312 tokens.
- In the stock comparison, stock streamed the PLE table from NVMe (it has no RAM-table mode); on this build that costs 0–5%.
- No task-level quality evaluation (GSM8K, KLD against BF16, tool-call suites) yet.
- Single-request decode is the target; concurrency above 1 was not measured.

## Reproduce it

[evidence/verify-2026-12-01/healthy-window/](evidence/verify-2026-12-01/healthy-window/README.md), [evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md) and [evidence/verify-2026-12-01/](evidence/verify-2026-12-01/README.md) hold the raw outputs, conditions, server logs and profiler tables behind every number on this page. To measure your own card against a running server:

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

Both clients default to `http://127.0.0.1:8001` (`--base-url` to change it). Please share your results, native Linux especially: open an issue with your card variant, power limit, OS, sampling settings and the raw output.

## How this was built

The kernels and docs were written with heavy use of AI coding agents (Codex and Claude), directed and tested by me. The numbers on this page were measured on 2026-12-01 on the public code, and claims from the first version of this README that did not reproduce were removed.

## Credits and license

Thanks to jpezzulli and the Penny Royal contributors for the runtime this is built on, its Flash-Next SM120 integration, and most of the documentation in this tree (base: [Penny Royal v3.1.7](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.7), `ed41c9dd0f`); to [SGLang](https://github.com/sgl-project/sglang) and the authors of the Flash-Next model support it carries; to Garner McCloud for the [sglang-ssd-stream](https://github.com/garnermccloud/sglang-ssd-stream) NVMe PLE reader in `tools/ple_nvme/ssd_stream/`; to [Marlin](https://github.com/IST-DASLab/marlin) (IST-DASLab, by way of vLLM and SGLang) for the weight layout the MoE kernels read; and to [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

The code is Apache-2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) and [MODIFICATIONS.md](MODIFICATIONS.md) record what this fork changed. Model checkpoints and third-party components keep their own licenses.

## Upstream documentation

The other documents in this tree are upstream's documentation for stock Penny Royal. They describe upstream's defaults (W8 at C=1, 524K context, HiCache/NIXL, RAM PLE, the container); where they differ, [QUICKSTART.md](QUICKSTART.md) and [SM120-SWITCHES.md](SM120-SWITCHES.md) apply here.

[UPSTREAM-README.md](UPSTREAM-README.md) (upstream's README, unmodified) · [BUILD.md](BUILD.md) · [RUN.md](RUN.md) · [CONFIGURATION.md](CONFIGURATION.md) · [LIMITATIONS.md](LIMITATIONS.md) · [NVME-PLE.md](NVME-PLE.md) · [FP8.md](FP8.md) · [BACKENDS.md](BACKENDS.md) · [MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md) · [RESULTS.md](RESULTS.md) · [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md) · [PROVENANCE.md](PROVENANCE.md) · [CHANGES.md](CHANGES.md)
