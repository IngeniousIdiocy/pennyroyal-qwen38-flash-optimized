# Qwen3.8-Flash-Next SM120 kernels for the RTX PRO 6000 Blackwell

This is an unofficial fork of [Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000) v3.1.7 (commit `ed41c9dd0f`) by jpezzulli, which is itself built on [SGLang](https://github.com/sgl-project/sglang). It is not affiliated with or endorsed by either project. It adds custom sm_120 CUDA kernels for decode, the NVFP4 mixture-of-experts layers and the QSA sparse attention, and it repacks the NVFP4 expert weights into the Marlin layout in place instead of keeping a second copy. The aim is faster single-request decode of Qwen3.8-Flash-Next on one 96 GB card.

Use it if you run Qwen3.8-Flash-Next on one RTX PRO 6000, mostly one request at a time, and want faster decode. Stay with stock Penny Royal if you rely on its HiCache/NIXL conversation persistence, 524K context, the prebuilt container, two GPUs, the 27B or DFlash2 profiles, or its release qualification: this fork inherits that code but has not tested it with the new kernels. Stock's default profile also leaves a larger KV pool (see [Memory](#memory)).

## Measured results

Measured on 2026-12-01 from a clean clone of this repository at commit `0ae003570`, built from scratch. One RTX PRO 6000 Blackwell Workstation Edition at its 600 W limit (it drew 503 W on average and 544 W at most during decode, with no power or thermal throttling), Windows driver 621.14, WSL2 with a 64 GB VM and no swap, CUDA 13.3. One request at a time (C=1), fixed W4 speculation (NEXTN, 3 draft steps, 4 verify tokens) with the checkpoint's own MTP head, `RadixArk/Qwen3.8-Flash-Next-NVFP4` with the NVMe PLE overlay and the PLE table held in host RAM. Nine fresh prompts (3 code, 3 reasoning, 3 prose), 1,500 new tokens each, prefix cache flushed before every request. Each cell is the median of 9 runs (3 prompts × 3), range in parentheses. ms/round is decode time per verify round; tokens/round is how many tokens each round committed. Later commits renamed the fork's switches and made the RAM table default to `auto`; with every switch unset they run the same kernels ([SM120-SWITCHES.md](SM120-SWITCHES.md)).

| Workload | Greedy tok/s | ms/round · tokens/round | Sampled tok/s | ms/round · tokens/round | Default chat client tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code, thinking off | 438.8 (408.5–460.9) | 8.04 · 3.53 | 406.9 (378.4–416.6) | 8.53 · 3.33 | 373.4 (347.2–383.7) |
| Reasoning, thinking on | 333.0 (285.5–395.0) | 8.22 · 2.69 | 259.0 (237.8–392.2) | 8.62 · 2.22 | 342.1 (298.5–414.7) |
| Prose, thinking off | 281.4 (261.7–300.7) | 7.87 · 2.21 | 239.2 (233.5–251.8) | 8.45 · 2.03 | 238.4 (220.0–248.0) |

Greedy is temperature 0. Sampled is temperature 1.0, top_p 0.95, top_k 20. "Default chat client" is `/v1/chat/completions` with no sampling parameters, so the server defaults apply, including thinking on at medium effort; for the code and prose prompts most of those tokens are reasoning text. That column is the closest to what a chat client shows. Greedy code round time ranged from 7.65 to 8.38 ms.

### Against stock Penny Royal v3.1.7

Same prompts and card, stock v3.1.7 at `ed41c9dd0f`, run two ways. Cells are median tok/s (range), then ms/round · tokens/round. Stock with this fork's flags is 6 runs per cell (3 prompts × 2).

| | Greedy code | Greedy prose | Sampled code | Sampled prose |
| --- | ---: | ---: | ---: | ---: |
| This fork | 438.8 (408.5–460.9)<br>8.04 · 3.53 | 281.4 (261.7–300.7)<br>7.87 · 2.21 | 406.9 (378.4–416.6)<br>8.53 · 3.33 | 239.2 (233.5–251.8)<br>8.45 · 2.03 |
| Stock, same fixed-W4 and Marlin flags | 325.2 (301.5–341.3)<br>10.76 · 3.56 | 200.4 (190.1–212.6)<br>11.12 · 2.21 | 293.8 (287.8–329.5)<br>11.11 · 3.38 | 179.2 (173.4–189.4)<br>11.17 · 2.01 |
| This fork vs stock, same flags | +34.9% | +40.4% | +38.5% | +33.5% |
| Stock, upstream's speculation and MoE profile | 360.6 (340.8–385.2)<br>14.86 · 5.42 | 161.7 (150.0–174.0)<br>14.40 · 2.33 | 327.3 (299.9–357.8)<br>accepts 4.88 | 142.2 (137.3–145.0)<br>accepts 2.09 |
| This fork vs stock, upstream profile | +21.7% | +74% | +24.3% | +68% |

With the same flags, both builds accept about the same number of tokens per round (3.53 against 3.56 on code, 2.21 against 2.21 on prose), so the whole gain is round time: 10.8–11.2 ms on stock, 7.9–8.5 ms here. In that comparison stock is forced onto the Marlin MoE backend, which it does not use by default, and it streams the PLE table from NVMe while this build held it in RAM; with the table on NVMe this build's numbers barely move (see [Host RAM](#host-ram)).

Upstream's own Flash-Next profile (`configs/pennyroyal/serve-flash-next.sh`: adaptive speculation, W8 at C=1, no Marlin) takes longer per round, 14.4–14.9 ms, but accepts more tokens on code, so the gap is smaller on code and larger on prose. That run did not replicate the rest of upstream's setup: HiCache/NIXL, 524K context with YaRN, upstream's chat template, or RAM-resident PLE. Upstream's published numbers use other prompts and sampling; they are in the [comparison table](#how-this-compares-to-other-single-card-stacks).

## Memory

Context 262,144 tokens, `--mem-fraction-static 0.981`, FP8 KV cache:

| Build | Target weights | Draft | KV pool |
| --- | ---: | ---: | ---: |
| This fork (Marlin MoE, repacked in place) | 70.73 GB | 7.09 GB | 884,672 tokens |
| Stock v3.1.7, upstream's profile (default MoE backend) | 71.28 GB | 3.74 GB | 1,101,312 tokens |
| Stock v3.1.7 forced onto Marlin | 79.82 GB | 7.06 GB | 204,800 tokens |

The fast MoE kernels read the Marlin weight layout. Stock can run Marlin, but then it keeps both the checkpoint-format expert weights and the Marlin copies, and only about 200K tokens of KV fit. Repacking in place is what makes the Marlin backend affordable on one card. It is not a KV-capacity win over stock as shipped: this build's pool is about 20% smaller than stock's default. The pool also moves by about 0.5% between boots of the same build.

## Long context

Two haystacks of real, non-repeating text from this repository (97,878 and 98,449 tokens), ten needles each at depths from 5% to 95%, each needle asked separately on the cached prefix: 20 of 20 recalled. Cold prefill ran at 6,595 and 7,679 tok/s (14.8 s and 12.8 s); a 100,189-token synthetic prefix prefilled at 4,548 tok/s. Decoding 1,024 greedy tokens on the cached prefix (runs 2 and 3 of 3): code 366.8 tok/s (361.5–372.1) at 8.65 ms/round, prose 252.1 tok/s (242.8–261.4) at 8.45 ms/round. Stock was not measured at 100K in this audit.

## Accuracy and parity

The parity suite (`scripts/pennyroyal/verify_parity_suite.py`) feeds fixed reference text through the model (teacher-forced) and compares the log-probabilities with a golden file recorded from stock v3.1.7 (`ed41c9dd0f`) under the same flags ([evidence/parity/](evidence/parity/README.md)). On the audit's clean build the cross-build verdict is PASS with 0 failures: |ΔNLL| 0.00071, 0.00031 and 0.00098 on prompts of 1,315, 10,910 and 68,390 tokens, mean |Δlogprob| 0.021–0.024 and p99 0.47–0.52. That is within the suite's thresholds, which were set from the run-to-run noise of an earlier stock build (v2.5.1) against itself. The suite also prints greedy exact-token-match counts, which aren't quoted here: one near-tie token flips the rest of the greedy text, so the count swings between runs of the same build and says nothing about parity. The QSA length-boundary and needle check, the multi-turn cache check and the static kernel check also pass. The suite's code-generation smoke test, one sampled HTML game, is not a parity gate; in the audit run it hit its 6,144-token cap without producing a script block.

This is parity with stock at the same settings, not with the original BF16 model. The experts stay in the checkpoint's NVFP4. The transformer projections that the checkpoint keeps in BF16, the HyperConnection mix weights and the LM head run as weight-only FP8 with one FP32 scale per output row: that is upstream's online FP8 conversion, which the launch forces on with `SGLANG_SM120_ONLINE_MXFP8=true` and which stock used too. The KV cache is FP8 (E4M3). <!-- RECONCILE: the fork's mxfp8_w8a16_gemv kernels (and the GDN/QSA/shared-expert fusions built on them) require one UE8M0 scale per 32 values in weight_scale_inv, which only MXFP8 checkpoints loaded through the FP8 config provide; the rowwise online-FP8 path stores a per-row scale elsewhere, so from the code they appear not to run in the measured configuration. SM120-SWITCHES.md says they serve the rowwise path. Confirm on the box (e.g. a counter or SGLANG_SM120_MXFP8_GEMV=0 A/B) and fix whichever text is wrong. --> The fused kernels change accumulation order, so output is not bit-identical to stock. No task-level quality evaluation (GSM8K, KLD against BF16, tool-call suites) has been run on this build yet.

## Images

Image input is supported through the same server path as upstream, and this fork keeps the multimodal rotary position offset on the GPU during decode (`forward_batch_info.py`) to avoid a host sync each round; its speed has not been independently verified because no benchmark harness for it had shipped at the time of the audit. <!-- RECONCILE: multimodal numbers pending box verification -->

## Host RAM

The per-layer embeddings (PLE) are a 47.68 GiB table that this build can hold in host RAM or stream from NVMe. `SGLANG_SSD_STREAM_RAM_TABLE` decides which. Unset or `auto`, the table goes into RAM only when available memory, the smaller of MemAvailable and the headroom under any cgroup v2 memory limit, is at least the table size plus 8 GiB; otherwise it streams from NVMe. Either way the server logs one line with the choice and the numbers. `1` or `0` forces RAM or NVMe, and any other value stops startup.

In the 64 GB WSL2 VM above (62 GiB visible, no swap) the in-RAM table worked: it loaded in 87.8 s during startup, the server process peaked at 50.45 GiB, and the lowest available memory during the run was 6.97 GiB, with no swapping and no decode stalls. Streaming from NVMe costs 0–5%:

| | Table in RAM (9 runs) | Table on NVMe (6 runs) |
| --- | ---: | ---: |
| Greedy code | 438.8 tok/s · 8.04 ms | 444.9 tok/s · 8.19 ms |
| Greedy prose | 281.4 · 7.87 | 269.5 · 8.28 |
| Sampled code | 406.9 · 8.53 | 407.0 · 8.51 |
| Sampled prose | 239.2 · 8.45 | 239.6 · 8.38 |

The build step compiles FlashInfer kernels and needs more than 5 GiB of free RAM at its default 4 jobs, so on a 64 GB host don't build while a server with the in-RAM table is running.

## Quickstart

You need an RTX PRO 6000 Blackwell, Linux x86-64 or WSL2 (only WSL2 has been measured), the CUDA 13.3 toolkit, GCC/G++ 15, Rust and uv, and local NVMe space for the checkpoint plus a ~48 GiB PLE overlay. This is a native build only: upstream's container image runs stock Penny Royal, not this code. [QUICKSTART.md](QUICKSTART.md) has the machine checks, client setup (Open WebUI, Claude Code) and troubleshooting. In short:

```bash
git clone https://github.com/IngeniousIdiocy/pennyroyal-qwen38-flash-optimized.git
cd pennyroyal-qwen38-flash-optimized
bash scripts/pennyroyal/setup_sm120.sh     # .venv, editable build, FlashInfer kernels, NVMe PLE reader

hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --local-dir /path/to/Qwen3.8-Flash-Next-NVFP4
.venv/bin/python scripts/pennyroyal/prepare_ple_nvme.py \
  --source /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --output /path/on/local-nvme/flash-next-ple

MODEL_DIR=/path/on/local-nvme/flash-next-ple bash scripts/pennyroyal/launch_sm120.sh
```

The server then answers on `127.0.0.1:8001` (OpenAI API under `/v1`, Anthropic Messages at `/v1/messages`) as model `Qwen3.8-Flash-Next-PennyRoyal`. On the audit machine the build took about 18 minutes, 13.3 of them compiling FlashInfer kernels. The first launch compiles more kernels and took 771 s, including loading the in-RAM table; a later launch with warm kernel caches and the table on NVMe took 338 s. <!-- RECONCILE: build and launch times; box worker is re-measuring -->

`launch_sm120.sh` starts the exact configuration measured on this page. You can override `HOST` (default `127.0.0.1`; a client in a Docker container needs `0.0.0.0`, which exposes the server to your network), `PORT` (`8001`), `CONTEXT_LENGTH` (`262144`), `CACHE_DIR` (`.cache` in the repository), `SERVED_MODEL_NAME`, `SOURCE_MODEL_DIR` (the original checkpoint; when set, the overlay is checked against it before startup) and `SGLANG_SSD_STREAM_RAM_TABLE`; extra arguments go to the server. What it sets:

- Speculation: `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` (fixed W4, the checkpoint's MTP head) with `--speculative-token-map configs/pennyroyal/frspec/flash-next-64k.pt` (FR-Spec, from upstream).
- MoE: `--moe-runner-backend marlin`, which the fast MoE kernels need, and `--speculative-moe-runner-backend flashinfer_cutlass` for the draft layer.
- Memory: `--quantization modelopt_fp4 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.981 --max-running-requests 4 --max-mamba-cache-size 24 --page-size 64 --chunked-prefill-size 4096`.
- Linear attention and cache: `--linear-attn-decode-backend flashinfer --linear-attn-prefill-backend flashinfer --mamba-radix-cache-strategy extra_buffer --mamba-ssm-dtype bfloat16 --mamba-track-interval 64 --gdn-mtp-cache-mode none`.
- Chat: `--reasoning-parser qwen3 --tool-call-parser qwen3_coder` and thinking on at medium effort unless a request turns it off (`--default-chat-template-kwargs '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}'`).
- Environment: `SGLANG_PLUGINS=ssd_stream PENNY_PLE_BACKEND=nvme` (the NVMe PLE reader, found first on `PYTHONPATH` in `.ple-nvme`), `SGLANG_SM120_ONLINE_MXFP8=true`, `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP=1`, `SGLANG_MAMBA_CONV_DTYPE=bfloat16`, `SGLANG_MM_PREPROCESS_DEVICE=cpu`, and it unsets `PYTORCH_CUDA_ALLOC_CONF` (expandable segments break on WSL2).

Every fast path has a switch; off means the call site runs Penny Royal v3.1.7's code. `1`, `true`, `yes` or `on` enables a switch and `0`, `false`, `no` or `off` disables it; setting a pre-rename name stops startup and prints the new one. The ones you are most likely to want:

| Variable | Default | What it controls |
| --- | --- | --- |
| `SGLANG_SSD_STREAM_RAM_TABLE` | `auto` | PLE table in host RAM or streamed from NVMe (`1` / `0` / `auto`, see [Host RAM](#host-ram)) |
| `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP` | off (the launcher sets `1`) | PLE row staging overlapped with CUDA graph replay |
| `SGLANG_SM120_MOE_MARLIN_GEMV` | on | GEMV for the NVFP4 Marlin-layout experts at small batch |
| `SGLANG_SM120_MOE_COLAUNCH` | on | router, shared expert and routed experts co-launched |
| `SGLANG_SM120_FUSED_CONV_GDN` | on | fused Conv1D + GDN decode |
| `SGLANG_SM120_HC_MIX_CUDA` | on | CUDA HyperConnection mix |
| `SGLANG_SM120_QSA_SPARSE_GQA_DECODE` | on | QSA sparse GQA decode |
| `SGLANG_SM120_FAST_TOPK_SPLITK` | on | split-K top-k for QSA index selection |
| `SGLANG_SM120_FUSED_FP8_KV_STORE` | on | FP8 quantization fused with the paged KV store |

[SM120-SWITCHES.md](SM120-SWITCHES.md) lists all of them with their fallbacks.

## What's inside

Kernels are in `python/sglang/kernels/jit/csrc/`; `git diff pennyroyal-v3.1.7..HEAD` shows every change against upstream.

- **MoE decode:** `moe/moe_w4a16_marlin_gemv_sm120.cuh` (NVFP4 experts in the Marlin layout, for small decode and verify batches), `moe/bf16_moe_gemv_sm120.cuh`, `moe/moe_colaunch_sm120.cuh` (routed and shared experts launched together), `moe/router_gemv_topk10_sm120.cuh` (router GEMV fused with top-10 selection), `moe/align_small_m.cuh`, `moe/moe_topk_sum_shared_gate.cuh`.
- **Linear attention and hyper-connections:** `mamba/fused_conv1d_gdn_decode_sm120.cuh`, `elementwise/hc_mix_sm120.cuh`, `elementwise/hc_combine_apply_norm.cuh`, `elementwise/qwen4_ple_post_sm120.cuh`, which replace many small per-layer launches inside the CUDA graphs.
- **Dense GEMV:** `gemm/bf16_gemv_sm120.cuh` for small-batch BF16 linears, and W8A16 GEMVs for MXFP8 weights (one scale per 32 values) in `gemm/mxfp8_w8a16_gemv_sm120.cuh` and `gemm/mxfp8_w8a16_gemv_silu_sm120.cuh`, with GDN-norm, QSA-gate and SiLU fusions. <!-- RECONCILE: whether the MXFP8 GEMVs run in the measured configuration; see the note under Accuracy and parity -->
- **QSA sparse attention and KV:** split-K radix top-k in upstream's `elementwise/fast_topk.cuh`, `attention/qsa_compact_kv_sm120.cuh`, `attention/qsa_sparse_gqa_decode_sm120.cuh`, and a fused FP8 KV store, `elementwise/kvcache_fp8_store_sm120.cuh`.
- **In-place Marlin repack:** `marlin_utils_fp4.py` and `gptq_marlin_repack.py` repack each expert into its own storage, and `modelopt_quant.py` skips the FlashInfer blockscale copies the Marlin backend doesn't use.
- **Multimodal:** the rotary position offset stays on the GPU during decode (`forward_batch_info.py`).
- **NVMe PLE reader** (`tools/ple_nvme/ssd_stream/`, Garner McCloud's reader as shipped by upstream, modified here): the optional in-RAM table with hugepage advice, and spin-polled completions overlapped with CUDA graph replay.

Not covered yet:

- Kernel-level tests, which check each fast kernel against its fallback path, are new and have not yet been run as part of an audit; the audited checks are the end-to-end parity suite and the benchmarks. <!-- RECONCILE: finalize once the kernel tests land and have been run on the card -->
- HiCache/NIXL, 524K context with YaRN, two GPUs, DFlash2 and the 27B profile have not been tested with these kernels.
- Image decode speed is unverified, and nothing above one concurrent request was measured in the audit.
- Only one card has been measured: a Workstation Edition at 600 W under WSL2. Native Linux, Max-Q cards and lower power limits are untested.

## How this compares to other single-card stacks

Each row is that project's own published number under its own conditions, read from its README or linked results on 2026-12-01. They are not directly comparable: prompts, sampling, thinking, checkpoints, drafters and power limits all differ, and nobody here ran a common benchmark. BetterBench 0.6.0, which some of these projects use, is not on PyPI and was not run on this build. This fork was measured at a 600 W limit; several of the others ran at 300–450 W.

| Project | Approach | Published C=1 numbers | Conditions | Checked |
| --- | --- | --- | --- | --- |
| This fork | Penny Royal 3.1.7 + sm_120 kernels, fixed W4, checkpoint MTP head | 438.8 tok/s greedy code, 406.9 sampled code, 239.2 sampled prose; 8.04 ms/round | Workstation, 600 W limit (503 W mean draw); 9 own prompts; temperature 0 and 1.0/0.95/20 | 2026-12-01 |
| [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) (stock Penny Royal) | SGLang, native MTP + FR-Spec, W8 at C=1, HiCache/NIXL | 197.87 tok/s mean single request; 252.83 mean on a real agentic coding workflow | temperature 0.8, top-p 0.95, top-k 40, min-p 0.05, xhigh reasoning, 524K context, its own NVFP4 conversion; mean of SGLang decode intervals incl. reasoning; measured October 21 on the 3.1 source `fe5f02c` and shown in the 3.1.7 README; power not stated for these screens | 2026-12-01 |
| [aiueo52/hyperburst-rtxpro6000](https://github.com/aiueo52/hyperburst-rtxpro6000) | SGLang fork on Penny Royal, adaptive draft width, reduced draft vocabulary, optional public H4 MTP head | BetterBench 0.6.0: 399.1 tok/s (production build) and 391.8 (public fork) with the checkpoint's head; 445.6 with the public H4 head | Max-Q, 300–325 W; BetterBench's own prompts; one server start per row | 2026-12-01 |
| [SSHdotCodes/qwen-3.8-flash-next-pro6000](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000) | SGLang 0.5.21, W4A16 Marlin experts, INT8 dense, custom decode kernels, W4 | 303.8 tok/s, 125.2 verify steps/s | temperature 1.0, top_p 0.95, top_k 20, xhigh, 4,096 tokens incl. reasoning; RedHatAI checkpoint; 580 W card limit per its earlier reports | 2026-12-01 |
| [lkarlslund/quench6k](https://github.com/lkarlslund/quench6k) | From-scratch Rust + sm_120a CUDA server, adaptive up to 6 MTP drafts, images and video | 223–338 tok/s (282 overall) on real served prompts; 530–573 on a repeating synthetic corpus | 600 W; real prompts sampled at temperature 0.6 and 1.0, top_p 0.95, top_k 20, 600-token answers | 2026-12-01 |
| [Cerynitius/vllm-inference-qwen38-flash](https://github.com/Cerynitius/vllm-inference-qwen38-flash) | vLLM 0.30.0, separate DFlash2 drafter + GPU n-gram extender (7 to 27 tokens), sm_120a kernels | 418.8 tok/s code from scratch, 411.5 math, 222.7 chat, 640 code edit with context | Workstation, 400 W; temperature 1.0, official sampling parameters, 3 prompts × 3 runs | 2026-12-01 |
| [local-inference-lab/rtx6kpro](https://github.com/local-inference-lab/rtx6kpro) | vLLM image (Karmic Kraken), MTP3, CPU PLE | 173.2 tok/s, 81.78 verifier steps/s; archived 600 W stock-clock run: 172.8 tok/s, 239.8 Sieve coding median | 173.2: Max-Q, VRAM +6000, 325 W. All: temperature 1, top-p 0.95, top-k 20 (xhigh on the 600 W rows) | 2026-12-01 |

Where others are ahead: hyperburst publishes 391.8–399.4 tok/s at C=1 (its normal and hyperpro editions) with the checkpoint's own head on a 300–325 W Max-Q, a similar range to this fork's numbers at 600 W on different prompts, so it gets more tokens per watt, and more again with its public H4 head; its wider drafts reach 655 tok/s greedy on code edits with the stock head (its per-genre table), a workload this fork hasn't measured and fixed W4 doesn't target. Cerynitius publishes 418.8 tok/s sampled code at 400 W, against 406.9 here at 600 W on different prompts, and 640 tok/s on code edits from its drafter. SSHdotCodes runs the same W4 shape at about the same round time as this fork and publishes KLD against BF16 and GSM8K results, which this fork does not have yet. Stock Penny Royal's default profile keeps a larger KV pool, and quench6k serves eight slots with images and video.

## Reproduce it

[evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md) holds the raw outputs behind every number on this page, the conditions, the server logs and the scripts the audit ran. To measure your own card against a running server:

```bash
# decode at C=1: 3 code, 3 reasoning, 3 prose prompts (--sampling greedy | sampled | default)
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite text --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_text.json
# ~99K-token haystacks: cold prefill, cached decode, needle recall
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite longctx --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_longctx.json
# power, clocks and throttle reasons beside a run, every 500 ms (Ctrl-C to stop)
bash scripts/pennyroyal/gpu_power_log.sh results/power.csv 500
# parity against the shipped stock v3.1.7 golden (gate 4 needs node on PATH)
.venv/bin/python scripts/pennyroyal/verify_parity_suite.py \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --source-dir . --label mine \
  --golden evidence/parity/stock_penny317_golden.json --out results/parity.json
```

`bench_decode.py` uses the audit's method and presets (greedy, sampled, and `default` for whatever the server's own defaults are); greedy and sampled text and long-context runs need `--model-dir` for the tokenizer. `--suite mm` runs a two-image conversation. Both clients default to `http://127.0.0.1:8001` (`--base-url` to change it).

If you run it, I'd like to see the results: open an issue with your card variant, power limit, OS, sampling settings and the raw output.

## How this was built

The kernels and docs were written with heavy use of AI coding agents (Codex and Claude), directed and tested by me. The numbers on this page were re-measured on 2026-12-01 from a clean clone of the public repository by an independent audit pass, and claims from the first version of this README that did not reproduce were removed.

## Credits and license

Thanks to:

- jpezzulli and the Penny Royal contributors, for the runtime this is built on, its Flash-Next SM120 integration, and most of the documentation in this tree. Base: [Penny Royal v3.1.7](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.7), `ed41c9dd0f`.
- [SGLang](https://github.com/sgl-project/sglang) and the authors of the Flash-Next model support it carries.
- Garner McCloud, for the [sglang-ssd-stream](https://github.com/garnermccloud/sglang-ssd-stream) NVMe PLE reader in `tools/ple_nvme/ssd_stream/`.
- [Marlin](https://github.com/IST-DASLab/marlin) (IST-DASLab, by way of vLLM and SGLang), for the weight layout the MoE kernels read.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

The code is Apache-2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) and [MODIFICATIONS.md](MODIFICATIONS.md) record what this fork changed. Model checkpoints and third-party components keep their own licenses.

## Upstream documentation

The other documents in this tree are upstream's documentation for stock Penny Royal. They describe upstream's defaults (W8 at C=1, 524K context, HiCache/NIXL, RAM PLE, the container), which differ from this fork; where they differ, [QUICKSTART.md](QUICKSTART.md) and [SM120-SWITCHES.md](SM120-SWITCHES.md) apply here.

[UPSTREAM-README.md](UPSTREAM-README.md) (upstream's README, unmodified) · [BUILD.md](BUILD.md) · [RUN.md](RUN.md) · [CONFIGURATION.md](CONFIGURATION.md) · [LIMITATIONS.md](LIMITATIONS.md) · [NVME-PLE.md](NVME-PLE.md) · [FP8.md](FP8.md) · [BACKENDS.md](BACKENDS.md) · [MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md) · [RESULTS.md](RESULTS.md) · [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md) · [PROVENANCE.md](PROVENANCE.md) · [CHANGES.md](CHANGES.md)
