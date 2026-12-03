# Qwen3.8-Flash-Next SM120 — Fastest Output-Exact Single-GPU Stack

The **fastest output-exact single-GPU inference stack for Qwen3.8-Flash-Next (NVFP4) on NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)**.

Built for maximum single-request (`C=1`) speed with zero accuracy compromises: up to **516.2 tok/s greedy** (**512.5 tok/s** default adaptive) and **460.8 tok/s sampled** (**448.3 tok/s** adaptive, **586.5 tok/s** peak) on code, **13.3–13.8K tok/s** cold prefill across 4K–128K context, **1,195,328 tokens** of FP8 KV cache capacity, and a **~2-minute** cold boot on a single 96 GB GPU and 64 GB host.

An unofficial fork of [Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000) v3.1.7 (`ed41c9dd0f`) on [SGLang](https://github.com/sgl-project/sglang); not affiliated with either project.

## Highlights

- **#1 Output-Exact Single-GPU Decode:**
  - **With optional H4 speculative draft head** *(unchanged base weights, 100% output-exact; applied locally from Hugging Face)*: **512.5 tok/s** greedy code (`adaptive`, `441.9–525.5`, `5.91` accepted tok/round) · **516.2 tok/s** (`w8`, `482.1–532.6`) · **427.5–460.8 tok/s** sampled code (`448.3` median / `586.5` peak in `adaptive_dl`) · **329.0–348.6 tok/s** greedy reasoning (`257.0–272.1` sampled) · **271.1–284.7 tok/s** greedy prose (`242.2–251.4` sampled).
  - **Stock checkpoint out-of-the-box** *(zero weight modifications)*: **475.6 tok/s** greedy code (`adaptive`, `439.9–497.4`) · **487.2 tok/s** (`w8`) · **417.3–432.5 tok/s** sampled code — **+44.6% greedy code / +38.5% sampled code** over stock Penny Royal v3.1.7 at W4 (`328.9` / `301.2 tok/s`), and **+31.9% greedy code / +64.9% greedy prose** over stock Penny Royal v3.1.7's default W8 adaptive profile (`360.6` / `161.7 tok/s`).
- **100% Output-Exact Verification:** Zero expert pruning, zero approximate attention, zero layer skipping, and zero lossy acceptance relaxation. Greedy output matches target numerics and sampled verification is distribution-exact (including `min_p`, `top_p`, and `top_k` fidelity). Validated by **8/8 passing cross-build logprob parity suites** (`0` failures vs stock Penny Royal v3.1.7) and **1,081 passing SM120 unit tests** (including **226 CPU switch guardrail tests** across all 89 switches).
- **100K Long Context & Full-Speed Prefill:** **13,280–13,850 tok/s** cold prefill across 4K–128K prompts (`9.68–9.97 s` TTFT at 128K), **20/20** needle recall at ~99K tokens (`12.8K–13.3K tok/s` cold prefill), and **407.4 tok/s** cached 100K code decode (**263.2 tok/s** cached prose).
- **1.19M-Token FP8 KV Cache on One 96 GB Card:** In-place NVFP4 Marlin repacking (`69.97 GB` target weights) plus native NVFP4 MTP draft quantization (`3.76 GB` draft weights, saving **3.34 GB VRAM / +26.9% KV capacity**) leaves room for **1,195,328 FP8 KV tokens** at W4 (`1,192,192` at adaptive W16) — nearly **6×** stock Marlin's ~205K–219K pool.
- **~2-Minute Cold Boot:** Multi-threaded `O_DIRECT` safetensors + bulk NVFP4 MoE loading, index-planned MTP shard reads, and multi-threaded `O_DIRECT` PLE RAM staging cut weight load to **29.5 s** (`4.7 s` PLE RAM load at `10.8 GB/s`, `45.8 s` scheduler init — down from ~7 min on unoptimized stock boot).
- **Runs on a 64 GB Host:** The 47.68 GiB per-layer embedding (PLE) table automatically loads into host RAM when memory permits (`~51 GiB` peak RSS, zero swap) or streams from NVMe on smaller hosts (0–5% decode overhead).
- **Production Serving Ready:** OpenAI (`/v1`) and Anthropic Messages (`/v1/messages`) endpoints, Qwen3 reasoning and Qwen3-Coder tool-call parsers, multimodal image support (**+54.2%** faster turn-1 / **+48.5%** faster cached turn-2 decode vs stock), and clean `SPEC_MODE` presets in one launcher.

> Measured under **WSL2 on Windows** (RTX PRO 6000 Blackwell Workstation Edition, 600 W limit), which adds GPU paravirtualization overhead. Native Linux removes that layer and is expected to perform at least as well.

## Verified Performance

Conditions: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (600 W limit, driver `621.14`, CUDA `13.3`, WSL2, 64 GB guest RAM), `RadixArk/Qwen3.8-Flash-Next-NVFP4` (`7b71922`), PLE table in host RAM, `DRAFT_QUANT=modelopt_fp4`, FR-Spec 64K draft vocabulary, single request (`C=1`), `n = 9` runs per cell (3 prompts × 3 runs, 1,500 max new tokens, prefix cache flushed before every request). Greedy = `temperature 0`; Sampled = `temperature 1.0`, `top_p 0.95`, `top_k 20`. Full logs and raw JSONs: [evidence/opt-2026-12-02/README.md](evidence/opt-2026-12-02/README.md).

### Single-Request (`C=1`) Decode Throughput (tok/s, median and min–max)

| Draft Head | `SPEC_MODE` | Greedy Code | Greedy Reasoning | Greedy Prose | Sampled Code | Sampled Reasoning | Sampled Prose | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Optional H4** *(default)* | `adaptive` | **512.5** *(441.9–525.5)* | 329.0 *(295.1–434.2)* | 271.1 *(255.5–279.2)* | 427.5 *(408.4–523.4)* | 257.0 *(238.3–355.3)* | 242.2 *(237.7–251.6)* | PASS |
| **Optional H4** | `adaptive_dl` | 490.9 *(463.4–510.3)* | 332.3 *(308.1–451.0)* | 269.2 *(258.8–283.5)* | **448.3** *(401.0–586.5)* | 254.0 *(236.2–384.1)* | 236.5 *(226.9–244.3)* | PASS |
| **Optional H4** | `w8` | **516.2** *(482.1–532.6)* | 306.0 *(284.4–452.1)* | 213.9 *(204.5–226.6)* | **460.8** *(420.0–492.1)* | 222.8 *(193.9–400.0)* | 192.8 *(183.5–197.4)* | — |
| **Optional H4** | `w4` | 439.5 *(429.4–446.6)* | **348.6** *(324.1–418.6)* | **284.7** *(275.2–296.2)* | 418.9 *(350.5–434.7)* | **272.1** *(248.9–378.2)* | **251.4** *(235.8–258.8)* | PASS |
| **Stock Checkpoint** *(default)* | `adaptive` | **475.6** *(439.9–497.4)* | 314.2 *(294.1–437.2)* | 266.6 *(250.0–271.1)* | **417.3** *(278.1–429.3)* | 252.0 *(233.3–350.6)* | 235.3 *(227.9–241.8)* | PASS |
| **Stock Checkpoint** | `w8` | **487.2** *(456.4–505.1)* | 290.1 *(259.1–445.3)* | 211.4 *(203.0–223.8)* | **432.5** *(397.3–526.3)* | 212.9 *(198.9–380.5)* | 184.4 *(177.0–196.0)* | — |
| **Stock Checkpoint** | `w4` | 435.3 *(423.9–444.9)* | 319.0 *(304.3–381.7)* | 272.4 *(255.0–283.3)* | 407.5 *(358.6–418.5)* | 255.5 *(244.3–363.8)* | 247.8 *(228.4–250.0)* | PASS |

- **Adaptive width behavior:** `SPEC_MODE=adaptive` selects verify widths `[3, 7, 15]` draft steps per round from draft confidence using a calibrated SM120 step-cost model — averaging **5.91 accepted tokens/round** on greedy code (`5.58` stock) while automatically dropping back to W4 on prose (`8.47 ms/round`).
- **Stock Penny Royal v3.1.7 reference (same GPU and prompt suite):** At W4, stock runs **328.9 tok/s** greedy code / **202.0** greedy prose (**301.2** / **179.4** sampled) at `10.8–11.2 ms/round` ([evidence/verify-2026-12-01/healthy-window/](evidence/verify-2026-12-01/healthy-window/README.md)); in its default W8 adaptive profile, stock runs **360.6** greedy code / **161.7** greedy prose (**327.3** / **142.2** sampled) ([evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md)).
- **Multimodal & serial decode:** Two-image conversations decode at **243.0 tok/s** turn 1 (**+54.2%** vs stock `157.6`) and **225.5 tok/s** cached turn 2 (**+48.5%** vs stock `151.9`) at W4. With speculation disabled (`M=1` serial decode), custom `M=1` kernels decode at **206.1–206.5 tok/s** (`4.85 ms/token`).

### Cold Prefill, 100K Long Context & System Footprint

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Cold prefill (4K–64K)** | **13,345–13,584 tok/s** full stack · **13,756–13,846 tok/s** prefill sweep | `0.30 s` TTFT at 4K, `2.45 s` at 32K, `4.91 s` at 64K (`n = 3`) |
| **Cold prefill (99K–128K)** | **12,914–13,150 tok/s** full stack · **13,283–13,535 tok/s** prefill sweep | `7.45–7.67 s` TTFT at 99K, `9.68–9.97 s` at 128K (`n = 3`) |
| **100K needle recall** | **20 / 20** | Two ~99K-token haystacks, 10 needles each across depths `0.05–0.95` |
| **100K cached decode (`adaptive` + H4)** | **407.4 tok/s** code (`397.3–417.6`) · **263.2 tok/s** prose (`251.4–274.9`) | `13,263` / `12,825 tok/s` cold prefill on ~98K–99K haystacks |
| **Cold startup (cached JIT)** | **~2 min** wall (`29.5 s` weight load · `4.7–9.7 s` PLE RAM · `45.8–50.6 s` init) | `O_DIRECT` + bulk NVFP4 MoE load + index-planned MTP (vs ~7 min unoptimized) |
| **VRAM & FP8 KV pool** | **1,195,328 KV tokens** (W4) · **1,192,192 KV tokens** (`adaptive` W16) | `69.97 GB` target + `3.76 GB` NVFP4 draft (`−3.34 GB` / `+26.9%` KV vs BF16 draft) |
| **Host RAM (64 GB box)** | **~51.0 GiB** peak RSS (0 swap) | 47.68 GiB PLE table auto-loaded to RAM; auto-streams from NVMe if `< 56 GiB` free |
| **Power scaling (W4 reference)** | `450 W`: `+1%` round time (`8.48 ms`) · `325 W`: `+10%` round time (`383.0 tok/s` greedy code) | Memory-bandwidth-bound decode ([power-sweep](evidence/verify-2026-12-01/power-sweep/README.md)) |

## Competitive Landscape (Single RTX PRO 6000 Blackwell)

Every third-party row below cites that project's own primary-source published numbers and conditions (checked 2026-12-01). Prompts, sampling, thinking settings, checkpoints, power limits, and OS differ across projects, so third-party rows are **not** apples-to-apples head-to-head runs (only the stock Penny Royal v3.1.7 A/B ran on the same rig and prompts).

### Output-Exact Single-GPU Stacks (No Expert Pruning, No Lossy Attention/Acceptance Approximations)

| Stack | Engine & Approach | Published `C=1` Speed | Conditions & Hardware |
| --- | --- | --- | --- |
| **This stack** | SGLang / Penny Royal fork, SM120 Marlin NVFP4 MoE + TC HC + FP8 GEMV + adaptive `[3,7,15]` MTP + FP4 draft | **512.5–516.2** greedy code / **427.5–460.8** sampled code (H4); **475.6–487.2** greedy / **417.3–432.5** sampled (stock head); **271.1–284.7** greedy prose; **13.3–13.8K** prefill | Workstation 600 W, WSL2, `RadixArk` NVFP4, 9 prompts × 1,500 tok, 64 GB host |
| [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) | Stock Penny Royal v3.1.7 (SGLang, native MTP + FR-Spec, W8 at `C=1`) | Published: **197.9** mean, **252.8** agentic coding.<br>Same-rig A/B (600 W): **328.9** greedy code / **202.0** prose (W4); **360.6** / **161.7** (W8 adaptive) | Published: `temp 0.8`, `xhigh`, 524K ctx. Same-rig A/B: same prompts & 600 W rig as above |
| [lkarlslund/quench6k](https://github.com/lkarlslund/quench6k) | Custom Rust + `sm_120a` CUDA server, adaptive up to 6 MTP drafts, vision + video | **223–338** (**282** overall) on real served prompts (`530–573` on a repeating synthetic corpus); **12–15K** prefill | Workstation 600 W, `temp 0.6/1.0`, `top_p 0.95`, `top_k 20`, 600-tok answers |
| [local-inference-lab/rtx6kpro](https://github.com/local-inference-lab/rtx6kpro) | vLLM (Karmic Kraken), MTP3, CPU PLE | **172.8–177.3** (`239.8` Sieve coding median) at 600 W stock clocks; **173.2–178.6** at 325 W Max-Q (+6000 VRAM OC) | `temp 1.0`, `top_p 0.95`, `top_k 20`, `xhigh` reasoning |
| Upstream vLLM / SGLang / ExLlamaV3 ([MarcoPizeta bench](https://github.com/MarcoPizeta/flash-next-rtxpro6000-bench)) | Stock vLLM (MTP3, INT4 PLE), stock SGLang cookbook (file PLE on 64 GB host), ExLlamaV3 (MTP) | vLLM: **101.6–140.5** (`1K–8K`), **98.9** (`32K`); SGLang: **36.5–46.3** (cookbook cites `148` with ≥64 GB free pinned RAM); EXL3: **168.9–172.8** (`1K`), **61.2–63.1** (`32K`) | Workstation 600 W, 64 GB host, Ubuntu, `temp 0.6`, thinking off |
| llama.cpp / GGUF ([Jackmeson1 bench](https://github.com/Jackmeson1/qwen38-flash-next-single-gpu)) | `llama.cpp` with `UD-Q4_K_XL` GGUF | **94** (`1K`) slowing to **59** (`32K`) *(same rig: vLLM ~150, Strata ~170)* | RTX PRO 6000 Server Edition, 4-bit GGUF |

### Lossy, Approximated, Re-Quantized, or External-Drafter Stacks

| Stack | Engine & Approximations | Published `C=1` Speed | Conditions & Trade-offs |
| --- | --- | --- | --- |
| [aiueo52/hyperburst-rtxpro6000](https://github.com/aiueo52/hyperburst-rtxpro6000) | SGLang fork on Penny Royal, adaptive up to 16 drafts + optional H4 head; **singleton expert pruning** + **NVFP4 GDN `qkvz`** (`hyperpro` adds **OEA**) | BetterBench 0.6.0: **391.8–399.1** (stock head), **445.6** (public H4).<br>Per-genre greedy (`thinking on`): **655 / 778** code edit, **297 / 330** prose, **398 / 463** agent (`hyperpro` H4: `927` code edit) | Max-Q **300–325 W**, native Ubuntu, ~100 GiB host RAM default. Singleton expert pruning cuts step time `9.5–11.7%` by altering target routing and introducing batch-dependent outputs |
| [Cerynitius/vllm-inference-qwen38-flash](https://github.com/Cerynitius/vllm-inference-qwen38-flash) | vLLM 0.30.0, **separate DFlash2 drafter** + GPU n-gram extender (up to 27 tokens), **lossy offline dense FP8 conversion** | **418.8** code from scratch, **411.5** math, **222.7** chat, **640** code edit with context | Workstation **400 W**, `temp 1.0`, 3 prompts × 3 runs; requires external DFlash2 model and lossy dense FP8 conversion |
| [SSHdotCodes/qwen-3.8-flash-next-pro6000](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000) | SGLang 0.5.21, W4A16 Marlin experts + **INT8 dense re-quant**, fixed W4 | **303.8** (`125.2` verify steps/s ≈ `7.99 ms/step`) | 580 W limit, `temp 1.0`, `xhigh`, RedHatAI checkpoint |

## Quickstart

Requirements: one NVIDIA RTX PRO 6000 Blackwell (96 GB), Linux x86-64 or WSL2, CUDA 13.3 toolkit, GCC/G++ 15, Rust, `uv`, and local NVMe space for the checkpoint plus the ~48 GiB PLE overlay. See [QUICKSTART.md](QUICKSTART.md) for machine checks, client setup (Open WebUI, Claude Code), and troubleshooting.

```bash
git clone https://github.com/IngeniousIdiocy/pennyroyal-qwen38-flash-optimized.git
cd pennyroyal-qwen38-flash-optimized
bash scripts/pennyroyal/setup_sm120.sh     # .venv, editable build, FlashInfer SM120 kernels, NVMe PLE reader

# Download the NVFP4 checkpoint and prepare the local NVMe PLE overlay
.venv/bin/hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --local-dir /path/to/Qwen3.8-Flash-Next-NVFP4
.venv/bin/python scripts/pennyroyal/prepare_ple_nvme.py \
  --source /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --output /path/on/local-nvme/flash-next-ple

# Start the server (default: SPEC_MODE=adaptive, DRAFT_QUANT=modelopt_fp4)
MODEL_DIR=/path/on/local-nvme/flash-next-ple \
SOURCE_MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
bash scripts/pennyroyal/launch_sm120.sh
```

Once the log prints `The server is fired up and ready to roll!`, send a request to the OpenAI (`/v1`) or Anthropic Messages (`/v1/messages`) endpoint:

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-PennyRoyal","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Build takes 16–18 minutes; the first start compiles JIT kernels and captures CUDA graphs (11–13 min); subsequent cold starts take **~2 minutes**.

### Optional: H4 Speculative Draft Head Overlay (100% Output-Exact)

For peak throughput (**512.5–516.2 tok/s** greedy code, **448.3–460.8 tok/s** sampled code), apply the public [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) draft head locally (Qwen Community License 1.0; **no weights are redistributed in this repository**). Only the MTP draft tensors change — base model weights and verified outputs are untouched:

```bash
.venv/bin/hf download aiueo52/Qwen3.8-Flash-Next-MTP-H4 \
  --revision cbae682eb40e1deac2991fd5691ad2a8835d7d15 \
  --local-dir /path/to/Qwen3.8-Flash-Next-MTP-H4

python3 /path/to/Qwen3.8-Flash-Next-MTP-H4/apply_head.py \
  --base /path/on/local-nvme/flash-next-ple \
  --head /path/to/Qwen3.8-Flash-Next-MTP-H4/h4-mtp.safetensors \
  --out /path/on/local-nvme/flash-next-ple-h4

# Launch with the H4 overlay (leave SOURCE_MODEL_DIR unset because the 3 MTP shards differ)
MODEL_DIR=/path/on/local-nvme/flash-next-ple-h4 bash scripts/pennyroyal/launch_sm120.sh
```

### Launcher Presets & Key Overrides

`scripts/pennyroyal/launch_sm120.sh` configures the full validated SM120 stack with clean environment presets (`HOST`, `PORT`, `CONTEXT_LENGTH`, `CACHE_DIR`, `SERVED_MODEL_NAME`, `SGLANG_SSD_STREAM_RAM_TABLE`, `DRAFT_QUANT`, `SPEC_MODE`; extra arguments pass straight to SGLang):

| Override | Value | Best For |
| --- | --- | --- |
| `SPEC_MODE=adaptive` *(default)* | Confidence-driven `[3, 7, 15]` width selection | Best overall balance across code, reasoning, and prose (`512.5` greedy code / `271.1` prose with H4; `475.6` / `266.6` stock) |
| `SPEC_MODE=adaptive_dl` | Adaptive `[3, 7, 15]` + CUDA-graph conditional draft stop + MoE verify-tail row skip | Highest adaptive sampled code (`448.3` median, `586.5` peak with H4) with `−1.33 ms/rd` MoE savings on prose |
| `SPEC_MODE=w4` | Fixed 3 draft steps / 4 verify tokens | Lowest fixed round time (`8.04–8.20 ms/rd`), peak prose & reasoning (`284.7` / `348.6` greedy with H4), `1,195,328` KV tokens |
| `SPEC_MODE=w8` | Fixed 7 draft steps / 8 verify tokens | Peak fixed-width code speed (`516.2` greedy / `460.8` sampled with H4; `487.2` / `432.5` stock) |
| `DRAFT_QUANT=modelopt_fp4` *(default)* | Native NVFP4 MTP draft experts | Saves `3.34 GB` VRAM (`+253K` KV tokens); set `DRAFT_QUANT=""` to keep BF16 draft experts |
| `SGLANG_SSD_STREAM_RAM_TABLE=auto` *(default)* | `auto` / `1` / `0` | Places the 47.68 GiB PLE table in host RAM when available memory exceeds table + 8 GiB, else streams from NVMe |

All **89 runtime switches** and their exact Penny Royal v3.1.7 fallbacks are documented in [SM120-SWITCHES.md](SM120-SWITCHES.md).

## Architecture & What's Inside

All custom kernels live in `python/sglang/kernels/jit/csrc/` with Python wrappers in `python/sglang/kernels/ops/`; every fast path has an independent switch that falls back cleanly to Penny Royal v3.1.7 ([MODIFICATIONS.md](MODIFICATIONS.md), [SM120-SWITCHES.md](SM120-SWITCHES.md)):

- **SM120 MoE & Router (`M = 1..16`):** NVFP4 Marlin-layout MoE GEMV (`moe/moe_w4a16_marlin_gemv_sm120.cuh`) with router logits fused directly into W13, shared-expert gate fused into W2, compile-time templated verify-tail row skipping (`kEnableVT`), top-10 router GEMV (`moe/router_gemv_topk10_sm120.cuh`), in-place NVFP4-to-Marlin repacking (freeing ~9.4 GB VRAM), and native NVFP4 draft experts (with a BF16 draft MoE GEMV fallback).
- **Persistent Tensor-Core HyperConnections:** Single-launch `mma.sync.m16n8k16` fused combine + RMSNorm + down + up (+ inject) across `M = 2..16` (`elementwise/hc_cn_down_up_tc_sm120.cuh`), collapsing 2,905 HC launches to 941 across 9 verify rounds (`−0.42 ms/round`), alongside `M = 1` CUDA mix and combine-norm fusions.
- **Dense Row-Wise FP8 & BF16 Kernels:** Shape-dispatched SM120 row-wise FP8 GEMV (`gemm/mxfp8_w8a16_gemv_sm120.cuh`), fused shared-expert `gate_up + SiLU` GEMV (`gemm/mxfp8_w8a16_gemv_silu_sm120.cuh`), `M = 1` GDN/QSA fusions, Triton fused GDN gated norm + `out_proj`, and BF16 small-linear GEMV (`gemm/bf16_gemv_sm120.cuh`).
- **QSA Sparse Attention, GDN & KV Pipeline:** SM120 sparse GQA decode up to `M = 16` (`attention/qsa_sparse_gqa_decode_sm120.cuh`), split-K radix top-k (`elementwise/fast_topk.cuh`), in-graph QSA metadata, fused FP8 KV quantization + paged scatter (`elementwise/kvcache_fp8_store_sm120.cuh`), zero-copy GDN `q/k/v/z/b/a` views and direct `b/a` stash writes, plus `M = 1` fused Conv1D + GDN decode (`mamba/fused_conv1d_gdn_decode_sm120.cuh`) and fused PLE post-processing (`elementwise/qwen4_ple_post_sm120.cuh`).
- **Output-Exact Adaptive Speculation & Sparse Verify:** Confidence-based `[3, 7, 15]` width policy (`adaptive_confidence.py`), CUDA-graph IF conditional draft stopping (`dl_graph.py`), exact verify-tail MoE row masking (`vt_kernels.py`), MTP draft-extend pruning, and top-`KP` sparse sampled verification (`sparse_verify.py`) with FlashInfer radix top-k and full `min_p` fidelity (`−0.21 ms/round` and `−18.1 W` on sampled decode).
- **SM120 Cold Prefill Acceleration:** Dynamic per-token FP8 `scaled_mm` for `M > 16` HyperConnection linears, key-split QSA MQA indexer prefill, in-place paged QSA chunk-prefill (eliminating per-layer `.tolist()` syncs and full-context K/V copies), SM120 QSA sparse prefill tiles, single-launch fused HyperConnection combine + grouped RMSNorm prefill, and unzeroed Marlin intermediate buffers.
- **Bit-Exact Fast Startup & PLE Streaming:** Index-planned MTP shard loading (reads only the 3 MTP shards instead of scanning 197), multi-threaded `O_DIRECT` + `preadv` safetensors reads, `O_DIRECT` bulk NVFP4 MoE loading with GPU Triton scatter, O(1) expert map indexing, startup GC coalescing, and multi-threaded `O_DIRECT` PLE RAM table loading (`tools/ple_nvme/ssd_stream/`) with graph-overlapped staging.

## Accuracy, Tests & Reproducibility

- **Cross-Build Parity:** **8/8** full cross-build parity runs passed with **0 cross-build failures** against the shipped stock Penny Royal v3.1.7 golden across 1K / 8K / 48K teacher-forced logprobs, 4-residue QSA >4.5K + needle recall, 6-turn `<think>`-stripping 63K–70K radix+Mamba branching, HTML/JS codegen smoke, and static SM120 `__ldg` coherence auditing ([evidence/opt-2026-12-02/README.md](evidence/opt-2026-12-02/README.md#parity-suite-final-pytest-and-production-restore), [evidence/parity/README.md](evidence/parity/README.md)).
- **Unit & Guardrail Tests:** **1,081 / 1,081** tests pass under `test/registered/jit/sm120/`, validating every custom SM120 kernel against FP32/FP64 or stock references (bitwise for data movement and in-place Marlin repack), CUDA-graph replay safety, sparse verify and `min_p` fidelity, adaptive/DL/VT policy guards, prefill kernels, startup loaders, and **226 CPU switch guardrail tests** across all 89 switches and 13 renamed-switch errors.
- **Reproduce Benchmarks:** All raw records live in [evidence/opt-2026-12-02/README.md](evidence/opt-2026-12-02/README.md) (plus baseline/power-sweep records in [evidence/verify-2026-12-01/README.md](evidence/verify-2026-12-01/README.md) and [evidence/audit-2026-12-01/README.md](evidence/audit-2026-12-01/README.md)). Run against your own server:

```bash
# Single-request decode (code, reasoning, prose; --sampling greedy | sampled | default)
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite text --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_text.json

# ~99K-token haystacks: cold prefill, 20/20 needle recall, cached decode
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite longctx --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_longctx.json

# Two-image, two-turn multimodal conversation
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite mm --out results/bench_mm.json

# GPU power, clocks, and throttle monitor beside a run (Ctrl-C to stop)
bash scripts/pennyroyal/gpu_power_log.sh results/power.csv 500
```

See [QUICKSTART.md](QUICKSTART.md#6-measure-and-check-parity) for parity suite and kernel unit-test commands. Native Linux benchmark reports are welcome via GitHub issues.

## Scope & Limitations

- Verified on one NVIDIA RTX PRO 6000 Blackwell Workstation Edition (600 W, WSL2). Native Linux, Max-Q cards, and other SM120 GPUs are expected to work but have not been directly measured here.
- Single-request (`C=1`) latency and throughput are the primary optimization target; high-concurrency throughput (`C > 1`) is not characterized here.
- Inherited upstream profiles for HiCache/NIXL, 524K context, multi-GPU (`--tp > 1`), DFlash2, and Qwen3.8-27B are untested with these kernels. Upstream's prebuilt container runs stock Penny Royal, not this fork.
- Accuracy is verified via cross-build logprob parity against stock Penny Royal v3.1.7 and 20/20 100K needle recall; full task-level eval benchmarks (e.g., GSM8K, HumanEval, KLD vs BF16) are not yet included.

## Credits & License

- **[Penny Royal v3.1.7](https://github.com/jpezzulli/sglang-rtxpro6000/releases/tag/pennyroyal-v3.1.7)** (`ed41c9dd0f`) by jpezzulli and contributors — base runtime, SM120 Flash-Next integration, and upstream documentation.
- **[SGLang](https://github.com/sgl-project/sglang)** and contributors to Flash-Next model support (including PRs [#36497](https://github.com/sgl-project/sglang/pull/36497) and [#30967](https://github.com/sgl-project/sglang/pull/30967)).
- **[aiueo52/sglang-rtxpro6000](https://github.com/aiueo52/sglang-rtxpro6000)** (`flash-next-fast`, Apache-2.0) — ported/adapted startup loaders, sparse sampled verify, confidence adaptive / conditional draft stop / verify-tail modules, and QSA prefill kernels; and **[aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)** (Qwen Community License 1.0) for the optional local H4 draft head.
- **Garner McCloud** for [sglang-ssd-stream](https://github.com/garnermccloud/sglang-ssd-stream) (`tools/ple_nvme/ssd_stream/`), **[Marlin](https://github.com/IST-DASLab/marlin)** (IST-DASLab) for the mixed-precision weight layout, and **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**.

Licensed under **Apache-2.0** ([LICENSE](LICENSE)). See [NOTICE](NOTICE) and [MODIFICATIONS.md](MODIFICATIONS.md) for attributions and the full change inventory. Model checkpoints and third-party components keep their own licenses; no model weights are redistributed here.

## Upstream Documentation

The remaining markdown documents in this tree come from upstream Penny Royal and describe upstream's defaults; where they differ, this page, [QUICKSTART.md](QUICKSTART.md), and [SM120-SWITCHES.md](SM120-SWITCHES.md) apply.

[UPSTREAM-README.md](UPSTREAM-README.md) · [BUILD.md](BUILD.md) · [RUN.md](RUN.md) · [CONFIGURATION.md](CONFIGURATION.md) · [LIMITATIONS.md](LIMITATIONS.md) · [NVME-PLE.md](NVME-PLE.md) · [FP8.md](FP8.md) · [BACKENDS.md](BACKENDS.md) · [MEMORY-AND-PERSISTENCE.md](MEMORY-AND-PERSISTENCE.md) · [RESULTS.md](RESULTS.md) · [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md) · [PROVENANCE.md](PROVENANCE.md) · [CHANGES.md](CHANGES.md)
