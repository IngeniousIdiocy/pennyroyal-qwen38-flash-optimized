<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

# Penny Royal — Qwen3.8-Flash-Optimized

**The fastest public native-MTP (`W4`) NVFP4 inference stack for Qwen3.8-Flash-Next on a single NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120) — and the fastest Penny Royal `v3.1.7` runtime as of November 30, 2026.**

Built on upstream [Penny Royal `v3.1.7`](https://github.com/jpezzulli/sglang-rtxpro6000) (`ed41c9dd0f`), this runtime replaces the decode, MoE, sparse-attention, and multimodal hot paths with purpose-built **SM120 Blackwell CUDA kernels**, **in-place Marlin NVFP4 weight repacking**, **GPU-cached multimodal MRoPE**, and an optional **deferred pageable-RAM PLE table** for 64 GB host machines — while preserving full upstream compatibility (524K context, FP8 KV cache, HiCache + NIXL, FR-Spec, OpenAI and Anthropic / Claude Code APIs, vision) and **verified cross-build logprob parity** against unmodified Penny Royal `v3.1.7`.

### At a Glance (Single NVIDIA RTX PRO 6000 Blackwell, 96 GB, Native NEXTN MTP-3 `W4`, Stock Checkpoint Head)

- **`8.00 ms/round` decode (`399.7–405.8 tok/s` coding, `99.0%` GPU utilization)** — **+36.7% to +40.9% faster** than unmodified Penny Royal `v3.1.7` (`11.20 ms/round`), with zero extra draft models or custom-trained heads required.
- **`353.1 tok/s` code and `319.2 tok/s` prose at 100K context** — **+39.0% to +46.3% faster** than stock `v3.1.7`, with `9,809 tok/s` cold prefill and **3/3 (100%)** needle recall at 10% / 50% / 90% depth.
- **`405.0 tok/s` cached multi-image multimodal decode (`99.0%` GPU utilization, `8.33 ms/round`)** — **+77.1% faster** than stock `v3.1.7` (`228.7 tok/s`, `65.5%` GPU).
- **`920,448` FP8 KV cache tokens on one 96 GB card (`3.82×` stock `v3.1.7`'s `240,832`)** — in-place Marlin NVFP4 weight repacking reclaims **9.39 GB of VRAM** (`69.97 GB` vs `79.36 GB`), fitting **3.5× concurrent 262K contexts** on a single GPU.
- **Verified accuracy (`0` parity failures):** Direct cross-build logprob verification against unmodified Penny Royal `v3.1.7` passes all gates (`255/256` exact token match at 48K MTP, `|ΔNLL| = 0.0013` at 48K, zero precision downgrades).
- **64 GB host-RAM friendly:** Deferred pageable-RAM PLE table loads the full 47.68 GiB embedding table after CUDA graph capture with `0 B` swap and CUDA-graph-overlapped spin-poll prefetching — zero NVMe I/O stalls during decode.

---

## Competitive Landscape as of November 30, 2026 (1× RTX PRO 6000 Blackwell)

The ecosystem for running Qwen3.8-Flash-Next on a single RTX PRO 6000 Blackwell spans mainstream runtimes, small specialist forks, and from-scratch Rust/Zig/C++ CUDA engines. Every entry below is taken directly from primary-source repository benchmarks and receipts as of **November 30, 2026**, including low-star community projects (`0★–42★`).

### A. Native NVFP4 + Stock Checkpoint MTP (Direct Apples-to-Apples Class)

These stacks run the exact NVFP4 checkpoint with its built-in MTP head (no extra DFlash2 model, no 3-bit downgrade, no custom-trained draft head):

| Project (Stars as of 2026-11-30) | Engine & Quant | Single-Request Decode (C=1) | Step Time / Long Context / Multimodal | Host RAM / KV Pool / Notes |
| --- | --- | --- | --- | --- |
| **Penny Royal Qwen3.8-Flash-Optimized (this repo)** | SGLang / Penny Royal `v3.1.7` + custom SM120 CUDA kernels · NVFP4 + rowwise FP8 · **MTP-3 (`W4`)** | **`399.7–405.8 tok/s`** code · **`296.2–317.2`** reasoning · **`257.2`** prose · **`316.5`** 4.7K HTML/JS | **`8.00 ms/rd`** · **`353.1` code / `319.2` prose @ 100K** · **`339.4–405.0` 2-PNG multimodal (`99.0%` GPU)** | **64 GB host (`0 B` swap)** · **`920,448` FP8 KV tokens** · `0` parity failures vs stock `v3.1.7` |
| [`lkarlslund/quench6k`](https://github.com/lkarlslund/quench6k) (`6★`) | From-scratch Rust + hand-written `sm_120a` CUDA · NVFP4 · adaptive `≤6` MTP | **Real served prompts (`--kv fp8`, sampled): `223–338 tok/s` (`282` overall; code fastest, prose slowest)** · plain serial: `179.9–197.9 tok/s` | Repeating synthetic corpus (`bench/context.ids`): `530–573 tok/s` (`581.8` greedy @ 8K, `12.4–15.1K` prefill) | Text-only (no vision) · `262K` ctx (8 slots) · stock 600 W |
| [`MiaAI-Lab/...-TernsorFold`](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-RTX-PRO-6000-TernsorFold) (`12★`) | TensorFold Zig v1.1.4 + 25 patches · NVFP4 · MTP `≤6` (79.6K vocab) | `364.9 tok/s` code (300 W, thinking off) · `271.4` prose (400 W) · `213.4` prose (300 W) | NVMe `pread` + read-ahead PLE | 300–400 W measured (600 W decode unmeasured) |
| [`thomasdenk79-cyber/speedy-luni-sglang-rtx6000`](https://github.com/thomasdenk79-cyber/speedy-luni-sglang-rtx6000) (`1★`) | SGLang + HyperBurst donor + self-learning 8K draft vocab · NVFP4 | `334 tok/s` BetterBench C1 (`320` NVFP4 KV) · `210` lab · `188` real 150K-ctx agent median | 150K-ctx agent verified (peak `568`) | 64 GB host (eGPU) · 26.8 GiB packed NVFP4 PLE in RAM |
| [`jpezzulli/sglang-rtxpro6000`](https://github.com/jpezzulli/sglang-rtxpro6000) (`215★`, Stock Penny Royal `v3.1.7`) | SGLang Penny Royal `v3.1.7` · NVFP4 + rowwise FP8 · NEXTN MTP-3 / adaptive W8 | Direct head-to-head: `283.7–293.3` code · `221.9` reasoning · `195.3` prose *(upstream mixed suite: `197.9` mean / `252.8` code / `491.9` code-edit at W8)* | `11.20 ms/rd` · `254.0` code / `218.1` prose @ 100K · `192.1–228.7` 2-PNG multimodal (`65.5%` GPU) | `240,832` FP8 KV tokens in head-to-head (`79.36 GB` target VRAM) |
| [`hyudryu/Qwen3.8-Flash-Next-FP4-1xRTXPro6000`](https://github.com/hyudryu/Qwen3.8-Flash-Next-FP4-1xRTXPro6000) (`12★`) | vLLM V3 + 49K pruned & dynamic prompt draft vocab · NVFP4 · MTP-4 | `287.0 tok/s` C1 coding (thinking off) · `662.2` C4 · `965.6` C8 | `13.5–14.6K tok/s` prefill (4K–131K) | 450 W cap · paired against unmodified base (`257.4`) |
| [`garnermccloud/sglang-ssd-stream`](https://github.com/garnermccloud/sglang-ssd-stream) (`13★`) | SGLang + Rust NVMe PLE reader · NVFP4 · adaptive `W4/W8` | `282.1` code / `194.6` prose / `164.0` reasoning (adaptive W4/W8) · `238.8` code / `187.6` prose (W4) | NVMe PLE (`64 MiB` working RAM) | Stock 600 W · greedy |
| [`beanscrack/swift-flashnext-inference`](https://github.com/beanscrack/swift-flashnext-inference) (`0★`) | vLLM Marlin + 49K vocab + skinny GEMMs · Swift-1.5 NVFP4 · MTP-4 | `~257 tok/s` code · `~240` multi-task (thinking off) | Host RAM PLE | Max-Q 300 W |
| [`daimonionnn/rtxpro6000-llm-toolkit`](https://github.com/daimonionnn/rtxpro6000-llm-toolkit) (`4★`) | Multi-engine benchmark harness (SGLang / vLLM / ExLlamaV3 / Strata) | SGLang NVFP4 RAM: `236–260 tok/s` · NVMe: `214–222 tok/s` · EXL3 5.05: `216` code / `119` prose | 2.6 s @ 32K, 9.7 s @ 128K prefill (Penny Royal 512K profile) | Includes EvalPlus + quality checks |
| [`gabrielolympie/sglang-flashnext-sm120`](https://github.com/gabrielolympie/sglang-flashnext-sm120) (`30★`) | 6 SGLang patches + Triton W8A16 + FR-Spec · NVFP4 | `231 tok/s` median (`243` peak) sampled · `203` greedy · `620–657` C4 · `758` C8 | `~10.4K` prefill · validated to 653K needle (YaRN 786K profile @ `185 tok/s`) | `572K` KV pool (4-way) / `827K` (single-session) |
| [`yhfgyyf/sglang-qwen38-flash-next-sm120`](https://github.com/yhfgyyf/sglang-qwen38-flash-next-sm120) (`4★`) | SGLang SM120 + NVMe PLE (`io_uring`) + fused GDN decode | `223–228 tok/s` aggregate decode | `13.0–14.2K tok/s` prefill | `TP=1` NVMe PLE |
| [`mratsim/sglang-qwen38fn-sm120-turbo`](https://github.com/mratsim/sglang-qwen38fn-sm120-turbo) (`20★`) | SGLang TP1 · NVFP4 | `~200 tok/s` per stream (`~800` C4, `~1,170` C8 on `estonia` reasoning) | `11–13K` prefill · `939K` KV pool (C4) | 360 W + **`+3000 MT/s` VRAM OC** |
| [`local-inference-lab/rtx6kpro`](https://github.com/local-inference-lab/rtx6kpro) (`1,229★`) | vLLM + B12X (`Karmic Kraken` / R28–R35) · NVFP4 · MTP-3 | Stock 600 W: `172.8–177.3` C1 (`239.8` Sieve med) · `+6000` VRAM OC: `199.7–204.0` C1 | `~11.8 ms/step` (`84.9 steps/s`) stock · `698–714` C8 agg. · `12.1K` 32K prefill | Pinned host RAM PLE |
| [`yepapa-nest/qwen38-flashnext-rtx6000`](https://github.com/yepapa-nest/qwen38-flashnext-rtx6000) (`10★`) | SGLang NVMe `io_uring` + breakable CUDA graphs · NVFP4 · NEXTN | `180.9` coding / `154.7` prose (non-thinking) · `148.2` coding / `125.7` prose (`xhigh`) | NVMe-streamed PLE | Stock 600 W |
| [`bertholomus/Qwen3.8-Flash-Next-NVFP4-Recipe`](https://github.com/bertholomus/Qwen3.8-Flash-Next-NVFP4-Recipe) (`0★`) | Stock TensorFold 1.2.9 · NVFP4 GPTQ · native MTP | `159 tok/s` C1 (768 tok, greedy, thinking off) | NVMe PLE | Stock 600 W |
| [`tpurtell/sm12x-exl3-qwen3.8-Flash-Next`](https://github.com/tpurtell/sm12x-exl3-qwen3.8-Flash-Next) (`23★`) | vLLM · EXL3 K4.25 / NVFP4 · MTP-2/3 | `152.8` C1 weighted (`185.6` code) EXL3 · `151.1` (`166.9` code) NVFP4 · `147.8` EXL3 mmap | `687K–797K` KV pool | 400 W cap |
| [`WombatSoftware/vllm-...-sharp-monitoring`](https://github.com/WombatSoftware/vllm-qwen3.8-flash-next-rtx-pro-6000-sharp-monitoring) (`3★`) | vLLM v0.34.0 · NVFP4 + BF16 MTP-3 | `124–173 tok/s` (0–131K ctx) | Pinned host RAM PLE | Stock 600 W |
| [`Jackmeson1/qwen38-flash-next-single-gpu`](https://github.com/Jackmeson1/qwen38-flash-next-single-gpu) (`1★`) | 4-engine shootout (Strata / vLLM / `llama.cpp` / SGLang) | Strata `207.9` MTP (`139.5` serial) · vLLM `152–154` MTP (`97.5` serial) · `llama.cpp` `94.0` · SGLang `37.9` | Tested at 1K & 32K | Stock 600 W |
| [`MarcoPizeta/flash-next-rtxpro6000-bench`](https://github.com/MarcoPizeta/flash-next-rtxpro6000-bench) (`4★`) | 64 GB host shootout (ExLlamaV3 / vLLM / upstream SGLang) | EXL3 `168.9–172.8` @ 1K (`63.1` @ 32K) · vLLM `101.6–140.5` (`98.9` @ 32K) · upstream SGLang file-PLE `43.5–46.3` | Upstream SGLang pinned PLE OOMs 64 GB hosts | Stock 600 W, 64 GB RAM |
| [`freriadoc/Avalon`](https://github.com/freriadoc/Avalon) (`530★`) | `llama.cpp` fork · GGUF | `66.1–98.4 tok/s` short warm | `62.3–88.0` @ 32K · `60.5–88.0` @ 131K · `57.3–81.1` @ 250K (`1.5–1.9K` prefill) | GGUF |
| [`dherichsen/qwen38-flash-next-sm120`](https://github.com/dherichsen/qwen38-flash-next-sm120) (`0★`) | SGLang PR #36583 + #36644 · NVFP4 | Field guide & FP8 QSA KV-cache patch set (no C1 tok/s table) | 65K / 120K–200K validation | Single SM120 GPU |

### B. Wide-Draft (`W8–W27`), Separate DFlash2 Drafters, Custom MTP Heads, & Sub-4-Bit Quants

Several specialist low-star repos push higher peak tok/s on repetitive coding/edits by widening speculation to `W8–W27`, training a separate MTP/DFlash2 drafter, using approximate MoE routing, or dropping weights to 3-bit. They are included here for a complete picture of the single-card frontier as of **November 30, 2026**:

| Project (Stars as of 2026-11-30) | What Differs From Native `W4` NVFP4 | Published C=1 Numbers | Tradeoffs / Step Time |
| --- | --- | --- | --- |
| [`aiueo52/hyperburst-rtxpro6000`](https://github.com/aiueo52/hyperburst-rtxpro6000) (`10★`) | SGLang fork (`flash-next-fast`) + **adaptive `W4/W8/W16`** + custom-trained `MTP-H4` head + optional approximate `hyperpro` MoE | Stock head: **`652`** code-edit / **`396`** agent / **`303`** EN prose (`W4` step **`8.92 ms`**) · Public `MTP-H4`: **`761`** code-edit / **`467`** agent / **`317`** EN prose (`hyperpro` + `H4`: **`927`** code-edit) | Requires **~100 GiB host RAM** (measured peak 100.5 GiB) + ~47 min initial nvcc build; **`W4` step (`8.92 ms`) is slower than our `8.00 ms`** |
| [`Cerynitius/vllm-inference-qwen38-flash`](https://github.com/Cerynitius/vllm-inference-qwen38-flash) (`1★`) | vLLM 0.30.0 + b12x + `sm_120a` kernels + separate **`incoai` DFlash2 + GPU n-gram hybrid (`W7/W15/W27`)** | **`640`** code-edit / **`418.8`** code / **`411.5`** math / `222.7` chat (`400 W`) | **`13.0 ms/step`** (requires separate DFlash2 model + 50 GB pinned RAM PLE; chat slower than our prose) |
| [`GPTwareAiTeam/Qwen3.8-Flash-Next-1RTX6000`](https://github.com/GPTwareAiTeam/Qwen3.8-Flash-Next-1RTX6000) (`1★`) | 21-patch ExLlamaV3 + TabbyAPI + **3.18 bpw EXL3** + separate **DFlash2** drafter | **`463.3`** file rewrite / `328.4` math / `313.5` code / `189.4` chat / `149.2` prose (`300 W`) | Lower-bit 3.18 bpw quant + separate DFlash2 drafter; prose drops to `149.2 tok/s` |
| [`hyukudan/strix-halo-engine-lab`](https://github.com/hyukudan/strix-halo-engine-lab) (`42★`) | Custom C++/CUDA Windows engine + `UD-Q4_K_XL` GGUF + **distilled Q8_0 wide MTP sidecar** | **`426.9`** edit / `294.9` JSON / `125.6` prose (`96.5` serial, 528 W) | Separate distilled sidecar; prose `125.6 tok/s` |
| [`lEWFkRAD/rtx-pro-6000-inference-lab`](https://github.com/lEWFkRAD/rtx-pro-6000-inference-lab) (`7★`) | Strata 0.1.56 + **3-bit (`IQ3_S`) GGUF** + separate **DFlash2 q8** drafter | **`414.6`** `reasoning-v1` / `392.4` code / `278.1` prose (600 W) | 3-bit quant + separate DFlash2 drafter |
| [`jpezzulli/sglang-rtxpro6000`](https://github.com/jpezzulli/sglang-rtxpro6000) (`215★`, DFlash2 alpha) | Penny Royal `v3.1.7` + separate **`incoai` DFlash2 (`W6`)** | `241.5` mean (`339.5` peak) regular screen / `259.4` coding | Experimental alpha profile; requires separate draft model |

> **Why per-round latency (`ms/round`) matters:** Speculative tok/s scales linearly with workload acceptance length (`W4` vs `W16`/`W27`, code-edit vs fresh prose, synthetic repeating text vs real prompts). Comparing the underlying engine clock — **`8.00 ms/round`** here vs **`8.92 ms/round`** (`aiueo52/hyperburst` `W4`), **`11.20 ms/round`** (stock Penny Royal `v3.1.7`), **`~11.8 ms/round`** (vLLM `rtx6kpro`), and **`13.0 ms/step`** (`Cerynitius` DFlash2+n-gram) — shows our SM120 kernel stack has the **lowest verified `W4` step latency** on a single RTX PRO 6000 Blackwell as of November 30, 2026, while keeping 64 GB host RAM compatibility, 920K FP8 KV capacity, and 99% GPU multimodal decode.

---

## Head-to-Head vs. Stock Penny Royal `v3.1.7`

Measured back-to-back on the exact same **NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)**, checkpoint (`RadixArk/Qwen3.8-Flash-Next-NVFP4` with NVMe PLE table), CUDA 13.3 / FlashInfer `0.7.0.post1` environment, and server flags (`--quantization modelopt_fp4 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.981 --context-length 262144 --speculative-algorithm NEXTN --speculative-num-steps 3 --moe-runner-backend marlin --speculative-moe-runner-backend flashinfer_cutlass`, `SGLANG_SM120_ONLINE_MXFP8=true`, `PENNY_PLE_BACKEND=nvme`, `SGLANG_SSD_STREAM_GRAPH_OVERLAP=1`):

| Metric (C=1, Greedy / Fixed Seed) | Stock Penny Royal `v3.1.7` (`ed41c9dd0f`) | **Penny Royal Qwen3.8-Flash-Optimized** | Delta |
| --- | ---: | ---: | ---: |
| **Warm Text Coding (`med decode / ms/round`)** | `293.3 tok/s` (`11.20 ms/rd`, `88.0%` GPU) | **`400.8 tok/s` (`8.00 ms/rd`, `99.0%` GPU)** | **+36.7%** (`-28.6%` ms/rd) |
| **Novel Coding (mean / peak)** | `283.7` / `294.7 tok/s` | **`399.7` / `405.8 tok/s`** | **+40.9%** |
| **Algorithmic Reasoning (Sieve, median / peak)** | `221.9` / `222.3 tok/s` | **`296.2` / `317.2 tok/s`** | **+33.5%** (`+42.7%` peak) |
| **Novel Prose (mean)** | `195.3 tok/s` | **`257.2 tok/s`** | **+31.7%** |
| **Long Single-File HTML/JS Codegen (~4.7K tok)** | `238.3 tok/s` (`4,108 tok / 17.24s`) | **`316.5 tok/s`** (`4,699 tok / 14.85s`, `node --check` pass) | **+32.8%** |
| **100K Cached Context — Code (post-first)** | `254.0 tok/s` (`254.9` peak) | **`353.1 tok/s` (`356.7` peak)** | **+39.0%** |
| **100K Cached Context — Prose (post-first)** | `218.1 tok/s` (`219.8` peak) | **`319.2 tok/s` (`326.5` peak)** | **+46.3%** |
| **100K Cold Prefill (`100,189 tokens`)** | `10,061 tok/s` (`9.96 s`) | **`9,809 tok/s`** (`10.21 s`) | Parity (`~10K tok/s`) |
| **100K Needle Recall (10% / 50% / 90% depth)** | `2 / 3` | **`3 / 3` (100%)** | Full recall |
| **2-PNG Multimodal — Turn 1 Decode** | `192.1 tok/s` (`14.83 ms/rd`, `65.5%` GPU) | **`339.4 tok/s` (`8.17 ms/rd`, `98.5%` GPU)** | **+76.7%** (`-44.9%` ms/rd) |
| **2-PNG Multimodal — Turn 2 Cached Decode** | `228.7 tok/s` (`14.58 ms/rd`, `65.5%` GPU) | **`405.0 tok/s` (`8.33 ms/rd`, `99.0%` GPU)** | **+77.1%** (`-42.9%` ms/rd) |
| **Target Model VRAM Footprint** | `79.36 GB` | **`69.97 GB`** | **`-9.39 GB` VRAM** |
| **Available FP8 KV Cache Pool (96 GB GPU)** | `240,832 tokens` | **`920,448 tokens`** | **3.82× KV capacity** |

---

## What's Inside

1. **Purpose-Built SM120 Blackwell CUDA Decode & MoE Kernels (`python/sglang/kernels/jit/csrc/`)**
   - **NVFP4 Marlin MoE GEMV & Co-Launch:** High-occupancy `moe_w4a16_marlin_gemv_sm120.cuh`, `bf16_moe_gemv_sm120.cuh`, `moe_colaunch_sm120.cuh`, `router_gemv_topk10_sm120.cuh`, `align_small_m.cuh`, and `moe_topk_sum_shared_gate.cuh` saturate GDDR7 bandwidth at small decode/verify batch sizes (`M=1..4`).
   - **Fused GDN + Conv1D & HyperConnection Pipeline:** `fused_conv1d_gdn_decode_sm120.cuh`, `hc_mix_sm120.cuh`, `hc_combine_apply_norm.cuh`, `kvcache_fp8_store_sm120.cuh`, and `qwen4_ple_post_sm120.cuh` collapse dozens of small elementwise and projection launches per layer into single memory-bound CUDA kernels inside CUDA graphs.
   - **SM120 GEMV Accelerators:** Custom `bf16_gemv_sm120.cuh`, `mxfp8_w8a16_gemv_sm120.cuh`, and `mxfp8_w8a16_gemv_silu_sm120.cuh` alongside Penny Royal `v3.1.7`'s native rowwise FP8 `w8a16_gemv`.

2. **Deep-Context QSA Sparse Attention Acceleration**
   - **Split-K Radix Top-K (`fast_topk.cuh`):** Accelerates QSA sparse index selection across long contexts (64K–262K+), keeping round latency flat from short prompts through 100K+ tokens.
   - **SM120 Compact KV & Sparse GQA Decode (`qsa_compact_kv_sm120.cuh`, `qsa_sparse_gqa_decode_sm120.cuh`):** Fused FP8 KV gather and sparse GQA decode tuned for Blackwell SM120.

3. **In-Place Marlin NVFP4 Repacking (`3.82×` FP8 KV Cache Capacity)**
   - Repacks 512-expert NVFP4 weights and scales in place (`marlin_utils_fp4.py`, `gptq_marlin_repack.py`) and skips unused FlashInfer swizzled blockscale copies under the Marlin MoE backend (`modelopt_quant.py`).
   - Cuts target model VRAM from **`79.36 GB` → `69.97 GB`**, expanding the single-GPU FP8 KV pool from **`240,832` → `920,448` tokens** — enough for **3.5× concurrent 262K contexts** or **1.75× 524K contexts** on one 96 GB card.

4. **GPU-Cached Multimodal MRoPE (`99%` GPU Utilization on Multi-Image Turns)**
   - Caches per-request `mrope_position_delta` on the GPU inside the decode loop (`forward_batch_info.py`), eliminating per-round host-to-device synchronization stalls on image-bearing sessions.
   - Keeps multi-image decode pinned at **`98.5–99.0%` GPU utilization** and **`8.17–8.33 ms/round`** (`405.0 tok/s`) instead of stalling at `65.5%` GPU / `14.6 ms/round`.

5. **Deferred Pageable-RAM PLE Table + Spin-Poll Prefetch (`SGLANG_SSD_STREAM_RAM_TABLE=1`)**
   - Optional zero-I/O acceleration for 64 GB+ host machines using the Penny Royal NVMe PLE checkpoint layout (`tools/ple_nvme/ssd_stream/`).
   - Loads the 47.68 GiB Per-Layer Embedding table into pageable anonymous RAM (with transparent hugepage advice) **after** weight loading and CUDA graph capture finish, keeping `0 B` swap on 64 GB hosts.
   - Combined with `SGLANG_SSD_STREAM_SPIN_POLL=1`, CUDA-graph-overlapped PLE prefetches complete in microseconds from system RAM rather than blocking on NVMe I/O.

---

## Accuracy & Cross-Build Parity Verification

All optimizations preserve exact model quantization and numerical fidelity — no precision downgrades, no pruned layers, and no approximate attention shortcuts.

Run the included 5-gate verification suite (`scripts/pennyroyal/verify_parity_suite.py`) against any reference build:

```bash
python scripts/pennyroyal/verify_parity_suite.py   --base-url http://127.0.0.1:8002   --source-dir .   --model-dir /path/to/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe   --label optimized   --golden /path/to/stock_penny317_golden.json   --out results/verify_optimized.json
```

**Verified Results vs. Unmodified Stock Penny Royal `v3.1.7` (`ed41c9dd0f`):**
- **Cross-Build Verdict:** **`PASS (0 failures)`**
- **1K Prefill Logprob Parity:** `|ΔNLL| = 0.00964`, `mean |Δlp| = 0.02453`, `p99 = 0.54994` (`< 0.80` gate)
- **8K Prefill Logprob Parity:** `|ΔNLL| = 0.00829`, `mean |Δlp| = 0.02424`, `p99 = 0.47609` (`< 0.80` gate)
- **48K Prefill & MTP Parity:** `|ΔNLL| = 0.00130`, `mean |Δlp| = 0.02440`, `p99 = 0.59761`; **255 / 256 exact token match** under NEXTN MTP (`prefix_mean |Δlp| = 0.01945`)
- **4-Residue QSA >4.5K Boundary Parity + Needle:** All 4 `mod 4` length residues pass (`mean |Δlp| = 0.0389–0.0467`), exact needle match (`ORBITAL-QUARTZ-4918`)
- **Multi-Turn `<think>`-Stripping Radix + Mamba Cache Branching (~70K ctx):** All 7 turns pass (`|ΔNLL| = 0.00973` warm-vs-cold)
- **Long-Form Codegen Gate:** Single-file 4,699-token HTML5/JS Doom clone passes `node --check` at `316.5 tok/s` with zero repetition defects
- **Static SM120 Coherence Audit:** `0` unsafe dynamic `__ldg` findings across all custom CUDA kernels

---

## Quickstart (Single RTX PRO 6000 Blackwell, 96 GB)

### 1. Environment & Build

Requires an NVIDIA RTX PRO 6000 Blackwell (SM120), CUDA 13.x, FlashInfer `>= 0.7.0.post1`, TileLang, and a Penny Royal NVMe-prepared `Qwen3.8-Flash-Next-NVFP4` checkpoint (see the upstream Penny Royal guide below for checkpoint preparation).

Build the `sglang_ssd_stream` Rust extension once in `tools/ple_nvme/ssd_stream` (or reuse your existing Penny Royal `v3.1.7` environment).

### 2. Launch Command

```bash
export MODEL_DIR="/path/to/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe"
export CACHE_DIR="/path/to/cache"
export REPO_DIR="$(pwd)"

# Important on WSL2 / WDDM: do NOT enable expandable_segments
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF

PYTHONPATH="$REPO_DIR/tools/ple_nvme/ssd_stream/src:$REPO_DIR/python" SGLANG_PLUGINS="ssd_stream" PENNY_PLE_BACKEND="nvme" SGLANG_SM120_ONLINE_MXFP8="true" SGLANG_SSD_STREAM_GRAPH_OVERLAP="1" SGLANG_SSD_STREAM_RAM_TABLE="1" SGLANG_SSD_STREAM_RAM_HUGEPAGE="1" SGLANG_SSD_STREAM_SPIN_POLL="1" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1" SGLANG_NUMA_BIND_V2="false" SGLANG_MAMBA_CONV_DTYPE="bfloat16" SGLANG_MM_PREPROCESS_DEVICE="cpu" SGLANG_CACHE_DIR="$CACHE_DIR/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_DIR/sglang/jit" python -m sglang.launch_server   --model-path "$MODEL_DIR"   --load-format safetensors   --served-model-name Qwen3.8-Flash-Next-PennyRoyal   --host 127.0.0.1   --port 8001   --tp 1   --dtype bfloat16   --quantization modelopt_fp4   --kv-cache-dtype fp8_e4m3   --mem-fraction-static 0.981   --context-length 262144   --page-size 64   --max-running-requests 4   --chunked-prefill-size 4096   --mamba-radix-cache-strategy extra_buffer   --mamba-ssm-dtype bfloat16   --max-mamba-cache-size 24   --gdn-mtp-cache-mode none   --linear-attn-decode-backend flashinfer   --linear-attn-prefill-backend flashinfer   --mamba-track-interval 64   --trust-remote-code   --reasoning-parser qwen3   --tool-call-parser qwen3_coder   --enable-cache-report   --default-chat-template-kwargs '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}'   --speculative-algorithm NEXTN   --speculative-num-steps 3   --speculative-eagle-topk 1   --speculative-num-draft-tokens 4   --speculative-token-map "$REPO_DIR/configs/pennyroyal/frspec/flash-next-64k.pt"   --moe-runner-backend marlin   --speculative-moe-runner-backend flashinfer_cutlass
```

> **Host RAM note:** Set `SGLANG_SSD_STREAM_RAM_TABLE=1` on hosts with **≥ 64 GB system RAM** for maximum speed (`~8.0 ms/round`). On hosts with **< 64 GB RAM**, omit `SGLANG_SSD_STREAM_RAM_TABLE` to stream PLE directly from NVMe with `SGLANG_SSD_STREAM_GRAPH_OVERLAP=1`.

### 3. Runtime Controls & Fallback Switches

Every custom SM120 fast path is enabled by default on SM120 GPUs and can be individually toggled for diagnostics or A/B profiling:

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `SGLANG_SSD_STREAM_RAM_TABLE` | `0` | Load the 47.68 GiB PLE table into deferred pageable host RAM after CUDA graph capture (set `1` on ≥ 64 GB hosts) |
| `SGLANG_SSD_STREAM_RAM_HUGEPAGE` | `1` | Advise transparent hugepages for the pageable RAM PLE table |
| `SGLANG_SSD_STREAM_SPIN_POLL` | `1` | Spin-poll CUDA-graph-overlapped PLE completions for microsecond latency |
| `SGLANG_SM120_MOE_W4A16_GEMV` | `1` | Custom SM120 NVFP4 Marlin MoE GEMV for small decode/verify batches |
| `SGLANG_SM120_MOE_COLAUNCH` | `1` | Co-launched MoE + shared-expert/router fusion on SM120 |
| `SGLANG_SM120_FUSED_CONV_GDN` | `1` | Fused Conv1D + GDN linear-attention decode kernel |
| `SGLANG_SM120_HC_MIX_CUDA` | `1` | SM120 CUDA HyperConnection mix + norm-combine kernels |
| `SGLANG_SM120_QSA_SPARSE_GQA_DECODE` | `1` | SM120 QSA sparse GQA decode and compact KV gather |
| `SGLANG_SM120_FAST_TOPK_SPLITK` | `1` | Split-K radix Top-K for long-context QSA index selection |
| `SGLANG_SM120_FUSED_FP8_KV_STORE` | `1` | Fused FP8 KV-cache quantization and paged scatter |

---

## Upstream Penny Royal `v3.1.7` Documentation

Everything below is the unmodified upstream documentation from [`jpezzulli/sglang-rtxpro6000`](https://github.com/jpezzulli/sglang-rtxpro6000) (`pennyroyal-v3.1.7`, built on [`sgl-project/sglang`](https://github.com/sgl-project/sglang)).

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

# Penny Royal — Qwen3.8 on RTX PRO 6000

Run long conversations, coding agents, and tool-heavy workflows on your own
hardware. Penny Royal is an SGLang-derived runtime tuned for **NVIDIA RTX PRO
6000 Blackwell (SM120), with one card (TP1) or two (TP2)**.

**Persistent conversation caching is at the heart of Penny.** HiCache and NIXL
keep reusable state in system RAM and on NVMe, beyond what fits on the GPU,
so long-running sessions can pick up from cached history.

**524K context · HiCache + NIXL · FR-Spec · FlashInfer verification · DFlash2**

[Get started](#build-and-launch) · [Conversation cache](#hicache-and-nixl) ·
[Performance](#performance) ·
[3.1.7 release notes](RELEASE_NOTES_3.1.7.md) · [Community results](COMMUNITY-RESULTS.md)

**Penny Royal 3.1:** Flash-Next runs native NEXTN MTP with FR-Spec as the
maintained default profile, with automatic KV pool sizing replacing the preset
cap; Flash-Next DFlash2 with a separate draft model, fixed concurrency
width routing (block 6 for one request, block 4 for two or more) and
FlashInfer draft-token verification is an **experimental / alpha** profile,
fully available to opt into.

**3.1.7 (November 19, 2026).** Claude Code requests can use `thinking.display: "updates"`. Multi-GPU Flash-Next launchers default CUDA expandable segments off. The release image is `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.7`. [Release notes](RELEASE_NOTES_3.1.7.md)

**3.1.6 (published 2026-11-06):** faster prefill on long cached prefixes, optional shared image preprocessing, and a hybrid-cache prefetch fix. The verified container is `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.6`, promoted without rebuilding. See the [3.1.6 notes](RELEASE_NOTES_3.1.6.md).

**3.1.5 (published 2026-11-03):** bounds temporary GPU memory in hybrid-Mamba checkpoint copies. The release image is `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.1.5`, promoted without rebuilding; see the [3.1.5 notes](RELEASE_NOTES_3.1.5.md). [3.1.4](RELEASE_NOTES_3.1.4.md), published 2026-10-29, stays available as the previous release.

**3.1.4 (published 2026-10-29):** fixes Anthropic `tool_reference` histories, improves Responses tools, replay and image handling, and installs the dependency versions qualified on the native host. [Release notes](RELEASE_NOTES_3.1.4.md). [3.1.3](RELEASE_NOTES_3.1.3.md) stays available as the previous release.

<a id="dflash2-maturity"></a>

> **DFlash2:** 27B is established and qualified; Flash-Next DFlash2 is alpha. Both need extra host RAM for the draft cache — **24.83 GB extra** in our 27B run. [RAM guidance](CONFIGURATION.md#capacity-and-memory).

<a id="hicache-and-nixl"></a>

## Built for long conversations and agents

Every tool call adds another turn. A coding session can build up hundreds of
thousands of tokens of history, and processing that history again costs time.

Penny keeps reusable conversation state across three layers:

| Where | What it does |
|---|---|
| **GPU memory** | Keeps active conversations ready for the next turn. |
| **System RAM — HiCache** | Holds reusable state beyond what fits on the GPU and brings it back when needed. |
| **NVMe storage — NIXL** | Keeps cached state on disk so matching conversation history can be restored, including after a server restart with the same configuration. |

When your client sends the next turn, Penny reuses the matching cached history
and processes the new material.

Qwen's hybrid models need their recurrent state restored alongside the
attention cache. Penny handles that complete state, including Flash-Next's
additional PLE and QSA state, so restored conversations can continue correctly.

Penny restored a **490K-token conversation** from cache and processed just
**five new tokens**, skipping almost half a million tokens of repeated prefill.

Both model profiles use this hierarchy. **NIXL disk caching is on by default**;
you can disable it while keeping GPU and RAM caching. The
[run guide](RUN.md#choose-hicache-ram-size) covers sizing and setup, and
[memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) explains
how the state is stored and restored.

## What's new in 3.1

Flash-Next keeps **native NEXTN MTP with FR-Spec as the maintained default**,
and its verify width is now **fixed by active concurrency** - block 8 for a
single running request, block 4 for two or more - so the width is identical at
every boot. **DFlash2 with FR-Spec** and its own draft model,
`incoai/Qwen3.8-Flash-Next-DFlash2`, is an **experimental / alpha** opt-in
profile with the same concurrency-routed widths (block 6 at one request, block
4 at two or more), and it now verifies accepted draft tokens with
**FlashInfer's SM120 kernel**.
The **KV pool is sized automatically** from profiled memory instead of a preset
cap; an explicit `MAX_TOTAL_TOKENS` remains available. Scheduler admission,
stop-regex inside speculative blocks and mixed-probability requests are fixed.
See the
[3.1 release notes](RELEASE_NOTES_3.1.md) for the full change list and the
[configuration reference](CONFIGURATION.md) for every supported setting.

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>

## Two model profiles

Both profiles support **524,288-token context**, tool calling, reasoning,
images, HiCache RAM prefix caching, and optional NIXL disk caching.

| Model | Weights | Speculative decoding | Checkpoints |
|---|---|---|---|
| **Qwen3.8 Flash-Next** | NVFP4 experts, automatic FP8 dense layers on SM120 | Maintained native NEXTN MTP with FR-Spec is the default, width routed by batch size (block 8 at C1, block 4 at C2+); **experimental / alpha** DFlash2 opt-in profile (separate draft model, FR-Spec, block 6 at C1 / block 4 at C2+) verifies draft tokens with FlashInfer | [Our OrcaRouter ModelOpt conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4) · [RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) · [Flash-Next DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| **Qwen3.8-27B** | FP8 | DFlash2 (established and qualified integration), with a separate draft model at fixed block 8 | [Qwen FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |

I personally run Flash-Next on **one RTX PRO 6000 at C=6**, with **524,288-token
context** and the KV pool sized automatically from profiled memory; the final
3.1 measurements resolved a shared **target KV pool** of **1,081,792 tokens**
on the maintained native-MTP profile and **1,210,944 tokens** on the optional
DFlash2 profile of this system. The profile reports the resolved number at
startup.
That pool is shared across active requests and cached prefixes.

### How draft width is routed

Both Flash-Next speculation paths read their verification width from a bundled
fixed policy, keyed only by how many requests are generating together: the
maintained native-MTP recipes from `configs/pennyroyal/adaptive-next.json`,
and the optional DFlash2 profile (NVFP4 target with the separate
`incoai/Qwen3.8-Flash-Next-DFlash2` draft and FR-Spec) from
`configs/pennyroyal/adaptive-dflash2.json`:

| Requests generating together | Native MTP (`next`, `next-plain`) | DFlash2 (`next-dflash2`, optional) |
|---|---|---|
| **C=1** | Fixed eight-token blocks. | Fixed six-token blocks. |
| **C=2 or more** | Fixed four-token blocks. | Fixed four-token blocks. |

One candidate width per tier means the width is a lookup, so it is identical
between boots, and a single request gets the wider draft without making every
request in a busy batch pay that extra draft work. On the maintained native-MTP
recipes that policy is a choice — `PENNY_MTP_POLICY=tiered` (the table above),
`adaptive` (the v3.0.2 policy, which may move between four and eight tokens at
one request) or `fixed-w4` (four tokens at every concurrency) — and it is one
setting on every launch route: `./configure-penny` saves it, a launch folder
carries it in its startup script, and
`PENNY_MTP_POLICY=fixed-w4 ./run-penny` or the same variable in front of
`docker compose up` decides it while nothing is saved
([details](CONFIGURATION.md#speculation-width-policy)). **C is request concurrency;
TP is the number of inference GPUs.**

**FR-Spec rides along at every concurrency.** FR-Spec narrows the vocabulary
searched by the draft head; routing selects how many tokens it drafts. The
target model keeps its full vocabulary. The maintained default is the
[FR-Spec native-MTP recipe](RUN.md#launch-flash-next-with-fr-spec), with the
[non-FR recipe](RUN.md#launch-flash-next-without-fr-spec-alternative) also
selectable - without the map, and with the same block 8 / block 4 routing; the
experimental / alpha [DFlash2 recipe](RUN.md#launch-flash-next-with-dflash2) -
which verifies its draft tokens with FlashInfer's SM120 kernel - remains
available as an opt-in. DFlash2 offers more token-pool capacity; we are still
evaluating performance across concurrency levels. TP2 for the DFlash2
profile is expected to work; it has not been tested on two-GPU hardware.

For 27B alternatives, see the [Swift 27B results](SWIFT-27B.md) and the
[OrcaRouter FP8 checkpoint](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-FP8).

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>
<a id="flash-next-v250-online-fp8-performance-at-a-glance"></a>

## Performance

### Flash-Next 3.1

**Native MTP default: 252.83 tok/s mean / 501.63 peak on a real coding
workflow, and 216.23 / 525.80 on the ten-slide presentation (agentic), single
request at block 8.**

Measured on one RTX PRO 6000 Blackwell, using our OrcaRouter ModelOpt NVFP4
checkpoint, FR-Spec, a 524K context limit, and normal non-greedy sampling. The
native rows are the final October 21 screens on the merged source
(`fe5f02c`); the DFlash2 rows keep their `a60f442` labels. Every rate is
SGLang's native generation rate, including reasoning; prefill, tool execution,
and idle time are separate.

| Profile / workload | Mean tok/s | Sampled peak tok/s |
|---|---:|---:|
| Native MTP (maintained default), single request, C1 W8 | **197.87** | **345.30** |
| Native MTP, full four-request batch, aggregate, C4 W4 | **555.11** | **731.06** |
| Native MTP, full six-request batch, aggregate, C6 W4 | **472.79** | **528.49** |
| Native MTP, coding workflow (agentic), C1 W8 | **252.83** | **501.63** |
| Native MTP, presentation workflow (agentic), C1 W8 | **216.23** | **525.80** |
| DFlash2 + FlashInfer (optional profile), single request, C1 W6 | **241.49** | **339.53** |
| DFlash2 + FlashInfer, six concurrent requests, aggregate, C6 W4 | **504.80** | **568.90** |
| DFlash2 + FlashInfer, presentation workflow (agentic), C1 W6 | **217.19** | **448.70** |

Both native workflows completed end to end at block 8 with one request
generating, and the finished presentation deck previewed.
[Current results](RESULTS.md#penny-royal-31) records the sources, intervals
and settings behind every number, plus the dated earlier screens.

| Cold prompt (Flash-Next DFlash2) | Mean prefill tok/s |
|---|---:|
| 63,906 tokens | **15,365.38** |
| 489,921 tokens | **8,715.05** |

The Flash-Next DFlash2 reasoning qualification scored **93.46/100**. See
[results and measurement settings](RESULTS.md#penny-royal-31)
for the tool checks, cache restore, sampling details, and earlier results.

[RESULTS.md](RESULTS.md#penny-royal-313-october-27-2026) adds the dated decode
and time-to-first-token rows measured on the 3.1.3 candidate on both qualified
profiles, with the launched configuration and interval counts. The Flash-Next
rows were measured with `adaptive` selected locally while the public width-policy
default stays `tiered`, so they are not a matched-baseline comparison and carry
no speed-up claim.

<a id="27b-fp8--dflash2-performance-at-a-glance"></a>

### Qwen3.8-27B FP8 with DFlash2

Current recorded performance on one RTX PRO 6000, fixed block 8:

| Workload | Mean tok/s | Sampled peak tok/s |
|---|---:|---:|
| Single request | **133.06** | **232.07** |
| Four concurrent requests, aggregate | **459.74** | **570.73** |

| Cold prompt | Mean prefill tok/s |
|---|---:|
| 63,906 tokens | 6,421.59 |
| 489,921 tokens | 1,677.10 |

The reasoning suite scored **96.94/100** on this profile.

[Benchmark history](RESULTS.md) keeps the earlier records — the October 10 3.0
screens, the 2.5.3 comparison, the public code-edit benchmark, and the dated
27B campaigns — with their original labels and timing methods.

<a id="independent-tp2-fp8-validation"></a>

Running two cards? [Community results](COMMUNITY-RESULTS.md) covers TP2 setups
and measurements from other users.

## Build and launch

Choose the installation path that suits your machine:

| Path | What you do |
|---|---|
| **[Prebuilt container](docker/pennyroyal/README.md)** | Download the image and launch files, edit your host configuration, and run it. Models and caches stay on the host. |
| **[Native installation](BUILD.md)** | Build the runtime, set your model and cache paths, and use the [native startup recipe](RUN.md). |

Both paths work with ordinary configuration files. The optional
**[beta configurator](CONFIGURE.md)** helps write those files and prints the
launch command. It is open for testing; please [report issues](https://github.com/jpezzulli/sglang-rtxpro6000/issues)
if you try it. The complete list of supported settings, defaults, interactions
and restart/cache effects is the [configuration reference](CONFIGURATION.md).

### Your container configuration stays outside the image

```text
your-host/
  run.sh                              image, GPU selection, ports and mounts
  config/start-flash-next-frspec.sh   model and SGLang startup settings
  config/nixl-posix-frspec.toml        optional disk-cache settings
```

Prepare those files before starting. `run.sh` starts Docker and mounts your
configuration directory read-only at `/config`; the container runs the startup
file from that mount. Models and writable caches are mounted separately.
Edit the host files and restart to apply changes. You can download a newer
image while keeping your own configuration—no container rebuild required.

The [container guide](docker/pennyroyal/README.md) provides the files and
commands; the beta configurator can generate the same ordinary files for you.

### Hardware and memory

The inference target is **RTX PRO 6000 Blackwell, TP1 or TP2**. An Ampere or
Ada Lovelace GPU can be used separately for image preprocessing; it is not an
extra tensor-parallel inference card. CPU preprocessing is also available. The
build is narrowed to RTX Blackwell inference and Ampere/Ada sidecar image
processing — other GPU build targets are trimmed, which keeps the release
slimmer and easier to download.

| Profile | Default host cache | Additional model-related host memory |
|---|---|---|
| Flash-Next | 32 GB HiCache | About 48 GiB for RAM-backed PLE |
| Flash-Next/DFlash2 | 32 GB HiCache | The draft's own host cache, on top of the target's budget |
| 27B/DFlash2 | 96 GB HiCache | Draft cache plus loading and runtime allocations |

A DFlash2 draft keeps a host cache of its own that is **additional to** the
HiCache figure above, so size host RAM from what a boot reports rather than
from the HiCache setting alone. The recorded 27B launch spent 79.45 GB of
target KV plus 16.63 GB of Mamba state - the 96 GB target/Mamba budget - and a
further 24.83 GB of draft sliding-window cache, about 120.91 GB of caches
before other process memory. This release documents that bill; it does not
reduce it. See [limitations](LIMITATIONS.md) and the
[configuration reference](CONFIGURATION.md#capacity-and-memory).

Leave room for the operating system and model loading. You can
[change the RAM cache size](RUN.md#choose-hicache-ram-size), or move Flash-Next's
PLE table to an SSD with [NVMe PLE](NVME-PLE.md).

NIXL disk caching is **on by default and optional**. Switching it off keeps GPU
and RAM prefix caching. NVMe PLE is a separate choice. The [launch guide](RUN.md)
explains cache sizing, GPU selection, concurrency, and startup.

The first start compiles kernels and captures CUDA graphs. Wait for the
server-ready message, then [check the API](RUN.md#smoke-through-the-normal-api).

**Help shape Penny Royal’s optimization priorities.** [Share your deployment and
workload](https://github.com/jpezzulli/sglang-rtxpro6000/discussions/154). Your
hardware, model, typical context size, concurrency, and biggest bottleneck help
guide future performance, memory, serving, and compatibility work.

## Built for the way we use it

Penny Royal started as my home runtime on thegrid. I wanted long conversations
and useful coding agents on the hardware I already owned. The tuning follows
that workload: keep several requests moving, make tool calls usable, and avoid
reprocessing a long conversation when its state can be restored.

The name comes from Penny Royal in Neal Asher's Polity books.

Thanks to **[aiueo52](https://github.com/aiueo52)** for the Flash-Next optimization
work and discussion, **[LandOfLemons](https://github.com/LandOfLemons)** for the
session-cache and WSL2 contributions, **[cube4elements](https://github.com/cube4elements)**
for the image-request crash fix, and **[untcoder2](https://github.com/untcoder2)**,
**[StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/)**, and
**[palves](https://github.com/palves)** for field testing and setup feedback.
For 3.1, **[@jhsmith409](https://github.com/jhsmith409)** and
**[@LocalhostRonin](https://github.com/LocalhostRonin)** contributed directly.
[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding across
these releases, including the ports and integration work. [John](https://github.com/jpezzulli),
Penny and Codex worked through the architecture, implementation, tuning,
verification-backend choice and debugging together, with plenty of back and forth
over what was actually worth keeping.

## Documentation

| I want to… | Read |
|---|---|
| Install or upgrade | [Native build](BUILD.md) · [Container](docker/pennyroyal/README.md) |
| Choose launch, cache, GPU, and context settings | [Run guide](RUN.md) · [Configuration reference](CONFIGURATION.md) |
| Understand conversation caching | [HiCache and NIXL](#hicache-and-nixl) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) |
| Try guided setup | [Beta configurator](CONFIGURE.md) |
| Understand the FP8 and SSD options | [Online FP8](FP8.md) · [NVMe PLE](NVME-PLE.md) |
| See measurements | [Results and history](RESULTS.md) · [Community reports](COMMUNITY-RESULTS.md) |
| Read the implementation details | [Backends](BACKENDS.md) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md) |
| Check changes and source lineage | [3.1.7 notes](RELEASE_NOTES_3.1.7.md) · [Machine-readable notes](release-3.1.7.json) · [History](CHANGES.md) · [Provenance](PROVENANCE.md) |
| Check known issues | [Limitations](LIMITATIONS.md) |
| Use an AI assistant for setup | [llms.txt](llms.txt) |

Our [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
contains the reasoning, tool, image, context, and performance tests.

To hear about new releases, choose **Watch → Custom → Releases** on GitHub.
If you build on Penny Royal, please link this repository and the version you
started from. Feedback, contributions, and real workload reports are welcome.

<p align="center">
  <img src="assets/brand/penny-royal/artwork/penny-royal-crystal-transparent.png" alt="Penny Royal crystal artwork" width="240">
</p>

## License

The SGLang-derived source is Apache-2.0. Model checkpoints and third-party
components retain their own licenses.

<!-- Preserve existing README links while detailed material lives on its own page. -->
<a id="current-release--pennyroyal-v251"></a>
<a id="current-release--pennyroyal-v250"></a>
<a id="current-release--pennyroyal-v253"></a>
<a id="v250-options--online-fp8-and-nvme-ple"></a>
<a id="retained-v240-flash-next-prefill-measurements"></a>
<a id="qwen38-27b-fp8dflash2--august-24-2026-campaign"></a>
<a id="27b-real-agentic-context-behavior"></a>
<a id="earlier-releases"></a>
<a id="v23--faster-flash-next-decoding-with-fr-spec"></a>
<a id="previous-v212--maintenance-release"></a>
<a id="qualified-configuration-matrix"></a>
<a id="resolved-backends-qwen38-27bdflash2"></a>
<a id="resolved-backends-qwen38-flash-next"></a>
<a id="sm120-enablement-was-scoped-not-indiscriminate"></a>
<a id="how-pennyroyal-selects-sm120-paths"></a>
<a id="memory-recovery-and-automatic-kv-sizing"></a>
<a id="scope-and-limitations"></a>
<a id="documentation-map"></a>

[3.1.7 release notes](RELEASE_NOTES_3.1.7.md) · [Benchmark history](RESULTS.md) ·
[Configuration reference](CONFIGURATION.md) · [Known issues](LIMITATIONS.md)

<!-- Compatibility anchors for earlier versions of this guide. -->
<a id="broader-model-support-without-hicachenixl"></a>
<a id="building-on-pennyroyal"></a>
<a id="choosing-your-settings"></a>
<a id="flash-next-precision-and-placement"></a>
<a id="hardware-storage-and-first-start-expectations"></a>
<a id="hicachenixl-persistence"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="qwen38-flash-next-nvfp4-with-online-fp8"></a>
<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>
<a id="source-changes-and-upstream-work"></a>
<a id="technical-reference"></a>
<a id="validation-suite"></a>
<a id="why-this-runtime-exists"></a>
