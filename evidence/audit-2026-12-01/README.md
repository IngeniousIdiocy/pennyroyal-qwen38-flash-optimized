# Clean-build audit, 2026-12-01

An independent rebuild of this repository from a fresh clone at commit
`0ae003570` and re-measurement on one card, run on 2026-12-01. Every number
below comes from the files in this directory. Paths were replaced with
placeholders (`<repo>`, `<models>`, `<audit-dir>`, `<stock-v3.1.7-checkout>`,
`<author-checkout>`, `<author-lab>`, `$HOME`, `<host>`); no measured value was
edited.

The commands recorded here use the environment variable names as of
`0ae003570`. Several were renamed afterwards (see
[SM120-SWITCHES.md](../../SM120-SWITCHES.md#renamed-in-this-commit)); the ones
that appear in these files are `SGLANG_SSD_STREAM_GRAPH_OVERLAP` (now
`SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP`), `SGLANG_SSD_STREAM_RAM_HUGEPAGE`
(now `SGLANG_SSD_STREAM_RAM_TABLE_HUGEPAGES`) and `SGLANG_SSD_STREAM_SPIN_POLL`
(now `SGLANG_SSD_STREAM_STAGING_SPIN_POLL`). Also, `SGLANG_SSD_STREAM_RAM_TABLE`
defaulted to on at `0ae003570`; it now defaults to `auto`.

## Conditions

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell **Workstation Edition** (not Max-Q), 96 GB, SM120 |
| Power limit | 600 W (default and maximum); no clock offsets |
| Measured draw during decode (optimized build) | mean 503 W, max 544 W; utilization mean 98.5 %; SM clock mean 2,789 MHz; 71 C mean, 81 C max; no power, thermal or HW slowdown reasons (`monitor/mon_opt_readme.csv`) |
| Driver | 621.14 (Windows host driver), CUDA UMD 13.5 |
| OS | Windows host, WSL2 kernel 6.6.87.2-microsoft-standard-WSL2, Ubuntu guest. The GPU also drove the Windows desktop. |
| Guest memory | `.wslconfig` `memory=64GB`, `swap=0`; the guest sees 62 GiB and 16 vCPUs (host has 94 GiB) |
| Toolchain | CUDA 13.3 (nvcc 13.3.73), gcc-15 15.2.0, Rust 1.97.1, uv-managed Python 3.12.13 |
| Python packages | torch 2.13.0, flashinfer-python 0.7.0.post1 with the SM120 fused-MoE module built by `scripts/pennyroyal/flashinfer/install.py` (sha256 `475b13b4...`), sglang-kernel 0.4.6.post1+cu130, triton 3.7.1, transformers 5.12.1 |
| Code | fresh `git clone` of this repository at `0ae003570`, built per `build-logs/` (sglang reports `0.0.0.dev17884+g0ae003570`) |
| Stock baseline | Penny Royal v3.1.7 (`ed41c9dd0f`), same virtual environment with `PYTHONPATH` pointed at the stock tree, stock NVMe reader |
| Model | `RadixArk/Qwen3.8-Flash-Next-NVFP4` revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`, NVMe PLE overlay prepared earlier with `scripts/pennyroyal/prepare_ple_nvme.py` (reused, not rebuilt) |
| Concurrency | one request at a time (C=1); prefix cache flushed before every request; 60 s GPU cooldown between servers |
| Servers | transient systemd units with `MemorySwapMax=0` (`scripts/start_server.sh`) |

Sampling per row:

- **greedy**: `/generate`, temperature 0; thinking off for code and prose, on for reasoning.
- **sampled**: `/generate`, temperature 1.0, top_p 0.95, top_k 20; same thinking.
- **default**: `/v1/chat/completions` with no sampling parameters and no
  `chat_template_kwargs`; the server default has thinking on
  (`enable_thinking: true, reasoning_effort: medium`), so most of the 1,500
  tokens are reasoning text even for code and prose prompts.

tok/s = (completion_tokens - 1) / (last token time - first token time).
ms/round = (last - first) / `spec_verify_ct`; accept = completion_tokens / `spec_verify_ct`.
Prompts: 3 coding, 3 reasoning, 3 prose (in `scripts/audit_bench.py`), 1,500 max new tokens.
Optimized rows: n = 9 (3 prompts x 3 runs). Stock and RAM-table-off rows: n = 6 (3 prompts x 2 runs).

## Exact commands

- Build: `scripts/buildA.sh` (failed: `cuda-tile` needs `wheel_stub`, `build-logs/buildA.log`),
  `scripts/buildA2.sh` (installs `wheel_stub`, reruns; 264 s), `scripts/buildB.sh`
  (FlashInfer SM120 step, 798 s at 4 jobs, then the NVMe reader, 7 s).
- Server: `scripts/start_server.sh` -> `scripts/launch_server.sh`, which is the README
  Quickstart command of `0ae003570` with port 8002. Configurations:
  `opt_readme` (README env, `PYTHONPATH=<repo>/.ple-nvme:<repo>/tools/ple_nvme/ssd_stream/src:<repo>/python`),
  `opt_noram` (same with `SGLANG_SSD_STREAM_RAM_TABLE=0`), `opt_default_cap44`
  (RAM-table variables unset, `MemoryMax=44G`), `stock_readme` (stock tree, README flags),
  `stock_upstreamish` (stock tree, `--speculative-num-steps 7 --speculative-num-draft-tokens 8
  --speculative-adaptive --speculative-adaptive-config configs/pennyroyal/adaptive-next.json
  --speculative-draft-model-quantization unquant`, no forced Marlin / FlashInfer-CUTLASS MoE runners).
- Decode: `scripts/run_bench.sh` -> `scripts/audit_bench.py`; 100K: `scripts/audit_100k.py`
  (real repository text, 2 haystacks x 10 needles) and the author's `bench_100k_context.py`
  (synthetic prefix); parity: `scripts/run_opt_all.sh` runs
  `scripts/pennyroyal/verify_parity_suite.py --golden <author-lab>/results/stock_penny317_golden.json`
  (that golden now ships as [`evidence/parity/stock_penny317_golden.json`](../parity/stock_penny317_golden.json)).
- Telemetry: `scripts/monitor.sh` (1 Hz nvidia-smi + cgroup memory).

`scripts/pennyroyal/bench_decode.py` in this repository reuses the prompts and
the method of `scripts/audit_bench.py` for its `text` suite.

## Results (copied from the audit report)

### Decode, optimized clean build, README launch (n = 9 per cell)

| Row | greedy tok/s median (range) | greedy ms/round, accept | sampled tok/s | sampled ms/round, accept | default chat/completions tok/s |
|---|---|---|---|---|---|
| Code (thinking off) | **438.8** (408.5–460.9) | 8.04 (7.65–8.38), 3.53 | **406.9** (378.4–416.6) | 8.53, 3.33 | **373.4** (347.2–383.7) |
| Reasoning (thinking on) | **333.0** (285.5–395.0) | 8.22, 2.69 | **259.0** (237.8–392.2) | 8.62, 2.22 | **342.1** (298.5–414.7) |
| Prose (thinking off) | **281.4** (261.7–300.7) | 7.87, 2.21 | **239.2** (233.5–251.8) | 8.45, 2.03 | **238.4** (220.0–248.0) |

Files: `bench/bench_opt_readme_{greedy,sampled,default}.{json,log}`, `transcripts/31-opt_readme-bench.txt`.

### Stock v3.1.7, same prompts (n = 6 per cell)

| Configuration | greedy code | greedy prose | sampled code | sampled prose |
|---|---|---|---|---|
| README flags (forced Marlin, fixed W4) | 325.2 (301.5–341.3) at 10.76 ms/round (10.41–11.72), accept 3.56 | 200.4 (190.1–212.6) at 11.12 ms/round, accept 2.21 | 293.8 (287.8–329.5) at 11.11 ms/round, accept 3.38 | 179.2 (173.4–189.4) at 11.17 ms/round, accept 2.01 |
| Upstream speculation/MoE profile (W8 adaptive) | 360.6 (340.8–385.2) at 14.86 ms/round, accept 5.42 | 161.7 (150.0–174.0) at 14.40 ms/round, accept 2.33 | 327.3 (299.9–357.8), accept 4.88 | 142.2 (137.3–145.0), accept 2.09 |

Optimized vs stock with the same flags: greedy code +34.9 %, prose +40.4 %;
sampled code +38.5 %, prose +33.5 %. Round time 10.8–11.2 ms becomes 7.9–8.5 ms;
acceptance per round is the same on both builds. Against stock in upstream's
speculation/MoE profile: greedy code +21.7 %, prose +74 %; sampled code +24.3 %,
prose +68 %.
Files: `bench/bench_stock_*`, `transcripts/21-stock_readme-bench.txt`, `transcripts/50-stock_upstreamish.txt`.

### PLE placement: RAM table on vs off (optimized build)

| Row | RAM table on (n = 9) | RAM table off (n = 6) | stock v3.1.7 (NVMe) |
|---|---|---|---|
| Greedy code | 438.8 tok/s, 8.04 ms/round | 444.9 (401.3–460.2), 8.19 ms/round | 325.2, 10.76 |
| Greedy prose | 281.4, 7.87 | 269.5 (251.9–276.7), 8.28 | 200.4, 11.12 |
| Sampled code | 406.9, 8.53 | 407.0, 8.51 | 293.8, 11.11 |
| Sampled prose | 239.2, 8.45 | 239.6, 8.38 | 179.2, 11.17 |

The RAM table is worth 0–5 % of round time. Files: `bench/bench_opt_noram_*`, `transcripts/40-opt_noram.txt`.

### Memory and KV pool (startup logs)

| Configuration | Target weights | Draft | KV pool (tokens) | Files |
|---|---|---|---|---|
| Optimized, README launch | 70.73 GB | 7.09 GB | 884,672 | `startup/server_opt_readme.excerpt.log` |
| Optimized, RAM table off | 70.73 GB | 7.09 GB | 884,672 | `startup/server_opt_noram.excerpt.log` |
| Stock v3.1.7, README flags | 79.82 GB | 7.06 GB | 204,800 | `startup/server_stock_readme.excerpt.log` |
| Stock v3.1.7, upstream speculation/MoE profile | 71.28 GB | 3.74 GB | 1,101,312 | `startup/server_stock_upstreamish.excerpt.log` |
| Optimized, README command without the installed reader | 92.77 GB used after target load, 0.00 GB free | — | — | `startup/server_opt_readme_FAILED_noplugin.excerpt.log` |

Stock's small pool under the README flags comes from forcing `--moe-runner-backend marlin`:
stock then keeps both its checkpoint-format expert weights and the Marlin copies.

Host memory, README launch (RAM table on, 62 GiB guest, swap 0): the table
(47.68 GiB) loaded in 87.8 s during startup; process VmHWM 50.45 GiB; minimum
MemAvailable over the whole run 6.97 GiB; no OOM, no decode stalls. With the
RAM-table variables unset under `MemoryMax=44G`, the table still loaded (the
default at `0ae003570` was on) and the scheduler was OOM-killed 24 s into the
load (anon-rss 43.4 GB): `transcripts/41-cap44.txt`, `monitor/mon_opt_default_cap44.csv`.

Startup with a cold JIT cache: 771 s optimized (weight load 423 s), 1,216 s stock.
Warm: 284–338 s.

### 100K context (optimized build)

| Measurement | Result |
|---|---|
| Needle recall, real text, 2 haystacks (97,878 and 98,449 tokens) x 10 depths | 20/20 |
| Cold prefill, real text | 6,595 and 7,679 tok/s (14.8 s, 12.8 s) |
| Cached-prefix decode, real text, greedy, runs 2–3 of 3, 1,024 tokens | code 366.8 (361.5–372.1) at 8.65 ms/round; prose 252.1 (242.8–261.4) at 8.45 ms/round |
| Author's script (synthetic 100,189-token prefix) | cold prefill 22.03 s = 4,548 tok/s; needles 3/3; code 332.8 (321.7, 344.0; n = 2); prose 309.0 (300.9, 317.0; n = 2) |

Files: `ctx100k/ctx100k_opt_readme_v2.*`, `ctx100k/ctx100k_author_script.*`, `transcripts/34-100k.txt`.
`ctx100k/ctx100k_opt_readme.*` is a first pass whose haystack was mis-built at
72.7K tokens; it is kept for completeness and not used above.

### Parity suite (optimized clean build vs stock v3.1.7 golden)

- Cross-build verdict: **PASS, 0 failures**. Teacher-forced prefill vs golden
  |ΔNLL| 0.00071 / 0.00031 / 0.00098 at the 1K / 8K / 48K prompts (1,315, 10,910 and
  68,390 tokens), mean |Δlp| 0.021–0.024, p99 0.47–0.52.
- Gates 2 (QSA residues + needle), 3 (6 turns + turn-7 probe, warm vs cold |ΔNLL| 0.0197)
  and 5 pass. Gate 4 (one sampled HTML/JS generation) hit the 6,144-token cap with no
  `<script>` block and failed `node --check`; it is now reported as a smoke test outside
  the verdict.
- Greedy exact-token match vs golden: 8/256, 7/256, 3/256 (first divergence at token 1, 0, 0).

Files: `parity/verify_opt_clean.{json,log}`, `transcripts/32-parity.txt`, `transcripts/33-parity-ids.txt`.

**What the exact-match count means.** Gate 1 also decodes 256 tokens greedily
(temperature 0, no seed involved) from the same prompt on both builds and counts
positions where the token IDs agree. Greedy decoding is a chaotic function of
the logits: at the first position where two candidates are nearly tied, a
floating-point difference of order 1e-3, normal between two kernel
implementations with different accumulation order, can flip the argmax, and
from there the two texts differ and positional matches fall to chance. The
golden itself has a chosen-token probability below 0.6 at about 20 of the 256
positions, including position 0 for the 8K and 48K prompts. So the count is
bimodal: close to 256 when no near-tie flips, single digits or teens when one
does. Same commit, same golden: the author's run on 2026-11-30 got 255/256 at
48K (first divergence at token 228; 3/256 and 10/256 at 1K and 8K), this audit
got 3/256. Stock v2.5.1 against the stock v3.1.7 golden gets 4/256, 15/256 and
14/256. The metric does not measure parity; the teacher-forced logprob
comparison does, and it passes.

### Author receipts (2026-11-30)

`author-receipts-2026-11-30/` holds the author's original result files for the
published head-to-head, produced from a working tree before the commits:
text/MTP suite (`mtp_*`), multimodal two-PNG test (`mm_*`, one request per row;
the harness that produced them is not in the repository), 100K (`ctx100k_*`) and
the parity run (`goldilocks_penny317_opt.json`, whose embedded `golden_diff`
was computed against the stock v2.5.1 golden and fails on p99; the published
parity numbers are this file diffed against the v3.1.7 golden with
`verify_parity_suite.py --diff-only`). The text rows there were sampled at
temperature 0.6 with fixed seeds, n = 1 to 5 requests per row.
