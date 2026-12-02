# Clean-clone verification, 2026-12-01 (evening)

A second pass after the audit in [../audit-2026-12-01/](../audit-2026-12-01/README.md):
a new clone of the `prepost-fixes` branch at `c74d83e27`, built with
`scripts/pennyroyal/setup_sm120.sh` exactly as QUICKSTART.md says, on the same
machine (one RTX PRO 6000 Blackwell Workstation Edition, 600 W limit, WSL2,
driver 621.14, CUDA 13.3, 62.8 GiB visible to Linux). The checkpoint and the
prepared PLE overlay were reused from the audit (HF revision `7b71922`); the
tree, the venv, the reader install and the JIT cache were new. Paths are
replaced by `<repo>`, `<checkpoint>`, `<overlay>`.

Medians with min–max and n. All servers ran on port 8002 with
`launch_sm120.sh` at its defaults unless stated.

## Build and start

| Step | Result |
|---|---|
| `setup_sm120.sh` | 16.4 min, exit 0 ([steps/setup.log](steps/setup.log)) |
| First start (cold JIT, RAM table auto -> on) | ready in 670 s |
| Later starts | 485 s (RAM table on), 420 s (RAM table off) |
| Target weights / MTP weights / KV tokens, RAM table on | 69.97 GB / 7.32 GB / 924,992 |
| Same, RAM table off (44 GiB cgroup) | 70.73 GB / 7.09 GB / 884,672 (as in the audit) |
| `PENNY_PLE_BACKEND=nvme`, reader not on `PYTHONPATH` | stops in 3–4 s with the install hint, no GPU allocation ([steps/neg_noreader.log](steps/neg_noreader.log)) |
| Old name `SGLANG_SSD_STREAM_GRAPH_OVERLAP=1` | stops at import naming `SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP` ([steps/neg_oldname.log](steps/neg_oldname.log)) |
| OpenAI chat (plain, streamed) and Anthropic `/v1/messages` (plain, streamed) | all answered ([steps/reqs/](steps/reqs/)) |
| 44 GiB cgroup (`systemd-run --scope -p MemoryMax=44G`) | `auto -> off` with the reason logged; served normally |

## Decode (bench_decode.py, n = 9 per row: 3 prompts x 3 runs)

| Config | Code | Reasoning | Prose |
|---|---|---|---|
| Greedy | 412.8 (398.1–432.9), 8.57 ms, accept 3.55 | 309.6 (285.8–390.9) | 256.5 (243.9–276.0) |
| Sampled | 382.7 (336.6–398.7), 8.81 ms | 250.0 (228.9–344.7) | 231.6 (221.4–240.8) |
| Server default sampling | 351.5 (327.7–380.5), 8.78 ms | 328.0 (311.0–401.5) | 225.2 (217.4–233.0) |
| Greedy, RAM table off (44 GiB cgroup) | 410.3 (398.8–428.8), 8.61 ms | 323.7 (292.1–373.9) | 256.8 (243.7–263.3) |

The audit measured 438.8 tok/s at 8.04 ms per round for greedy code. That was
not reproduced this evening by either build: the production server on the same
machine, running the public commit `0ae003570`, measured 411.8 (393.9–433.1) at
8.50 ms right after this run ([bench/bench_prod0ae_text_greedy_code.json](bench/bench_prod0ae_text_greedy_code.json)),
so the 0.45 ms per round is the machine's state, not a change on this branch.
GPU power during the greedy run: 489 W mean, 535 W max, SM clock 2,795 MHz,
the same clock-event bitmask (0x400) as at idle.

100K context (`--suite longctx`, greedy): cold prefill 4,617 and 5,544 tok/s
on 99,071- and 98,869-token haystacks; needle recall 20 of 20; decode on the
cached prefix (runs 2 and 3 of 3), code 348.9 (338.9–358.8) and prose 240.5 (234.9–246.1), n = 2.

Multimodal (`--suite mm`, two PNG screenshots in turn 1 and a follow-up turn 2, 1,024 tokens each): turn 1
239.4 (236.6–239.4), turn 2 with the image prefix cached 233.9 (211.8–246.0),
n = 3. Stock v3.1.7 was not measured this time.

## Parity

`verify_parity_suite.py` against `evidence/parity/stock_penny317_golden.json`:
cross-build verdict PASS (0 failures), 0 self-gate failures. Gate 4 (sampled
HTML codegen smoke test, informational) did not pass: the 6,144-token output
was cut at the length limit before a `<script>` block ([parity/parity.log](parity/parity.log)).

## Kernel tests

`test/registered/jit/sm120`: 416 tests. The first run
([tests/kernel_tests_cold.log](tests/kernel_tests_cold.log), 297 s with a cold
JIT cache) had 12 failures; all were test errors except one real bug, fixed in
the wrapper: with a BF16 KV cache `qsa_valid_counts_compact_kv_sm120` counted
the element size twice (illegal address or wrong rows; FP8 KV, the measured
configuration, was unaffected). After the fixes all 416 pass in 44 s warm
([tests/kernel_tests_warm.log](tests/kernel_tests_warm.log)). Reader tests
(`tools/ple_nvme/ssd_stream/tests`): 53 passed after updating a stale staging
test; `gpu_smoke.py` passed.

## Which fast paths run

[active-paths/kernel_table.txt](active-paths/kernel_table.txt) is the kernel
table from a torch-profiler capture of 40 decode steps (about 39 verify rounds)
of a greedy code request. The per-switch reading is the last column of the
kernel table in [SM120-SWITCHES.md](../../SM120-SWITCHES.md#kernel-fast-paths).
The largest single kernel is upstream's rowwise-FP8 `_w8a16_gemv_kernel`
(36 % of GPU time); none of the fork's MXFP8 GEMV kernels ran.

## Follow-up: why greedy code moved from 8.04 to about 8.5 ms per round

Same machine, same day, same kernels. Greedy code, ms per round (median of n = 9):

| Time (EST) | Server | Client | ms/round | tok/s |
|---|---|---|---|---|
| 14:48 | audit build of `0ae003570`, RAM table on | audit client | 8.04 (7.65–8.38) | 438.8 |
| 15:13 | same, RAM table off | audit client | 8.19 | 444.9 |
| 19:21 | this branch, defaults | `bench_decode.py` | 8.57 (8.39–8.67) | 412.8 |
| 19:44 | this branch, unreached switches off | `bench_decode.py` | 8.48 (8.34–8.69) | 417.8 |
| 19:55 | this branch, 44 GiB cgroup (RAM table off) | `bench_decode.py` | 8.61 (8.40–8.74) | 410.3 |
| 20:06 | production, public `0ae003570` | `bench_decode.py` | 8.50 (8.38–8.67) | 411.8 |
| 20:18–20:27 | production, interleaved A B A B | audit client | 8.48, 8.56 | 412.5, 410.7 |
| same | same | `bench_decode.py` | 8.61, 8.57 | 407.7, 413.3 |

Pooled production run (n = 18 per client): audit client 411.6 tok/s
(400.6–429.7) at 8.49 ms (8.33–8.89); `bench_decode.py` 410.4 (396.7–433.2) at
8.58 ms (8.35–8.76). Records: [bench/prodab/](bench/prodab/). Production had no
other requests in flight apart from a 64-token request about every 70 s from a
local client; the 8002 servers had none.

Ruled out:
- **Harness.** The two clients send the same nine prompts (checked by
  comparing the literals), the same `/generate` request with temperature 0,
  thinking off, 1,500 tokens, a cache flush before each request and a warmup,
  and compute ms/round with the same formula. Interleaved on one server they
  agree to within 0.1 ms.
- **Code.** The public commit on production gives the same 8.5 ms as this
  branch.
- **GPU clock, power and temperature.** During the greedy runs: afternoon 489 W
  mean, 536 W max, SM 2,782 MHz, memory 13,365 MHz, 61 °C mean; evening 489 W,
  535 W, 2,795 MHz, 13,365 MHz, 62 °C; production A/B 477 W, 2,819 MHz, 60 °C.
  The clock-event bitmask was the same (0x400) in every sample.
- **Other GPU clients.** The Windows process list on the GPU (desktop, Steam,
  Chrome, Edge, Copilot, Terminal) was the same set in both sessions.
- **RAM table and huge pages.** Afternoon 29.3 GiB of the table in huge pages,
  evening 31.6–33.2 GiB. The RAM table off measured the same as on in both
  sessions.
- **Host memory.** MemAvailable was 7–9 GiB with the table loaded in both
  sessions.
- **Reboot.** Windows last booted on 2026-11-06 and the WSL guest has been up
  since the previous day, so neither session followed a reboot.

Not determined: the host CPU side. During decode the scheduler process takes
one full core and Windows' System process another 70–80 % (GPU
paravirtualization). Neither was recorded in the afternoon, and the CPU
frequency counters could not be read this time. The size of the change points
the same way. Greedy rounds slowed by 0.45–0.63 ms (code, reasoning, prose)
but sampled rounds by only 0.31 ms. If the GPU had slowed, rounds with more
GPU work would slow at least as much; a slower CPU step would instead be
partly hidden behind the extra sampling work. The change was a step between
15:13 and 19:21: every evening set, on both builds and with both clients, fell
in 8.46–8.61 ms.

Honest range for greedy code on this machine: medians of 407.7–417.8 tok/s
(8.46–8.61 ms per round) in nine evening sets, against 438.8 and 444.9 tok/s
in the two afternoon sets, cause unidentified.

## Follow-up: 69.97 GB versus 70.73 GB of target weights

"Load weight begin" reported 92.77 GB free in every launch, so the difference
lies in what the weight load itself allocates. Six launches:

| Launch | Build | RAM table | Locked-memory limit | Target / MTP weights | KV tokens |
|---|---|---|---|---|---|
| afternoon README launch | `0ae003570` | on (forced) | unlimited (unit) | 70.73 / 7.09 GB | 884,672 |
| afternoon RAM table off | `0ae003570` | off | unlimited | 70.73 / 7.09 | 884,672 |
| production, 20:01 | `0ae003570` | on (forced) | unlimited | 70.73 / 7.09 | 884,672 |
| evening default | this branch | auto -> on | 64 MiB (default) | 69.97 / 7.32 | 924,992 |
| evening, unreached switches off | this branch | auto -> on | 64 MiB | 69.97 / 7.32 | 924,992 |
| evening 44 GiB scope | this branch | auto -> off | 7.8 GiB | 70.73 / 7.09 | 884,672 |

The RAM table alone does not explain it: production loads the table and
reports 70.73. Between 0ae003570 and this branch the reader changed only how
the RAM-table setting is resolved, not what is allocated. The two 69.97 GB
launches are the only ones started with the default 64 MiB locked-memory
limit, but they also differ in RAM-table mode and environment from the 44 GiB
launch. Settling it needs one more launch of this branch with the RAM table on
and an unlimited locked-memory limit; that needs a production stop, so it was
not done. Net, the 69.97 GB launches had 0.53 GB more free after both loads,
and the KV cache took it (+40,320 tokens).

## Follow-up: the slow state cleared with a Windows reboot

Same client (`bench_decode.py --suite text --sampling greedy --kinds code`), same nine
prompts, production server at the public commit `0ae003570`, n = 9 per set. Raw records:
`bench/machine-state/`.

| When (2026-12-01, Eastern) | Machine state | tok/s, median (range) | ms per round, median (range) | Accepted tokens per round |
| --- | --- | --- | --- | --- |
| 20:41 | fresh WSL guest, same Windows session | 410.8 (402.1–420.4) | 8.643 (8.382–8.770) | 3.555 |
| 20:42 | same | 410.1 (398.1–416.5) | 8.598 (8.530–8.851) | 3.555 |
| 21:15 | after a Windows reboot (booted 21:06) | 428.6 (414.1–438.1) | 8.216 (8.186–8.267) | 3.538 |
| 21:15 | same | 430.0 (408.8–434.9) | 8.246 (8.227–8.296) | 3.546 |

What this shows: restarting the WSL guest did not help, although the fresh guest loaded the
whole 47.68 GiB RAM table on huge pages (47.60 GiB, against 29–33 GiB earlier that evening).
Restarting Windows did. So the slow state was on the Windows side.

What it does not show: which Windows-side condition caused it. Before the reboot that Windows
session had been up for 25 days, and at 18:53 it logged 40 GPU driver graphics exceptions
(`nvlddmkm` event 13) while the new kernel tests were hitting the BF16 compact-KV wrapper bug
described above (fixed in this branch; the shipped FP8-KV configuration does not use that
path). The last fast measurement was at 15:13 and the first slow one at 19:21, with nothing
measured in between. After the reboot there were no driver events.

The post-reboot round time (8.22–8.25 ms) is inside the afternoon session's range (7.65–8.38)
and above its median (8.04). The post-reboot KV pool on production was 900,480 tokens; it was
882,368 and 884,672 on earlier boots that day.
