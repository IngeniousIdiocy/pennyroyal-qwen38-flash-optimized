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
cached prefix, code 358.8 (338.9–372.3) and prose 242.5 (234.9–246.1), n = 3.

Multimodal (`--suite mm`, image + two turns, 1,024 tokens each): turn 1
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
