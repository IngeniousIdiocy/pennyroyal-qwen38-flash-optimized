# Measurement window on the healthy machine, 2026-12-01 (night)

One production stop on the same machine as [../README.md](../README.md), after the
Windows reboot that cleared the slow state. Measure, record, restore: no kernel,
default or launcher change. Times are US Eastern. Medians with min–max and n.
Paths are replaced by `<repo>` (branch clone), `<prod-repo>` (production tree),
`<stock-repo>`, `<overlay>`, `<checkpoint>`, `<results>`, `<logs>`, `<scripts>`.

## Conditions

| Item | Value |
|---|---|
| Windows | booted 21:06:36; power plan Balanced; 0 `nvlddmkm` events since boot at every check (21:31, 21:42, 21:47, 21:53, 22:02, 22:09, 22:22, 22:39, 22:50) |
| GPU | RTX PRO 6000 Blackwell Workstation Edition, driver 621.14 (nvidia-smi 620.70.03, CUDA UMD 13.5), power limit 600 W (default 600), max SM clock 3,090 MHz |
| Measured draw | 466 W mean, 494 W max (production, greedy code); 445 W / 470 W (serial decode, code); 387 W / 409 W (stock, greedy code). SM clock means 2,688–2,860 MHz; clock-event mask 0x400 (also set at idle) in every bench, plus 0x4 (software power cap) in some samples of the 100K prefill, max 606 W ([bench/power_summary.txt](bench/power_summary.txt), samples with utilization >= 90 %) |
| WSL guest | up since 21:06:54, kernel 6.6.87.2-microsoft-standard-WSL2, 62.8 GiB, swap 0, 16 vCPU. The kernel log carries `dxgkio_escape: Ioctl failed: -22` lines from nvidia-smi polling (951 of them before the window, during the healthy production run); they are not GPU faults |
| Production before the stop | unit active since 21:07:00, 0 restarts, public commit `0ae003570` (clean tree), RAM table forced on, locked-memory limit unlimited, KV 900,480 tokens, MemAvailable 8.0 GiB, disk 332 GB free |
| Branch build | the verified clone: `c74d83e27` plus the BF16 compact-KV fix, identical to this branch's `60e94f98f`. Runtime code equals the branch head; only `setup_sm120.sh` and the tests differ, so it was not re-synced |
| Stock build | Penny Royal v3.1.7 `ed41c9dd0f`, launched as in the audit (production's venv, `PYTHONPATH` on the stock tree, its own warm JIT cache, stock NVMe reader) |
| Other traffic | a `/v1/models` poll every 30 s. No other generate requests in the 15 minutes before the stop. The non-streaming counters show one 8-token request (80 prompt tokens) per production lifetime; the 64-token prober was not seen |

## Stop and restore

| Event | Time |
|---|---|
| Baseline gate and reference sets on production | 21:35–21:38 |
| Idle check (120 s, token counters unchanged, nothing running) | ended just before the stop |
| Production stopped | 21:41:00 (GPU released 21:42:16) |
| Production started through its unchanged unit | 22:32:17 |
| `/health` 200, real chat completion answered (`'Paris'`) | 22:39:27 |
| Downtime | 58 min 27 s (cap 75 min) |
| Leaving gate on production | 22:39:50–22:40:19 |

## Launches

Every launch went through `<scripts>/srv_hw.sh` ([diff](scripts/srv_hw.diff) against the
earlier `srv.sh`: an optional launcher and optional unit properties) or, for stock, the
audit's `start_server.sh`. Port 8002. Ready = launch timestamp to "The server is fired up" in the server log.

| Launch | Build | Delta from `launch_sm120.sh` at its defaults | `ulimit -l` | RAM table | Target / MTP weights | KV tokens | Ready |
|---|---|---|---|---|---|---|---|
| A, first try | branch | speculative-decoding flags removed ([launch_serial.diff](scripts/launch_serial.diff)) | 64 MiB | auto -> on | 69.97 / – GB | 1,606,016 | 274 s; OOM-killed at 21:48:30, see below |
| A | branch | same | 64 MiB | auto -> on | 69.97 / – | 1,606,016 | 265 s |
| B | branch | A plus `SGLANG_SM120_MOE_COLAUNCH=0 SGLANG_SM120_FUSED_CONV_GDN=0 SGLANG_SM120_PLE_POST_FUSE=0 SGLANG_SM120_HC_CN_MIX_FUSE=0` | 64 MiB | auto -> on | 69.97 / – | 1,606,016 | 274 s |
| C | stock v3.1.7 | the audit's same-flags MTP launch (NEXTN 3 steps / topk 1 / 4 draft tokens, FR-Spec map, `--moe-runner-backend marlin`, `--speculative-moe-runner-backend flashinfer_cutlass`) | unlimited | none (stock reader streams from NVMe) | 79.63 / 7.06 | 219,328 | 403 s |
| D | branch | defaults plus `--speculative-draft-kv-cache-dtype bf16` | unlimited | auto -> on | 69.97 / 7.13 | 939,520 (draft pool BF16, 0.90 + 0.90 GB) | 382 s |
| production, 21:07 boot | `0ae003570` | its unit | unlimited | forced on | 70.50 / 7.11 | 900,480 | – |
| production, restore | `0ae003570` | its unit | unlimited | forced on | 70.54 / 7.09 | 899,200 (draft FP8, 0.43 + 0.43 GB) | 430 s to `/health` 200 |

"Load weight begin" had 92.77 GB free in every branch launch and at the restore.

**A's first try** was killed by the host OOM killer, not by a GPU error: a
torch-profiler capture with CPU and GPU activity over 200 steps grew the scheduler
from about 51 GiB (47.68 GiB of it the RAM table) to 61.6 GiB of anonymous memory
while exporting the trace ([startup/server_hw_A_oom.log](startup/server_hw_A_oom.log)). No CUDA error in the log,
no driver event. A was relaunched unchanged and profiled with GPU activity only over
60 steps.

## Benches

`bench_decode.py --suite text`, 3 prompts x 3 runs, 1,500 tokens, cache flushed
before each request. Production = public commit on port 8001, same kernels as the
branch. ms per round and accepted tokens per round come from `spec_verify_ct`; serial
decode has no rounds, so ms per token = 1000 / tok/s.

| Server | Sampling | Kind | tok/s | ms per round (or per token) | Accepted per round | n |
|---|---|---|---|---|---|---|
| production, before stop | greedy | code | 430.48 (416.21–437.40) | 8.228 (8.199–8.271) | 3.563 (3.431–3.589) | 9 |
| production, before stop | sampled | code | 392.19 (375.95–421.60) | 8.492 (8.421–8.588) | 3.333 (3.178–3.623) | 9 |
| production, before stop | greedy | prose | 271.92 (251.71–278.98) | 8.158 (8.084–8.200) | 2.225 (2.055–2.276) | 9 |
| production, before stop | sampled | prose | 238.00 (231.34–242.52) | 8.414 (8.355–8.456) | 2.003 (1.953–2.052) | 9 |
| A, serial | greedy | code | 206.12 (204.33–207.03) | 4.852 per token (4.830–4.894) | – | 9 |
| A, serial | greedy | prose | 206.45 (205.60–207.16) | 4.844 per token (4.827–4.864) | – | 9 |
| B, serial, M = 1 group off | greedy | code | 199.46 (198.32–200.47) | 5.014 per token (4.988–5.042) | – | 9 |
| B, serial, M = 1 group off | greedy | prose | 198.74 (198.19–200.02) | 5.032 per token (5.000–5.046) | – | 9 |
| C, stock v3.1.7 | greedy | code | 328.91 (313.86–343.46) | 10.812 (10.637–11.006) | 3.571 (3.430–3.731) | 9 |
| C, stock v3.1.7 | sampled | code | 301.22 (277.37–310.97) | 11.059 (10.981–11.158) | 3.333 (3.067–3.417) | 9 |
| C, stock v3.1.7 | greedy | prose | 202.04 (193.39–208.95) | 10.953 (10.863–11.011) | 2.217 (2.124–2.290) | 9 |
| C, stock v3.1.7 | sampled | prose | 179.39 (174.41–186.61) | 11.153 (11.071–11.180) | 2.001 (1.951–2.086) | 9 |
| C, stock v3.1.7 | mm turn 1 | 2 PNGs, 1,024 tokens | 157.64 (154.83–167.57) | 12.799 (12.750–13.939) | 2.147 (2.012–2.160) | 3 |
| C, stock v3.1.7 | mm turn 2 | cached image prefix | 151.85 (140.52–158.35) | 14.416 (13.833–14.851) | 2.103 (2.028–2.354) | 3 |
| D, draft KV BF16 | greedy | code | 437.57 (428.96–451.89) | 8.241 (8.211–8.257) | 3.614 (3.538–3.713) | 9 |
| D, draft KV BF16 | sampled | code | 407.27 (380.68–422.61) | 8.513 (8.442–8.547) | 3.440 (3.240–3.614) | 9 |
| D, draft KV BF16 | greedy | prose | 281.64 (263.41–285.56) | 8.188 (8.078–8.214) | 2.290 (2.158–2.333) | 9 |
| D, draft KV BF16 | sampled | prose | 242.00 (232.39–253.70) | 8.427 (8.336–8.454) | 2.033 (1.966–2.137) | 9 |
| production, after restore | greedy | code | 429.88 (417.16–444.21) | 8.223 (8.205–8.239) | 3.538 (3.439–3.650) | 9 |

Gate: greedy code on production had to be within 8.0–8.35 ms per round before the stop
and after the restore: 8.228 and 8.223. No default-MTP configuration of the branch was
on the card during the window; D (non-default) measured 8.241.

### Serial decode: what the M = 1 kernels buy

A against B: +3.34 % on code (206.12 against 199.46 tok/s), +3.88 % on prose (206.45
against 198.74), 0.16–0.19 ms per token. `MOE_COLAUNCH=0` in B changes nothing because
co-launch is not reached in A either (below). The M = 1 Marlin GEMV variants have no
switch of their own and were on in both.

### Head-to-head with stock in tonight's state

Ours = production before the stop (public commit, same kernels as the branch), stock = C.
Same client, prompts and sampling; same acceptance per round on both builds.

| Row | Ours | Stock | Ours vs stock, tok/s | Round time |
|---|---|---|---|---|
| greedy code | 430.48 | 328.91 | +30.9 % | 8.228 vs 10.812 ms (−23.9 %) |
| sampled code | 392.19 | 301.22 | +30.2 % | 8.492 vs 11.059 (−23.2 %) |
| greedy prose | 271.92 | 202.04 | +34.6 % | 8.158 vs 10.953 (−25.5 %) |
| sampled prose | 238.00 | 179.39 | +32.7 % | 8.414 vs 11.153 (−24.6 %) |
| mm turn 1 | 243.03 | 157.64 | +54.2 % | 8.539 vs 12.799 |
| mm turn 2 | 225.54 | 151.85 | +48.5 % | 8.720 vs 14.416 |

The mm row for ours was measured on production after the restore (22:48), not in the
window. Stock streams the PLE table from NVMe (it has no RAM-table mode); the audit
measured the RAM table at 0–5 % of round time on this build.

### Draft-head KV in BF16 (D)

`--speculative-draft-kv-cache-dtype` exists in this tree (`python/sglang/srt/server_args.py:2289`)
and sets the KV dtype of the speculative draft worker only
(`python/sglang/srt/mem_cache/kv_cache_dtype.py:33`). With a BF16 draft cache the SM120
sparse GQA decode kernel is not used for the draft layer (it requires FP8 K/V,
`qwen_sparse_attn_backend.py:2190-2200`), so the draft attention takes the fallback path.

Against production before the stop, accepted tokens per round rose by 1.4 % (greedy
code), 3.2 % (sampled code), 2.9 % (greedy prose) and 1.5 % (sampled prose), and tok/s
by 1.7 %, 3.8 %, 3.6 % and 1.7 %, with round times within 0.03 ms. All four go the same
way but every acceptance range overlaps production's, and D ran the branch tree with an
unlimited locked-memory limit, not production's tree, with no branch-at-defaults MTP
launch in the same window as a control. The size is a few percent, not a fifth of
accepted drafts. KV pool 939,520 tokens; per token the BF16 draft pool takes 1.92 KB
against 0.96 KB in FP8 beside 11.45 KB for the target pool (from the logged sizes),
about 7 % fewer tokens at equal memory.

### Weight memory: 69.97 GB versus 70.73 GB

D was launched with `ulimit -l unlimited` and the RAM table on and reported 69.97 GB of
target weights, like A and B (64 MiB) and the two earlier branch launches. The
locked-memory limit is not the cause. On this branch, every launch with the RAM table
on reported 69.97 GB; the one launch with it off (the 44 GiB scope earlier) reported
70.73. Production's own tree, which loads an older reader from its `PYTHONPATH` and
forces the table on, reported 70.50 and 70.54 GB tonight and 70.73–70.79 on earlier
boots. Which part of the reader or RAM-table path takes the 0.53–0.76 GB is not settled
by these logs. D's KV figure is not comparable with the earlier 924,992 because its
draft pool is BF16; W was not run separately.

## Fast paths in serial decode (A)

Torch-profiler capture, GPU activity, 60 steps requested (59 decode graph replays) of a
greedy code request, the server at A's settings ([profile/kernel_table_serial.txt](profile/kernel_table_serial.txt)).
Every target forward is one token. Share = share of all GPU kernel time in the capture,
which also holds the request's 28-token prefill.

| Fast path | Reached at M = 1 | Share | If not, the gate |
|---|---|---|---|
| `MOE_COLAUNCH` (router + shared up, W13 + shared down, W2 from logits) | no | – | the eligibility check needs `weight_scale_inv` on the shared-expert linears (`python/sglang/srt/models/qwen2_moe.py:746-747`); with `SGLANG_SM120_ONLINE_MXFP8=true` they are rowwise FP8 whose scale is kept on the weight tensor, so it fails and the separate router, W13 and W2 launches run |
| `FUSED_CONV_GDN` | yes: 36 per step | 2.08 % | – |
| `FUSED_CONV_GDN_NORM` | no | – | the kernel runs with `kFuseGatedNorm` false; the model passes the norm inputs only with the opt-in `GDN_FUSED_GATED_NORM` and an MXFP8 `out_proj` (`python/sglang/srt/models/qwen3_5.py:954-957`). The norm runs as `gdn_gated_rmsnorm_d128` (0.66 %) |
| `PLE_POST_FUSE` | yes: stage 1 and stage 2, once per step | 0.06 % | – |
| Marlin GEMV W13 with top-k, M = 1 mode 7 | yes: 48 per step | 10.36 % | – |
| Marlin GEMV W2, M = 1 mode 15 (shared gate fused) | yes: 48 per step | 7.28 % | – |
| Marlin GEMV W13 without top-k, M = 1 mode 6 | no | – | with `FUSE_ROUTER_W13` on, the router runs GEMV-only (3.16 %) and W13 takes the top-k (mode 7) |
| `HC_CN_MIX_FUSE` (M = 1 cap) | yes: every layer | 7.60 % | – |
| `GDN_FUSED_GATED_NORM` | no | – | off by default |
| MXFP8 family: `MXFP8_GEMV`, `GDN_NORM_OUT_FUSE`, `QSA_SIGMOID_OUT_FUSE`, `GDN_IN_PROJ_FOLD`, `MXFP8_GEMV_SILU` | no | – | the dense linears are rowwise FP8, not MXFP8; upstream's `_w8a16_gemv_kernel` is the largest kernel (41.96 %) |
| `ROUTER_FUSED_TOPK` | no | – | see mode 6: the router runs GEMV-only |

The other rows are in the serial-decode column of
[SM120-SWITCHES.md](../../../SM120-SWITCHES.md#kernel-fast-paths).

## Production after the restore (live, no downtime)

Same client against production on port 8001, 22:40–22:48, power log alongside. No other
generate traffic apart from one 8-token non-streaming request.

| Sampling | Code | Reasoning | Prose |
|---|---|---|---|
| Greedy | 429.01 (413.98–446.06), 8.238 ms, accept 3.538 | 327.78 (310.26–405.20), 8.297 ms, 2.708 | 270.21 (255.29–282.24), 8.151 ms, 2.190 |
| Sampled | 392.35 (378.02–433.59), 8.492 ms, 3.330 | 253.27 (231.90–347.31), 8.582 ms, 2.168 | 236.70 (232.45–246.01), 8.416 ms, 1.984 |
| Server default sampling | 375.64 (336.54–391.87), 8.468 ms, 3.178 | 351.46 (309.86–420.70), 8.494 ms, 2.970 | 229.41 (226.37–242.81), 8.455 ms, 1.946 |

n = 9 per cell. 100K context (`--suite longctx`, greedy): prompts of 99,071 and 98,869
tokens, cold prefill 12,435 and 13,098 tok/s, needle recall 10/10 and 10/10; decode on
the cached prefix of the first haystack (runs 2 and 3 of 3), code 360.80 (357.63–363.96)
at 8.606 ms per round and prose 257.42 (256.17–258.67) at 8.438 ms, n = 2. Multimodal
(`--suite mm`): turn 1 243.03 (230.40–253.99) at 8.539 ms, accept 2.069; turn 2 with
the image prefix cached 225.54 (224.32–242.08) at 8.720 ms, accept 1.969; n = 3.
GPU power: 515 W mean, 545 W max (text greedy); 534 W / 554 W (mm).

## Files

- `bench/`: one JSON and log per bench, `power_*.csv` alongside each, `power_summary.txt`, `hw_post_run.log`
- `startup/`: server logs of A (both), B, C and D, 1 Hz GPU and memory monitors, production's startup lines for both boots
- `profile/`: the serial kernel table and the profiled request's output
- `scripts/`: the launcher, `srv.sh` and `profile.sh` deltas, the production stop and GPU-error checks, the post-restore run
