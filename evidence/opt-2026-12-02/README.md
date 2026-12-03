# Optimization campaign verification, 2026-12-02

End-to-end GPU benchmarking, roofline profiling, parity validation, and unit testing for the SM120 optimization campaign on branch `prepost-fixes`, from baseline commit `5c9d5698b` through final code commit `31e4d1269`.

## Machine, build, and conventions

- **GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`SM 12.0`, 188 SMs, 102.61 GB VRAM, L2 = 128 MiB, 600 W power limit).
- **Host / software:** WSL2 (62.8 GiB visible to Linux), NVIDIA driver `621.14`, CUDA `13.3` (PyTorch `2.13.0+cu130`).
- **Base checkpoint & overlay:** `RadixArk/Qwen3.8-Flash-Next-NVFP4` (HF revision `7b71922`) with the NVMe PLE overlay (`<overlay>`).
- **Optional H4 MTP draft head (`<overlay-h4>`):** Built locally from `aiueo52/Qwen3.8-Flash-Next-MTP-H4` pinned at revision `cbae682eb40e1deac2991fd5691ad2a8835d7d15` using its `apply_head.py` against a local prepared NVMe overlay. **Zero model weights are redistributed in this repository.**
- **Commit sequence measured (`5c9d5698b..31e4d1269`):**
  - `5c9d5698b` — campaign baseline (post-reboot clean state from [../verify-2026-12-01/](../verify-2026-12-01/README.md))
  - `35536c4fa` — Group A: bit-exact startup acceleration (`SGLANG_MTP_INDEX_PLAN`, `O_DIRECT` + bulk MoE load, multi-threaded `O_DIRECT` PLE RAM table load, GC freeze/coalescing)
  - `06fb5366b` — Group D1: `min_p` target-verify fidelity fix + opt-in SM120 sparse sampled verify
  - `07701bb05` — Group C: M = 16 kernel readiness + C3 Confidence adaptive width, DL conditional stop, and VT Marlin MoE tail-row skip
  - `ec99f9ce4` — Group B: row-wise FP8 GEMV, B3 fused `gate_up + SiLU`, B1 fusions/co-launch, B6 M = 1..4
  - `057ad76e7` — Group E: 6 cold prefill optimizations (`ROWWISE_FP8_PREFILL_MM`, `QSA_MQA_KSPLIT`, `QSA_PAGED_PREFILL`, `QSA_PREFILL_SM120_TILES`, `HC_COMBINE_NORM_PREFILL`, `MARLIN_EMPTY_CACHE`)
  - `2919b44b9` — Fixes-2a: template Marlin GEMV `kEnableVT` (`v25`), tune Group B M/shape caps, fix 11 SM120 unit tests
  - `d6aabfe29` — Second-Crack #1: single-launch persistent Tensor-Core HyperConnection kernel (`SGLANG_SM120_HC_CN_DOWN_UP_TC`, M = 2..16)
  - `87d01a208` — Second-Crack #2: unified TC GDN/QSA `out_proj` fusion (`ROWWISE_FP8_OUT_FUSE_TC`) and Triton M16 tile overrides (`TRITON_W8A16_TUNED_M16`) — both measured slower and kept off
  - `31e4d1269` — Final code commit: missing `logger` import fix in `base_spec_worker.py` for the C1/C3 confidence channel
- **Path sanitization:** Local machine paths in all raw JSON and log records are replaced by `<repo>`, `<checkpoint>`, `<overlay>`, `<overlay-h4>`, `<verify>`, and `<home>`.
- **Statistics:** Decode numbers from `bench_decode.py` are medians with `(min–max)` across **`n = 9`** (3 prompts x 3 runs) per cell unless stated. Cold prefill sweeps use **`n = 3`** per prompt length.

## Headline before vs after summary

All decode cells are `n = 9` medians `(min–max)` in tok/s (`bench_decode.py --suite text`, port 8002, 600 W limit). **Geomean** is the geometric mean of the 6 suite medians (greedy & sampled x code, reasoning, prose); **Mean** is their arithmetic mean.

| Config | Weights | Spec mode | Greedy Code | Greedy Reas. | Greedy Prose | Sampled Code | Sampled Reas. | Sampled Prose | 6-suite Geomean | 6-suite Mean | Parity | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (`5c9d5698b`) | Stock | Fixed W4 | 430.16 (419.56–435.88) | 320.05 (311.47–399.11) | 273.19 (255.11–276.75) | 391.89 (374.27–414.27) | 241.50 (221.18–355.40) | 240.53 (230.55–254.97) | 308.15 | 316.22 | Golden ref | Baseline |
| Stock W4 kernel stack (`sc_stack_tc_plus_gemv`) | Stock | Fixed W4 | 435.30 (423.88–444.91) | 318.98 (304.28–381.71) | 272.38 (255.00–283.30) | 407.51 (358.64–418.53) | 255.51 (244.29–363.77) | 247.76 (228.44–249.95) | 314.93 (+2.2%) | 322.91 (+2.1%) | PASS (0 fail) | **Stay (`SPEC_MODE=w4`)** |
| **Stock champion (`c3_stock_champion`)** | **Stock** | **Adaptive `[3,7,15]`** | **475.57** (439.85–497.36) | 314.23 (294.13–437.22) | 266.59 (250.02–271.09) | **417.25** (278.11–429.34) | 251.99 (233.27–350.63) | 235.30 (227.94–241.79) | **315.47 (+2.4%)** | **326.82 (+3.4%)** | PASS (0 fail) | **Stay (Stock default)** |
| H4 Fixed W4 (`c1_h4_w4`) | H4 overlay | Fixed W4 | 439.47 (429.36–446.59) | **348.61** (324.08–418.57) | **284.68** (275.18–296.20) | 418.87 (350.49–434.68) | **272.09** (248.88–378.18) | **251.35** (235.83–258.75) | **328.18 (+6.5%)** | 335.85 (+6.2%) | PASS (0 fail) | **Stay (`SPEC_MODE=w4`)** |
| H4 Fixed W8 (`c1_h4_w8`) | H4 overlay | Fixed W8 | **516.15** (482.12–532.59) | 305.99 (284.43–452.09) | 213.94 (204.52–226.59) | **460.77** (419.95–492.13) | 222.81 (193.89–399.95) | 192.82 (183.50–197.38) | 295.73 (−4.0%) | 318.75 (+0.8%) | — | **Stay (`SPEC_MODE=w8`)** |
| **H4 Champion (`c3a_conf_h4`)** | **H4 overlay** | **Adaptive `[3,7,15]`** | **512.48** (441.88–525.54) | 329.03 (295.09–434.19) | 271.08 (255.45–279.22) | 427.49 (408.35–523.39) | 257.01 (238.28–355.30) | 242.17 (237.71–251.63) | **326.71 (+6.0%)** | **339.88 (+7.5%)** | **PASS (0 fail)** | **Stay (Default `adaptive`)** |
| H4 Adaptive + DL (`c3_full_h4_stepup0`) | H4 overlay | Adaptive + DL (`STEPUP=0`) | 490.85 (463.40–510.27) | 332.25 (308.09–450.98) | 269.15 (258.79–283.50) | **448.28** (400.96–586.53) | 253.95 (236.24–384.13) | 236.52 (226.93–244.26) | 325.16 (+5.5%) | 338.50 (+7.0%) | PASS (0 fail) | **Stay (`SPEC_MODE=adaptive_dl`)** |

Additional non-decode headline gains (baseline `5c9d5698b` -> champion `31e4d1269`):

- **Cold startup (`load_weight` / `scheduler_e2e`):** `294.64 s -> 29.46 s` (**10.0x faster**; `36.69 s` = 8.0x on initial Group A run) and `339.89 s -> 50.59 s` (**6.7x faster**; best `45.79 s` = 7.4x).
- **MTP draft VRAM & KV capacity (B4):** draft weights `7.10 GB -> 3.76 GB` (**−3.34 GB VRAM**), KV pool `942,208 -> 1,195,328` tokens at W4 (**+253,120**; `1,192,192` at adaptive W16, **+249,984**).
- **Cold prefill (4K–128K, Group E):** `+2.8% to +8.2%` isolated (`prefill_grp_e_all.json`) and `+0.1% to +6.1%` in full champion stack (`prefill_champion.json`); 128K TTFT `10.23 s -> 9.68 s` (`grp_e_all`) / `9.97 s` (`champion`).
- **100K long-context (champion):** `20/20` needle recall, cold prefill `13,262.5` & `12,825.3 tok/s`, cached 100K decode `407.43 tok/s` code (`397.30–417.56`, `n = 2`; all 3 runs median `412.08`) and `263.15 tok/s` prose (`251.38–274.92`, `n = 2`).
- **Sampled verify power & latency (D1):** `−0.206 ms/rd` on sampled code and `−18.1 W` median GPU power (`524.4 W -> 506.3 W`).

## Accounting & baseline drift notes (Section 3)

1. **Why baseline W4 decode was already tight:** The fork already ran SM120 Marlin NVFP4 MoE GEMV, in-place Marlin repack, FP8 KV store, NVMe PLE RAM table, and FR-Spec 64K. The B2 roofline ([microbench/b2_gemv_roofline.json](microbench/b2_gemv_roofline.json)) established that upstream Triton `w8a16_gemv` was already operating at **76.0–79.3%** of the `1,467.45 GB/s` 512 MiB D2D graph roof across M = 1..16, leaving ~`746 us` total dense-GEMV headroom at M = 4 — concentrated in small/tall shapes (`HC mix_down`, `HC mix_up`, `shared_down`, `shared_gate_up`, `GDN out_proj`), not large shapes (`GDN in_proj_qkvz` at 102.3% of D2D roof, `QSA qkv_proj` at 100.0%).
2. **Marlin W2 `kEnableVT` drift caught and fixed (`2919b44b9`):** Adding dynamic VT row-skip branches inside the Marlin MoE GEMV at `07701bb05` added register/branch pressure even when VT was disabled (`bench_base_057_warm_text_greedy.json`: `8.423 ms/rd` greedy code vs `8.227 ms/rd` at `5c9d5698b`). Profiling [microbench/kernels_057_drift.txt](microbench/kernels_057_drift.txt) vs [microbench/kernels_v25_drift.txt](microbench/kernels_v25_drift.txt) showed Marlin W2 dropped from `21,766 us` to `19,175 us` across 19 verify rounds (**−0.136 ms/rd**) after templating `kEnableVT` (`v25`, `2919b44b9`), leaving `kEnableVT=false` zero-cost when VT is off while enabling `kEnableVT=true` when DL/VT is active.
3. **Why wider widths + confidence selection beat pure kernel tuning alone:** At fixed W4 (`8.11–8.23 ms/rd`), code acceptance saturates near `3.54–3.61` tokens/round because 4 draft tokens cap the horizon. Extending all SM120 decode/verify kernels cleanly to M = 16 and pairing them with the H4 MTP head + Confidence adaptive `[3, 7, 15]` selection jumps greedy code acceptance to **`5.906`** (`512.48 tok/s`) while automatically dropping back to W4 on prose (`8.468 ms/rd`, `271.08 tok/s`).

## Group A — Bit-exact startup acceleration

Raw logs: [startup/startup_summaries.txt](startup/startup_summaries.txt), decode neutrality records: [bench/bench_grp_a_full_text_greedy.json](bench/bench_grp_a_full_text_greedy.json), [bench/bench_base_v25_text_greedy.json](bench/bench_base_v25_text_greedy.json), [bench/bench_base_v25_noafast_text_greedy.json](bench/bench_base_v25_noafast_text_greedy.json).

| Launch | Target load (s) | MTP load (s) | Total `load_weight` (s) | PLE RAM table 47.68 GiB | `scheduler_e2e` (s) | `tokenizer_e2e` (s) | KV tokens |
|---|---|---|---|---|---|---|---|
| Baseline (`5c9d5698b`) | 158.26 (69.97 GB) | 136.38 (7.10 GB) | 294.64 | 34.74 s (1.47 GB/s, buffered) | 339.89 | 345.29 | 942,208 |
| A1 + A2.2 (`grp_a1_a22`) | 155.19 (69.97 GB) | 3.71 (7.11 GB, **36.8x**) | 158.90 | 5.69 s (9.00 GB/s, `direct(4T)`, **6.1x**) | 176.11 | 181.79 | 940,928 |
| Full Group A (`grp_a_full`) | 34.02 (69.97 GB) | 2.67 (7.11 GB) | 36.69 (**8.0x**) | 5.73 s (8.93 GB/s, `direct(4T)`) | 52.23 (**6.5x**) | 58.20 | 940,736 |
| Full Group A (`base_v25`) | 29.55 (69.97 GB) | 2.75 (7.11 GB) | 32.30 (**9.1x**) | 4.74 s (10.81 GB/s, `direct(4T)`) | 45.79 (**7.4x**) | 51.29 | 940,736 |
| Champion (`champion_c3a_conf_h4`, +B4) | 26.22 (69.97 GB) | 3.24 (3.76 GB) | 29.46 (**10.0x**) | 9.68 s (5.29 GB/s, `direct(4T)`) | 50.59 (**6.7x**) | 56.31 | 1,192,192 |

- **Decode neutrality:** `base_v25` (Group A on) greedy code `424.74 (409.07–443.08)` at `8.355 ms/rd` vs `base_v25_noafast` (Group A off) `424.11 (407.33–434.17)` at `8.375 ms/rd` (`n = 9`, 0 decode cost).
- **Verdict:** **Stay.** All 8 Group A switches (`SGLANG_MTP_INDEX_PLAN=1`, `SGLANG_SSD_STREAM_RAM_DIRECT_READ=1`, `SGLANG_WEIGHT_DIRECT_READ=1`, `SGLANG_MOE_BULK_LOAD=1`, `SGLANG_EXPERT_MAP_INDEX=1`, `SGLANG_BULK_HEADER_SCRATCH=1`, `SGLANG_LOAD_GC_FREEZE=1`, `SGLANG_GRAPH_GC_COLLECT=once`) are enabled by default in `scripts/pennyroyal/launch_sm120.sh`.

## Group B & Second-Crack — Kernels, roofline, and draft quantization

### B2 GEMV Roofline (`microbench/b2_gemv_roofline.json`)

512 MiB D2D CUDA-graph roof: **`1,467.45 GB/s`** (`0.7317 ms`, range `0.7301–0.7330 ms`; 256 MiB roof `1,467.21 GB/s`).

| M | Target body (us) | Roof (us) | Headroom (us) | Eff. BW (GB/s) | % Roof | + `lm_head` (us) |
|---|---|---|---|---|---|---|
| 1 | 3,076.4 | 2,440.5 | 635.8 | 1,164.2 | 79.3% | 3,467.6 |
| 4 | 3,202.7 | 2,456.5 | 746.1 | 1,125.6 | 76.7% | 3,595.2 |
| 8 | 3,241.1 | 2,478.0 | 763.0 | 1,122.0 | 76.5% | 3,635.0 |
| 16 | 3,315.7 | 2,521.0 | 794.7 | 1,115.8 | 76.0% | 3,712.3 |

Top M = 4 per-step headroom targets in `b2_gemv_roofline.json`: `HC mix_down` (`+271.7 us`, 45.0% roof), `HC mix_up` (`+147.9 us`, 60.3%), `shared_down` (`+109.6 us`, 33.3%), `shared_gate_up` (`+109.4 us`, 49.8%), `GDN out_proj` (`+75.8 us`, 83.7%), `QSA indexer` (`+35.3 us`, 27.8%), `QSA o_proj` (`+19.6 us`, 86.8%).

### Rotating >= 512 MiB L2-cold kernel microbenchmarks (`microbench/group_b_microbench.txt`, `group_b_gemv_sweep.txt`, `second_crack_microbench.txt`)

- **B1 `ROWWISE_FP8_GEMV`:** Wins by `−305.3 us` (1.09x) at M = 1 across the layer-weighted sum and wins on small/medium shapes at M = 4 (`shared_down` `−50.4 us` 1.44x, `shared_gate_up` `−48.7 us` 1.29x, `qsa_indexer` `−16.7 us` 1.51x, `gdn_out/qsa_o` `−29.3 us` 1.05x), while regressing on wide shapes at M = 4 (`gdn_in_qkvz` `+42.1 us`, `qsa_qkv_proj` `+18.2 us`) and overall at M >= 8 (`+902.0 us` at M = 8, `+4,299.9 us` at M = 16). Shape/M dispatch caps were tuned accordingly in `2919b44b9`.
- **B3 `ROWWISE_FP8_GEMV_SILU` (48L):** Beats Triton+SiLU across M = 1..8: `−126.8 us` (1.87x) at M = 1, `−128.5 us` (1.72x) at M = 4, `−78.5 us` (1.33x) at M = 8 (regresses `+33.3 us` at M = 16 -> capped at M <= 8).
- **B1 Fusions:** `GDN_NORM_OUT_FUSE` and `QSA_SIGMOID_OUT_FUSE` win at M = 1 (`−79.9 us` / `−18.4 us`) and regress at M = 4 (`+427.2 us` / `+92.7 us`) -> capped at `MAX_M=1`. `GDN_IN_PROJ_FOLD` wins at M = 1 (`−101.6 us`) and M = 4 (`−73.8 us`), regresses at M = 8 (`+24.1 us`) -> capped at M <= 4.
- **B5 `GDN_PDL_NORM=0`:** Lets upstream Triton `_norm_out_proj_fused` run (`13.06 us` vs `13.96 us` PDL+Triton at M = 4 -> `−32.4 us/rd` across 36L; `13.39 vs 14.08 us` at M = 8; `13.61 vs 14.25 us` at M = 16).
- **B6 `HC_CN_MAX_M=4` & `MOE_COLAUNCH_MAX_M=4`:** `hc_mix_cn` won at M = 1 (`−138.0 us`) and M = 2 (`−25.3 us`) but regressed `+109.2 us` at M = 4 (superseded by Second-Crack #1). `moe_colaunch_rowwise` won in isolated microbench (`−321.5 us/48L` at M = 4) but regressed E2E by `+0.44 ms/rd` (see table below) due to losing dual-stream overlap with Marlin MoE and saturating the 600 W power cap.
- **Second-Crack #1 `SGLANG_SM120_HC_CN_DOWN_UP_TC=1` (`d6aabfe29`):** Persistent Tensor-Core (`mma.sync.m16n8k16`) fused HC combine+norm+down+up(+inject). Microbench (`97L`): `−57.5 us` (1.06x) at M = 4, `−288.5 us` (1.28x) at M = 8, near-parity (`+14.3 us`, 0.99x) at M = 16. Full-server trace ([microbench/kernels_sc_stack_tc.txt](microbench/kernels_sc_stack_tc.txt) vs [microbench/kernels_b4_draft_fp4.txt](microbench/kernels_b4_draft_fp4.txt), 9 verify rounds each) collapsed 2,905 HC kernel launches to 941 and cut total HC GPU time from `14,579 us` to `10,770 us` (**−0.423 ms/round**).
- **Second-Crack #2 audit (`87d01a208`, `second_crack_microbench.txt`):**
  - `TRITON_W8A16_TUNED_M16`: slower than stock Triton across M = 4, 8, 16 on `qsa_indexer` (`+1.2 / +2.6 / +5.6 us`), `shared_gate_up` (`−1.7 / +3.6 / +24.2 us`), and `GDN fused norm` (`15.06 vs 12.90 us` at M = 4, `15.16 vs 13.39 us` at M = 8, `14.73 vs 13.61 us` at M = 16).
  - `ROWWISE_FP8_OUT_FUSE_TC`: slower than `B5_off` on GDN (`+54.9 / +107.0 / +243.1 us` at M = 4 / 8 / 16) and slower than `sigmoid_mul + Triton` on QSA (`+12.5 / +30.3 / +66.8 us`). Both stay **off**.

### Group B & Second-Crack E2E Results (`n = 9` per cell)

| Run | Greedy Code (ms/rd) | Greedy Prose (ms/rd) | Sampled Code (ms/rd) | Sampled Prose (ms/rd) | 6-suite Geomean | Parity | Verdict |
|---|---|---|---|---|---|---|---|
| `base_5c9d5698b` | 430.16 (419.56–435.88), 8.227 ms | 273.19 (255.11–276.75), 8.184 ms | 391.89 (374.27–414.27), 8.493 ms | 240.53 (230.55–254.97), 8.398 ms | 308.15 | Golden ref | Baseline |
| `b5_pdl0` (`GDN_PDL_NORM=0`) | 430.29 (413.13–442.33), 8.261 ms | 272.72 (263.98–281.18), 8.161 ms | 401.76 (383.32–407.56), 8.455 ms | 240.43 (233.31–244.44), 8.412 ms | 312.27 (+1.3%) | — | **Stay** |
| `grp_b_gemv_b3` (B1+B3, no colaunch) | 425.58 (414.45–437.75), 8.275 ms | 269.02 (254.42–275.50), 8.195 ms | — | — | — | — | **Stay** |
| `grp_b_colaunch` (`MOE_COLAUNCH_MAX_M=4`) | 403.78 (387.67–422.88), 8.812 ms | 254.10 (241.48–265.27), 8.756 ms | — | — | — | — | **Drop (`MAX_M=4`)** |
| `grp_b_full` (with `MOE_COLAUNCH_MAX_M=4`) | 408.47 (395.94–416.83), 8.654 ms | 257.36 (248.48–262.40), 8.628 ms | 373.51 (369.16–395.63), 8.925 ms | 226.48 (218.67–235.23), 8.891 ms | 294.12 (−4.6%) | PASS (0 fail) | **Drop (`MAX_M=4`)** |
| `b4_draft_fp4` (NVFP4 draft, −3.35 GB) | 425.11 (415.60–437.59), 8.286 ms | 269.16 (261.99–280.31), 8.193 ms | 392.40 (378.04–416.47), 8.540 ms | 236.94 (227.91–243.44), 8.480 ms | 308.05 | PASS (0 fail) | **Stay** |
| `sc_stack_tc` (SC#1 TC HC + B5 + B4 + D1) | 418.94 (406.84–448.56), 8.332 ms | 259.79 (247.92–280.96), 8.243 ms | 404.48 (394.33–434.63), 8.263 ms | 245.90 (236.87–253.86), 8.237 ms | 314.06 (+1.9%) | PASS (0 fail) | **Stay** |
| **`sc_stack_tc_plus_gemv`** (+B1/B3 GEMV) | **435.30** (423.88–444.91), **8.109 ms** | 272.38 (255.00–283.30), **8.042 ms** | **407.51** (358.64–418.53), **8.200 ms** | **247.76** (228.44–249.95), **8.150 ms** | **314.93 (+2.2%)** | Covered above | **Stay** |

## Group C — Speculative width curve, H4 draft head, Confidence/DL/VT, draft KV, and token map

### C1 Width Curve & `STEP_A` / `STEP_B` Linear Timing Fit (`n = 9` per cell)

| Config | S | Greedy Code (ms/rd, acc) | Greedy Reas. | Greedy Prose | Sampled Code (ms/rd, acc) | Sampled Reas. | Sampled Prose | 6-suite Geomean | Power med (G / S) |
|---|---|---|---|---|---|---|---|---|---|
| Stock W4 (`sc_stack_tc_plus_gemv`) | 3 | 435.30 (423.88–444.91), 8.109 ms, 3.538 | 318.98 (304.28–381.71) | 272.38 (255.00–283.30) | 407.51 (358.64–418.53), 8.200 ms, 3.341 | 255.51 (244.29–363.77) | 247.76 (228.44–249.95) | 314.93 | 599.5 / 600.0 W |
| Stock W5 (`c1_stock_w5`) | 4 | 443.37 (420.04–461.58), 9.431 ms, 4.202 | 311.79 (298.95–400.02) | 242.70 (233.55–254.92) | — | — | — | — | 514.7 W / — |
| Stock W6 (`c1_stock_w6`) | 5 | 461.27 (437.54–486.92), 10.125 ms, 4.673 | 315.30 (283.86–431.75) | 229.08 (213.71–238.86) | 415.94 (381.35–463.79), 10.176 ms, 4.237 | 225.37 (211.09–404.61) | 209.82 (202.33–215.29) | 294.72 | 532.0 / 562.9 W |
| Stock W8 (`c1_stock_w8`) | 7 | 487.24 (456.42–505.06), 11.209 ms, 5.535 | 290.08 (259.05–445.25) | 211.41 (203.00–223.79) | 432.53 (397.31–526.33), 11.314 ms, 4.918 | 212.90 (198.88–380.54) | 184.39 (177.03–195.99) | 282.41 | 570.5 / 599.9 W |
| Stock W16 (`c1_stock_w16`) | 15 | 401.14 (349.44–434.00), 16.780 ms, 6.787 | 206.65 (181.99–343.93) | 142.14 (133.37–148.79) | — | — | — | — | 599.8 W / — |
| H4 W4 (`c1_h4_w4`) | 3 | 439.47 (429.36–446.59), 8.207 ms, 3.614 | 348.61 (324.08–418.57) | 284.68 (275.18–296.20) | 418.87 (350.49–434.68), 8.250 ms, 3.464 | 272.09 (248.88–378.18) | 251.35 (235.83–258.75) | **328.18** | 597.7 / 600.0 W |
| H4 W6 (`c1_h4_w6`) | 5 | 483.20 (451.43–501.29), 10.186 ms, 4.950 | 311.91 (299.01–434.96) | 241.98 (234.60–251.68) | 436.28 (405.53–527.80), 10.287 ms, 4.491 | 228.57 (213.90–372.73) | 208.53 (202.37–219.83) | 301.98 | 533.9 / 564.0 W |
| H4 W8 (`c1_h4_w8`) | 7 | **516.15** (482.12–532.59), 11.273 ms, 5.792 | 305.99 (284.43–452.09) | 213.94 (204.52–226.59) | **460.77** (419.95–492.13), 11.344 ms, 5.229 | 222.81 (193.89–399.95) | 192.82 (183.50–197.38) | 295.73 | 571.3 / 599.7 W |
| H4 W16 (`c1_h4_w16`) | 15 | 431.90 (363.61–492.22), 16.881 ms, 7.353 | 212.70 (196.37–317.51) | 148.38 (141.02–157.88) | 373.64 (308.01–442.72), 17.014 ms, 6.329 | 151.33 (136.07–292.35) | 130.07 (124.04–132.95) | 215.53 | 599.9 / 600.1 W |

- **Linear round-time fit (`ms/rd = STEP_A + STEP_B * S`) across H4 `S in {3, 5, 7, 15}`:**
  - Greedy 3 suites (12 medians): `STEP_A = 6.368 ms`, `STEP_B = 0.706 ms/step`.
  - Sampled 3 suites (12 medians): `STEP_A = 6.404 ms`, `STEP_B = 0.712 ms/step`.
  - All 6 suites pooled (24 medians): `STEP_A = 6.386 ms`, `STEP_B = 0.709 ms/step`.
  - Launcher calibration: `SGLANG_ADAPTIVE_STEP_A=6.404`, `SGLANG_ADAPTIVE_STEP_B=0.706` (vs upstream default `9.74` / `0.70`).
- **600 W power cap note:** At W16, GPU power pins at `599.8–600.1 W` (`81–88 °C`) and SM clock dips to `2,655–2,692 MHz` (vs `2,767–2,812 MHz` at W4/W6/W8; see [startup/power_summary.txt](startup/power_summary.txt)).

### C2 H4 MTP Draft Head

- Standalone on baseline (`bench_c2_h4_w4_text_*.json` vs `base_5c9d5698b`): 6-suite geomean `320.87` vs `308.15` (**+4.1%**); greedy code `441.27 (429.64–445.71)`, reasoning `345.55 (315.36–394.01)` (**+8.0%**), prose `278.15 (269.66–291.62)`; sampled code `407.06 (396.04–415.87)`, reasoning `258.18 (242.38–363.67)`, prose `244.85 (240.59–260.26)`.
- Cross-build parity ([parity/parity_c2_h4_w4.log](parity/parity_c2_h4_w4.log)): **PASS (0 failures)**.
- **Verdict:** **Stay** (optional local overlay build documented in `launch_sm120.sh`; no weights committed).

### C3 Confidence Adaptive, DL Conditional Stop, and VT Marlin MoE Tail-Row Skip (`n = 9` per cell)

| Config | Greedy Code (ms/rd, acc) | Greedy Reas. | Greedy Prose (ms/rd) | Sampled Code (ms/rd, acc) | Sampled Reas. | Sampled Prose (ms/rd) | Geomean | Mean | Parity | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **`c3a_conf_h4`** (Conf `[3,7,15]`, H4) | **512.48** (441.88–525.54), 11.614 ms, 5.906 | 329.03 (295.09–434.19) | 271.08 (255.45–279.22), 8.468 ms | 427.49 (408.35–523.39), 11.566 ms, 5.000 | 257.01 (238.28–355.30) | 242.17 (237.71–251.63), 8.480 ms | **326.71** | **339.88** | PASS (0 fail) | **Stay (Default `adaptive`)** |
| **`c3_stock_champion`** (Conf `[3,7,15]`, Stock) | **475.57** (439.85–497.36), 11.562 ms, 5.576 | 314.23 (294.13–437.22) | 266.59 (250.02–271.09), 8.457 ms | 417.25 (278.11–429.34), 10.796 ms, 4.286 | 251.99 (233.27–350.63) | 235.30 (227.94–241.79), 8.517 ms | **315.47** | **326.82** | Covered by `c3_full_stock` | **Stay (Stock default)** |
| **`c3_full_h4_stepup0`** (Conf + DL `STEPUP=0`, H4) | 490.85 (463.40–510.27), 11.566 ms, 5.639 | 332.25 (308.09–450.98) | 269.15 (258.79–283.50), 8.629 ms | **448.28** (400.96–586.53), 11.425 ms, 5.137 | 253.95 (236.24–384.13) | 236.52 (226.93–244.26), 8.711 ms | 325.16 | 338.50 | Covered by `c3_full_h4` | **Stay (`adaptive_dl`)** |
| `c3_hostw_h4` (+`HOSTW=1`, H4) | 507.52 (449.47–517.83), 11.364 ms, 5.837 | 318.05 (299.28–436.39) | 271.66 (259.26–282.01), 8.499 ms | 428.28 (365.13–467.82), 11.142 ms, 4.886 | 253.56 (235.15–340.88) | 243.32 (232.33–255.57), 8.538 ms | 324.09 | 337.07 | — | **Drop (`HOSTW=1`)** |
| `c3_dl_fixed8_h4` (Fixed W8 + DL/VT, H4) | 506.27 (476.28–528.06), 11.168 ms, 5.660 | 331.87 (307.27–452.52) | 256.72 (249.99–268.58), 9.286 ms | 423.32 (405.14–486.34), 11.171 ms, 4.732 | 249.23 (221.37–373.77) | 231.20 (227.32–235.34), 9.187 ms | 318.92 | 333.10 | — | Ablation |
| `c3_full_h4` (Conf + DL `STEPUP=1`, H4) | 473.67 (442.57–510.62), 13.023 ms, 6.173 | 333.42 (315.52–440.42) | 252.50 (239.60–260.40), 9.285 ms | 429.44 (365.28–462.32), 12.108 ms, 5.051 | 244.43 (218.60–384.03) | 219.91 (215.48–230.99), 9.275 ms | 311.89 | 325.56 | PASS (0 fail) | **Drop (`STEPUP=1`)** |
| `c3_full_stock` (Conf + DL `STEPUP=1`, Stock) | 437.33 (399.58–462.85), 14.458 ms, 6.410 | 306.44 (291.99–391.36) | 235.97 (222.38–242.19), 9.715 ms | 402.18 (371.39–431.44), 12.923 ms, 5.319 | 247.06 (218.29–339.39) | 210.56 (203.90–218.77), 9.582 ms | 295.19 | 306.59 | PASS (0 fail) | **Drop (`STEPUP=1`)** |
| `c3_dl_fixed16_h4` (Fixed W16 + DL/VT, H4) | 475.82 (444.38–514.39), 13.072 ms, 6.224 | 288.37 (257.49–421.19) | 215.06 (210.62–225.45), 10.123 ms | 401.20 (345.79–450.40), 12.883 ms, 5.137 | 214.97 (202.23–358.25) | 196.22 (190.29–203.87), 10.058 ms | 281.67 | 298.61 | — | Ablation |

- **Kernel-trace proof of VT Marlin MoE row skip & DL draft stop:** Comparing [microbench/kernels_c3_full_h4_code.txt](microbench/kernels_c3_full_h4_code.txt) and [microbench/kernels_c3_full_h4_prose.txt](microbench/kernels_c3_full_h4_prose.txt) (19 verify rounds = 912 MoE W13/W2 calls each):
  - Marlin W13 (`kEnableVT=true`): `43,865 us` (`2.309 ms/rd`) on code -> `26,949 us` (`1.418 ms/rd`, **−38.6%**) on prose.
  - Marlin W2 (`kEnableVT=true`): `28,723 us` (`1.512 ms/rd`) on code -> `20,371 us` (`1.072 ms/rd`, **−29.1%**) on prose.
  - Total Marlin MoE W13+W2 saved by VT padding-tail skip on prose: **`−1.330 ms/round`** (`72,588 -> 47,320 us`).
  - DL conditional stop skipped ~47% of draft MoE calls (`_draft_moe_up_gate_kernel`: 106 -> 56 calls) and ~51% of draft FP8 GEMV calls (`195 -> 95`) on prose.

### C4 (BF16 Draft KV) & C5 (49K FR-Spec Token Map)

| Config | Greedy Code (ms/rd, acc) | Greedy Reas. | Greedy Prose | Sampled Code (ms/rd, acc) | Sampled Reas. | Sampled Prose | 6-suite Geomean | Verdict |
|---|---|---|---|---|---|---|---|---|
| `c4_draft_kv_bf16` | 428.87 (416.17–443.27), 8.448 ms, 3.632 | 314.63 (299.47–407.53) | 269.42 (260.13–274.02) | 393.14 (366.93–430.59), 8.726 ms, 3.425 | 247.24 (229.54–353.36) | 235.79 (230.05–248.64) | 306.75 (−0.4% vs `b4_draft_fp4`) | **Drop** |
| `c5_tokmap_49k` | 413.39 (398.09–425.57), 8.327 ms, 3.464 | 315.17 (294.01–397.21) | 264.83 (252.24–276.74) | 376.82 (367.41–397.59), 8.626 ms, 3.254 | 251.21 (226.63–368.95) | 234.72 (227.25–238.92) | 302.53 (−1.8% vs `b4_draft_fp4`) | **Drop (keep 64K)** |

## Group D — Sampling & verify optimizations

- **D1 (`06fb5366b`: `min_p` verify fix + `SGLANG_SM120_SPEC_SPARSE_VERIFY=1` + `SGLANG_SM120_SPEC_SPARSE_TOPK=1`):**
  - Fixed a real `min_p` filtering bug in target-only speculative verify (unit-tested against non-speculative `Sampler` in `test_sm120_sparse_verify.py`).
  - E2E (`bench_d1_sparse_text_*.json` vs `base_v25_noafast`): sampled code `394.47 (370.51–429.74)` at **`8.438 ms/rd`** vs `387.52 (374.52–401.69)` at `8.644 ms/rd` (**−0.206 ms/rd**); sampled reasoning `8.569 vs 8.730 ms/rd` (`−0.161 ms/rd`); sampled prose `8.385 vs 8.555 ms/rd` (`−0.170 ms/rd`); sampled median GPU power dropped **`524.4 W -> 506.3 W` (−18.1 W)** ([startup/power_summary.txt](startup/power_summary.txt)). Greedy path unchanged.
  - **Verdict:** **Stay.**
- **D2 (`bench_d2_rejsamp_text_sampled.json`):** Alternative rejection-sampling path regressed sampled round time to `9.980 ms/rd` (`+1.542 ms/rd`), dropping sampled code to `345.65 (320.56–358.91)` and sampled prose to `216.28 (210.70–222.67)`.
  - **Verdict:** **Drop.**

## Group E — Cold prefill optimizations (4K–128K) & 32K trace

### 32K baseline profiler breakdown ([microbench/trace_prefill32k_base_5c9d5698b.txt](microbench/trace_prefill32k_base_5c9d5698b.txt))

- Wall span `2,513.93 ms`, GPU busy `2,258.76 ms` (`89.8%`), idle gaps `255.17 ms` (`10.2%`).
- Top GPU categories: Marlin MoE `36.99%` (`837.67 ms`), Dense FP8 GEMM + Quant `13.29%` (`300.89 ms`), HC non-GEMM `10.63%` (`240.67 ms`), QSA / Sparse Attn / Indexer `10.53%` (`238.48 ms`), GDN `9.44%` (`213.71 ms`), BF16 Dense GEMM incl. HC mix `8.32%` (`188.38 ms`), Elementwise / Dequant / Copy `7.47%` (`169.22 ms`, including `46.33 ms` Marlin `FillFunctor` zero-fill).

### Cold prefill sweep (all 6 Group E switches, `n = 3` per length)

Records: [bench/prefill_base_5c9d5698b.json](bench/prefill_base_5c9d5698b.json), [bench/prefill_grp_e_all.json](bench/prefill_grp_e_all.json), [bench/prefill_champion.json](bench/prefill_champion.json).

| Prompt length | Baseline `5c9d5698b` tok/s (min–max, TTFT) | Group E isolated (`grp_e_all`) | Delta vs Base | Champion stack (`prefill_champion`) | Delta vs Base |
|---|---|---|---|---|---|
| 4,096 | 12,782.3 (10,049.1–13,384.3, 0.32 s) | 13,834.4 (9,998.9–13,984.0, 0.30 s) | **+8.2%** | 13,559.9 (12,880.8–13,562.9, 0.30 s) | **+6.1%** |
| 16,384 | 13,379.4 (13,286.4–13,522.1, 1.22 s) | 13,763.1 (11,135.9–14,325.5, 1.19 s) | **+2.9%** | 13,583.8 (13,531.4–13,610.2, 1.21 s) | **+1.5%** |
| 32,768 | 13,375.4 (13,251.0–13,657.4, 2.45 s) | 13,755.5 (13,480.6–13,774.2, 2.38 s) | **+2.8%** | 13,385.0 (13,308.7–13,515.2, 2.45 s) | **+0.1%** |
| 65,536 | 12,855.7 (12,361.5–13,547.0, 5.10 s) | 13,846.1 (13,073.6–13,882.7, 4.73 s) | **+7.7%** | 13,345.0 (13,123.9–13,489.4, 4.91 s) | **+3.8%** |
| 99,000 | 12,710.4 (12,486.8–12,985.2, 7.79 s) | 13,282.5 (13,151.8–13,685.8, 7.45 s) | **+4.5%** | 12,914.3 (12,906.8–13,025.5, 7.67 s) | **+1.6%** |
| 131,072 | 12,813.4 (12,678.0–12,814.4, 10.23 s) | 13,535.0 (13,291.0–13,569.6, 9.68 s) | **+5.6%** | 13,149.8 (12,892.9–13,172.4, 9.97 s) | **+2.6%** |

- Parity ([parity/parity_grp_e_all.log](parity/parity_grp_e_all.log)): **CROSS-BUILD VERDICT: PASS (0 failures)**, **0 self-gate failures**.
- **Verdict:** **Stay** (all 6 Group E switches enabled by default in `launch_sm120.sh`).

## 100K long-context needle recall & cached decode

Record: [bench/bench_champion_longctx_longctx_greedy.json](bench/bench_champion_longctx_longctx_greedy.json) (champion `c3a_conf_h4` stack, greedy).

- **Cold prefill:** Haystack 0 (`97,795` tokens) `13,262.5 tok/s` (`7.37 s` TTFT); Haystack 1 (`99,147` tokens) `12,825.3 tok/s` (`7.73 s` TTFT).
- **Needle recall:** **`20 / 20`** (`10/10` on both haystacks across depths `0.05..0.95`).
- **Cached 100K decode (Haystack 0, runs 2–3 of 3, `n = 2`):**
  - Code: **`407.43 tok/s`** (`397.30–417.56`, `12.189–12.203 ms/rd`, accept `4.853–5.095`; all 3 runs median `412.08`). Up `+16.8%` vs `348.9 tok/s` in `verify-2026-12-01`.
  - Prose: **`263.15 tok/s`** (`251.38–274.92`, `8.715–8.790 ms/rd`, accept `2.212–2.398`; all 3 runs median `257.19`). Up `+9.4%` vs `240.5 tok/s` in `verify-2026-12-01`.

## Parity suite, final pytest, and production restore

### Cross-build parity (`verify_parity_suite.py` vs `evidence/parity/stock_penny317_golden.json`)

All **8 / 8** parity runs passed cross-build verification with **0 cross-build failures**:

| Run | Cross-build verdict | Self-gate notes | Gate 4 (sampled HTML smoke, informational) | Record |
|---|---|---|---|---|
| `c2_h4_w4` | **PASS (0 failures)** | 3 (`mtp_vs_self` drift at 1k/8k) | 0 issues | [parity/parity_c2_h4_w4.log](parity/parity_c2_h4_w4.log) |
| `grp_b_full` | **PASS (0 failures)** | 2 (`short_1k mtp_vs_self`) | 0 issues | [parity/parity_grp_b_full.log](parity/parity_grp_b_full.log) |
| `b4_draft_fp4` | **PASS (0 failures)** | 2 (`mid_8k mtp_vs_self`) | 1 issue (JS syntax in sampled doom) | [parity/parity_b4_draft_fp4.log](parity/parity_b4_draft_fp4.log) |
| `grp_e_all` | **PASS (0 failures)** | 0 | 3 issues (sampled doom truncated at length) | [parity/parity_grp_e_all.log](parity/parity_grp_e_all.log) |
| `sc_stack_tc` | **PASS (0 failures)** | 3 (`mid_8k mtp_vs_self`, `48k_t1.0` `0.03084 > 0.030`) | 0 issues | [parity/parity_sc_stack_tc.log](parity/parity_sc_stack_tc.log) |
| `c3_full_h4` | **PASS (0 failures)** | 1 (`48k_t1.0` `0.03527 > 0.030`) | 1 issue (JS syntax in sampled doom) | [parity/parity_c3_full_h4.log](parity/parity_c3_full_h4.log) |
| `c3_full_stock` | **PASS (0 failures)** | 1 (`mid_8k mtp_vs_self`) | 0 issues | [parity/parity_c3_full_stock.log](parity/parity_c3_full_stock.log) |
| `champion_c3a_conf_h4` | **PASS (0 failures)** | 1 (`48k_t1.0` `0.04536 > 0.030`) | 0 issues | [parity/parity_champion_c3a_conf_h4.log](parity/parity_champion_c3a_conf_h4.log) |

### Final pytest suites (`31e4d1269`) & production restore

- **SM120 kernel & switch suite (`pytest test/registered/jit/sm120`):** **`1,081 passed, 0 failed`** (20 warnings) in `453.15 s` ([tests/pytest_final_31e4d1269.log](tests/pytest_final_31e4d1269.log)), including 100% pass on `test_sm120_switches.py` (all 89 fork switches + 13 renamed checks).
- **NVMe PLE reader suite (`tools/ple_nvme/ssd_stream/tests`):** `52 passed, 1 failed` in `6.44 s` ([tests/pytest_reader_31e4d1269.log](tests/pytest_reader_31e4d1269.log)); the single failure was `test_serve_uses_own_python_environment` asserting `MAX_JOBS == "1"` when the shell had `MAX_JOBS=4` inherited from `build-env.sh`. All functional reader, config, and Penny Royal integration tests passed.
- **Production restore:** After all GPU benchmarks and pytest runs completed, port 8002 test servers were shut down and the production service on the test machine was verified cleanly restored.

## Directory layout

- `bench/` — 61 `bench_*.json` decode/long-context records and 3 `prefill_*.json` cold prefill sweeps.
- `microbench/` — `b2_gemv_roofline.json`, `group_b_microbench.txt`, `group_b_gemv_sweep.txt`, `second_crack_microbench.txt`, 7 `kernels_*.txt` torch-profiler summaries, and `trace_prefill32k_base_5c9d5698b.txt`.
- `parity/` — 8 `parity_*.json` and 8 `parity_*.log` records against `evidence/parity/stock_penny317_golden.json`.
- `startup/` — `startup_summaries.txt` and `power_summary.txt`.
- `tests/` — `pytest_final_31e4d1269.log` and `pytest_reader_31e4d1269.log`.
