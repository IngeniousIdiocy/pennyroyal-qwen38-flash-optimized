== greedy start 1796154487
== greedy end 1796154628 rc=0
{
 "code": {
  "n": 9,
  "median_tps": 438.8,
  "min_tps": 408.46,
  "max_tps": 460.91,
  "median_completion_tokens": 1500,
  "median_ms_round": 8.038,
  "min_ms_round": 7.652,
  "max_ms_round": 8.38,
  "median_accept": 3.529
 },
 "reasoning": {
  "n": 9,
  "median_tps": 333.0,
  "min_tps": 285.52,
  "max_tps": 394.96,
  "median_completion_tokens": 1500,
  "median_ms_round": 8.215,
  "min_ms_round": 7.756,
  "max_ms_round": 9.276,
  "median_accept": 2.688
 },
 "prose": {
  "n": 9,
  "median_tps": 281.4,
  "min_tps": 261.69,
  "max_tps": 300.65,
  "median_completion_tokens": 1500,
  "median_ms_round": 7.869,
  "min_ms_round": 7.52,
  "max_ms_round": 8.455,
  "median_accept": 2.209
 }
}
== sampled start 1796154628
== sampled end 1796154839 rc=0
{
 "code": {
  "n": 9,
  "median_tps": 406.9,
  "min_tps": 378.36,
  "max_tps": 416.63,
  "median_completion_tokens": 1500,
  "median_ms_round": 8.528,
  "min_ms_round": 8.003,
  "max_ms_round": 8.803,
  "median_accept": 3.333
 },
 "reasoning": {
  "n": 9,
  "median_tps": 259.0,
  "min_tps": 237.8,
  "max_tps": 392.2,
  "median_completion_tokens": 1500,
  "median_ms_round": 8.623,
  "min_ms_round": 8.063,
  "max_ms_round": 8.767,
  "median_accept": 2.219
 },
 "prose": {
  "n": 9,
  "median_tps": 239.2,
  "min_tps": 233.45,
  "max_tps": 251.82,
  "median_completion_tokens": 1500,
  "median_ms_round": 8.451,
  "min_ms_round": 7.981,
  "max_ms_round": 8.791,
  "median_accept": 2.027
 }
}
== default start 1796154839
== default end 1796154994 rc=0
{
 "code": {
  "n": 9,
  "median_tps": 373.4,
  "min_tps": 347.24,
  "max_tps": 383.66,
  "median_completion_tokens": 1500
 },
 "reasoning": {
  "n": 9,
  "median_tps": 342.1,
  "min_tps": 298.48,
  "max_tps": 414.68,
  "median_completion_tokens": 1500
 },
 "prose": {
  "n": 9,
  "median_tps": 238.4,
  "min_tps": 219.95,
  "max_tps": 248.02,
  "median_completion_tokens": 1500
 }
}
== 100k start 1796154994
== 100k end 1796155081 rc=0
{"prompt_tokens": 72694, "cached_tokens": 72640, "completion_tokens": 13, "ttft_s": 0.523, "gen_s": 0.032, "post_first_tps": 369.65, "spec_verify_ct": 4, "ms_per_round": 8.116, "accept_len": 3.25, "text": "OBSIDIAN-AMBER-2735", "expected": "OBSIDIAN-AMBER-2735", "depth": 0.45, "passed": true}
{"prompt_tokens": 72694, "cached_tokens": 72640, "completion_tokens": 13, "ttft_s": 0.341, "gen_s": 0.024, "post_first_tps": 506.83, "spec_verify_ct": 3, "ms_per_round": 7.892, "accept_len": 4.333, "text": "PERIDOT-NEBULA-1320", "expected": "PERIDOT-NEBULA-1320", "depth": 0.55, "passed": true}
{"prompt_tokens": 72694, "cached_tokens": 72640, "completion_tokens": 12, "ttft_s": 0.196, "gen_s": 0.024, "post_first_tps": 459.18, "spec_verify_ct": 3, "ms_per_round": 7.985, "accept_len": 4.0, "text": "UMBRA-NEBULA-6881", "expected": "UMBRA-NEBULA-6881", "depth": 0.65, "passed": true}
{"prompt_tokens": 72694, "cached_tokens": 72640, "completion_tokens": 12, "ttft_s": 0.336, "gen_s": 0.024, "post_first_tps": 456.88, "spec_verify_ct": 3, "ms_per_round": 8.025, "accept_len": 4.0, "text": "GRANITE-BASALT-7047", "expected": "GRANITE-BASALT-7047", "depth": 0.75, "passed": true}
{"prompt_tokens": 72694, "cached_tokens": 72640, "completion_tokens": 12, "ttft_s": 0.288, "gen_s": 0.031, "post_first_tps": 352.72, "spec_verify_ct": 4, "ms_per_round": 7.797, "accept_len": 3.0, "text": "FJORD-TUNDRA-4539", "expected": "FJORD-TUNDRA-4539", "depth": 0.85, "passed": true}
{"prompt_tokens": 72694, "cached_tokens": 72640, "completion_tokens": 12, "ttft_s": 0.339, "gen_s": 0.024, "post_first_tps": 466.43, "spec_verify_ct": 3, "ms_per_round": 7.861, "accept_len": 4.0, "text": "SEXTANT-LUMEN-5608", "expected": "SEXTANT-LUMEN-5608", "depth": 0.95, "passed": true}
{
 "recall": [
  "10/10",
  "10/10"
 ],
 "prefill_tps": [
  3912.3,
  4635.3
 ],
 "code": {
  "note": "first run includes suffix prefill; summary uses runs 2..n (cached)",
  "median_tps_cached": 390.86,
  "min": 381.69,
  "max": 400.03,
  "median_ms_round": 8.237
 },
 "prose": {
  "note": "first run includes suffix prefill; summary uses runs 2..n (cached)",
  "median_tps_cached": 261.48,
  "min": 253.58,
  "max": 269.38,
  "median_ms_round": 8.3385
 }
}
== parity start 1796155081
/usr/bin/node
