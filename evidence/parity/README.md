# Parity golden

`stock_penny317_golden.json` is the output of
`scripts/pennyroyal/verify_parity_suite.py` run against stock Penny Royal v3.1.7
(`ed41c9dd0f`) on 2026-11-30, with the same server flags as this fork's launch
(`--moe-runner-backend marlin`, fixed W4 NEXTN, FR-Spec, FP8 KV, NVMe PLE,
`--mem-fraction-static 0.981`) and the `RadixArk/Qwen3.8-Flash-Next-NVFP4`
checkpoint at revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`. Only its
`source_dir` field was replaced with a placeholder.

Use it with `--golden evidence/parity/stock_penny317_golden.json`. The cross-build
verdict compares teacher-forced prefill logprobs on fixed reference tokens, so
it needs the same tokenizer (the checkpoint above). To make your own golden, run
the suite against any reference server without `--golden` and keep the `--out`
file.

The golden's own self-gates record two failures on stock (`G1:mid_8k` MTP vs
self-prefill |ΔNLL| 0.04085 > 0.035, and gate 4's sampled HTML failing
`node --check`); they do not enter the cross-build comparison.
