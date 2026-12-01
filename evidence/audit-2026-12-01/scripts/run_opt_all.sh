#!/bin/bash
A=<audit-dir>; R=$A/results; PY=$A/repo/.venv/bin/python
M=<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe
export PATH=$A/repo/.venv/bin:/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH
bash $A/scripts/run_bench.sh opt_readme code,reasoning,prose 3 greedy,sampled,default
echo "== 100k start $(date +%s)"
$PY -I $A/scripts/audit_100k.py --model-dir $M --corpus-root $A/repo --out $R/ctx100k_opt_readme.json > $R/ctx100k_opt_readme.log 2>&1
echo "== 100k end $(date +%s) rc=$?"; tail -30 $R/ctx100k_opt_readme.log
echo "== parity start $(date +%s)"; which node
cd $A/repo && $PY scripts/pennyroyal/verify_parity_suite.py --base-url http://127.0.0.1:8002 --source-dir . --model-dir $M --label optimized_clean \
  --golden <author-lab>/results/stock_penny317_golden.json --out $R/verify_opt_clean.json > $R/verify_opt_clean.log 2>&1
echo "== parity end $(date +%s) rc=$?"; tail -45 $R/verify_opt_clean.log
echo ALL_DONE
