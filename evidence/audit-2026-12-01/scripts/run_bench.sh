#!/bin/bash
# usage: run_bench.sh LABEL KINDS RUNS MODES   -> results/bench_LABEL_MODE.json
LABEL=$1; KINDS=$2; RUNS=$3; MODES=$4
PY=<repo>/.venv/bin/python
R=<audit-dir>/results; mkdir -p $R
M=<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe
for mode in ${MODES//,/ }; do
  echo "== $mode start $(date +%s)"
  $PY -I <audit-dir>/scripts/audit_bench.py --model-dir $M --mode $mode --kinds $KINDS --runs $RUNS --label $LABEL --out $R/bench_${LABEL}_${mode}.json > $R/bench_${LABEL}_${mode}.log 2>&1
  echo "== $mode end $(date +%s) rc=$?"
  tail -40 $R/bench_${LABEL}_${mode}.log | sed -n '/^{$/,$p'
done
