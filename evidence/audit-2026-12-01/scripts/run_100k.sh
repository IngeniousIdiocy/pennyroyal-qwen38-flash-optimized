#!/bin/bash
A=<audit-dir>; R=$A/results; PY=$A/repo/.venv/bin/python
M=<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe
echo "== mine start $(date +%s)"
$PY -I $A/scripts/audit_100k.py --model-dir $M --corpus-root $A/repo --target 99000 --out $R/ctx100k_opt_readme_v2.json > $R/ctx100k_opt_readme_v2.log 2>&1
echo "== mine end rc=$?"; grep -E '"seed"|prefill_tps' $R/ctx100k_opt_readme_v2.log | head -4 | cut -c1-300; sed -n '/^{$/,$p' $R/ctx100k_opt_readme_v2.log
echo "== author start $(date +%s)"
cd /tmp && $PY <author-lab>/bench_100k_context.py --base-url http://127.0.0.1:8002 --label audit_author_script --out $R/ctx100k_author_script.json > $R/ctx100k_author_script.log 2>&1
echo "== author end rc=$?"; tail -12 $R/ctx100k_author_script.log
echo DONE100K
