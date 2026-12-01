#!/bin/bash
# usage: wait_ready.sh LABEL [timeout_s]
L=<audit-dir>/logs/server_$1.log; T=${2:-1500}
for i in $(seq 1 $((T/5))); do
  curl -s --max-time 3 http://127.0.0.1:8002/health >/dev/null 2>&1 && curl -s --max-time 3 http://127.0.0.1:8002/v1/models | grep -q Penny && { echo READY after $((i*5))s; break; }
  systemctl is-active -q audit-srv || { echo SERVER_DIED; break; }
  sleep 5
done
grep -E 'LAUNCH_T0|Load weight end|KV Cache is allocated|max_total_num_tokens|RAM table|SSD Stream enabled|startup timings|Error|error|Traceback' $L | cut -c1-330 | tail -30
