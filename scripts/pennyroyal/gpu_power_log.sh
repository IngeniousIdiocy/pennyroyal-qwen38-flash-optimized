#!/usr/bin/env bash
# Sample GPU power draw, power limit, temperature, utilization and clocks to CSV
# until interrupted (Ctrl-C). Run it beside bench_decode.py.
#
# Usage: bash scripts/pennyroyal/gpu_power_log.sh OUT.csv [interval_ms (default 1000)] [gpu index (default 0)]
set -euo pipefail

OUT="${1:?usage: gpu_power_log.sh OUT.csv [interval_ms] [gpu_index]}"
INTERVAL_MS="${2:-1000}"
GPU="${3:-0}"
SMI="$(command -v nvidia-smi || true)"
[[ -n "$SMI" ]] || SMI=/usr/lib/wsl/lib/nvidia-smi   # WSL2 location, often not on PATH
[[ -x "$SMI" ]] || { echo "nvidia-smi not found" >&2; exit 1; }

exec "$SMI" -i "$GPU" -lms "$INTERVAL_MS" --format=csv,nounits \
  --query-gpu=timestamp,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem,memory.used,clocks_event_reasons.active \
  > "$OUT"
