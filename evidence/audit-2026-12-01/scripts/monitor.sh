#!/bin/bash
# usage: monitor.sh UNIT OUTCSV  -- 1 Hz samples of GPU + cgroup memory
U=$1; OUT=$2; CG=/sys/fs/cgroup/system.slice/$U.service
echo "ts,util,power_w,temp_c,sm_mhz,mem_mhz,vram_mib,throttle,cg_cur_gib,cg_peak_gib,cg_swap_gib,memavail_gib,cached_gib" > $OUT
while true; do
  g=$(timeout 5 /usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used,clocks_event_reasons.active --format=csv,noheader,nounits | tr -d ' ')
  cur=$(awk '{printf "%.2f",$1/2^30}' $CG/memory.current 2>/dev/null); pk=$(awk '{printf "%.2f",$1/2^30}' $CG/memory.peak 2>/dev/null)
  sw=$(awk '{printf "%.2f",$1/2^30}' $CG/memory.swap.current 2>/dev/null)
  ma=$(awk '/MemAvailable/{printf "%.2f",$2/2^20}' /proc/meminfo); ca=$(awk '/^Cached/{printf "%.2f",$2/2^20}' /proc/meminfo)
  echo "$(date +%s.%N | cut -c1-14),$g,$cur,$pk,$sw,$ma,$ca" >> $OUT
  sleep 1
done
