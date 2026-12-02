#!/bin/bash
source <scripts>/env.sh
r=$(bash $S/idle.sh 120); echo "$r"
echo "$r" | grep -q '^IDLE$' || { echo "NOT IDLE, not stopping ($(et))"; exit 1; }
journalctl -u <prod-unit> --since '-3 min' --no-pager | grep -E 'POST' | grep -vE 'flush_cache' | tail -3 | cut -c1-200
echo "STOP_T $(et) $(date +%s)"; sudo -n systemctl stop <prod-unit>
n=0; for i in $(seq 1 90); do u=$(smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [[ $u =~ ^[0-9]+$ ]] && (( u <= 3072 )) && n=$((n+1)) || n=0; (( n >= 3 )) && break; sleep 2; done
echo "prod stopped; gpu used ${u} MiB ($(et)); unit $(systemctl show -p ActiveState --value <prod-unit>)"
