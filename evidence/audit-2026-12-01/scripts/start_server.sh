#!/bin/bash
# usage: start_server.sh LABEL REPO VENV [MEMMAX] [KEY=VAL...]  -> transient unit audit-srv, log logs/server_LABEL.log, monitor logs/mon_LABEL.csv
LABEL=$1; REPO=$2; VENV=$3; MEMMAX=$4; shift 4
L=<audit-dir>/logs
PROPS="-p MemoryAccounting=yes -p MemorySwapMax=0 -p LimitMEMLOCK=infinity"
[[ -n $MEMMAX && $MEMMAX != none ]] && PROPS="$PROPS -p MemoryMax=$MEMMAX"
sudo -n systemctl reset-failed audit-srv audit-mon 2>/dev/null
sudo -n systemd-run --unit=audit-srv --collect --uid=<user> --gid=<user> $PROPS -p WorkingDirectory=$REPO -E HOME=$HOME ${EXTRA_ARGS:+-E EXTRA_ARGS="$EXTRA_ARGS"} ${PYPATH:+-E PYPATH="$PYPATH"} ${CACHE_DIR:+-E CACHE_DIR="$CACHE_DIR"} ${TOKMAP:+-E TOKMAP="$TOKMAP"} ${SPEC_ARGS:+-E SPEC_ARGS="$SPEC_ARGS"} ${MOE_ARGS+-E MOE_ARGS="$MOE_ARGS"} \
  /bin/bash -c "<audit-dir>/scripts/launch_server.sh $LABEL $REPO $VENV $* > $L/server_$LABEL.log 2>&1"
sudo -n systemd-run --unit=audit-mon --collect /bin/bash <audit-dir>/scripts/monitor.sh audit-srv $L/mon_$LABEL.csv
sleep 2; systemctl is-active audit-srv audit-mon
