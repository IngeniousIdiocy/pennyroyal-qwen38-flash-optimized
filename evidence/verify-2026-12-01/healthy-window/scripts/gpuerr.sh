#!/bin/bash
# usage: gpuerr.sh LOGFILE -- GPU error strings in a server log, and recent dxg kernel messages
grep -aciE 'illegal memory|illegal address|CUDA error|cudaError|unspecified launch failure|device-side assert|Xid|misaligned address|an illegal instruction' "$1"
grep -aiE 'illegal memory|illegal address|CUDA error|cudaError|unspecified launch failure|device-side assert|Xid|misaligned' "$1" | head -5 | cut -c1-300
sudo -n dmesg -T 2>/dev/null | grep -iE 'dxg|nvidia|gpu' | tail -3
