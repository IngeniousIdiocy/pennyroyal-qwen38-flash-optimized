#!/usr/bin/env bash
# Phase B: FlashInfer SM120 packaging step (BUILD.md) + NVMe PLE reader (BUILD.md "Optional NVMe PLE reader")
set -x
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
cd <repo>
source .venv/bin/activate
source scripts/pennyroyal/build-env.sh
T0=$(date +%s)
.venv/bin/python scripts/pennyroyal/flashinfer/install.py
echo "FI_RC=$? FI_S=$(( $(date +%s)-T0 ))"
T1=$(date +%s)
PYTHON="$PWD/.venv/bin/python" bash tools/ple_nvme/install.sh
echo "PLE_RC=$? PLE_S=$(( $(date +%s)-T1 ))"
ls .ple-nvme
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check
echo "CHECK_RC=$?"
python - <<'PY'
import importlib.metadata as m
for name in ("sglang", "torch", "flashinfer-python", "nixl-cu13"):
    try: print(name, m.version(name))
    except Exception as e: print(name, "MISSING", e)
PY
nvcc --version | tail -1; gcc-15 --version | head -1
echo PHASE_B_DONE
