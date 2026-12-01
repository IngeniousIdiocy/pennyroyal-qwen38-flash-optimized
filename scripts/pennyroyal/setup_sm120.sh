#!/usr/bin/env bash
# Build this fork in place: check prerequisites, create .venv, install SGLang,
# package the FlashInfer SM120 module, install the NVMe PLE reader into
# .ple-nvme. It is the "Fresh install" sequence of BUILD.md run inside this
# checkout, plus the wheel_stub and reader steps a clean clone needs.
#
# Usage: bash scripts/pennyroyal/setup_sm120.sh
# Takes about 18 minutes on a warm network (FlashInfer alone about 13 minutes
# at the default 4 jobs). Set PENNY_BUILD_JOBS before running to change that.
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

missing=()
need() { command -v "$1" >/dev/null 2>&1 || missing+=("$1 ($2)"); }
need git "git"
need uv "uv: https://docs.astral.sh/uv/"
need nvcc "CUDA 13.3 toolkit at /usr/local/cuda"
need gcc-15 "GCC 15"
need g++-15 "G++ 15"
need cargo "Rust toolchain (rustup)"
need nvidia-smi "NVIDIA driver; under WSL2 it is /usr/lib/wsl/lib/nvidia-smi"
if [[ ${#missing[@]} -gt 0 ]]; then
  printf 'Missing prerequisites:\n' >&2
  printf '  - %s\n' "${missing[@]}" >&2
  exit 1
fi
nvcc_version="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
[[ "$nvcc_version" == 13.3 ]] || echo "warning: nvcc is $nvcc_version; BUILD.md qualifies CUDA 13.3" >&2
avail_kib="$(awk '/MemAvailable/ {print $2}' /proc/meminfo)"
if (( avail_kib < 6 * 1024 * 1024 )); then
  echo "warning: $((avail_kib / 1024 / 1024)) GiB RAM available; the FlashInfer step needs more" \
    "than 5 GiB at 4 jobs (stop a running server, or set PENNY_BUILD_JOBS=2)" >&2
fi

uv python install 3.12.13
[[ -d .venv ]] || uv venv --python 3.12.13 .venv
source .venv/bin/activate
uv pip install pip "setuptools>=61.0" "setuptools-rust>=1.10" \
  "setuptools-scm>=8.0" wheel build ninja
# cuda-tile ships as a wheel_stub sdist; --no-build-isolation needs its backend.
uv pip install wheel_stub

source scripts/pennyroyal/build-env.sh

uv pip install --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  --no-build-isolation -e python

.venv/bin/python scripts/pennyroyal/flashinfer/install.py
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check

if [[ -e .ple-nvme ]]; then
  echo ".ple-nvme exists; to rebuild the reader after source changes:" \
    "rm -rf .ple-nvme && PYTHON=\"\$PWD/.venv/bin/python\" bash tools/ple_nvme/install.sh"
else
  PYTHON="$PWD/.venv/bin/python" bash tools/ple_nvme/install.sh
fi

echo "Build complete. Next: prepare the NVMe PLE overlay (QUICKSTART.md step 4), then"
echo "  MODEL_DIR=/path/to/prepared-overlay bash scripts/pennyroyal/launch_sm120.sh"
