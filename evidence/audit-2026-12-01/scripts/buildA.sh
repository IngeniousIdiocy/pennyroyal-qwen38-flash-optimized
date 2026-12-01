#!/usr/bin/env bash
# Phase A of clean build: clone + venv + editable install (BUILD.md "Fresh install", repo URL swapped to public repo)
set -x
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
A=<audit-dir>
mkdir -p $A; cd $A
date +%s > $A/tA0
T0=$(date +%s)
git clone https://github.com/IngeniousIdiocy/pennyroyal-qwen38-flash-optimized.git repo || exit 1
cd repo
git log --oneline -1
T1=$(date +%s); echo "CLONE_S=$((T1-T0))"
uv python install 3.12.13
uv venv --python 3.12.13 .venv
source .venv/bin/activate
uv pip install pip "setuptools>=61.0" "setuptools-rust>=1.10" "setuptools-scm>=8.0" wheel build ninja
source scripts/pennyroyal/build-env.sh
env | grep -E 'CUDA|^CC|^CXX|JOBS|ARCH'
uv pip install --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  --no-build-isolation -e python
RC=$?
T2=$(date +%s); echo "PIPINSTALL_S=$((T2-T1)) RC=$RC"
python - <<'PY'
import importlib.metadata as m
for name in ("sglang", "torch", "flashinfer-python", "sglang-kernel", "tilelang", "nixl-cu13", "triton", "flashinfer-jit-cache", "flashinfer-cubin"):
    try: print(name, m.version(name))
    except Exception: print(name, "MISSING")
PY
echo PHASE_A_DONE
