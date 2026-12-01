#!/usr/bin/env bash
# Phase A retry: hobbyist follows uv's hint (install wheel_stub, rerun with --no-build-isolation)
set -x
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
cd <repo>
source .venv/bin/activate
source scripts/pennyroyal/build-env.sh
<author-checkout>/.venv/bin/python -c 'import importlib.metadata as m; print("PROD cuda-tile", m.version("cuda-tile"))' 2>&1
T1=$(date +%s)
uv pip install wheel_stub
uv pip install --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  --no-build-isolation -e python
RC=$?
T2=$(date +%s); echo "PIPINSTALL2_S=$((T2-T1)) RC=$RC"
python - <<'PY'
import importlib.metadata as m
for name in ("sglang", "torch", "flashinfer-python", "sglang-kernel", "tilelang", "nixl-cu13", "triton", "cuda-tile", "flashinfer-jit-cache", "flashinfer-cubin", "transformers"):
    try: print(name, m.version(name))
    except Exception: print(name, "MISSING")
PY
echo PHASE_A2_DONE
