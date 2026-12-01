#!/usr/bin/env bash
# Start the server with the measured single-card configuration (fixed W4 MTP,
# FR-Spec, FP8 KV, NVMe PLE reader, 262K context). Sets PYTHONPATH so the
# installed reader in .ple-nvme is found before the source tree, which has no
# compiled reader module.
#
# Usage: MODEL_DIR=/path/to/prepared-overlay bash scripts/pennyroyal/launch_sm120.sh [extra server args]
# Overrides (environment): HOST (127.0.0.1), PORT (8001), CONTEXT_LENGTH (262144),
#   CACHE_DIR (<repo>/.cache), SERVED_MODEL_NAME (Qwen3.8-Flash-Next-PennyRoyal),
#   SOURCE_MODEL_DIR (original checkpoint; when set, runs the NVMe PLE preflight),
#   SGLANG_SSD_STREAM_RAM_TABLE (1 / 0 / auto, default auto).
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the NVMe-prepared checkpoint overlay}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
CACHE_DIR="${CACHE_DIR:-$REPO/.cache}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.8-Flash-Next-PennyRoyal}"
PLUGIN_DIR="$REPO/.ple-nvme"
READER_SRC="$REPO/tools/ple_nvme/ssd_stream/src/sglang_ssd_stream"

[[ -x "$REPO/.venv/bin/python" ]] || { echo "No .venv; run scripts/pennyroyal/setup_sm120.sh" >&2; exit 1; }
[[ -f "$PLUGIN_DIR/sglang_ssd_stream/plugin.py" ]] || {
  echo "NVMe PLE reader missing in $PLUGIN_DIR; run:" >&2
  echo "  PYTHON=\"$REPO/.venv/bin/python\" bash $REPO/tools/ple_nvme/install.sh" >&2
  exit 1
}
for src in "$READER_SRC"/*.py; do
  cmp -s "$src" "$PLUGIN_DIR/sglang_ssd_stream/$(basename "$src")" || {
    echo "The installed reader in $PLUGIN_DIR is older than $READER_SRC ($(basename "$src") differs);" >&2
    echo "  rm -rf \"$PLUGIN_DIR\" && PYTHON=\"$REPO/.venv/bin/python\" bash $REPO/tools/ple_nvme/install.sh" >&2
    exit 1
  }
done

source "$REPO/.venv/bin/activate"
source "$REPO/scripts/pennyroyal/build-env.sh"
export PATH="$CUDA_HOME/bin:$PATH"
# WSL2/WDDM: expandable_segments must stay off.
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF

export PYTHONPATH="$PLUGIN_DIR:$REPO/python"
export SGLANG_PLUGINS=ssd_stream PENNY_PLE_BACKEND=nvme
export SGLANG_SM120_ONLINE_MXFP8=true
export SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP=1
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_NUMA_BIND_V2=false
export SGLANG_MAMBA_CONV_DTYPE=bfloat16 SGLANG_MM_PREPROCESS_DEVICE=cpu
export SGLANG_CACHE_DIR="$CACHE_DIR/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_DIR/sglang/jit"

if [[ -n "${SOURCE_MODEL_DIR:-}" ]]; then
  echo "Checking NVMe PLE overlay against $SOURCE_MODEL_DIR ..." >&2
  CUDA_VISIBLE_DEVICES='' python "$REPO/scripts/pennyroyal/check_ple_nvme.py" \
    --source "$SOURCE_MODEL_DIR" --prepared "$MODEL_DIR" >/dev/null
fi

exec python -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --load-format safetensors \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --tp 1 \
  --dtype bfloat16 \
  --quantization modelopt_fp4 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.981 \
  --context-length "$CONTEXT_LENGTH" \
  --page-size 64 \
  --max-running-requests 4 \
  --chunked-prefill-size 4096 \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size 24 \
  --gdn-mtp-cache-mode none \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-prefill-backend flashinfer \
  --mamba-track-interval 64 \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-cache-report \
  --default-chat-template-kwargs '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}' \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --speculative-token-map "$REPO/configs/pennyroyal/frspec/flash-next-64k.pt" \
  --moe-runner-backend marlin \
  --speculative-moe-runner-backend flashinfer_cutlass \
  "$@"
