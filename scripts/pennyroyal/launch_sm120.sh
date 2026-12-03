#!/usr/bin/env bash
# Start the server with the validated opt-2026-12-02 single-card configuration:
#   - Group A bit-exact fast startup (O_DIRECT/bulk MoE load, MTP index plan,
#     multi-threaded O_DIRECT PLE RAM load, GC freeze/coalescing)
#   - Group B + Second-Crack #1 SM120 decode kernels (persistent TC HC,
#     GDN_PDL_NORM=0 Triton fused norm+out_proj, row-wise FP8 GEMV + SiLU +
#     M=1 fusions; rejected ROWWISE_FP8_OUT_FUSE_TC / TRITON_W8A16_TUNED_M16
#     stay OFF, MOE_COLAUNCH_MAX_M stays 1)
#   - Group B4 NVFP4 draft experts (--speculative-draft-model-quantization
#     modelopt_fp4, saving ~3.35 GB VRAM / +255K KV tokens)
#   - Group D1 sparse sampled verify (top-KP sparse verify + FlashInfer top-k)
#   - Group E cold prefill optimizations (rowwise FP8 scaled_mm, QSA MQA
#     key-split, paged chunk prefill, SM120 tiles, fused HC combine+norm,
#     unzeroed Marlin intermediate cache)
#   - Group C speculative mode selector (SPEC_MODE: adaptive [default],
#     adaptive_dl, w4, w8) + FR-Spec 64K, FP8 KV, NVMe PLE reader, 262K ctx.
#
# Sets PYTHONPATH so the installed reader in .ple-nvme is found before the
# source tree, which has no compiled reader module.
#
# Usage:
#   MODEL_DIR=/path/to/prepared-overlay bash scripts/pennyroyal/launch_sm120.sh [extra server args]
#
# Optional local H4 MTP draft head (not redistributed in this repository):
#   Download aiueo52/Qwen3.8-Flash-Next-MTP-H4 at revision
#   cbae682eb40e1deac2991fd5691ad2a8835d7d15 and run its apply_head.py against
#   a local prepared NVMe overlay to build an H4-patched overlay. Point
#   MODEL_DIR at that H4 overlay and leave SOURCE_MODEL_DIR unset/empty
#   (the 3 MTP shards differ from the stock base checkpoint).
#
# Overrides (environment):
#   HOST (127.0.0.1), PORT (8001), CONTEXT_LENGTH (262144),
#   CACHE_DIR (<repo>/.cache), SERVED_MODEL_NAME (Qwen3.8-Flash-Next-PennyRoyal),
#   SOURCE_MODEL_DIR (original stock checkpoint; when set, runs NVMe PLE preflight),
#   SGLANG_SSD_STREAM_RAM_TABLE (1 / 0 / auto, default auto),
#   DRAFT_QUANT (modelopt_fp4; set empty "" for BF16 draft experts),
#   SPEC_MODE (adaptive | adaptive_dl | w4 | w8; default adaptive),
#   ADAPTIVE_CONFIG (<repo>/configs/pennyroyal/adaptive/w16_c1.json).
#   Every SGLANG_* switch below is overridable via the caller's environment.
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the NVMe-prepared checkpoint overlay}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
CACHE_DIR="${CACHE_DIR:-$REPO/.cache}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.8-Flash-Next-PennyRoyal}"
SPEC_MODE="${SPEC_MODE:-adaptive}"
ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$REPO/configs/pennyroyal/adaptive/w16_c1.json}"
DRAFT_QUANT="${DRAFT_QUANT-modelopt_fp4}"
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
export SGLANG_SM120_ONLINE_MXFP8="${SGLANG_SM120_ONLINE_MXFP8:-true}"
export SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP="${SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP:-1}"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_NUMA_BIND_V2=false
export SGLANG_MAMBA_CONV_DTYPE=bfloat16 SGLANG_MM_PREPROCESS_DEVICE=cpu
export SGLANG_CACHE_DIR="$CACHE_DIR/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_DIR/sglang/jit"

# Group A: bit-exact fast startup (8-10x weight load, 6.5x scheduler boot, 0 decode cost)
export SGLANG_MTP_INDEX_PLAN="${SGLANG_MTP_INDEX_PLAN:-1}"
export SGLANG_SSD_STREAM_RAM_DIRECT_READ="${SGLANG_SSD_STREAM_RAM_DIRECT_READ:-1}"
export SGLANG_WEIGHT_DIRECT_READ="${SGLANG_WEIGHT_DIRECT_READ:-1}"
export SGLANG_MOE_BULK_LOAD="${SGLANG_MOE_BULK_LOAD:-1}"
export SGLANG_EXPERT_MAP_INDEX="${SGLANG_EXPERT_MAP_INDEX:-1}"
export SGLANG_BULK_HEADER_SCRATCH="${SGLANG_BULK_HEADER_SCRATCH:-1}"
export SGLANG_LOAD_GC_FREEZE="${SGLANG_LOAD_GC_FREEZE:-1}"
export SGLANG_GRAPH_GC_COLLECT="${SGLANG_GRAPH_GC_COLLECT:-once}"

# Group B + Second-Crack #1: validated SM120 decode kernels
# (ROWWISE_FP8_OUT_FUSE_TC and TRITON_W8A16_TUNED_M16 remain off; MOE_COLAUNCH_MAX_M stays 1)
export SGLANG_SM120_HC_CN_DOWN_UP_TC="${SGLANG_SM120_HC_CN_DOWN_UP_TC:-1}"
export SGLANG_SM120_GDN_PDL_NORM="${SGLANG_SM120_GDN_PDL_NORM:-0}"
export SGLANG_SM120_ROWWISE_FP8_GEMV="${SGLANG_SM120_ROWWISE_FP8_GEMV:-1}"
export SGLANG_SM120_ROWWISE_FP8_GEMV_SILU="${SGLANG_SM120_ROWWISE_FP8_GEMV_SILU:-1}"
export SGLANG_SM120_ROWWISE_FP8_FUSIONS="${SGLANG_SM120_ROWWISE_FP8_FUSIONS:-1}"
export SGLANG_SM120_MOE_COLAUNCH_MAX_M="${SGLANG_SM120_MOE_COLAUNCH_MAX_M:-1}"

# Group D1: sparse sampled verify (-0.206 ms/rd sampled, -18.1 W)
export SGLANG_SM120_SPEC_SPARSE_VERIFY="${SGLANG_SM120_SPEC_SPARSE_VERIFY:-1}"
export SGLANG_SM120_SPEC_SPARSE_TOPK="${SGLANG_SM120_SPEC_SPARSE_TOPK:-1}"

# Group E: cold prefill optimizations (+2.8-8.2% cold prefill 4K-128K, 0 parity failures)
export SGLANG_SM120_ROWWISE_FP8_PREFILL_MM="${SGLANG_SM120_ROWWISE_FP8_PREFILL_MM:-1}"
export SGLANG_SM120_QSA_MQA_KSPLIT="${SGLANG_SM120_QSA_MQA_KSPLIT:-1}"
export SGLANG_SM120_QSA_PAGED_PREFILL="${SGLANG_SM120_QSA_PAGED_PREFILL:-1}"
export SGLANG_SM120_QSA_PREFILL_SM120_TILES="${SGLANG_SM120_QSA_PREFILL_SM120_TILES:-1}"
export SGLANG_SM120_HC_COMBINE_NORM_PREFILL="${SGLANG_SM120_HC_COMBINE_NORM_PREFILL:-1}"
export SGLANG_SM120_MARLIN_EMPTY_CACHE="${SGLANG_SM120_MARLIN_EMPTY_CACHE:-1}"

# Group C + B4: speculative width mode & draft quantization
SPEC_ARGS=(
  --speculative-algorithm NEXTN
  --speculative-eagle-topk 1
  --speculative-token-map "$REPO/configs/pennyroyal/frspec/flash-next-64k.pt"
)
if [[ -n "$DRAFT_QUANT" ]]; then
  SPEC_ARGS+=(--speculative-draft-model-quantization "$DRAFT_QUANT")
fi

case "$SPEC_MODE" in
  adaptive)
    # Default: #1 overall arithmetic mean (H4 & Stock), #1 adaptive 6-suite geomean, 100% parity
    export SGLANG_ADAPTIVE_POLICY="${SGLANG_ADAPTIVE_POLICY:-confidence}"
    export SGLANG_ADAPTIVE_STEP_A="${SGLANG_ADAPTIVE_STEP_A:-6.404}"
    export SGLANG_ADAPTIVE_STEP_B="${SGLANG_ADAPTIVE_STEP_B:-0.706}"
    SPEC_ARGS+=(
      --speculative-num-steps 15
      --speculative-num-draft-tokens 16
      --speculative-adaptive
      --speculative-adaptive-config "$ADAPTIVE_CONFIG"
    )
    ;;
  adaptive_dl)
    # #1 sampled code (448.3 tok/s, max 586.5 on H4), -1.33 ms/rd VT Marlin MoE tail skip on prose
    export SGLANG_ADAPTIVE_POLICY="${SGLANG_ADAPTIVE_POLICY:-confidence}"
    export SGLANG_ADAPTIVE_STEP_A="${SGLANG_ADAPTIVE_STEP_A:-6.404}"
    export SGLANG_ADAPTIVE_STEP_B="${SGLANG_ADAPTIVE_STEP_B:-0.706}"
    export SGLANG_RND_DL_TAU_BY_S="${SGLANG_RND_DL_TAU_BY_S:-3:0,7:0.15,15:0.35}"
    export SGLANG_RND_DL_STEPUP="${SGLANG_RND_DL_STEPUP:-0}"
    SPEC_ARGS+=(
      --speculative-num-steps 15
      --speculative-num-draft-tokens 16
      --speculative-adaptive
      --speculative-adaptive-config "$ADAPTIVE_CONFIG"
    )
    ;;
  w4)
    # Lowest fixed-width latency (8.04-8.20 ms/rd) and highest prose/reasoning (284.7 / 348.6 on H4)
    SPEC_ARGS+=(
      --speculative-num-steps 3
      --speculative-num-draft-tokens 4
    )
    ;;
  w8)
    # Peak fixed-width code (516.2 greedy / 460.8 sampled on H4)
    SPEC_ARGS+=(
      --speculative-num-steps 7
      --speculative-num-draft-tokens 8
    )
    ;;
  *)
    echo "Unknown SPEC_MODE='$SPEC_MODE' (expected: adaptive, adaptive_dl, w4, w8)" >&2
    exit 1
    ;;
esac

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
  "${SPEC_ARGS[@]}" \
  --moe-runner-backend marlin \
  --speculative-moe-runner-backend flashinfer_cutlass \
  "$@"
