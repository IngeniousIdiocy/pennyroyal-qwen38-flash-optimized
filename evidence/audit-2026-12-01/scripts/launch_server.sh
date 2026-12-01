#!/bin/bash
# usage: launch_server.sh LABEL REPO VENV [KEY=VAL ...]   extra server args via EXTRA_ARGS; PYPATH overrides PYTHONPATH
# Emulates a hobbyist shell after BUILD.md: venv activated + build-env.sh sourced, then README Quickstart launch verbatim (port 8002).
LABEL=$1; REPO=$2; VENV=$3; shift 3
source "$VENV/bin/activate"
source <repo>/scripts/pennyroyal/build-env.sh
export PATH=/usr/local/cuda/bin:$PATH
export MODEL_DIR="<models>/RadixArk-Qwen3.8-Flash-Next-NVFP4-Penny25NVMe"
export CACHE_DIR="${CACHE_DIR:-<audit-dir>/cache}"
export REPO_DIR="$REPO"
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
export PYTHONPATH="${PYPATH:-$REPO_DIR/tools/ple_nvme/ssd_stream/src:$REPO_DIR/python}" SGLANG_PLUGINS="ssd_stream" PENNY_PLE_BACKEND="nvme" SGLANG_SM120_ONLINE_MXFP8="true" SGLANG_SSD_STREAM_GRAPH_OVERLAP="1" SGLANG_SSD_STREAM_RAM_TABLE="1" SGLANG_SSD_STREAM_RAM_HUGEPAGE="1" SGLANG_SSD_STREAM_SPIN_POLL="1" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1" SGLANG_NUMA_BIND_V2="false" SGLANG_MAMBA_CONV_DTYPE="bfloat16" SGLANG_MM_PREPROCESS_DEVICE="cpu" SGLANG_CACHE_DIR="$CACHE_DIR/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_DIR/sglang/jit"
for kv in "$@"; do
  if [[ $kv == -* ]]; then unset "${kv#-}"; else export "$kv"; fi
done
TOKMAP="${TOKMAP:-$REPO_DIR/configs/pennyroyal/frspec/flash-next-64k.pt}"
env | grep -E '^(SGLANG|PENNY|PYTHONPATH|CUDA|FLASHINFER)' | sort
echo "LAUNCH_T0=$(date +%s)"
exec python -m sglang.launch_server   --model-path "$MODEL_DIR"   --load-format safetensors   --served-model-name Qwen3.8-Flash-Next-PennyRoyal   --host 127.0.0.1   --port 8002   --tp 1   --dtype bfloat16   --quantization modelopt_fp4   --kv-cache-dtype fp8_e4m3   --mem-fraction-static 0.981   --context-length 262144   --page-size 64   --max-running-requests 4   --chunked-prefill-size 4096   --mamba-radix-cache-strategy extra_buffer   --mamba-ssm-dtype bfloat16   --max-mamba-cache-size 24   --gdn-mtp-cache-mode none   --linear-attn-decode-backend flashinfer   --linear-attn-prefill-backend flashinfer   --mamba-track-interval 64   --trust-remote-code   --reasoning-parser qwen3   --tool-call-parser qwen3_coder   --enable-cache-report   --default-chat-template-kwargs '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}'   --speculative-algorithm NEXTN   ${SPEC_ARGS:---speculative-num-steps 3   --speculative-eagle-topk 1   --speculative-num-draft-tokens 4}   --speculative-token-map "$TOKMAP"   ${MOE_ARGS---moe-runner-backend marlin   --speculative-moe-runner-backend flashinfer_cutlass} $EXTRA_ARGS
