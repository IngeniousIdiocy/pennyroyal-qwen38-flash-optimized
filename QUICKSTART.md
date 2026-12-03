# Quickstart: one RTX PRO 6000 Blackwell, from source

This builds the SM120 stack from source and starts the validated single-card
configuration (confidence-adaptive NEXTN MTP with `SPEC_MODE=adaptive`, native
NVFP4 draft experts via `DRAFT_QUANT=modelopt_fp4`, FR-Spec 64K, FP8 KV cache
with ~1.19M-token capacity, fast `O_DIRECT` + bulk MoE startup, NVMe/RAM PLE
reader, and 262K context). The upstream container image and upstream `git clone`
give you stock Penny Royal v3.1.7, not this fork.

Tested: WSL2 (Ubuntu) on Windows with one NVIDIA RTX PRO 6000 Blackwell (96 GB,
600 W). Native Linux removes WSL2's GPU paravirtualization layer and is expected
to perform at least as well; native-Linux reports are welcome.

## 1. Check the machine

| Need | Check | Notes |
|---|---|---|
| SM120 GPU, 96 GB | `nvidia-smi --query-gpu=name,memory.total --format=csv` | On WSL2 use `/usr/lib/wsl/lib/nvidia-smi` if it is not on PATH. |
| Driver for CUDA 13.x | `nvidia-smi` header shows CUDA Version 13.x | WSL2 prints it as `CUDA UMD Version`. |
| CUDA toolkit 13.3 | `/usr/local/cuda/bin/nvcc --version` | Other versions are untested. The scripts put `/usr/local/cuda/bin` on PATH themselves. |
| gcc 15 | `gcc-15 --version && g++-15 --version` | Used for the CUDA and JIT builds. |
| uv | `uv --version` (or `~/.local/bin/uv --version`) | Installs Python 3.12.13 and the venv. The setup script adds `~/.local/bin` to PATH. |
| Rust | `cargo --version` | Builds the NVMe PLE reader. |
| Host RAM visible to Linux | `grep -E 'MemTotal\|MemAvailable' /proc/meminfo` | WSL2 gives Linux 50 % of host RAM unless `.wslconfig` sets `memory=`. See the RAM table note below. |
| Free RAM while building | same | FlashInfer's build wants more than 5 GiB free. |
| Disk | `df -h` | Checkpoint plus a ~48 GiB PLE overlay; put the overlay on a local NVMe drive. |

**RAM table.** The 47.68 GiB per-layer-embedding (PLE) table is either loaded
into host RAM at startup via multi-threaded `O_DIRECT` (up to `10.8 GB/s`) or
streamed from NVMe per token. By default (`SGLANG_SSD_STREAM_RAM_TABLE` unset,
i.e. `auto`) it goes into RAM only when the smaller of MemAvailable and any
cgroup memory limit is at least 47.68 GiB plus an 8 GiB margin, otherwise it
streams from NVMe. A 64 GB host or WSL2 allocation normally gets the RAM table
(~51 GiB peak RSS, zero swap); smaller hosts stream from NVMe automatically
(0–5 % decode overhead). The server logs one line with the choice and the
numbers. Set `1` or `0` to force either mode.

## 2. Build (16–18 minutes)

```bash
git clone https://github.com/IngeniousIdiocy/pennyroyal-qwen38-flash-optimized.git
cd pennyroyal-qwen38-flash-optimized
bash scripts/pennyroyal/setup_sm120.sh
```

The script checks the tools above, creates `.venv`, builds the fork editable
against the CUDA 13.0 PyTorch index, builds FlashInfer from the pinned source
(about 13 of those minutes), and installs the NVMe PLE reader into `.ple-nvme`.
It is safe to rerun.

## 3. Get the checkpoint and prepare the PLE overlay

```bash
.venv/bin/hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --local-dir /path/to/Qwen3.8-Flash-Next-NVFP4

.venv/bin/python scripts/pennyroyal/prepare_ple_nvme.py \
  --source /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --output /path/on/local-nvme/flash-next-ple
```

The output directory must not exist yet. It holds the extracted PLE bytes and
symlinks to the other checkpoint files, so keep both directories unchanged while
serving. Details: [NVME-PLE.md](NVME-PLE.md).

### Optional: apply the H4 speculative draft head overlay (100% output-exact)

For peak decode throughput (**512.5–516.2 tok/s** greedy code, **448.3–460.8
tok/s** sampled code), you can apply the public
[aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)
draft head locally (Qwen Community License 1.0; no weights are redistributed in
this repository). Base model weights and target outputs are untouched — only the
3 shards holding `mtp.*` draft tensors are rewritten, and everything else is
symlinked:

```bash
.venv/bin/hf download aiueo52/Qwen3.8-Flash-Next-MTP-H4 \
  --revision cbae682eb40e1deac2991fd5691ad2a8835d7d15 \
  --local-dir /path/to/Qwen3.8-Flash-Next-MTP-H4

python3 /path/to/Qwen3.8-Flash-Next-MTP-H4/apply_head.py \
  --base /path/on/local-nvme/flash-next-ple \
  --head /path/to/Qwen3.8-Flash-Next-MTP-H4/h4-mtp.safetensors \
  --out /path/on/local-nvme/flash-next-ple-h4
```

When serving the H4 overlay, point `MODEL_DIR` at
`/path/on/local-nvme/flash-next-ple-h4` and leave `SOURCE_MODEL_DIR` unset
(because the 3 MTP shards differ from the stock checkpoint).

## 4. Start the server

Stock checkpoint overlay:

```bash
MODEL_DIR=/path/on/local-nvme/flash-next-ple \
SOURCE_MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
bash scripts/pennyroyal/launch_sm120.sh
```

Or with the optional H4 draft-head overlay:

```bash
MODEL_DIR=/path/on/local-nvme/flash-next-ple-h4 \
bash scripts/pennyroyal/launch_sm120.sh
```

The first start compiles JIT kernels and captures CUDA graphs (11–13 minutes).
Subsequent cold starts take **~2 minutes** (`29.5 s` weight load via `O_DIRECT`
+ bulk MoE loader, `4.7–9.7 s` PLE RAM load at up to `10.8 GB/s`, `45.8–50.6 s`
scheduler init). The server is ready when the log prints
`The server is fired up and ready to roll!`.

**Launcher presets and overrides:**

- `SPEC_MODE` (default `adaptive`):
  - `adaptive` — confidence-driven `[3, 7, 15]` width switching (best overall balance across code, reasoning, and prose).
  - `adaptive_dl` — adaptive `[3, 7, 15]` + CUDA-graph conditional draft stop + MoE verify-tail row skip (peak adaptive sampled code).
  - `w4` — fixed 3 draft steps / 4 verify tokens (lowest round latency `8.04–8.20 ms/rd`, peak prose & reasoning, `1,195,328` KV tokens).
  - `w8` — fixed 7 draft steps / 8 verify tokens (peak fixed-width code speed).
- `DRAFT_QUANT` (default `modelopt_fp4`): native NVFP4 MTP draft experts (`3.76 GB`, saving `3.34 GB` VRAM / `+253K` KV tokens); set `DRAFT_QUANT=""` for BF16 draft experts.
- `SOURCE_MODEL_DIR` (optional, stock checkpoint only): validates the NVMe PLE overlay against the source checkpoint before launch.
- Additional overrides (`HOST`, `PORT`, `CONTEXT_LENGTH`, `CACHE_DIR`, `SERVED_MODEL_NAME`, `SGLANG_SSD_STREAM_RAM_TABLE`, and every `SGLANG_*` switch) are listed at the top of `scripts/pennyroyal/launch_sm120.sh`; extra CLI arguments pass through to SGLang.

Smoke test:

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-PennyRoyal","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 5. Connect a client

The server listens on `127.0.0.1:8001` and speaks the OpenAI API under `/v1`
and the Anthropic Messages API at `/v1/messages`. The default model name is
`Qwen3.8-Flash-Next-PennyRoyal`.

- **Open WebUI in Docker:** start the server with `HOST=0.0.0.0` so the
  container can reach it, then add an OpenAI connection with base URL
  `http://host.docker.internal:8001/v1` and any API key. On a shared network,
  `0.0.0.0` exposes the server to every machine that can reach this one.
- **Claude Code:** point it at the Anthropic endpoint, for example
  `ANTHROPIC_BASE_URL=http://127.0.0.1:8001 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=Qwen3.8-Flash-Next-PennyRoyal claude`.

## 6. Measure and check parity

```bash
# decode speed: text (greedy or sampled), 100K context, multimodal
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite text --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_text_greedy.json
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite text --sampling sampled \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_text_sampled.json
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite longctx --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_longctx.json
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite mm --out results/bench_mm.json

# GPU power, clocks and throttle reasons beside a benchmark (Ctrl-C to stop)
bash scripts/pennyroyal/gpu_power_log.sh results/power.csv 500

# parity against stock Penny Royal v3.1.7 (needs node on PATH for the HTML smoke test)
.venv/bin/python scripts/pennyroyal/verify_parity_suite.py \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --source-dir . --label mine \
  --golden evidence/parity/stock_penny317_golden.json --out results/parity.json
```

`--sampling default` uses the server's own sampling settings; `greedy` and
`sampled` are fixed presets recorded in the output JSON. The parity verdict
compares teacher-forced log-probabilities; the greedy exact-match counts it
prints are informational (see [evidence/parity/README.md](evidence/parity/README.md)).
Full benchmark, roofline, parity, and pytest records are in
[evidence/opt-2026-12-02/README.md](evidence/opt-2026-12-02/README.md).

## Running the kernel tests

**1,081 tests** under `test/registered/jit/sm120/` validate each SM120 kernel
against the path it replaces (or FP32/FP64 / plain PyTorch references) at the
model's shapes, including CUDA-graph replay checks, sparse verify & `min_p`
fidelity, adaptive/DL/VT guards, prefill kernels, startup loaders, and **226 CPU
switch guardrail tests** (`test_sm120_switches.py`) covering all 89 switches and
13 renamed-switch errors. Stop the server first so GPU memory is free:

```bash
uv pip install --python .venv/bin/python pytest   # once; setup does not install it
.venv/bin/python -m pytest test/registered/jit/sm120 -v
```

About 7.5 minutes on a fresh JIT cache (`~/.cache/sglang/jit`), and under a
minute once cached. Without an SM120 GPU, the GPU kernel tests skip and the CPU
tests (including all 226 switch guardrails) still run. Coverage by file:
[SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-tests).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Startup stops with `PENNY_PLE_BACKEND=nvme, but the ssd_stream NVMe PLE reader plugin was not loaded` | The reader is not installed or not first on `PYTHONPATH`. Run `PYTHON=$PWD/.venv/bin/python bash tools/ple_nvme/install.sh`, or use `launch_sm120.sh`, which sets the path. |
| `launch_sm120.sh` says the installed reader is older than the source | Remove `.ple-nvme` and rerun `tools/ple_nvme/install.sh` as the message shows. |
| `check_ple_nvme.py` fails when using the H4 draft head | Leave `SOURCE_MODEL_DIR` unset/empty when serving an H4-patched overlay (the 3 `mtp.*` shards differ from the stock checkpoint). |
| Startup stops naming a renamed variable | A switch was renamed; set the new name it prints. Table: [SM120-SWITCHES.md](SM120-SWITCHES.md#renamed-in-this-commit). |
| Process killed or host out of memory at startup | The RAM table did not fit. Set `SGLANG_SSD_STREAM_RAM_TABLE=0`, close other programs, or raise `memory=` in `.wslconfig`. |
| Build fails on `wheel_stub` | Rerun `setup_sm120.sh`; it installs `wheel_stub` before the editable build. |
| CUDA allocator errors on WSL2 | Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the launcher unsets it. |
| FlashInfer build killed | Less than ~5 GiB free RAM during the build; close other programs and rerun. |
| On WSL2, decode is slightly slower than expected or long-prompt prefill degrades | Restart Windows to reset the WDDM/WSL2 GPU paravirtualization state; restarting only the WSL guest may not clear it. |

All runtime switches: [SM120-SWITCHES.md](SM120-SWITCHES.md).
