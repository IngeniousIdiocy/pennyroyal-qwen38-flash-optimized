# Quickstart: one RTX PRO 6000 Blackwell, from source

This builds the fork from source and starts the measured single-card
configuration (native NEXTN MTP, FR-Spec, FP8 KV, NVMe PLE reader, 262K
context). The upstream container image and the upstream `git clone` give you
stock Penny Royal v3.1.7, not this fork.

Tested: WSL2 (Ubuntu) on Windows with one RTX PRO 6000 Blackwell 96 GB.
Not tested here: native Linux, other SM120 cards, multi-GPU.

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

**RAM table.** The 47.68 GiB per-layer-embedding (PLE) table is either copied
into host RAM at startup or streamed from NVMe per token. By default
(`SGLANG_SSD_STREAM_RAM_TABLE` unset, i.e. `auto`) it goes into RAM only when
the smaller of MemAvailable and any cgroup memory limit is at least 47.68 GiB
plus an 8 GiB margin, otherwise it streams from NVMe. A 64 GB WSL2 allocation
normally gets the RAM table; less gets NVMe streaming, which measured 0–5 %
slower decode. The server logs one line with the choice and the numbers. Set
`1` or `0` to force it.

## 2. Build (16–18 minutes)

```bash
git clone <this repository> pennyroyal-qwen38-flash-optimized
cd pennyroyal-qwen38-flash-optimized
bash scripts/pennyroyal/setup_sm120.sh
```

The script checks the tools above, creates `.venv`, builds the fork editable
against the CUDA 13.0 PyTorch index, builds FlashInfer from the pinned source
(about 13 of those minutes), and installs the NVMe PLE reader into
`.ple-nvme`. It is safe to rerun.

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
links to the other checkpoint files, so keep both directories unchanged while
serving. Details: [NVME-PLE.md](NVME-PLE.md).

## 4. Start the server

```bash
MODEL_DIR=/path/on/local-nvme/flash-next-ple \
SOURCE_MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4 \
bash scripts/pennyroyal/launch_sm120.sh
```

The first start compiles kernels and captures CUDA graphs: 11–13 minutes.
Later starts take 5–8 minutes (the RAM table, if used, loads in 30–88 s of
that). The server is ready when the log shows `The server is fired up`.
`SOURCE_MODEL_DIR` is optional; it checks the overlay against the checkpoint
before starting. Other overrides (`HOST`, `PORT`, `CONTEXT_LENGTH`,
`CACHE_DIR`, `SERVED_MODEL_NAME`) are listed at the top of the script; extra
arguments go to the server.

Smoke test:

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-PennyRoyal","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 5. Connect a client

The server listens on `127.0.0.1:8001` and speaks the OpenAI API under `/v1`
and the Anthropic Messages API at `/v1/messages`. The model name is
`Qwen3.8-Flash-Next-PennyRoyal`.

- **Open WebUI in Docker:** start the server with `HOST=0.0.0.0` so the
  container can reach it, then add an OpenAI connection with base URL
  `http://host.docker.internal:8001/v1` and any API key. On a shared network,
  `0.0.0.0` exposes the server to every machine that can reach this one.
- **Claude Code:** point it at the Anthropic endpoint, for example
  `ANTHROPIC_BASE_URL=http://127.0.0.1:8001 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=Qwen3.8-Flash-Next-PennyRoyal claude`.

Neither client setup was part of the 2026-12-01 audit; they follow the
upstream API support.

## 6. Measure and check parity

```bash
# decode speed: text (greedy, matches the published numbers), 100K context, multimodal
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite text --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_text.json
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite longctx --sampling greedy \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --out results/bench_longctx.json
.venv/bin/python scripts/pennyroyal/bench_decode.py --suite mm --out results/bench_mm.json

# GPU power, clocks and throttle reasons beside a benchmark (Ctrl-C to stop)
bash scripts/pennyroyal/gpu_power_log.sh results/power.csv 500

# parity against stock Penny Royal v3.1.7 (needs node for the HTML smoke test)
.venv/bin/python scripts/pennyroyal/verify_parity_suite.py \
  --model-dir /path/to/Qwen3.8-Flash-Next-NVFP4 --source-dir . --label mine \
  --golden evidence/parity/stock_penny317_golden.json --out results/parity.json
```

`--sampling default` uses the server's own sampling settings; `greedy` and
`sampled` are fixed presets recorded in the output JSON. The parity verdict
compares teacher-forced log-probabilities; the greedy exact-match counts it
prints are informational (see [evidence/parity/README.md](evidence/parity/README.md)).
The commands and results of the 2026-12-01 audit are in
[evidence/audit-2026-12-01/](evidence/audit-2026-12-01/README.md).

## Running the kernel tests

Each SM120 kernel is compared with the path it replaces (or plain PyTorch) at
the model's shapes; the switch-plumbing test runs on the CPU. Stop the server
first: the tests need a few GB of GPU memory.

```bash
uv pip install --python .venv/bin/python pytest   # once; setup does not install it
.venv/bin/python -m pytest test/registered/jit/sm120 -v
```

About 5 minutes on the first run (most of it compiling kernels into
`~/.cache/sglang/jit`), under a minute (44 s) later. Without an SM120 GPU the kernel
tests skip and only the CPU test runs. What each file covers, and which fast
paths only the end-to-end parity suite covers: [SM120-SWITCHES.md](SM120-SWITCHES.md#kernel-tests).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Startup stops with `PENNY_PLE_BACKEND=nvme, but the ssd_stream NVMe PLE reader plugin was not loaded` | The reader is not installed or not first on `PYTHONPATH`. Run `PYTHON=$PWD/.venv/bin/python bash tools/ple_nvme/install.sh`, or use `launch_sm120.sh`, which sets the path. (Older builds silently put the table on the GPU instead and filled all 96 GB.) |
| `launch_sm120.sh` says the installed reader is older than the source | Remove `.ple-nvme` and rerun `tools/ple_nvme/install.sh` as the message shows. |
| Startup stops naming a renamed variable | A switch was renamed; set the new name it prints. Table: [SM120-SWITCHES.md](SM120-SWITCHES.md#renamed-in-this-commit). |
| Process killed or host out of memory at startup | The RAM table did not fit. Set `SGLANG_SSD_STREAM_RAM_TABLE=0`, close other programs, or raise `memory=` in `.wslconfig`. |
| Build fails on `wheel_stub` | Rerun `setup_sm120.sh`; it installs `wheel_stub` before the editable build. |
| CUDA allocator errors on WSL2 | Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the launcher unsets it. |
| FlashInfer build killed | Less than ~5 GiB free RAM during the build; close other programs and rerun. |
| On WSL2, decode a few percent slower than expected and long-prompt prefill much slower | Restart Windows. Seen once, after 25 days of uptime; a fresh WSL guest alone did not clear it. |

All runtime switches: [SM120-SWITCHES.md](SM120-SWITCHES.md).
