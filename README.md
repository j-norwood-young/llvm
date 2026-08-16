# LLVM

LLVM is a Docker Compose setup and helper scripts for running LLMs with [vLLM](https://github.com/vllm-project/vllm). It is tuned for **Qwen3.6 MoE** across **two RTX 3090s** (tensor parallel size 2).

Default model: `QuantTrio/Qwen3.6-35B-A3B-AWQ`, served as an OpenAI-compatible API on port 8000.

## Requirements

- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Two NVIDIA GPUs (defaults assume dual RTX 3090)
- Disk space for model weights under `MODELS_DIR`

## Quick start

```bash
cp .env.example .env
# Edit MODELS_DIR, HF_TOKEN, and other knobs as needed

./scripts/download-model.sh
docker compose up -d
```

The API is at `http://localhost:8000`. Example:

```bash
curl http://localhost:8000/v1/models
```

## Configuration

Copy `.env.example` to `.env`. Main variables:

| Variable | Default | Description |
| --- | --- | --- |
| `MODELS_DIR` | `./models` | Host directory mounted at `/models` |
| `VLLM_MODEL` | `/models/QuantTrio/Qwen3.6-35B-A3B-AWQ` | Model path inside the container |
| `VLLM_SERVED_NAME` | `Qwen3.6-35B-A3B` | Name exposed by the OpenAI API |
| `VLLM_PORT` | `8000` | Host port |
| `VLLM_MAX_MODEL_LEN` | `60000` | Max context length |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.92` | GPU memory fraction |
| `HF_TOKEN` | _(empty)_ | Hugging Face token for gated/private models |

Compose also enables FlashInfer attention, prefix caching, chunked prefill, Qwen tool-call and reasoning parsers, and `tensor-parallel-size=2`.

## Hermes networking

vLLM joins a shared Docker network named `inference` (also referenced by `../hermes`). From the Hermes container, use the Compose service hostname:

```yaml
# in Hermes config.yaml (HERMES_HOME)
model:
  provider: custom
  model: Qwen3.6-35B-A3B
  base_url: http://vllm:8000/v1
  api_key: "none"
```

Start LLVM first so the `inference` network exists, then start Hermes.

## Scripts

### `scripts/download-model.sh`

Downloads a Hugging Face model into `MODELS_DIR` (default: `QuantTrio/Qwen3.6-35B-A3B-AWQ`).

```bash
# Optional overrides
VLLM_MODEL_ID=org/model-name HF_TOKEN=hf_... ./scripts/download-model.sh
```

### `scripts/bench-serve.sh`

Runs `vllm bench serve` against an already-running Compose server (does not start the server).

```bash
./scripts/bench-serve.sh
```

Bench knobs (`VLLM_BENCH_*`) are documented in `.env.example`.

### `scripts/record-benchmark.sh`

Same client benchmark as above, but saves raw JSON under `benchmarks/raw/` and appends a row to `benchmarks/results.csv` (model, serve config, GPU count/IDs/names, aggregate throughput, **single-stream tok/s**, TTFT/TPOT latency).

After the main run it does a short `--max-concurrency 1` probe (`VLLM_BENCH_SINGLE_STREAM_PROMPTS`, default **5**) so per-prompt decode TPS does not require 100 serial requests.

GPU fields are auto-detected from the running `vllm` container (or host `nvidia-smi`), and respect `CUDA_VISIBLE_DEVICES` / `VLLM_BENCH_GPU_*` overrides.

```bash
docker compose up -d
# wait until the server is ready
./scripts/record-benchmark.sh

# optional note (CLI preferred; also accepts VLLM_BENCH_NOTES)
./scripts/record-benchmark.sh "after raising max_num_seqs"
./scripts/record-benchmark.sh --note "single GPU"
```

### Benchmarks UI

`benchmarks/index.html` loads `benchmarks/results.csv` and charts model/config comparisons. Serve the folder locally (browsers block `fetch` on `file://`):

```bash
cd benchmarks && python3 -m http.server 8765
# open http://127.0.0.1:8765
```

Demo rows are included in the CSV for UI testing. Real runs append new rows; they do not replace the demos.

## License

MIT — see [LICENSE](LICENSE).
