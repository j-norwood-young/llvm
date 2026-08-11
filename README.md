# LLVM

LLVM is a Docker Compose setup and helper scripts for running LLMs with [vLLM](https://github.com/vllm-project/vllm). It is tuned for **Qwen3.6** across **two RTX 3090s** (tensor parallel size 2).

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
| `VLLM_SERVED_NAME` | `Qwen3.6-35B-A3B-ripper` | Name exposed by the OpenAI API |
| `VLLM_PORT` | `8000` | Host port |
| `VLLM_MAX_MODEL_LEN` | `60000` (compose) / `8192` (example env) | Max context length |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.92` | GPU memory fraction |
| `HF_TOKEN` | _(empty)_ | Hugging Face token for gated/private models |

Compose also enables FlashInfer attention, prefix caching, chunked prefill, Qwen tool-call and reasoning parsers, and `tensor-parallel-size=2`.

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

## License

MIT — see [LICENSE](LICENSE).
