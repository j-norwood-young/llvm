# LLVM

LLVM is a Docker Compose setup and helper scripts for running LLMs with [vLLM](https://github.com/vllm-project/vllm) and [LMCache](https://docs.lmcache.ai/). It is tuned for **Qwen3.6 MoE** (hybrid GDN) across **two RTX 3090s** (tensor parallel size 2).

Default model: `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound`, served as an OpenAI-compatible API on port 8000. KV cache is offloaded/shared via an LMCache MP server.

## Requirements

- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Two NVIDIA GPUs (defaults assume dual RTX 3090)
- **CUDA 13.x-capable driver** (this host reports CUDA 13.2). Images default to the LMCache **CUDA 13.0** channel (`lmcache/vllm-openai:latest` + `lmcache/standalone:latest`). Use `*:latest-cu129` only on CUDA 12.9 hosts — see [Installation](https://docs.lmcache.ai/getting_started/installation.html) and [compatibility](https://docs.lmcache.ai/getting_started/compatibility.html).
- Disk space for model weights under `MODELS_DIR`
- Enough host RAM for LMCache L1 (default 20 GiB) plus OS/vLLM overhead

## Quick start

```bash
cp .env.example .env
# Edit MODELS_DIR, HF_TOKEN, and other knobs as needed

./scripts/download-model.sh
docker compose up -d
```

Services: `lmcache` (KV cache server) and `vllm` (OpenAI API). The API is at `http://localhost:8000`. Example:

```bash
curl http://localhost:8000/v1/models
curl http://localhost:8080/healthcheck   # LMCache HTTP frontend
```

After the first load, confirm the attention block size in vLLM logs and set `LMCACHE_CHUNK_SIZE` / `VLLM_MAX_NUM_BATCHED_TOKENS` to match (see LMCache section below).

## Configuration

Copy `.env.example` to `.env`. Main variables:

| Variable | Default | Description |
| --- | --- | --- |
| `MODELS_DIR` | `./models` | Host directory mounted at `/models` |
| `VLLM_MODEL` | `/models/Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` | Model path inside the container |
| `VLLM_SERVED_NAME` | `Qwen3.6-35B-A3B` | Name exposed by the OpenAI API |
| `VLLM_PORT` | `8000` | Host port |
| `VLLM_MAX_MODEL_LEN` | `60000` | Max context length |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.92` | GPU memory fraction |
| `VLLM_MAX_NUM_BATCHED_TOKENS` | `2111` | Prefer `2N-1` for hybrid models (`N` = block size) |
| `VLLM_IMAGE` | `lmcache/vllm-openai:latest` | vLLM+LMCache image (CUDA 13.0) |
| `LMCACHE_IMAGE` | `lmcache/standalone:latest` | Standalone LMCache server (CUDA 13.0) |
| `LMCACHE_L1_SIZE_GB` | `20` | CPU L1 cache size (GiB) |
| `LMCACHE_CHUNK_SIZE` | `1056` | Must match vLLM unified block size `N` |
| `LMCACHE_PORT` | `5555` | ZMQ port (vLLM → LMCache) |
| `LMCACHE_HTTP_PORT` | `8080` | Host port for LMCache health/status |
| `HF_TOKEN` | _(empty)_ | Hugging Face token for gated/private models |

Compose enables FlashInfer attention, prefix caching, chunked prefill, `--mamba-cache-mode align`, Qwen tool-call and reasoning parsers, `tensor-parallel-size=2`, and the LMCache MP connector (`LMCacheMPConnector` with isolated IPC so the shared `inference` network still works for Hermes).

### LMCache (hybrid Qwen3.6)

This model is `Qwen3_5MoeForConditionalGeneration` (linear attention + full attention). Per the [Qwen3.5/3.6/3.8 recipe](https://docs.lmcache.ai/recipes/qwen3_5.html):

1. LMCache runs with `--separate-object-groups` and `--chunk-size N`.
2. vLLM runs with `--mamba-cache-mode align` and `--enable-prefix-caching`.
3. Set `--max-num-batched-tokens` to `2N-1` for finest reuse (default assumes `N=1056` → `2111`).

Check `N` after startup:

```bash
docker compose logs vllm 2>&1 | grep -i 'attention block size'
```

If `N` differs from `1056`, update `LMCACHE_CHUNK_SIZE` and `VLLM_MAX_NUM_BATCHED_TOKENS=$((2*N-1))`, then recreate:

```bash
docker compose up -d --force-recreate
```

### GPU OOM / crash loops

If vLLM OOMs during CUDA-graph capture, lower `VLLM_GPU_MEMORY_UTILIZATION` (try `0.88`–`0.90`). After a failed start, **recreate both services** — LMCache can keep holding GPU memory from the previous vLLM registration, so a vLLM-only restart will fail with “Free memory … less than desired GPU memory utilization”:

```bash
docker compose up -d --force-recreate lmcache vllm
```

MP mode wiring follows the [quickstart](https://docs.lmcache.ai/getting_started/quickstart.html) / [deployment guide](https://docs.lmcache.ai/mp/deployment.html): vLLM connects to service hostname `lmcache` with `lmcache.mp.isolated_ipc=true` (no `network_mode: host`).

## Qwen4 (llama.cpp)

`docker-compose.qwen4.yml` runs Qwen4-35B-A3B from [Unsloth's GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), on one or two RTX 3090s. The API is at `http://localhost:8100` (`QWEN4_PORT`). It needs the GPUs, so stop the vLLM stack first, and only run one profile at a time.

| Profile | Quant | GPUs | Context (shared) | RAM for n-gram table |
| --- | --- | --- | --- | --- |
| `single` | 4-bit `UD-IQ4_XS` | 1 | 64K | 11.5 GB |
| `dual` | 6-bit `UD-Q6_K_XL` | 2 | 256K | 21.8 GB |

```bash
VLLM_MODEL_ID=unsloth/Qwen4-35B-A3B-GGUF VLLM_MODEL_INCLUDE='^UD-(IQ4_XS|Q6_K_XL)/' ./scripts/download-model.sh
# Tokenizer, only needed for benchmarks
VLLM_MODEL_ID=Qwen/Qwen4-35B-A3B VLLM_MODEL_INCLUDE='^tokenizer-compat/' ./scripts/download-model.sh

docker compose -f docker-compose.qwen4.yml --profile dual up -d     # or: --profile single
docker compose -f docker-compose.qwen4.yml --profile dual down
```

## Hermes networking

vLLM joins a shared Docker network named `inference` (also referenced by `../hermes`). From the Hermes container, use the Compose service hostname:

```yaml
# in hermes/data/config.yaml (bind-mounted HERMES_HOME)
model:
  provider: custom
  default: Qwen3.6-35B-A3B
  base_url: http://vllm:8000/v1
  # Not "none" — Hermes rejects that as a placeholder and then cannot compress.
  api_key: no-key-required
  context_length: 90000  # must match VLLM_MAX_MODEL_LEN
  # Prompt + this cap must fit in max-model-len. Qwen's 65536 default overflows 90k.
  max_tokens: 32768
auxiliary:
  compression:
    provider: custom
    model: Qwen3.6-35B-A3B
    base_url: http://vllm:8000/v1
    api_key: no-key-required
custom_providers:
  - name: local-vllm
    base_url: http://vllm:8000/v1
    api_key: no-key-required
    model: Qwen3.6-35B-A3B
    models:
      Qwen3.6-35B-A3B:
        context_length: 90000
  - name: qwen38-mlx
    base_url: http://100.110.86.15:8000/v1
    key_env: QWEN38_MLX_API_KEY   # set in hermes/.env
    model: Qwen3.8-27B-MLX-4bit
    models:
      Qwen3.8-27B-MLX-4bit:
        context_length: 150000
```

Start LLVM first so the `inference` network exists, then start Hermes. In WebUI, pick `Qwen3.8-27B-MLX-4bit` (provider `custom:qwen38-mlx`) to use the remote MLX server.

## Scripts

### `scripts/download-model.sh`

Downloads a Hugging Face model into `MODELS_DIR` (default: `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound`).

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
