#!/usr/bin/env bash
set -euo pipefail

# HTTP client benchmark against the already-running Compose vLLM server.
# Does not start or restart the server.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

PORT="${VLLM_PORT:-8000}"
BASE_URL="${VLLM_BENCH_BASE_URL:-http://127.0.0.1:${PORT}}"
MODEL="${VLLM_SERVED_NAME:-Qwen3.6-35B-A3B}"
# Local weights path *inside* the container (same layout as the Compose server).
TOKENIZER="${VLLM_MODEL:-/models/Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound}"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
INPUT_LEN="${VLLM_BENCH_INPUT_LEN:-512}"
OUTPUT_LEN="${VLLM_BENCH_OUTPUT_LEN:-256}"
NUM_PROMPTS="${VLLM_BENCH_NUM_PROMPTS:-500}"
REQUEST_RATE="${VLLM_BENCH_REQUEST_RATE:-inf}"
DATASET_NAME="${VLLM_BENCH_DATASET:-random}"
BACKEND="${VLLM_BENCH_BACKEND:-openai}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"

echo "Benchmarking ${MODEL} at ${BASE_URL}"
echo "  tokenizer=${TOKENIZER}"
echo "  input-len=${INPUT_LEN} output-len=${OUTPUT_LEN}"
echo "  num-prompts=${NUM_PROMPTS} request-rate=${REQUEST_RATE}"
echo

# One-shot client container. Image ENTRYPOINT is ["vllm","serve"] — override it.
# --model is the API served name; --tokenizer is the local path (avoids Hugging Face).
# Mount MODELS_DIR so the tokenizer files are available in the client.
exec docker run --rm --network host \
  -v "${MODELS_DIR}:/models:ro" \
  --entrypoint vllm \
  "${IMAGE}" \
  bench serve \
  --backend "${BACKEND}" \
  --base-url "${BASE_URL}" \
  --model "${MODEL}" \
  --tokenizer "${TOKENIZER}" \
  --dataset-name "${DATASET_NAME}" \
  --input-len "${INPUT_LEN}" \
  --output-len "${OUTPUT_LEN}" \
  --request-rate "${REQUEST_RATE}" \
  --num-prompts "${NUM_PROMPTS}"
