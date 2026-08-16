#!/usr/bin/env bash
set -euo pipefail

# Run vLLM bench serve against the Compose server and append one row to
# benchmarks/results.csv. Also keeps the raw JSON under benchmarks/raw/.
#
# Does not start or restart the server — start Compose first:
#   docker compose up -d
#   ./scripts/record-benchmark.sh
#   ./scripts/record-benchmark.sh "after raising max_num_seqs"
#   ./scripts/record-benchmark.sh --note "single GPU"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

NOTES="${VLLM_BENCH_NOTES:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--note)
      [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 1; }
      NOTES="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: record-benchmark.sh [NOTE]
       record-benchmark.sh --note NOTE

Run vLLM bench serve against the Compose server and append one row to
benchmarks/results.csv. NOTE is stored in the CSV notes column
(overrides VLLM_BENCH_NOTES if set).
EOF
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      exit 1
      ;;
    *)
      # Positional note (join remaining args so quoting is optional).
      NOTES="$*"
      break
      ;;
  esac
done

PORT="${VLLM_PORT:-8000}"
BASE_URL="${VLLM_BENCH_BASE_URL:-http://127.0.0.1:${PORT}}"
MODEL="${VLLM_SERVED_NAME:-Qwen3.8-27B-AWQ}"
TOKENIZER="${VLLM_MODEL:-/models/cyankiwi/Qwen3.8-27B-AWQ-INT4}"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
INPUT_LEN="${VLLM_BENCH_INPUT_LEN:-512}"
OUTPUT_LEN="${VLLM_BENCH_OUTPUT_LEN:-256}"
NUM_PROMPTS="${VLLM_BENCH_NUM_PROMPTS:-100}"
REQUEST_RATE="${VLLM_BENCH_REQUEST_RATE:-inf}"
DATASET_NAME="${VLLM_BENCH_DATASET:-random}"
BACKEND="${VLLM_BENCH_BACKEND:-openai}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"

MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-}"
GPU_MEM_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-}"
MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-}"
TP_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-2}"
GPU_COUNT="${VLLM_BENCH_GPU_COUNT:-}"
GPU_IDS="${VLLM_BENCH_GPU_IDS:-${CUDA_VISIBLE_DEVICES:-${NVIDIA_VISIBLE_DEVICES:-}}}"
GPU_NAMES="${VLLM_BENCH_GPU_NAMES:-}"

CSV="${ROOT}/benchmarks/results.csv"
RAW_DIR="${ROOT}/benchmarks/raw"
mkdir -p "${RAW_DIR}"

STAMP="$(date -u +%Y%m%d-%H%M%S)"
SAFE_MODEL="$(echo "${MODEL}" | tr '/ ' '__')"
RESULT_JSON="result-${SAFE_MODEL}-${STAMP}.json"
HOST_RESULT="${RAW_DIR}/${RESULT_JSON}"

HEADER="timestamp,model,model_path,max_model_len,gpu_memory_utilization,max_num_seqs,tensor_parallel_size,gpu_count,gpu_ids,gpu_names,input_len,output_len,num_prompts,request_rate,request_throughput,output_token_throughput,total_token_throughput,mean_ttft_ms,median_ttft_ms,p99_ttft_ms,mean_tpot_ms,median_tpot_ms,p99_tpot_ms,mean_itl_ms,benchmark_duration_s,notes"

if [[ ! -f "${CSV}" ]]; then
  printf '%s\n' "${HEADER}" > "${CSV}"
fi

# Fill blank serve knobs from resolved Compose command (current config).
if [[ -z "${MAX_MODEL_LEN}" || -z "${GPU_MEM_UTIL}" || -z "${MAX_NUM_SEQS}" || -z "${VLLM_TENSOR_PARALLEL_SIZE:-}" ]]; then
  if command -v docker >/dev/null 2>&1; then
    COMPOSE_CMD="$(
      (cd "${ROOT}" && docker compose config --format json 2>/dev/null) \
        | python3 -c '
import json, sys
data = json.load(sys.stdin)
cmd = (data.get("services") or {}).get("vllm", {}).get("command") or []
print("\n".join(str(x) for x in cmd))
' 2>/dev/null || true
    )"
    flag_value() {
      local flag="$1" prev=""
      while IFS= read -r tok; do
        if [[ "${prev}" == "${flag}" ]]; then
          printf '%s' "${tok}"
          return 0
        fi
        prev="${tok}"
      done <<< "${COMPOSE_CMD}"
      return 1
    }
    if [[ -z "${MAX_MODEL_LEN}" ]]; then
      MAX_MODEL_LEN="$(flag_value --max-model-len || true)"
    fi
    if [[ -z "${GPU_MEM_UTIL}" ]]; then
      GPU_MEM_UTIL="$(flag_value --gpu-memory-utilization || true)"
    fi
    if [[ -z "${MAX_NUM_SEQS}" ]]; then
      MAX_NUM_SEQS="$(flag_value --max-num-seqs || true)"
    fi
    if [[ -z "${VLLM_TENSOR_PARALLEL_SIZE:-}" ]]; then
      TP_SIZE="$(flag_value --tensor-parallel-size || echo "${TP_SIZE}")"
    fi
  fi
fi

# Discover which GPUs the serve stack can see (container first, then host).
detect_gpus() {
  local smi_cmd=()
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'vllm'; then
    smi_cmd=(docker exec vllm nvidia-smi)
  elif command -v nvidia-smi >/dev/null 2>&1; then
    smi_cmd=(nvidia-smi)
  else
    return 0
  fi

  local query
  query="$("${smi_cmd[@]}" --query-gpu=index,name --format=csv,noheader 2>/dev/null || true)"
  [[ -z "${query}" ]] && return 0

  OVERRIDE_IDS="${GPU_IDS}" TP="${TP_SIZE}" python3 -c '
import os, sys
override_ids = os.environ.get("OVERRIDE_IDS", "").strip()
tp = os.environ.get("TP", "").strip()
lines = [ln.strip() for ln in sys.stdin if ln.strip()]
gpus = []
for ln in lines:
    idx, _, name = ln.partition(",")
    gpus.append((idx.strip(), name.strip()))

if override_ids and override_ids.lower() not in {"all", "void"}:
    wanted = [x.strip() for x in override_ids.split(",") if x.strip() != ""]
    by_idx = {i: n for i, n in gpus}
    selected = []
    for w in wanted:
        if w in by_idx:
            selected.append((w, by_idx[w]))
        else:
            try:
                ord_i = int(w)
            except ValueError:
                continue
            if 0 <= ord_i < len(gpus):
                selected.append(gpus[ord_i])
    gpus = selected or gpus
elif tp.isdigit() and int(tp) > 0 and int(tp) < len(gpus):
    gpus = gpus[: int(tp)]

print(len(gpus))
print(",".join(i for i, _ in gpus))
print(";".join(n for _, n in gpus))
' <<< "${query}"
}

if [[ -z "${GPU_COUNT}" || -z "${GPU_IDS}" || -z "${GPU_NAMES}" ]]; then
  mapfile -t GPU_INFO < <(detect_gpus || true)
  if [[ ${#GPU_INFO[@]} -ge 3 ]]; then
    [[ -z "${GPU_COUNT}" ]] && GPU_COUNT="${GPU_INFO[0]}"
    [[ -z "${GPU_IDS}" ]] && GPU_IDS="${GPU_INFO[1]}"
    [[ -z "${GPU_NAMES}" ]] && GPU_NAMES="${GPU_INFO[2]}"
  fi
fi

# Sensible fallbacks when nvidia-smi is unavailable.
if [[ -z "${GPU_COUNT}" ]]; then
  if [[ -n "${GPU_IDS}" && "${GPU_IDS}" != "all" ]]; then
    GPU_COUNT="$(awk -F',' '{print NF}' <<< "${GPU_IDS}")"
  else
    GPU_COUNT="${TP_SIZE}"
  fi
fi

echo "Recording benchmark for ${MODEL} at ${BASE_URL}"
echo "  tokenizer=${TOKENIZER}"
echo "  gpus=${GPU_COUNT} ids=${GPU_IDS:-?} names=${GPU_NAMES:-?}"
echo "  input-len=${INPUT_LEN} output-len=${OUTPUT_LEN}"
echo "  num-prompts=${NUM_PROMPTS} request-rate=${REQUEST_RATE}"
echo "  csv=${CSV}"
echo "  raw=${HOST_RESULT}"
echo

# Client container: ENTRYPOINT is ["vllm","serve"] — override it.
# Mount MODELS_DIR for the tokenizer and RAW_DIR for --save-result output.
docker run --rm --network host \
  -v "${MODELS_DIR}:/models:ro" \
  -v "${RAW_DIR}:/results" \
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
  --num-prompts "${NUM_PROMPTS}" \
  --save-result \
  --result-dir /results \
  --result-filename "${RESULT_JSON}"

if [[ ! -f "${HOST_RESULT}" ]]; then
  echo "error: expected result file missing: ${HOST_RESULT}" >&2
  exit 1
fi

# Prefer python3 for robust JSON → CSV; fall back to a minimal jq path.
append_row() {
  local json_path="$1"
  python3 - "${json_path}" "${CSV}" "${MODEL}" "${TOKENIZER}" \
    "${MAX_MODEL_LEN}" "${GPU_MEM_UTIL}" "${MAX_NUM_SEQS}" "${TP_SIZE}" \
    "${GPU_COUNT}" "${GPU_IDS}" "${GPU_NAMES}" \
    "${INPUT_LEN}" "${OUTPUT_LEN}" "${NUM_PROMPTS}" "${REQUEST_RATE}" \
    "${NOTES}" <<'PY'
import csv, json, sys
from datetime import datetime, timezone
from pathlib import Path

(
    json_path,
    csv_path,
    model,
    model_path,
    max_model_len,
    gpu_mem,
    max_num_seqs,
    tp_size,
    gpu_count,
    gpu_ids,
    gpu_names,
    input_len,
    output_len,
    num_prompts,
    request_rate,
    notes,
) = sys.argv[1:17]

data = json.loads(Path(json_path).read_text(encoding="utf-8"))

def num(key, default=""):
    v = data.get(key, default)
    if v is None:
        return ""
    return v

# Percentile fields may be named p99_* or live under percentiles_* lists.
def p99(metric: str):
    key = f"p99_{metric}"
    if key in data and data[key] is not None:
        return data[key]
    percentiles = data.get(f"percentiles_{metric}")
    if isinstance(percentiles, list):
        for item in percentiles:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and float(item[0]) == 99:
                return item[1]
            if isinstance(item, dict) and float(item.get("percentile", -1)) == 99:
                return item.get("value", "")
    return ""

timestamp = data.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
# Normalize date-like strings to ISO-ish UTC when possible.
if isinstance(timestamp, str) and "T" not in timestamp:
    timestamp = timestamp.replace(" ", "T")
    if not timestamp.endswith("Z"):
        timestamp += "Z"

row = {
    "timestamp": timestamp,
    "model": model or data.get("model_id", ""),
    "model_path": model_path or data.get("tokenizer_id", ""),
    "max_model_len": max_model_len,
    "gpu_memory_utilization": gpu_mem,
    "max_num_seqs": max_num_seqs,
    "tensor_parallel_size": tp_size,
    "gpu_count": gpu_count,
    "gpu_ids": gpu_ids,
    "gpu_names": gpu_names,
    "input_len": num("input_len", input_len),
    "output_len": num("output_len", output_len),
    "num_prompts": num("num_prompts", num_prompts),
    "request_rate": num("request_rate", request_rate),
    "request_throughput": num("request_throughput"),
    "output_token_throughput": num("output_throughput"),
    "total_token_throughput": num("total_token_throughput"),
    "mean_ttft_ms": num("mean_ttft_ms"),
    "median_ttft_ms": num("median_ttft_ms"),
    "p99_ttft_ms": p99("ttft_ms"),
    "mean_tpot_ms": num("mean_tpot_ms"),
    "median_tpot_ms": num("median_tpot_ms"),
    "p99_tpot_ms": p99("tpot_ms"),
    "mean_itl_ms": num("mean_itl_ms"),
    "benchmark_duration_s": num("duration"),
    "notes": notes,
}

fieldnames = [
    "timestamp",
    "model",
    "model_path",
    "max_model_len",
    "gpu_memory_utilization",
    "max_num_seqs",
    "tensor_parallel_size",
    "gpu_count",
    "gpu_ids",
    "gpu_names",
    "input_len",
    "output_len",
    "num_prompts",
    "request_rate",
    "request_throughput",
    "output_token_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "benchmark_duration_s",
    "notes",
]

path = Path(csv_path)
write_header = not path.exists() or path.stat().st_size == 0
with path.open("a", encoding="utf-8", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
    if write_header:
        writer.writeheader()
    writer.writerow(row)

print("Appended row to", csv_path)
for k in (
    "gpu_count",
    "gpu_ids",
    "gpu_names",
    "request_throughput",
    "output_token_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "mean_tpot_ms",
):
    print(f"  {k}={row[k]}")
PY
}

append_row "${HOST_RESULT}"

echo
echo "View results: open benchmarks/index.html (serve the folder if needed)"
echo "  cd benchmarks && python3 -m http.server 8765"
