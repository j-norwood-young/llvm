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
MODEL="${VLLM_SERVED_NAME:-Qwen3.6-35B-A3B}"
TOKENIZER="${VLLM_MODEL:-/models/Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound}"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
INPUT_LEN="${VLLM_BENCH_INPUT_LEN:-512}"
OUTPUT_LEN="${VLLM_BENCH_OUTPUT_LEN:-256}"
NUM_PROMPTS="${VLLM_BENCH_NUM_PROMPTS:-100}"
REQUEST_RATE="${VLLM_BENCH_REQUEST_RATE:-inf}"
# Short concurrency=1 probe for per-prompt decode TPS (not 100 — too slow).
SINGLE_STREAM_PROMPTS="${VLLM_BENCH_SINGLE_STREAM_PROMPTS:-5}"
DATASET_NAME="${VLLM_BENCH_DATASET:-random}"
BACKEND="${VLLM_BENCH_BACKEND:-openai}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"

MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-}"
GPU_MEM_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-}"
MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-}"
TP_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-}"
GPU_COUNT="${VLLM_BENCH_GPU_COUNT:-}"
# Prefer explicit bench overrides only. Do not inherit a stale host
# CUDA_VISIBLE_DEVICES from an earlier single-GPU experiment.
GPU_IDS="${VLLM_BENCH_GPU_IDS:-}"
GPU_NAMES="${VLLM_BENCH_GPU_NAMES:-}"

CSV="${ROOT}/benchmarks/results.csv"
RAW_DIR="${ROOT}/benchmarks/raw"
mkdir -p "${RAW_DIR}"

# Stamp/filenames are finalized after live server knobs are resolved below.
STAMP="$(date -u +%Y%m%d-%H%M%S)"
RESULT_JSON=""
HOST_RESULT=""
SINGLE_JSON=""
HOST_SINGLE=""

HEADER="timestamp,model,model_path,max_model_len,gpu_memory_utilization,max_num_seqs,tensor_parallel_size,gpu_count,gpu_ids,gpu_names,input_len,output_len,num_prompts,request_rate,request_throughput,output_token_throughput,total_token_throughput,single_stream_tps,mean_ttft_ms,median_ttft_ms,p99_ttft_ms,mean_tpot_ms,median_tpot_ms,p99_tpot_ms,mean_itl_ms,benchmark_duration_s,notes"

if [[ ! -f "${CSV}" ]]; then
  printf '%s\n' "${HEADER}" > "${CSV}"
fi

# Prefer the *running* server's argv over .env — .env can disagree with one-off
# compose overrides (e.g. VLLM_MAX_NUM_SEQS=4 for a single-GPU experiment).
flag_value_from() {
  local haystack="$1" flag="$2" prev=""
  while IFS= read -r tok; do
    if [[ "${prev}" == "${flag}" ]]; then
      printf '%s' "${tok}"
      return 0
    fi
    prev="${tok}"
  done <<< "${haystack}"
  return 1
}

# Which server container is running: vLLM, or llama.cpp (docker-compose.qwen4.yml).
CONTAINER="$(docker ps --format '{{.Names}}' 2>/dev/null | grep -xE 'vllm|qwen4-single|qwen4-dual' | head -n1 || true)"
CONTAINER="${CONTAINER:-vllm}"
LLAMA=""
[[ "${CONTAINER}" == qwen4-* ]] && LLAMA=1

LIVE_CMD=""
if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${CONTAINER}"; then
  LIVE_CMD="$(
    docker inspect "${CONTAINER}" --format '{{range .Config.Cmd}}{{println .}}{{end}}' 2>/dev/null || true
  )"
fi

COMPOSE_CMD=""
if [[ -z "${LLAMA}" ]] && command -v docker >/dev/null 2>&1; then
  COMPOSE_CMD="$(
    (cd "${ROOT}" && docker compose config --format json 2>/dev/null) \
      | python3 -c '
import json, sys
data = json.load(sys.stdin)
cmd = (data.get("services") or {}).get("vllm", {}).get("command") or []
print("\n".join(str(x) for x in cmd))
' 2>/dev/null || true
  )"
fi

resolve_flag() {
  local flag="$1"
  local val=""
  if [[ -n "${LIVE_CMD}" ]]; then
    val="$(flag_value_from "${LIVE_CMD}" "${flag}" || true)"
  fi
  if [[ -z "${val}" && -n "${COMPOSE_CMD}" ]]; then
    val="$(flag_value_from "${COMPOSE_CMD}" "${flag}" || true)"
  fi
  printf '%s' "${val}"
}

# Always prefer live/compose for serve knobs when available.
LIVE_MAX_MODEL_LEN="$(resolve_flag --max-model-len)"
LIVE_GPU_MEM_UTIL="$(resolve_flag --gpu-memory-utilization)"
LIVE_MAX_NUM_SEQS="$(resolve_flag --max-num-seqs)"
LIVE_TP_SIZE="$(resolve_flag --tensor-parallel-size)"
LIVE_SERVED_NAME="$(resolve_flag --served-model-name)"
LIVE_MODEL_PATH=""
if [[ -n "${LIVE_CMD}" ]]; then
  LIVE_MODEL_PATH="$(printf '%s\n' "${LIVE_CMD}" | head -n1)"
fi

[[ -n "${LIVE_MAX_MODEL_LEN}" ]] && MAX_MODEL_LEN="${LIVE_MAX_MODEL_LEN}"
[[ -n "${LIVE_GPU_MEM_UTIL}" ]] && GPU_MEM_UTIL="${LIVE_GPU_MEM_UTIL}"
[[ -n "${LIVE_MAX_NUM_SEQS}" ]] && MAX_NUM_SEQS="${LIVE_MAX_NUM_SEQS}"
[[ -n "${LIVE_TP_SIZE}" ]] && TP_SIZE="${LIVE_TP_SIZE}"
[[ -n "${LIVE_SERVED_NAME}" ]] && MODEL="${LIVE_SERVED_NAME}"
[[ -n "${LIVE_MODEL_PATH}" && "${LIVE_MODEL_PATH}" == /models/* ]] && TOKENIZER="${LIVE_MODEL_PATH}"

MODEL_PATH="${TOKENIZER}"

if [[ -n "${LLAMA}" ]]; then
  BASE_URL="${VLLM_BENCH_BASE_URL:-http://127.0.0.1:$(docker port "${CONTAINER}" 8000/tcp | head -n1 | sed 's/.*://')}"
  MODEL="$(resolve_flag --alias)"
  MODEL_PATH="$(resolve_flag --model)"
  MAX_MODEL_LEN="$(resolve_flag --ctx-size)"
  MAX_NUM_SEQS="$(resolve_flag --parallel)"
  GPU_MEM_UTIL=""
  TP_SIZE=""  # layer split, not tensor parallel; GPUs come from the container
  TOKENIZER="$(docker inspect "${CONTAINER}" --format '{{range .Config.Env}}{{println .}}{{end}}' \
    | sed -n 's/^BENCH_TOKENIZER=//p')"
else
  # Defaults only if nothing resolved.
  TP_SIZE="${TP_SIZE:-2}"
fi

SAFE_MODEL="$(echo "${MODEL}" | tr '/ ' '__')"
RESULT_JSON="result-${SAFE_MODEL}-${STAMP}.json"
HOST_RESULT="${RAW_DIR}/${RESULT_JSON}"
SINGLE_JSON="result-${SAFE_MODEL}-${STAMP}-single.json"
HOST_SINGLE="${RAW_DIR}/${SINGLE_JSON}"

# Always prefer the running container's visible devices when present.
if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${CONTAINER}"; then
  LIVE_NVD="$(
    docker inspect "${CONTAINER}" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null \
      | sed -n 's/^NVIDIA_VISIBLE_DEVICES=//p' | head -n1 || true
  )"
  if [[ -n "${LIVE_NVD}" ]]; then
    if [[ "${LIVE_NVD}" == "all" || "${LIVE_NVD}" == "void" ]]; then
      GPU_IDS=""
    else
      GPU_IDS="${LIVE_NVD}"
    fi
  fi
fi

# Discover which GPUs the serve stack can see (container first, then host).
detect_gpus() {
  local smi_cmd=()
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${CONTAINER}"; then
    smi_cmd=(docker exec "${CONTAINER}" nvidia-smi)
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
echo "  single-stream-prompts=${SINGLE_STREAM_PROMPTS} (max-concurrency=1)"
echo "  csv=${CSV}"
echo "  raw=${HOST_RESULT}"
echo

run_bench() {
  local out_name="$1"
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
    --save-result \
    --result-dir /results \
    --result-filename "${out_name}" \
    "${@:2}"
}

# Aggregate / concurrent serving bench.
run_bench "${RESULT_JSON}" --num-prompts "${NUM_PROMPTS}"

if [[ ! -f "${HOST_RESULT}" ]]; then
  echo "error: expected result file missing: ${HOST_RESULT}" >&2
  exit 1
fi

# Short single-stream probe: per-prompt decode TPS without waiting on 100 serial runs.
echo
echo "Single-stream probe (${SINGLE_STREAM_PROMPTS} prompts, max-concurrency=1)..."
run_bench "${SINGLE_JSON}" \
  --num-prompts "${SINGLE_STREAM_PROMPTS}" \
  --max-concurrency 1

if [[ ! -f "${HOST_SINGLE}" ]]; then
  echo "error: expected single-stream result missing: ${HOST_SINGLE}" >&2
  exit 1
fi

# Prefer python3 for robust JSON → CSV.
append_row() {
  local json_path="$1"
  local single_path="$2"
  python3 - "${json_path}" "${single_path}" "${CSV}" "${MODEL}" "${MODEL_PATH}" \
    "${MAX_MODEL_LEN}" "${GPU_MEM_UTIL}" "${MAX_NUM_SEQS}" "${TP_SIZE}" \
    "${GPU_COUNT}" "${GPU_IDS}" "${GPU_NAMES}" \
    "${INPUT_LEN}" "${OUTPUT_LEN}" "${NUM_PROMPTS}" "${REQUEST_RATE}" \
    "${NOTES}" <<'PY'
import csv, json, sys
from datetime import datetime, timezone
from pathlib import Path

(
    json_path,
    single_path,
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
) = sys.argv[1:18]

data = json.loads(Path(json_path).read_text(encoding="utf-8"))
single = json.loads(Path(single_path).read_text(encoding="utf-8"))

def num(obj, key, default=""):
    v = obj.get(key, default)
    if v is None:
        return ""
    return v

# Percentile fields may be named p99_* or live under percentiles_* lists.
def p99(obj, metric: str):
    key = f"p99_{metric}"
    if key in obj and obj[key] is not None:
        return obj[key]
    percentiles = obj.get(f"percentiles_{metric}")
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

mean_tpot = num(data, "mean_tpot_ms")
# Prefer measured single-stream output throughput; fall back to 1000/TPOT.
single_tps = num(single, "output_throughput")
if single_tps == "" and mean_tpot not in ("", 0, 0.0):
    try:
        single_tps = 1000.0 / float(mean_tpot)
    except (TypeError, ValueError, ZeroDivisionError):
        single_tps = ""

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
    "input_len": num(data, "input_len", input_len),
    "output_len": num(data, "output_len", output_len),
    "num_prompts": num(data, "num_prompts", num_prompts),
    "request_rate": num(data, "request_rate", request_rate),
    "request_throughput": num(data, "request_throughput"),
    "output_token_throughput": num(data, "output_throughput"),
    "total_token_throughput": num(data, "total_token_throughput"),
    "single_stream_tps": single_tps,
    "mean_ttft_ms": num(data, "mean_ttft_ms"),
    "median_ttft_ms": num(data, "median_ttft_ms"),
    "p99_ttft_ms": p99(data, "ttft_ms"),
    "mean_tpot_ms": mean_tpot,
    "median_tpot_ms": num(data, "median_tpot_ms"),
    "p99_tpot_ms": p99(data, "tpot_ms"),
    "mean_itl_ms": num(data, "mean_itl_ms"),
    "benchmark_duration_s": num(data, "duration"),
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
    "single_stream_tps",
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
# Migrate older CSVs missing single_stream_tps.
if path.exists() and path.stat().st_size > 0:
    with path.open("r", encoding="utf-8", newline="") as fh:
        existing = list(csv.DictReader(fh))
        old_fields = list(existing[0].keys()) if existing else []
    if old_fields and "single_stream_tps" not in old_fields:
        for er in existing:
            if not er.get("single_stream_tps"):
                tpot = er.get("mean_tpot_ms") or ""
                try:
                    er["single_stream_tps"] = str(1000.0 / float(tpot)) if tpot else ""
                except (TypeError, ValueError, ZeroDivisionError):
                    er["single_stream_tps"] = ""
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(existing)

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
    "single_stream_tps",
    "mean_ttft_ms",
    "mean_tpot_ms",
):
    print(f"  {k}={row[k]}")
PY
}

append_row "${HOST_RESULT}" "${HOST_SINGLE}"

echo
echo "View results: open benchmarks/index.html (serve the folder if needed)"
echo "  cd benchmarks && python3 -m http.server 8765"
