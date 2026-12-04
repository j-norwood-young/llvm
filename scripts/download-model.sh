#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_ID="${VLLM_MODEL_ID:-Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound}"
# Optional extended regex: only download matching paths (e.g. one quant of a GGUF repo).
INCLUDE="${VLLM_MODEL_INCLUDE:-}"
DEST="${MODELS_DIR}/${MODEL_ID}"
API_URL="https://huggingface.co/api/models/${MODEL_ID}/tree/main?recursive=1"
BASE_URL="https://huggingface.co/${MODEL_ID}/resolve/main"

CURL_AUTH=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")
  echo "Using HF_TOKEN for authenticated downloads"
else
  echo "Warning: HF_TOKEN unset; gated/private models will fail" >&2
fi

mkdir -p "${DEST}"
TMP_TREE="$(mktemp)"
trap 'rm -f "${TMP_TREE}"' EXIT

echo "Listing files for ${MODEL_ID}..."
curl -fsSL "${CURL_AUTH[@]}" "${API_URL}" -o "${TMP_TREE}"

mapfile -t FILES < <(python3 - "${TMP_TREE}" "${INCLUDE}" <<'PY'
import json, re, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
for item in data:
    if item.get("type") == "file" and re.search(sys.argv[2], item["path"]):
        print(item["path"])
PY
)

echo "Downloading ${#FILES[@]} files into ${DEST}"
for path in "${FILES[@]}"; do
  out="${DEST}/${path}"
  mkdir -p "$(dirname "${out}")"
  echo "→ ${path}"
  curl -fL --retry 5 --retry-delay 2 -C - \
    "${CURL_AUTH[@]}" \
    -o "${out}" \
    "${BASE_URL}/${path}"
done

echo "Done: ${DEST}"
