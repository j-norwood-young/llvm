#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-/home/jason/Models}"
MODEL_ID="${VLLM_MODEL_ID:-QuantTrio/Qwen3.6-35B-A3B-AWQ}"
DEST="${MODELS_DIR}/${MODEL_ID}"
API_URL="https://huggingface.co/api/models/${MODEL_ID}/tree/main?recursive=1"
BASE_URL="https://huggingface.co/${MODEL_ID}/resolve/main"

mkdir -p "${DEST}"
TMP_TREE="$(mktemp)"
trap 'rm -f "${TMP_TREE}"' EXIT

echo "Listing files for ${MODEL_ID}..."
curl -fsSL "${API_URL}" -o "${TMP_TREE}"

mapfile -t FILES < <(python3 - "${TMP_TREE}" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
for item in data:
    if item.get("type") == "file":
        print(item["path"])
PY
)

echo "Downloading ${#FILES[@]} files into ${DEST}"
for path in "${FILES[@]}"; do
  out="${DEST}/${path}"
  mkdir -p "$(dirname "${out}")"
  echo "→ ${path}"
  curl -fL --retry 5 --retry-delay 2 -C - \
    -o "${out}" \
    "${BASE_URL}/${path}"
done

echo "Done: ${DEST}"
