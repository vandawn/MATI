#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash run_prune_plantnet_images.sh <processed_root> <images_root> <output_root> [stage] [keep_mode] [link_mode]"
  exit 1
fi

PROCESSED_ROOT="$1"
IMAGES_ROOT="$2"
OUTPUT_ROOT="$3"
STAGE="${4:-combined}"
KEEP_MODE="${5:-files}"
LINK_MODE="${6:-symlink}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python "${SCRIPT_DIR}/prune_plantnet_images.py" \
  --processed-root "${PROCESSED_ROOT}" \
  --images-root "${IMAGES_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --stage "${STAGE}" \
  --keep-mode "${KEEP_MODE}" \
  --link-mode "${LINK_MODE}" \
  --write-manifest
