#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STANFORD_IMAGES_ROOT="${1:?Need Stanford images root}"
STANFORD_ANNOTATIONS_ROOT="${2:?Need Stanford annotations root}"
OXFORD_IMAGES_ROOT="${3:?Need Oxford images root}"
OXFORD_ANNOTATIONS_ROOT="${4:?Need Oxford annotations root}"
AKC_CSV="${5:?Need akc csv path}"
OUTPUT_ROOT="${6:?Need output root}"
SEED="${7:-20260424}"

python "${SCRIPT_DIR}/build_dog_benchmark.py" \
  --stanford-images-root "${STANFORD_IMAGES_ROOT}" \
  --stanford-annotations-root "${STANFORD_ANNOTATIONS_ROOT}" \
  --oxford-images-root "${OXFORD_IMAGES_ROOT}" \
  --oxford-annotations-root "${OXFORD_ANNOTATIONS_ROOT}" \
  --akc-csv "${AKC_CSV}" \
  --output-root "${OUTPUT_ROOT}" \
  --seed "${SEED}"
