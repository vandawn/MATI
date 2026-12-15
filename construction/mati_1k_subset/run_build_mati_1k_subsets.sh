#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

# Default paths follow the original project layout under ${MATI_ROOT}.
MODEL_READY_DIR="${MODEL_READY_DIR:-${MATI_ROOT}/data/MATI/model_ready}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${MATI_ROOT}/data/MATI}"
CODE_DIR="${CODE_DIR:-${MATI_ROOT}/data/code/MATI_1K_subset_builder}"
SEED="${SEED:-42}"
TOTAL_SIZE="${TOTAL_SIZE:-1000}"
MIN_DOMAIN_QUOTA="${MIN_DOMAIN_QUOTA:-20}"

python "$CODE_DIR/build_mati_1k_subsets.py" \
  --model-ready-dir "$MODEL_READY_DIR" \
  --output-root "$OUTPUT_ROOT" \
  --total-size "$TOTAL_SIZE" \
  --min-domain-quota "$MIN_DOMAIN_QUOTA" \
  --seed "$SEED"
