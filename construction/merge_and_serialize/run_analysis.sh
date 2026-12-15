#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

CODE_DIR="${MATI_ROOT}/data/code/merge_and_analysis"
INPUT_PATH="${MATI_ROOT}/data/final_dataset/combined_hypothesis_tasks.jsonl"
OUTPUT_DIR="${MATI_ROOT}/data/final_dataset_analysis"

mkdir -p "$CODE_DIR"
mkdir -p "$OUTPUT_DIR"

cd "$CODE_DIR"
python analyze_combined_dataset.py \
  --input "$INPUT_PATH" \
  --output_dir "$OUTPUT_DIR"
