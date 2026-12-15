#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: bash run_prepare_and_build_cars1000_pipeline.sh <cars1000_root> <class_map_json> <output_root> <seed>"
  exit 1
fi

CARS1000_ROOT="$1"
CLASS_MAP_JSON="$2"
OUTPUT_ROOT="$3"
SEED="$4"
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"

PREP_DIR="${OUTPUT_ROOT}/step00_prepared"
RAW_DIR="${OUTPUT_ROOT}/step01_raw"
ONTO_DIR="${OUTPUT_ROOT}/step02_ontology"
STAT_DIR="${OUTPUT_ROOT}/step03_stats"
SIG_DIR="${OUTPUT_ROOT}/step04_signals"
WM_DIR="${OUTPUT_ROOT}/step05_world_model"
ERLOU_DIR="${OUTPUT_ROOT}/step06_erlou"
EPI_DIR="${OUTPUT_ROOT}/step07_episodes"
INST_DIR="${OUTPUT_ROOT}/step08_instantiated"
TASK_DIR="${OUTPUT_ROOT}/step09_tasks"
AUDIT_DIR="${OUTPUT_ROOT}/step10_audit"

mkdir -p "$OUTPUT_ROOT"

echo "[0/10] Prepare Car-1000 reference tables"
python "${CODE_DIR}/step_00_prepare_cars1000_reference_tables.py" \
  --class-map-json "$CLASS_MAP_JSON" \
  --all-images-root "${CARS1000_ROOT}/all_images" \
  --output-dir "$PREP_DIR"

echo "[1/10] Extract Car-1000 tables"
python "${CODE_DIR}/step_01_extract_cars1000_tables.py" \
  --cars1000-root "$CARS1000_ROOT" \
  --prepared-dir "$PREP_DIR" \
  --output-dir "$RAW_DIR"

echo "[2/10] Build ontology vocabulary"
python "${CODE_DIR}/step_02_build_ontology_vocabulary.py" \
  --input-dir "$RAW_DIR" \
  --output-dir "$ONTO_DIR" \
  --domain-name cars1000 \
  --root-supercategory-name car

echo "[3/10] Compute attribute statistics"
python "${CODE_DIR}/step_03_compute_attribute_statistics.py" \
  --input-dir "$RAW_DIR" \
  --ontology-dir "$ONTO_DIR" \
  --output-dir "$STAT_DIR"

echo "[4/10] Select reasoning signals"
python "${CODE_DIR}/step_04_select_reasoning_signals.py" \
  --stats-dir "$STAT_DIR" \
  --ontology-dir "$ONTO_DIR" \
  --output-dir "$SIG_DIR"

echo "[5/10] Build reasoning world model"
python "${CODE_DIR}/step_05_build_reasoning_world_model.py" \
  --step01-dir "$RAW_DIR" \
  --step02-dir "$ONTO_DIR" \
  --step04-dir "$SIG_DIR" \
  --output-dir "$WM_DIR" \
  --domain-name cars1000 \
  --root-supercategory-name car

echo "[6/10] Build local units"
python "${CODE_DIR}/step_06_build_local_units.py" \
  --world-model-dir "$WM_DIR" \
  --output-dir "$ERLOU_DIR" \
  --domain-name cars1000 \
  --group-mode brand_anchor_clue \
  --min-support-leaves 2 \
  --min-query-leaves 1 \
  --min-images-per-leaf 8 \
  --min-unique-model-families 3 \
  --max-leaves-per-erlou 12

echo "[7/10] Sample base episodes"
python "${CODE_DIR}/step_07_sample_base_episodes.py" \
  --erlou-dir "$ERLOU_DIR" \
  --world-model-dir "$WM_DIR" \
  --output-dir "$EPI_DIR" \
  --support-k 2 \
  --query-k 1 \
  --episodes-per-erlou 18 \
  --seed "$SEED"

echo "[8/10] Instantiate local worlds"
python "${CODE_DIR}/step_08_instantiate_local_worlds.py" \
  --episodes-dir "$EPI_DIR" \
  --output-dir "$INST_DIR" \
  --name-pool-file "${CODE_DIR}/name_pool_1200.json" \
  --background-members-per-episode 3 \
  --seed "$SEED"

echo "[9/10] Generate multimodal hypothesis tasks"
python "${CODE_DIR}/step_09_generate_multimodal_hypothesis_tasks.py" \
  --instantiated-dir "$INST_DIR" \
  --output-dir "$TASK_DIR" \
  --shuffle-hypotheses \
  --seed "$SEED"

echo "[10/10] Audit dataset quality"
python "${CODE_DIR}/step_10_audit_dataset_quality.py" \
  --hypothesis-dir "$TASK_DIR" \
  --output-dir "$AUDIT_DIR"

echo "Done. Outputs written to: ${OUTPUT_ROOT}"
