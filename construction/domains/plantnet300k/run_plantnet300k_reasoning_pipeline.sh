#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLANTNET_ROOT="${1:-${MATI_ROOT}/data/rawdata/plantnet_300k_v2}"
TRAIT_LONG_CSV="${2:-${MATI_ROOT}/data/processed/plantnet300k_processed_mm_v1/step00_prepared/plant_trait_long.csv}"
OUTPUT_ROOT="${3:-${MATI_ROOT}/data/processed/plantnet300k_processed_mm_v1}"
SEED="${4:-20260403}"
WFO_TAXONOMY_CSV="${5:-${MATI_ROOT}/data/processed/plantnet300k_processed_mm_v1/step00_prepared/wfo_taxonomy_minimal.csv}"
ALIAS_CSV="${6:-${MATI_ROOT}/data/processed/plantnet300k_processed_mm_v1/step00_prepared/plantnet_name_aliases.csv}"
ORGAN_FILTER="${7:-leaf}"

STEP01_DIR="${OUTPUT_ROOT}/step01_raw"
STEP02_DIR="${OUTPUT_ROOT}/step02_ontology"
STEP03_DIR="${OUTPUT_ROOT}/step03_stats"
STEP04_DIR="${OUTPUT_ROOT}/step04_selection"
STEP05_DIR="${OUTPUT_ROOT}/step05_world_model"
STEP06_DIR="${OUTPUT_ROOT}/step06_erlou"
STEP07_DIR="${OUTPUT_ROOT}/step07_episodes"
STEP08_DIR="${OUTPUT_ROOT}/step08_instantiated"
STEP09_DIR="${OUTPUT_ROOT}/step09_tasks"
STEP10_DIR="${OUTPUT_ROOT}/step10_audit"

mkdir -p "${OUTPUT_ROOT}"

echo "[1/10] Extract Pl@ntNet-300K tables + join trait source"
python "${SCRIPT_DIR}/step_01_extract_plantnet300k_tables.py" \
  --plantnet-root "${PLANTNET_ROOT}" \
  --trait-long-csv "${TRAIT_LONG_CSV}" \
  --wfo-taxonomy-csv "${WFO_TAXONOMY_CSV}" \
  --name-alias-csv "${ALIAS_CSV}" \
  --organ-filter "${ORGAN_FILTER}" \
  --output-dir "${STEP01_DIR}" \
  --seed "${SEED}"

echo "[2/10] Build ontology vocabulary"
python "${SCRIPT_DIR}/step_02_build_ontology_vocabulary.py" \
  --input-dir "${STEP01_DIR}" \
  --output-dir "${STEP02_DIR}" \
  --domain-name plants \
  --root-supercategory-name plant

echo "[3/10] Compute trait statistics"
python "${SCRIPT_DIR}/step_03_compute_attribute_statistics.py" \
  --input-dir "${STEP01_DIR}" \
  --ontology-dir "${STEP02_DIR}" \
  --output-dir "${STEP03_DIR}"

echo "[4/10] Select reasoning signals"
python "${SCRIPT_DIR}/step_04_select_reasoning_signals.py" \
  --stats-dir "${STEP03_DIR}" \
  --ontology-dir "${STEP02_DIR}" \
  --output-dir "${STEP04_DIR}" \
  --shared-min-support 8 \
  --shared-min-prevalence 0.20 \
  --shared-min-leaf-coverage 0.35 \
  --shared-max-per-parent 2 \
  --leaf-min-images 20 \
  --leaf-min-clue-candidates 1 \
  --clue-min-support 4 \
  --clue-min-prevalence 0.30 \
  --clue-min-gap 0.12 \
  --clue-min-wilson-lower 0.12 \
  --clue-max-parent-prevalence 0.80 \
  --clue-max-per-leaf 3

echo "[5/10] Build reasoning world model"
python "${SCRIPT_DIR}/step_05_build_reasoning_world_model.py" \
  --step01-dir "${STEP01_DIR}" \
  --step02-dir "${STEP02_DIR}" \
  --step04-dir "${STEP04_DIR}" \
  --plantnet-root "${PLANTNET_ROOT}" \
  --output-dir "${STEP05_DIR}" \
  --min-clues-per-instance 1

echo "[6/10] Build local units"
python "${SCRIPT_DIR}/step_06_build_local_units.py" \
  --world-model-dir "${STEP05_DIR}" \
  --output-dir "${STEP06_DIR}" \
  --min-support-leaves 1 \
  --min-query-leaves 1 \
  --min-images-per-leaf 8

echo "[7/10] Sample base episodes"
python "${SCRIPT_DIR}/step_07_sample_base_episodes.py" \
  --erlou-dir "${STEP06_DIR}" \
  --world-model-dir "${STEP05_DIR}" \
  --output-dir "${STEP07_DIR}" \
  --support-k 1 \
  --query-k 1 \
  --episodes-per-erlou 40 \
  --seed "${SEED}"

echo "[8/10] Instantiate local worlds"
python "${SCRIPT_DIR}/step_08_instantiate_local_worlds.py" \
  --episodes-dir "${STEP07_DIR}" \
  --output-dir "${STEP08_DIR}" \
  --name-pool-file "${SCRIPT_DIR}/name_pool_1200.json" \
  --background-members-per-episode 3 \
  --seed "${SEED}"

echo "[9/10] Generate multimodal hypothesis tasks"
python "${SCRIPT_DIR}/step_09_generate_multimodal_hypothesis_tasks.py" \
  --instantiated-dir "${STEP08_DIR}" \
  --output-dir "${STEP09_DIR}" \
  --shuffle-hypotheses \
  --seed "${SEED}"

echo "[10/10] Audit dataset quality"
python "${SCRIPT_DIR}/step_10_audit_dataset_quality.py" \
  --hypothesis-dir "${STEP09_DIR}" \
  --output-dir "${STEP10_DIR}"

echo "Done. Outputs written to: ${OUTPUT_ROOT}"
