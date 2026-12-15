#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEAFSNAP_ROOT="${1:-${MATI_ROOT}/data/rawdata/leafsnap-dataset}"
WFO_ROOT="${2:-${MATI_ROOT}/data/rawdata/WFO}"
TRAIT_ROOT="${3:-${MATI_ROOT}/data/rawdata/plant_trait}"
OUTPUT_ROOT="${4:-${MATI_ROOT}/data/processed/leafsnap_processed_mm_v1}"
SEED="${5:-20260403}"

PREP_DIR="${OUTPUT_ROOT}/step00_prepared"
mkdir -p "${PREP_DIR}"

echo "[0A/0C] Prepare WFO minimal taxonomy"
python "${SCRIPT_DIR}/step_00_prepare_wfo_taxonomy_minimal.py" \
  --wfo-root "${WFO_ROOT}" \
  --output-csv "${PREP_DIR}/wfo_taxonomy_minimal.csv"

echo "[0B/0C] Prepare Leafsnap alias table"
python "${SCRIPT_DIR}/step_00_prepare_leafsnap_name_aliases.py" \
  --leafsnap-root "${LEAFSNAP_ROOT}" \
  --wfo-taxonomy-csv "${PREP_DIR}/wfo_taxonomy_minimal.csv" \
  --output-csv "${PREP_DIR}/leafsnap_name_aliases.csv"

echo "[0C/0C] Prepare plant trait long table"
python "${SCRIPT_DIR}/step_00_prepare_trait_long_from_combined.py" \
  --leafsnap-root "${LEAFSNAP_ROOT}" \
  --combined-trait-csv "${TRAIT_ROOT}/combined_data.csv" \
  --name-alias-csv "${PREP_DIR}/leafsnap_name_aliases.csv" \
  --output-csv "${PREP_DIR}/plant_trait_long.csv"

echo "Prepared:"
echo "  ${PREP_DIR}/wfo_taxonomy_minimal.csv"
echo "  ${PREP_DIR}/leafsnap_name_aliases.csv"
echo "  ${PREP_DIR}/plant_trait_long.csv"

bash "${SCRIPT_DIR}/run_leafsnap_reasoning_pipeline.sh" \
  "${LEAFSNAP_ROOT}" \
  "${PREP_DIR}/plant_trait_long.csv" \
  "${OUTPUT_ROOT}" \
  "${SEED}" \
  "${PREP_DIR}/wfo_taxonomy_minimal.csv" \
  "${PREP_DIR}/leafsnap_name_aliases.csv"
