#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPCARS_ROOT="${1:-${MATI_ROOT}/data/rawdata/CompCars}"
FUELECONOMY_ROOT="${2:-${MATI_ROOT}/data/rawdata/fueleconomy}"
VPIC_SQL="${3:-${MATI_ROOT}/data/rawdata/VPIC/vPICList_lite_2026_03.sql}"
OUTPUT_ROOT="${4:-${MATI_ROOT}/data/processed/compcars_processed_mm_v1}"
SEED="${5:-20260414}"

PREP_DIR="${OUTPUT_ROOT}/step00_prepared"
mkdir -p "${PREP_DIR}"

echo "[0A/0C] Prepare CompCars reference tables"
python "${SCRIPT_DIR}/step_00_prepare_compcars_reference_tables.py" \
  --compcars-root "${COMPCARS_ROOT}" \
  --output-dir "${PREP_DIR}"

echo "[0B/0C] Prepare FuelEconomy normalized tables"
python "${SCRIPT_DIR}/step_00_prepare_fueleconomy_tables.py" \
  --vehicles-csv "${FUELECONOMY_ROOT}/vehicles.csv" \
  --emissions-csv "${FUELECONOMY_ROOT}/emissions.csv" \
  --output-dir "${PREP_DIR}"

echo "[0C/0C] Prepare optional vPIC vocab"
python "${SCRIPT_DIR}/step_00_prepare_vpic_vocab_from_sql.py" \
  --vpic-sql "${VPIC_SQL}" \
  --output-dir "${PREP_DIR}" || true

bash "${SCRIPT_DIR}/run_compcars_reasoning_pipeline.sh" \
  "${COMPCARS_ROOT}" \
  "${PREP_DIR}" \
  "${OUTPUT_ROOT}" \
  "${SEED}"
