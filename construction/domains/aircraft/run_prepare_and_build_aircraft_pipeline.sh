#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FGVC_ROOT="${1:?Need FGVC root, e.g. /path/to/fgvc-aircraft-2013b}"
FAA_CSV="${2:?Need FAA csv path}"
DOC8643_TYPES_CSV="${3:?Need doc8643AircraftTypes.csv path}"
DOC8643_MANUFACTURERS_CSV="${4:?Need doc8643Manufacturers.csv path}"
OPENSKY_CSV="${5:-}"
OUTPUT_ROOT="${6:?Need output root, e.g. /path/to/output}"
SEED="${7:-20260415}"

STEP00_DIR="${OUTPUT_ROOT}/step00_prepared"
mkdir -p "${OUTPUT_ROOT}"

echo "[0/10] Prepare Aircraft reference tables"
python "${SCRIPT_DIR}/step_00_prepare_aircraft_reference_tables.py" \
  --fgvc-root "${FGVC_ROOT}" \
  --faa-csv "${FAA_CSV}" \
  --doc8643-types-csv "${DOC8643_TYPES_CSV}" \
  --doc8643-manufacturers-csv "${DOC8643_MANUFACTURERS_CSV}" \
  --opensky-aircraft-csv "${OPENSKY_CSV}" \
  --output-dir "${STEP00_DIR}"

bash "${SCRIPT_DIR}/run_aircraft_reasoning_pipeline.sh" \
  "${STEP00_DIR}" \
  "${OUTPUT_ROOT}" \
  "${SEED}"
