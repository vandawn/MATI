#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FISHVISTA_ROOT="${1:?Need Fish-Vista root, e.g. /path/to/fish-vista}"
FISHBASE_ROOT="${2:?Need FishBase root}"
FISHTRAITS_ROOT="${3:?Need FishTraits root}"
OUTPUT_ROOT="${4:?Need output root, e.g. /path/to/output}"
SEED="${5:-20260417}"

STEP00_DIR="${OUTPUT_ROOT}/step00_prepared"
mkdir -p "${OUTPUT_ROOT}"

echo "[0/10] Prepare Fish reference tables"
python "${SCRIPT_DIR}/step_00_prepare_fish_reference_tables.py" --fishvista-root "${FISHVISTA_ROOT}" --fishbase-root "${FISHBASE_ROOT}" --fishtraits-root "${FISHTRAITS_ROOT}" --output-dir "${STEP00_DIR}"
bash "${SCRIPT_DIR}/run_fish_reasoning_pipeline.sh" "${STEP00_DIR}" "${OUTPUT_ROOT}" "${SEED}"
