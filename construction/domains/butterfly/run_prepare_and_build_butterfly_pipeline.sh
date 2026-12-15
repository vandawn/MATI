
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BUTTERFLY200_ROOT="${1:?Need Butterfly200 root}"
LEPTRAITS_ROOT="${2:?Need LepTraits root}"
HOSTS_ROOT="${3:?Need HOSTS root}"
OUTPUT_ROOT="${4:?Need output root}"
SEED="${5:-20260416}"

STEP00_DIR="${OUTPUT_ROOT}/step00_prepared"
mkdir -p "${OUTPUT_ROOT}"

echo "[0/10] Prepare Butterfly reference tables"
python "${SCRIPT_DIR}/step_00_prepare_butterfly_reference_tables.py" \
  --butterfly200-root "${BUTTERFLY200_ROOT}" \
  --leptraits-root "${LEPTRAITS_ROOT}" \
  --hosts-root "${HOSTS_ROOT}" \
  --output-dir "${STEP00_DIR}"

bash "${SCRIPT_DIR}/run_butterfly_reasoning_pipeline.sh" \
  "${BUTTERFLY200_ROOT}" \
  "${STEP00_DIR}" \
  "${OUTPUT_ROOT}" \
  "${SEED}"
