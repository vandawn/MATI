#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash run_step_11_compare_sampling_budgets.sh <RUN_A_ROOT> <RUN_B_ROOT> <OUTPUT_DIR> [LABEL_A] [LABEL_B]"
  exit 1
fi

RUN_A_ROOT="$1"
RUN_B_ROOT="$2"
OUTPUT_DIR="$3"
LABEL_A="${4:-budget_a}"
LABEL_B="${5:-budget_b}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[11/11] Compare sampling budgets"
python "${SCRIPT_DIR}/step_11_compare_sampling_budgets.py" \
  --run-a-root "${RUN_A_ROOT}" \
  --run-b-root "${RUN_B_ROOT}" \
  --label-a "${LABEL_A}" \
  --label-b "${LABEL_B}" \
  --output-dir "${OUTPUT_DIR}"
