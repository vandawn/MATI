#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIT_ROOT="${1:-${MATI_ROOT}/data/rawdata/bird_traits}"
mkdir -p "${TRAIT_ROOT}"

python "${SCRIPT_DIR}/step_00_prepare_taxonomy_map_from_avilist.py"   --input-file "${TRAIT_ROOT}/AviList-v2025-11Jun-extended.xlsx"   --sheet-name "AviList v2025 extended"   --output-csv "${TRAIT_ROOT}/avilist_taxonomy_map.csv"

python "${SCRIPT_DIR}/step_00_prepare_trait_long_table_from_avonet.py"   --input-file "${TRAIT_ROOT}/AVONET Supplementary dataset 1.xlsx"   --sheet-name "AVONET2_eBird"   --output-csv "${TRAIT_ROOT}/avonet_trait_long.csv"

python "${SCRIPT_DIR}/step_00_merge_trait_long_tables.py"   --input-csvs "${TRAIT_ROOT}/avonet_trait_long.csv"   --output-csv "${TRAIT_ROOT}/bird_trait_long.csv"

python "${SCRIPT_DIR}/step_00_build_default_nabirds_aliases.py"   --output-csv "${TRAIT_ROOT}/nabirds_name_aliases.csv"

echo "Prepared:"
echo "  ${TRAIT_ROOT}/avilist_taxonomy_map.csv"
echo "  ${TRAIT_ROOT}/bird_trait_long.csv"
echo "  ${TRAIT_ROOT}/nabirds_name_aliases.csv"
