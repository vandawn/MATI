#!/usr/bin/env bash
: "${MATI_ROOT:?Set MATI_ROOT to the folder that holds data/ (see construction/README.md)}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NABIRDS_ROOT="${1:-${MATI_ROOT}/data/rawdata/nabirds}"
TRAIT_ROOT="${2:-${MATI_ROOT}/data/rawdata/bird_traits}"
OUTPUT_ROOT="${3:-${MATI_ROOT}/data/processed/nabirds_processed_mm_v3_ep24}"
SEED="${4:-20260403}"

bash "${SCRIPT_DIR}/run_prepare_bird_traits_example.sh" "${TRAIT_ROOT}"

bash "${SCRIPT_DIR}/run_nabirds_reasoning_pipeline.sh"   "${NABIRDS_ROOT}"   "${TRAIT_ROOT}/bird_trait_long.csv"   "${OUTPUT_ROOT}"   "${SEED}"   "${TRAIT_ROOT}/avilist_taxonomy_map.csv"   "${TRAIT_ROOT}/nabirds_name_aliases.csv"
