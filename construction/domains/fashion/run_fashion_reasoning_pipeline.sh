#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: bash run_fashion_reasoning_pipeline.sh <fashionpedia_root> <images_root> <work_dir>"
  exit 1
fi

FASHIONPEDIA_ROOT="$1"
IMAGES_ROOT="$2"
WORK_DIR="$3"

python step_01_extract_fashionpedia_tables.py \
  --fashionpedia-root "$FASHIONPEDIA_ROOT" \
  --output-dir "$WORK_DIR/step01_raw"

python step_02_build_ontology_vocabulary.py \
  --input-dir "$WORK_DIR/step01_raw" \
  --output-dir "$WORK_DIR/step02_ontology"

python step_03_compute_attribute_statistics.py \
  --input-dir "$WORK_DIR/step01_raw" \
  --ontology-dir "$WORK_DIR/step02_ontology" \
  --output-dir "$WORK_DIR/step03_stats"

python step_04_select_reasoning_signals.py \
  --stats-dir "$WORK_DIR/step03_stats" \
  --ontology-dir "$WORK_DIR/step02_ontology" \
  --output-dir "$WORK_DIR/step04_selection"

python step_05_build_reasoning_world_model.py \
  --step01-dir "$WORK_DIR/step01_raw" \
  --step02-dir "$WORK_DIR/step02_ontology" \
  --step04-dir "$WORK_DIR/step04_selection" \
  --images-root "$IMAGES_ROOT" \
  --output-dir "$WORK_DIR/step05_world_model"

python step_06_build_local_units.py \
  --world-model-dir "$WORK_DIR/step05_world_model" \
  --output-dir "$WORK_DIR/step06_erlou" \
  --min-support-leaves 1 \
  --min-query-leaves 1 \
  --min-images-per-leaf 3

python step_07_sample_base_episodes.py \
  --erlou-dir "$WORK_DIR/step06_erlou" \
  --world-model-dir "$WORK_DIR/step05_world_model" \
  --output-dir "$WORK_DIR/step07_episodes" \
  --support-k 1 \
  --query-k 1 \
  --episodes-per-erlou 12 \
  --seed 20260403

python step_08_instantiate_local_worlds.py \
  --episodes-dir "$WORK_DIR/step07_episodes" \
  --output-dir "$WORK_DIR/step08_instantiated" \
  --name-pool-file "$(pwd)/name_pool_1200.json" \
  --background-members-per-episode 3 \
  --shuffle-sentences \
  --seed 20260403

python step_09_generate_multimodal_hypothesis_tasks.py \
  --instantiated-dir "$WORK_DIR/step08_instantiated" \
  --output-dir "$WORK_DIR/step09_tasks" \
  --shuffle-hypotheses \
  --export-text-only-ablation \
  --seed 20260403

python step_10_audit_dataset_quality.py \
  --hypothesis-dir "$WORK_DIR/step09_tasks" \
  --output-dir "$WORK_DIR/step10_audit"
