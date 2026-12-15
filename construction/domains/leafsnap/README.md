# Leafsnap Reasoning Pipeline (plant-domain supplement; schema-aligned with fashion and bird)

This package builds a **plant-domain multimodal abductive-then-inductive benchmark** using:

- **Leafsnap** as the image instance source
- **WFO** as the taxonomy / hierarchy source
- **plant_trait/combined_data.csv** as the trait source

The **final task schema** is kept aligned with your existing fashion and bird pipelines.

## Important design choice

Leafsnap itself does **not** include hierarchy or attributes.
This package therefore follows the same **multi-source construction pattern** you have already accepted for bird:

- image source
- hierarchy source
- trait source

## What this package expects

### Leafsnap root

Example:

```text
$MATI_ROOT/data/rawdata/leafsnap-dataset
├── leafsnap-dataset-images.txt
├── leafsnap-dataset-readme.txt
└── dataset/
    ├── images/
    └── segmented/
```

### WFO root

Example:

```text
$MATI_ROOT/data/rawdata/WFO
└── classification.csv
```

### Plant trait root

Example:

```text
$MATI_ROOT/data/rawdata/plant_trait
└── combined_data.csv
```

## New preparation steps in this package

### `step_00_prepare_wfo_taxonomy_minimal.py`
Reads WFO `classification.csv` robustly and extracts a compact taxonomy table.

### `step_00_prepare_leafsnap_name_aliases.py`
Builds a small alias table for known or near-match Leafsnap ↔ WFO name mismatches.

### `step_00_prepare_trait_long_from_combined.py`
Scans the large `combined_data.csv` in chunks and keeps only a curated subset of plant traits useful for this benchmark.

Currently the v1 curation focuses on:

**Shared-property candidates**
- plant growth form
- plant woodiness
- leaf phenology type

**Visual-clue candidates**
- leaf type
- leaf compoundness
- leaf shape
- leaflet number
- leaf texture
- leaf arrangement
- leaf margin

## Final task schema

The final output remains aligned with your existing fashion / bird tasks:

- `sample_id`
- `episode_id`
- `stage`
- `parent_category_name`
- `world_model_text`
- `world_model_structured`
- `observation_text`
- `observation_structured`
- `support_image_inputs`
- `query_image_inputs`
- `requires_image`
- `candidate_hypotheses`
- `gold_hypotheses`
- `gold_indices`

## Suggested run

```bash
cd $MATI_ROOT/data/code/leafsnap_reasoning_pipeline_mm_v1

bash run_prepare_and_build_leafsnap_pipeline.sh \
  $MATI_ROOT/data/rawdata/leafsnap-dataset \
  $MATI_ROOT/data/rawdata/WFO \
  $MATI_ROOT/data/rawdata/plant_trait \
  $MATI_ROOT/data/processed/leafsnap_processed_mm_v1 \
  20260403
```

## Output structure

```text
OUTPUT_ROOT/
├── step00_prepared/
├── step01_raw/
├── step02_ontology/
├── step03_stats/
├── step04_selection/
├── step05_world_model/
├── step06_erlou/
├── step07_episodes/
├── step08_instantiated/
├── step09_tasks/
└── step10_audit/
```

## Important honesty note

This v1 plant pipeline is designed to be **practical and runnable** with the files you already have.
It is honest about two limitations:

1. Leafsnap is fundamentally a **tree / leaf subdomain**, not the whole plant kingdom.
2. The trait table is extremely large and heterogeneous, so the package uses a curated trait subset and simple consensus rules. You should still manually inspect the resulting ERLOUs and clues before treating the dataset as publication-final.
