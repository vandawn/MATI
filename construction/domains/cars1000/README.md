# Car-1000 model-level multimodal abductive-then-inductive benchmark pipeline

This package builds a **Car-1000 model-level expansion domain** in the same `step00 -> step10/11` layout as the existing bird / plant / CompCars pipelines.

## Core design

- `root_supercategory = car`
- `parent_category = make / brand`
- `leaf_subtype = make + model` (model-level, **not** year-level)
- `shared_property` comes from `type_info` and model-name heuristics
- `visual_clue_attribute` comes from abstracted body shape cues derived from `coarse_type` / `fine_type`

This design is deliberate:
- Car-1000 does not provide stable year metadata, bbox, or viewpoints.
- It **does** provide large-scale model-level image coverage plus two-layer type information.
- Therefore it is best treated as a **model-level cars expansion domain**, rather than a CompCars replacement.

## Required inputs

- Car-1000 root, e.g. `$MATI_ROOT/data/rawdata/Car-1000`
- A class mapping JSON in the format you showed, containing:
  - `id`
  - `name_from_old`
  - `type_info`

## Step outputs

### Step 00
Prepared tables under `step00_prepared/`:
- `cars1000_class_lookup.csv`
- `cars1000_make_lookup.csv`
- `cars1000_coarse_type_lookup.csv`
- `cars1000_fine_type_lookup.csv`

### Step 01
Unified raw tables under `step01_raw/`:
- `categories.csv`
- `attributes.csv`
- `species_trait_assignments.csv`
- `images_train_instances.csv`
- `images_val_instances.csv`
- `annotations_train_instances.csv`
- `annotations_val_instances.csv`

### Steps 02-10
These mirror the existing pipeline layout:
- `step02_ontology/`
- `step03_stats/`
- `step04_selection/`
- `step05_world_model/`
- `step06_erlou/`
- `step07_episodes/`
- `step08_instantiated/`
- `step09_tasks/`
- `step10_audit/`

## Run

```bash
bash run_prepare_and_build_cars1000_pipeline.sh \
  $MATI_ROOT/data/rawdata/Car-1000 \
  /path/to/cars1000_class_map.json \
  $MATI_ROOT/data/processed/cars1000_processed_mm_v1 \
  20260414
```

## Notes

- The original Car-1000 train/val/test split is **not** used. Step 01 rebuilds a deterministic train/val split from all images.
- Parent categories remain **brand-level** for compatibility with the existing cars pipeline.
- To reduce same-model repetition, Step 06/07 use the improved ERLOU logic:
  - brand + anchor visual clue grouping
  - minimum distinct model families
  - diverse support/query selection
- Because Car-1000 does not provide bbox or viewpoint metadata, those fields are left blank in Step 01 and preserved as optional placeholders downstream.
