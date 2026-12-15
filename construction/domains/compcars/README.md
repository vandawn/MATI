# Cars multimodal abductive-then-inductive benchmark pipeline

This package builds a cars-domain benchmark in the same `step00 -> step10/11` format as the user's bird and plant pipelines.

## Data sources expected

- **CompCars** root, e.g. `$MATI_ROOT/data/rawdata/CompCars`
- **FuelEconomy** root containing `vehicles.csv` and `emissions.csv`
- **vPIC** PostgreSQL plain SQL dump (optional but supported)

## Core design

- `root_supercategory = car`
- `parent_category = make / brand`
- `leaf_subtype = model + year`
- `shared_property` comes mainly from CompCars model attributes and FuelEconomy structured specs
- `visual_clue_attribute` comes from abstracted body silhouette / door layout / footprint cues

The parent category is **make**, not raw body type. This is deliberate:
- it gives enough sibling diversity for induction,
- it lets body silhouette and door layout become usable visual clues,
- and it avoids making the main clue identical to the parent label.

## Step outputs

### Step 00
Prepared tables under `step00_prepared/`:
- `compcars_make_lookup.csv`
- `compcars_model_lookup.csv`
- `compcars_car_type_lookup.csv`
- `compcars_model_attributes.csv`
- `fueleconomy_vehicle_norm.csv`
- `fueleconomy_emissions_summary.csv` (if available)
- `vpic_*_lookup.csv` (optional; produced only if COPY blocks are found)

### Step 01
Raw unified tables under `step01_raw/`:
- `categories.csv`
- `attributes.csv`
- `species_trait_assignments.csv`
- `images_train_instances.csv`
- `images_val_instances.csv`
- `annotations_train_instances.csv`
- `annotations_val_instances.csv`
- `fueleconomy_leaf_matches.csv`

### Steps 02-10
These mirror the existing bird/plant pipeline layout:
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
bash run_prepare_and_build_compcars_pipeline.sh \
  $MATI_ROOT/data/rawdata/CompCars \
  $MATI_ROOT/data/rawdata/fueleconomy \
  $MATI_ROOT/data/rawdata/VPIC/vPICList_lite_2026_03.sql \
  $MATI_ROOT/data/processed/compcars_processed_mm_v1 \
  20260414
```

## Notes

- The vPIC parser is intentionally optional and best-effort. The main pipeline does **not** depend on it.
- FuelEconomy matching is heuristic because CompCars model strings and EPA model strings are not perfectly aligned.
- The main runnable path is **CompCars + FuelEconomy**. vPIC is used as an auxiliary normalization source.
- If you want a Stanford Cars prototype pipeline later, it can reuse most of the later generic steps and only needs a separate Step 01 extractor.
