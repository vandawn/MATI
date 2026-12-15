# NABirds Reasoning Pipeline (bird-domain supplement; schema-aligned with fashion and CUB)

This package extends your **bird-domain benchmark** using **NABirds as the image / hierarchy source** while keeping the **final task schema aligned** with your existing fashion and CUB pipelines.

## What NABirds already gives you

From the NABirds metadata you shared, the dataset already contains:

- `classes.txt`
- `hierarchy.txt`
- `images.txt`
- `image_class_labels.txt`
- `train_test_split.txt`
- `bounding_boxes.txt`
- `parts/parts.txt`
- `parts/part_locs.txt`

So NABirds already provides:

1. a class hierarchy
2. image instances
3. bounding boxes
4. part locations

## What NABirds does **not** give you

NABirds does **not** provide a native structured attribute table like CUB.

To keep the benchmark aligned with your prior **attribute-mediated** design, you still need:

1. a **taxonomy / name mapping table**
   - at minimum: common name -> scientific name
   - preferably also order / family / genus
2. a **species-level trait table**
   - used to generate shared properties and visual clues

## Recommended external sources

### Minimal viable route

- **taxonomy map**: AviList (or eBird taxonomy)
- **trait source**: AVONET

This is the easiest honest route to make NABirds usable in your benchmark.

### Better route

- **taxonomy map**: AviList
- **trait source 1**: AVONET (morphology; better for image-groundable clues)
- **trait source 2**: BIRDBASE (broader ecological / life-history traits; better for richer shared properties)

Recommended interpretation:

- use **AVONET-style morphology** mainly for `visual_clue`
- optionally use a curated subset of **BIRDBASE** for extra `shared_property`

## Final task schema

The final task fields are kept aligned with your prior benchmarks:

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

## New helper scripts included

### `step_00_prepare_taxonomy_map_from_avilist.py`
Converts AviList-like XLSX/CSV into a compact taxonomy map with:

- `common_name`
- `scientific_name`
- `order_name`
- `family_name`
- `genus_name`

### `step_00_prepare_trait_long_table_from_table.py`
Converts a wide bird trait spreadsheet (CSV/XLSX) into the standardized long format expected by the pipeline.

Outputs at least:

- `species_name`
- `scientific_name`
- `common_name`
- `attribute_group_name`
- `attribute_value_name`
- `attribute_name`
- `attribute_source`
- `is_image_groundable`

### `step_00_merge_trait_long_tables.py`
Merges multiple long trait CSVs into one `bird_trait_long.csv` file.

## Key design choice in this v2 package

Unlike the first draft pipeline, **this v2 package does not discard non-image-groundable traits during Step 1**.

Instead:

- all supplied traits can contribute to `shared_property`
- only traits flagged with `is_image_groundable = 1` are eligible for `visual_clue`

This makes the package better aligned with your benchmark design.

## Expected NABirds input directory

Typical layout:

```text
$MATI_ROOT/data/rawdata/nabirds
├── images/
├── bounding_boxes.txt
├── classes.txt
├── hierarchy.txt
├── image_class_labels.txt
├── images.txt
├── train_test_split.txt
└── parts/
    ├── parts.txt
    └── part_locs.txt
```

## Required external files for the main run

The main pipeline expects:

1. `bird_trait_long.csv`
2. `avilist_taxonomy_map.csv` (recommended)
3. optionally `nabirds_name_alias.csv` for any unresolved common-name mismatches

## Suggested build order

### A. Prepare external taxonomy + traits

```bash
cd $MATI_ROOT/data/code/nabirds_reasoning_pipeline_mm_v2
bash run_prepare_bird_traits_example.sh $MATI_ROOT/data/rawdata/bird_traits
```

This helper script is only an example template.
You may need to edit the column names once you inspect the real AVONET / BIRDBASE files.

### B. Run the NABirds benchmark pipeline

```bash
cd $MATI_ROOT/data/code/nabirds_reasoning_pipeline_mm_v2
bash run_nabirds_reasoning_pipeline.sh \
  $MATI_ROOT/data/rawdata/nabirds \
  $MATI_ROOT/data/rawdata/bird_traits/bird_trait_long.csv \
  $MATI_ROOT/data/processed/nabirds_processed_mm_v2 \
  20260403 \
  $MATI_ROOT/data/rawdata/bird_traits/avilist_taxonomy_map.csv
```

If some species names fail to match, add an alias CSV and pass it as the 6th argument:

```text
nabirds_name,external_common_name
Gray Jay,Canada Jay
```

## Output structure

```text
OUTPUT_ROOT/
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

This bird supplement can preserve your benchmark **format** and **construction logic**, but because traits are injected from external species-level sources rather than directly annotated per image as in CUB, it should be treated as a **supplementary bird-domain benchmark** and manually reviewed before being treated as publication-ready final data.


## Directly runnable with your current files

Put these two files under:

`$MATI_ROOT/data/rawdata/bird_traits/`

- `AviList-v2025-11Jun-extended.xlsx`
- `AVONET Supplementary dataset 1.xlsx`

Then run:

```bash
cd $MATI_ROOT/data/code/nabirds_reasoning_pipeline_mm_v3

bash run_prepare_and_build_nabirds_pipeline.sh \
  $MATI_ROOT/data/rawdata/nabirds \
  $MATI_ROOT/data/rawdata/bird_traits \
  $MATI_ROOT/data/processed/nabirds_processed_mm_v3 \
  20260403
```
