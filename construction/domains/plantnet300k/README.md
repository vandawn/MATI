# Pl@ntNet-300K Reasoning Pipeline (plant-domain main benchmark; schema-aligned with fashion / bird / Leafsnap)

This package builds a **plant-domain multimodal abductive-then-inductive benchmark** using:

- **Pl@ntNet-300K-v2** as the image instance source
- **WFO** as the taxonomy / hierarchy source
- **plant_trait/combined_data.csv** as the trait source

The **final task schema** is aligned with your existing fashion / bird / Leafsnap pipelines.

## Expected input structure

### Pl@ntNet root

Example:

```text
$MATI_ROOT/data/rawdata/plantnet_300k_v2
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── plantnet300K_metadata.csv
├── species_metadata.csv
└── README.md
```

A typical image path is expected to look like:

```text
images/test/0000/00cb71f7033060cf4aba0b4beed1ea96d40b7816.jpg
```

### WFO root

```text
$MATI_ROOT/data/rawdata/WFO
├── classification.csv
├── deprecated_names_lookup.csv
└── deduplicated_ids_lookup.csv
```

### Plant trait root

```text
$MATI_ROOT/data/rawdata/plant_trait
└── combined_data.csv
```

## Important design choice

Pl@ntNet-300K has a useful `organ` field. For v1, this pipeline defaults to:

- `--organ-filter leaf`

This is intentional: the current curated trait subset is primarily **leaf-groundable**, so starting with leaf images is the safest way to keep the visual-clue design coherent.

You can later experiment with:

- `leaf,flower`
- `all`

but the default v1 recommendation is `leaf`.

## Preparation steps

### `step_00_prepare_wfo_taxonomy_minimal.py`
Reads WFO `classification.csv` robustly and extracts a compact species-level taxonomy table.

### `step_00_prepare_plantnet_name_aliases.py`
Builds a small alias table for unmatched or near-match Pl@ntNet species names against WFO.

### `step_00_prepare_trait_long_from_combined.py`
Scans the large `combined_data.csv` in chunks and keeps only a curated subset of plant traits useful for this benchmark.

Current v1 curated groups:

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

The final output remains aligned with your existing tasks:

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
cd $MATI_ROOT/data/code/plantnet300k_reasoning_pipeline_mm_v1

bash run_prepare_and_build_plantnet300k_pipeline.sh \
  $MATI_ROOT/data/rawdata/plantnet_300k_v2 \
  $MATI_ROOT/data/rawdata/WFO \
  $MATI_ROOT/data/rawdata/plant_trait \
  $MATI_ROOT/data/processed/plantnet300k_processed_mm_v1 \
  20260403 \
  leaf
```

## Optional Step 11

This package also includes:

- `step_11_compare_sampling_budgets.py`

You can reuse it exactly as you did for bird / Leafsnap to compare `24` vs `40` budgets.

## Honesty note

This v1 package is designed to be **practical and runnable** with the files you are downloading now.
It is honest about two limitations:

1. The default `leaf` organ filter reflects the current trait curation and is a quality-first choice.
2. The trait table is extremely large and heterogeneous, so the package uses a curated subset and simple consensus rules. You should still manually inspect the resulting ERLOUs and clues before treating the dataset as publication-final.
