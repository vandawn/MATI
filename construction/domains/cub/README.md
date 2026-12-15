# CUB Reasoning Pipeline (multimodal abductive-then-inductive benchmark)

This package builds a **bird-domain** benchmark from **CUB-200-2011** while keeping the **final task schema aligned** with the existing fashion pipeline.

## Design goal

The final task format is kept consistent with your fashion benchmark:

- `world_model_text`
- `world_model_structured`
- `observation_text`
- `observation_structured`
- `support_image_inputs`
- `query_image_inputs`
- `candidate_hypotheses`
- `gold_hypotheses`
- `gold_indices`
- `requires_image`

The front half of the pipeline is adapted to CUB data.

## Key CUB-specific choices

Because CUB does not provide an external taxonomy file in the raw package, this version derives the **parent category** from the lexical head of the class name:

- `Song Sparrow` -> parent `Sparrow`
- `Ring Billed Gull` -> parent `Gull`
- `Green Kingfisher` -> parent `Kingfisher`

This is a deterministic rule-based derivation from the raw class labels, not a manual annotation step.

The root supercategory is fixed to `bird`.

The leaf categories are the CUB species/classes.

The visual attributes come from CUB's `attributes/image_attribute_labels.txt`, filtered to **present** attributes with minimum certainty.

## Expected input directory

The script expects the standard extracted CUB layout:

```text
$MATI_ROOT/data/rawdata/cub2002011/extracted/CUB_200_2011
├── attributes/
│   ├── attributes.txt
│   └── image_attribute_labels.txt
├── images/
├── bounding_boxes.txt
├── classes.txt
├── image_class_labels.txt
├── images.txt
├── train_test_split.txt
└── parts/
    ├── parts.txt
    └── part_locs.txt   (optional)
```

## Output structure

The run script writes:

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

## Files

### Step 1
`step_01_extract_cub_tables.py`

Reads standard CUB files and writes flat tables:

- `categories.csv`
- `attributes.csv`
- `images_train_instances.csv`
- `images_val_instances.csv`
- `annotations_train_instances.csv`
- `annotations_val_instances.csv`
- optional part tables

### Step 2
`step_02_build_ontology_vocabulary.py`

Builds:

- `parent_groups.csv`
- `category_vocab.csv`
- `attribute_vocab.csv`
- `ontology_nodes.jsonl`
- `ontology_edges.jsonl`

### Step 3
`step_03_compute_attribute_statistics.py`

Computes:

- parent-group shared-property stats
- leaf-specific clue stats
- leaf support table

Outputs include:

- `category_attribute_stats.csv`
- `leaf_attribute_clue_stats.csv`
- `leaf_support.csv`

### Step 4
`step_04_select_reasoning_signals.py`

Selects:

- shared parent properties
- leaf subtype candidates (species)
- leaf-specific visual clues

Outputs include:

- `selected_shared_properties.csv`
- `selected_subtype_candidates.csv`
- `selected_visual_clue_attributes.csv`
- `manual_review_queue.csv`

### Step 5
`step_05_build_reasoning_world_model.py`

Builds the world model and image bindings.

Outputs include:

- `nodes.jsonl`
- `edges.jsonl`
- `attributes.jsonl`
- `node_attribute_links.jsonl`
- `rules.jsonl`
- `images.jsonl`
- `leaf_instance_bindings.csv`
- `provenance.jsonl`

### Step 6-10
These match the same abstract structure as your fashion benchmark:

- local unit construction
- episode sampling
- instantiation
- final task export
- quality audit

## How to run

From inside the code directory:

```bash
bash run_cub_reasoning_pipeline.sh \
  $MATI_ROOT/data/rawdata/cub2002011/extracted/CUB_200_2011 \
  $MATI_ROOT/data/processed/cub_processed_mm_v1 \
  20260403
```

If you omit arguments, the script uses the exact paths above as defaults.

## Important note

This pipeline is designed to make the **final task format** consistent with your fashion benchmark.
It does **not** claim biological perfection in taxonomy because parent groups are derived from the CUB class names unless you later swap in a stronger bird taxonomy source.

That said, it is fully runnable on raw CUB-200-2011 alone and preserves the benchmark construction logic:

**raw data -> ontology -> signal selection -> world model -> local units -> episodes -> instantiated worlds -> multimodal hypothesis tasks -> audit**
