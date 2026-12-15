# Fashion Reasoning Pipeline (attribute-mediated multimodal version)

This package builds a **multimodal abductive-then-inductive benchmark** from Fashionpedia.

The intended design is:

- text reveals **parent category facts** and **shared properties**
- image reveals **intermediate visual clue attributes**
- the target hypothesis is still a **leaf subtype**, not directly written in text
- support cases enable **abduction** over instances
- shared parent properties enable **induction**
- query cases require **transfer**

## Important honesty note

This code can implement the **dataset structure** you want and can automate most of the pipeline.
It cannot guarantee perfect non-leakage from images in a strict semantic sense, because a strong vision model may still directly infer the subtype from the image itself.

What this package does enforce is:

1. the final exported task keeps images in the input
2. the text does **not** reveal the target leaf
3. the image-side supervision is framed as **visual clue attributes**, not as the leaf label itself
4. an audit report is produced so you can manually inspect likely leakage

So yes, **code can implement a strong approximation of your intended format**, but the final high-quality benchmark still benefits from manual review.

---

## Required input

The code expects a Fashionpedia directory like:

```text
$MATI_ROOT/data/rawdata/fashionpedia/
├── annotations/
│   ├── instances_attributes_train.json
│   ├── instances_attributes_val.json
│   ├── attributes_train.json
│   ├── attributes_val.json
│   └── test_images_info.json
└── images/
    ├── train2020/
    └── val_test2020/
```

---

## Files

### `step_01_extract_fashionpedia_tables.py`
Reads the raw Fashionpedia JSON files and writes flat CSV tables.

Outputs:
- `categories.csv`
- `attributes.csv`
- `images_train_instances.csv`
- `images_val_instances.csv`
- `annotations_train_instances.csv`
- `annotations_val_instances.csv`
- global attribute CSVs

### `step_02_build_ontology_vocabulary.py`
Builds ontology vocabulary from categories, supercategories, attributes, and attribute groups.

Outputs:
- `category_vocab.csv`
- `attribute_vocab.csv`
- `supercategories.csv`
- `attribute_groups.csv`
- `ontology_nodes.jsonl`
- `ontology_edges.jsonl`

### `step_03_compute_attribute_statistics.py`
Computes category-attribute association statistics from train annotations.

Outputs:
- `category_attribute_stats.csv`
- `category_attribute_top15.csv`

### `step_04_select_reasoning_signals.py`
Selects three kinds of signals:

1. **shared parent properties**
2. **leaf subtype candidates**
3. **visual clue attributes**

The visual clues are the important new part: they are intended to be image-revealed intermediate facts, not the target subtype itself.

Outputs:
- `selected_shared_properties.csv`
- `selected_subtype_candidates.csv`
- `selected_visual_clue_attributes.csv`
- `manual_review_queue.csv`
- `category_selection_summary.csv`

### `step_05_build_reasoning_world_model.py`
Builds the reasoning world model and binds images to leaf instances.

Outputs:
- `nodes.jsonl`
- `edges.jsonl`
- `attributes.jsonl`
- `node_attribute_links.jsonl`
- `rules.jsonl`
- `images.jsonl`
- `leaf_instance_bindings.csv`
- `provenance.jsonl`

### `step_06_build_local_units.py`
Builds ERLOU-like local ontology units.

Outputs:
- `erlous.jsonl`
- `erlou_summary.csv`

### `step_07_sample_base_episodes.py`
Samples base episodes.

Important: this step keeps the parent/shared property in text and leaves the subtype clue for image-side revelation.

Outputs:
- `episodes.jsonl`
- `episode_summary.csv`

### `step_08_instantiate_local_worlds.py`
Assigns many randomized names from a 1200-name pool and instantiates support/query/background members.

Outputs:
- `instantiated_episodes.jsonl`
- `entity_name_map.jsonl`
- `instantiated_episode_summary.csv`

### `step_09_generate_multimodal_hypothesis_tasks.py`
Exports final hypothesis tasks.

This is the most important final task file.

Outputs:
- `stage_a_samples.jsonl`
- `stage_b_samples.jsonl`
- `stage_c_samples.jsonl`
- `combined_hypothesis_tasks.jsonl`

The combined file keeps:
- text
- support/query image inputs
- image-revealed clue attributes
- candidate hypotheses
- gold hypotheses
- gold indices

Optional text-only ablation outputs can also be produced.

### `step_10_audit_dataset_quality.py`
Builds a simple audit report for likely text leakage or clue-name leakage.

Outputs:
- `quality_audit.csv`
- `step10_summary.json`

### `name_pool_1200.json`
A large randomized name pool for instantiation.

### `run_fashion_reasoning_pipeline.sh`
One-shot shell runner for all steps.

---

## Recommended commands

### Run from scratch

```bash
cd $MATI_ROOT/data/code/fashion_reasoning_pipeline_mm_v1
bash run_fashion_reasoning_pipeline.sh \
  $MATI_ROOT/data/rawdata/fashionpedia \
  $MATI_ROOT/data/rawdata/fashionpedia/images \
  $MATI_ROOT/data/rawdata/fashion_processed_mm
```

### If you already finished earlier steps and only want final task export

Start from Step 08 if you already have `step07_episodes/episodes.jsonl`:

```bash
python step_08_instantiate_local_worlds.py \
  --episodes-dir $MATI_ROOT/data/rawdata/fashion_processed_mm/step07_episodes \
  --output-dir $MATI_ROOT/data/rawdata/fashion_processed_mm/step08_instantiated \
  --name-pool-file $MATI_ROOT/data/code/fashion_reasoning_pipeline_mm_v1/name_pool_1200.json \
  --background-members-per-episode 3 \
  --shuffle-sentences \
  --seed 20260403

python step_09_generate_multimodal_hypothesis_tasks.py \
  --instantiated-dir $MATI_ROOT/data/rawdata/fashion_processed_mm/step08_instantiated \
  --output-dir $MATI_ROOT/data/rawdata/fashion_processed_mm/step09_tasks \
  --shuffle-hypotheses \
  --export-text-only-ablation \
  --seed 20260403

python step_10_audit_dataset_quality.py \
  --hypothesis-dir $MATI_ROOT/data/rawdata/fashion_processed_mm/step09_tasks \
  --output-dir $MATI_ROOT/data/rawdata/fashion_processed_mm/step10_audit
```

---

## Final outputs you will care about most

### Main benchmark task file
- `step09_tasks/combined_hypothesis_tasks.jsonl`

### Text-only ablation
- `step09_tasks/combined_hypothesis_tasks_text_only.jsonl`

### Audit report
- `step10_audit/quality_audit.csv`

---

## What is still worth manual checking

You should still manually inspect at least these:

1. whether selected visual clues are truly visible in the image
2. whether any clue name is too close to the target subtype name
3. whether the shared induction rule is semantically reasonable
4. whether some images still make the target subtype trivially obvious

This code automates the pipeline, but your final publication-quality dataset will still be better if you manually review the top ERLOUs and the top clue attributes.
