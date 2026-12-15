# MATI 1K Subset Builder

This package builds two fixed 1,000-sample subsets from the MATI model-ready files:

- `MATI-1K-representative`
- `MATI-1K-balanced`

The default input path is:

```bash
$MATI_ROOT/data/MATI/model_ready
```

The default code path is:

```bash
$MATI_ROOT/data/code/MATI_1K_subset_builder
```

The output folders will be created under:

```bash
$MATI_ROOT/data/MATI/model_ready/MATI-1K-representative
$MATI_ROOT/data/MATI/model_ready/MATI-1K-balanced
```

## Install on the server

```bash
mkdir -p $MATI_ROOT/data/code
unzip MATI_1K_subset_builder_code.zip -d $MATI_ROOT/data/code/
```

This creates:

```bash
$MATI_ROOT/data/code/MATI_1K_subset_builder
```

## Run

```bash
cd $MATI_ROOT/data/code/MATI_1K_subset_builder
bash run_build_mati_1k_subsets.sh
```

Or run the Python script directly:

```bash
python build_mati_1k_subsets.py \
  --model-ready-dir $MATI_ROOT/data/MATI/model_ready \
  --output-root $MATI_ROOT/data/MATI/model_ready \
  --total-size 1000 \
  --min-domain-quota 20 \
  --seed 42
```

## Output files in each subset folder

Each subset folder contains filtered versions of the model-ready files:

```text
combined_hypothesis_tasks.model_input.jsonl
combined_hypothesis_tasks.labels.jsonl
combined_hypothesis_tasks.supervised.jsonl
stage_a_hypothesis_tasks.model_input.jsonl
stage_a_hypothesis_tasks.labels.jsonl
stage_a_hypothesis_tasks.supervised.jsonl
stage_b_hypothesis_tasks.model_input.jsonl
stage_b_hypothesis_tasks.labels.jsonl
stage_b_hypothesis_tasks.supervised.jsonl
stage_c_hypothesis_tasks.model_input.jsonl
stage_c_hypothesis_tasks.labels.jsonl
stage_c_hypothesis_tasks.supervised.jsonl
selected_sample_ids.txt
selected_episode_ids.txt
subset_metadata.csv
subset_report.json
model_ready_report.full_dataset_copy.json
```

The official 1K evaluation subset should use the `combined_hypothesis_tasks.*` files. The stage-specific files are also filtered by the selected combined episodes for convenience.

## Strategy

### MATI-1K-representative

- Uses all combined samples as the sampling pool.
- Gives each domain a minimum quota of 20 samples.
- Allocates the remaining samples approximately proportional to the full domain distribution.
- Preserves the difficulty-bin distribution within each domain.

### MATI-1K-balanced

- Uses all combined samples as the sampling pool.
- Makes domain counts as even as possible, subject to available samples.
- Makes the global easy / medium / hard difficulty counts as even as possible.
- Uses a small max-flow allocation to satisfy both domain quotas and difficulty quotas under available domain/difficulty capacities.

## Difficulty score

Difficulty is computed transparently from available model-ready fields:

```text
difficulty =
    z(log(candidate_count / num_gold))
  + 0.5 * z(log(num_leaves + 1))
  + 0.5 * z(log(prompt_words + 1))
```

The full dataset is split into global tertiles:

```text
easy / medium / hard
```

## Reproducibility

The default random seed is `42`. The selected sample IDs are saved in:

```text
selected_sample_ids.txt
```

Use the same file for all commercial VLMs and local VLMs to ensure fair comparison.
