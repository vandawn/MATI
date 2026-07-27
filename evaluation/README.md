# MATI evaluation toolkit

This directory contains the model-independent portion of the MATI evaluation
workflow. All utilities use only the Python standard library and use
repository-relative defaults.

## 1. Validate the public subset

From the repository root:

```bash
python scripts/validate_mati1k.py
```

This checks record alignment, candidate/gold consistency, summary statistics,
relative image references, and common private-path or credential patterns.

## 2. Prepare model requests

```bash
python evaluation/prepare_prompts.py
```

This creates `outputs/mati1k_requests.jsonl`. Each record contains:

- `sample_id`;
- the model-ready `prompt`;
- ordered support/query image references and bounding boxes; and
- the required prediction schema.

Source images are not distributed with this repository. If you have assembled
them under a local directory corresponding to the records' `image/` prefix,
check every reference while exporting:

```bash
python evaluation/prepare_prompts.py --image-root /path/to/local/image
```

No local path is written into the exported requests.

## 3. Produce predictions

Run the prompts and ordered images with the VLM or API of your choice. Write one
JSON object per line, keyed by `sample_id`. The evaluator accepts either of the
following forms:

```json
{"sample_id": "...", "selected_option_labels": ["A", "D"]}
```

```json
{"sample_id": "...", "prediction": {"selected_option_labels": ["A", "D"]}}
```

Model-specific adapters, scheduler scripts, checkpoints, credentials, and
machine-specific cache settings are intentionally outside this public toolkit.

## 4. Evaluate predictions

```bash
python evaluation/evaluate.py \
  --predictions outputs/my-model/predictions.jsonl \
  --output outputs/my-model/metrics.json
```

The output contains set exact match (EM), raw F1 (rF1), chance-normalized F1
(nF1), micro-F1 (MiF1), and parse success.

To make aggregation labels explicit, add a top-level string field such as
`"model": "My VLM"` to a copied metrics summary. Otherwise the parent directory
name is used.

## 5. Aggregate model summaries

```bash
python evaluation/aggregate_results.py \
  outputs/model-a/metrics.json \
  outputs/model-b/metrics.json
```

The command prints a Markdown table and writes `outputs/leaderboard.csv`.
