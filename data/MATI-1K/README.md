# MATI-1K

MATI-1K is the representative, cost-controlled subset used for hosted/API model evaluation in the MATI paper. It contains 1,000 combined-task episodes sampled from all 11 source domains.

## Files

| File | Records | Purpose |
|:--|--:|:--|
| `model_inputs.jsonl` | 1,000 | Model-visible evaluation inputs |
| `labels.jsonl` | 1,000 | Gold answers and candidate metadata |

The two files are joined by `sample_id`. Keeping evaluation-time inputs and labels separate prevents accidental answer exposure during inference.

## Model-input fields

- `sample_id`, `episode_id`, `schema_version`, and `stage`
- `source_domain` and `source_dataset`
- `task_instruction` and `world_model_structured`
- `support_cases` and `query_cases`
- `candidate_hypotheses`
- `prediction_schema` and the serialized `prompt`

Each support or query case may include an `image.image_path`. These are relative references beginning with `image/`; third-party source images are not included in this repository.

## Label fields

- `gold_option_labels`, `gold_indices`, and `gold_hypotheses`
- `num_gold` and `answer_json`
- `candidate_normalization` and `candidate_count`

## Expected prediction format

The evaluator accepts one JSON object per line with the matching `sample_id` and one of the following:

```json
{"sample_id": "...", "selected_option_labels": ["A", "D"]}
```

or:

```json
{"sample_id": "...", "pred_option_labels": ["A", "D"]}
```

It also accepts `selected_option_labels` inside `parsed_json` or `prediction`.

## Integrity

The packaged subset contains:

- 1,000 unique model-input records and 1,000 matching label records;
- 2,348 relative image references and 2,320 unique image paths;
- all 11 MATI domains;
- no absolute user paths, usernames, email addresses, credentials, stage-specific duplicates, supervised duplicates, or generated reports.

Run the repository validator from the project root:

```bash
python scripts/validate_mati1k.py
```
