# MATI evaluation toolkit

This folder contains the code that produced the paper's zero-shot numbers (Table 2, the 95% confidence intervals
and the rule-selection analysis of Sec. 6.2 / App. C.2).

Requirements: Python 3.8 or later. Everything except `bootstrap_ci.py` uses only the standard library.
`bootstrap_ci.py` needs NumPy 1.17 or later (for `numpy.random.default_rng`); the paper's intervals were computed
with NumPy 2.2.6 and are reproduced exactly by it. Unit tests: `python -m unittest discover -s tests -v`.

The scripts read `data/MATI-1K/combined/` by default; pass `--inputs` and `--labels` (or `--input`) for MATI-Full.

| File | Purpose |
|---|---|
| `mati_eval.py` | Shared logic: prompt template, output parser, candidate-to-stage rule, F1 / F1_rand / nF1 |
| `prepare_prompts.py` | Export one request per episode with the paper prompt and the ordered images |
| `evaluate.py` | Score a prediction file: episode rF1, nF1, EM, MiF1, parse rate; stage rF1 and nF1 for HA, RI and TR |
| `aggregate_results.py` | Collect several `evaluate.py` summaries into one Table 2-style CSV |
| `bootstrap_ci.py` | Domain-stratified ERLOU-cluster bootstrap CIs (B = 10,000, seed 42) |
| `rule_selection.py` | Stated vs visible-trait rule selection rates and the Spearman correlations |

## 1. Prepare requests

```bash
python evaluation/prepare_prompts.py --output outputs/mati1k_requests.jsonl
```

Each line has `sample_id`, `prompt`, `images` and `image_markers`. Send `images` in order: the prompt refers to
them as "Image 1", "Image 2", and so on. The paper's API runs put `image_markers[i]` as a text part right before
image i. The open-source runs used each model's chat template, with the images placed before the prompt text.

The prompt is rebuilt from the structured fields of each record. In v1.0 the `prompt` field of
`combined/model_inputs.jsonl` (and of `supervised/combined.jsonl`) holds exactly this prompt. The `prompt` fields of
the stage views and of their `supervised/` files were regenerated with the same builder; the paper did not evaluate
those views. No `prompt` field contains an image file name. **Do not send `image_path` to a model**: some file names
contain the class label (all of CUB, part of Dogs and Fish). The paper's runs never showed file names to the models.

## 2. Prediction format

One JSON object per line, keyed by `sample_id`. Any of these works:

```json
{"sample_id": "...", "raw_response": "<the model's text output>"}
{"sample_id": "...", "support_abduction": ["A"], "rule_induction": ["B"], "query_transfer": ["C"], "selected_option_labels": ["A", "B", "C"]}
{"sample_id": "...", "prediction": {"selected_option_labels": ["A", "B", "C"]}}
```

A raw response is parsed exactly as in the paper:

- the first JSON object (or list) in the text is used, after removing `<think>...</think>` and code fences;
- the selection is the union of the flat lists (`selected_option_labels`, `selected_indices`,
  `selected_hypotheses`, and their aliases) and the three component lists;
- items may be option labels, 0-based indices or the hypothesis text;
- if nothing valid is found, any valid option label appearing in the raw text is used.

The component lists are only used to collect the selection. The stage of each candidate comes from the candidate
itself (next section), not from the list the model put it in. A missing prediction counts as an empty selection.

## 3. Metrics

For a unit with C candidates, g gold candidates and K selected candidates, of which TP are gold:

- F1 = 2·TP / (K + g)
- F1_rand = 2·K·g / (C·(K + g)) (Eq. 8)
- nF1 = (F1 − F1_rand) / (1 − F1_rand), and nF1 = 0 when F1_rand = 1 (Eq. 9)

F1_rand = 1 only happens when K = g = C. In MATI this occurs only in RI units where every RI candidate is gold
(92.2% of MATI-Full episodes) and the model selects all of them.

The **episode** unit is the whole candidate set. Each **stage unit** (HA, RI, TR) is the episode restricted to the
candidates of that stage:

- hypotheses starting with "All", "Every", "Each" or "Members of" are RI;
- a hypothesis about a support entity is HA;
- a hypothesis about a query entity is TR.

The `candidate_stage` field of `labels.jsonl` lists the same stage for every candidate (it equals the stage views
for every episode).

Reported numbers are means over episodes, in percent. MiF1 is pooled over all episodes. Parse is the share of
outputs that contained valid JSON.

```bash
python evaluation/evaluate.py --predictions outputs/my-model/predictions.jsonl --model "My VLM" \
    --output outputs/my-model/metrics.json --per-episode outputs/my-model/per_episode.jsonl
```

`metrics.json` holds the exact means (`percent`) and two rounded versions, `percent_4dp` and `percent_1dp`, both
rounded half-up from the exact value.

Per-domain and per-difficulty results: add `--by domain` and/or `--by difficulty`. The summary then also holds
`by_domain` and `by_difficulty` (same metrics per group; difficulty bins come from the `difficulty` field of
`labels.jsonl`), and `--breakdown-csv FILE` writes them as one table.

## 4. Tables, confidence intervals, rule selection

```bash
python evaluation/aggregate_results.py outputs/*/metrics.json
python evaluation/bootstrap_ci.py --per-episode outputs/*/per_episode.jsonl --output outputs/ci.csv
python evaluation/rule_selection.py --per-episode outputs/*/per_episode.jsonl --output outputs/rule_selection.csv
```

For the CIs, every per-episode file must come from the same dataset file. The resampling plan depends on the
episode order, and that order is the order of the model-input file. Run the bootstrap on the released file order
to reproduce the paper's intervals.

`rule_selection.py` defines:

- a **stated** rule: a gold RI rule whose property appears in a support case's text facts;
- a **visible-trait** rule: any other gold RI rule.

Selection rates are pooled per model and then averaged over models. See the docstring for the other quantities.

## 5. Reproducing the paper

`predictions/` holds the 22 zero-shot runs of Table 2 (`sample_id`, `raw_response`, `selected_option_labels`).
Scoring them reproduces Table 2, for example:

```bash
python evaluation/evaluate.py --inputs data/MATI-Full/combined/model_inputs.jsonl \
    --labels data/MATI-Full/combined/labels.jsonl \
    --predictions predictions/MATI-Full/qwen3_vl_32b_instruct.jsonl --model Qwen3-VL-32B
```

`results/` contains the paper's tables computed from the released predictions:

- `results/table2_zero_shot.csv`: every cell to four decimals (exact value, rounded half-up), next to the
  one-decimal value printed in the paper;
- `results/table2_zero_shot.md`: the table as printed in the paper, with CIs;
- `results/table2_ci.csv`: point estimates and 95% intervals to four decimals, with the paper's intervals.

Rounding the four-decimal values half-up gives the paper's numbers, except for three cells whose exact value lies
exactly on a rounding boundary (x.x5), where the paper prints the value rounded down; they are marked in the
Markdown table.
