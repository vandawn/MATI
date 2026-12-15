# Results

Every number here was computed from the released predictions (`predictions/`) or, for the experiments whose outputs
are not released, from the run outputs of the paper.

**File formats**
- **CSV:** the exact values, to four decimals. Where the paper prints a value, it is in a separate column.
- **Markdown:** the table as laid out in the paper, with the paper's one-decimal values.
- **Rounding:** values are in percent, rounded half-up from the exact value.

| File | Paper | Contents |
|---|---|---|
| `table2_zero_shot.csv` / `.md` | Table 2 | All 22 zero-shot runs (9 open-source on MATI-Full; 8 API and 5 open-source on MATI-1K), 11 metrics, with 95% CIs |
| `table2_ci.csv` | Table 2 | Point estimates and 95% intervals (domain-stratified ERLOU-cluster bootstrap, B = 10,000, seed 42) |
| `by_domain.csv` / `.md` | Fig. 7 | Table 2 metrics per domain (`evaluate.py --by domain`) |
| `by_difficulty.csv` / `.md` | Sec. 6 | Table 2 metrics per difficulty bin (`evaluate.py --by difficulty`) |
| `table3_modality.csv` / `.md` | Table 3 | Modality ablation (Full / Image / Text), mean of four 8B open-source models on MATI-Full |
| `table3_modality_detail.csv` | Table 3 | Per-model and per-domain values behind Table 3 |
| `candidate_buckets.csv` / `.md` | Sec. 6.3, Fig. 6 | rF1, F1_rand and nF1 by number of candidates; 8-model (as in the paper) and 9-model means |
| `candidate_buckets_per_model.csv` | Sec. 6.3 | Per-model values per bucket |
| `table4_label_revealed.csv` / `.md` | Table 4, App. A.2 | HA nF1 with support labels revealed and without images |
| `table7_stage_dependence.csv` / `.md` | Table 7, App. C.1 | Label intervention and sequential propagation |
| `rule_selection.csv` / `.md` | Sec. 6.2, App. C.2 | Stated vs visible-trait rule selection, two-rule pools, Spearman correlations (13 models, MATI-1K) |
| `rule_selection_per_model.csv` | App. C.2 | Per-model counts and rates |
| `support_split.csv` / `.md` | App. C.3 | Single- vs multi-support episodes |
| `prompting.csv` / `.md` | App. C.4 | 3-shot, 5-shot, CoT and 5-shot CoT for five open-source models on MATI-Full |
| `posttraining.csv` / `.md` | App. C.4 | InternVL3.5-8B zero-shot, LoRA SFT and SFT + GRPO on the post-training test split |
| `efficiency_open_models.csv` | App. D.1 | Seconds per episode, episodes per minute and GPU-hours of the open-source models (one A100-80GB) |
| `efficiency_api_models.csv` | App. D.1 | Seconds per episode, episodes per minute, cost and token usage (input, output, reasoning, cached) of the API models |
| `efficiency.md` | App. D.1 | Both efficiency tables and the token usage |
| `efficiency_tradeoff.png` / `.pdf` | App. D.1 | nF1 against seconds per episode (open-source) and against API cost (proprietary); Pareto-front models filled and joined |

## Notes

**Table 2 boundary cells.** Three exact values lie exactly on a rounding boundary (x.x5); the paper's value is
rounded down there. The cells are marked † in `table2_zero_shot.md`.

**Candidate buckets.** The numbers of Sec. 6.3 use 8 models: the MATI-Full models of Table 2 without Gemma3-12B.
The 9-model values are given as well.

**Prompting**
- Demonstration episodes are excluded from scoring, so 3-shot runs score 8,821 episodes and 5-shot runs 8,819.
- Qwen3-VL-8B lost some requests to runtime failures: 48 (5-shot), 9 (CoT) and 47 (5-shot CoT). These are not in
  the denominators.
- The prediction files of these runs are not in `predictions/`.

**Post-training**
- Model: InternVL3.5-8B.
- The split is in `splits/posttraining/`.
- The prediction files are not in `predictions/`.

**Efficiency**
- **Open-source models:** time is inference time without model loading. Gemma3-12B is not timed.
- **API models:** time is the end-to-end API time per episode.
- **API cost** is the cost of one MATI-1K run at each provider's list price at evaluation time.
- **Pareto front:** a model is dominated if another is at least as fast (open-source) or as cheap (API) and at least
  as accurate, and strictly better in one of the two. Two x values within 5% of each other count as equal.

**Reproducing**
- `evaluation/evaluate.py`, `evaluation/bootstrap_ci.py` and `evaluation/rule_selection.py` reproduce Table 2, the
  CIs, the breakdowns and the rule-selection numbers from `predictions/`. See `evaluation/README.md`.
- The other tables were compiled from the paper's run outputs with the same scoring code.
