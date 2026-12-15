# Rule selection (Sec. 6.2, App. C.2; MATI-1K, 13 models)

Definitions (also in `evaluation/rule_selection.py`):

- A rule candidate is an RI candidate of the form "All/Every/Each G are/have/has/is P." or "Members of G tend to have P."; P is its property.
- A stated rule is a gold rule whose property P appears in a support case's text facts ("<entity> is P." or "<entity> has P."; group-membership facts are ignored). Every other gold rule is a visible-trait rule.
- Selection rate: selected rules of a type divided by all gold rules of that type, pooled over the episodes of one model. The paper reports the mean over the 13 models and the lowest and highest model.
- Two-rule pools: episodes with exactly two gold rules; share in which the model selected exactly one RI candidate.
- Spearman rho over the 13 models, average ranks for ties; HA and TR nF1 are the Table 2 values.

| Quantity | Value (%) | Exact |
|:--|--:|--:|
| Stated rules selected, mean over models | 96.7 | 96.7462 |
| Stated rules selected, lowest model | 83.6 | 83.6000 |
| Stated rules selected, highest model | 99.5 | 99.5000 |
| Visible-trait rules selected, mean over models | 12.1 | 12.0501 |
| Visible-trait rules selected, lowest model | 3.0 | 2.9691 |
| Visible-trait rules selected, highest model | 22.1 | 22.0903 |
| All gold rules selected, mean over models | 58.0 | 58.0306 |
| Two-rule pools where exactly one rule is chosen, mean over models | 88.7 | 88.6899 |
| Spearman rho, visible-trait selection rate vs HA nF1 (13 models) | 0.39 | 0.3901 |
| Spearman rho, HA nF1 vs TR nF1 (13 models) | 0.95 | 0.9451 |

The "Value" column holds the numbers printed in the paper. Per-model values are in `rule_selection_per_model.csv`; `evaluation/rule_selection.py` reproduces them from `evaluate.py --per-episode` output.
