# Human audit (App. A.3)

Two annotators independently audited 200 MATI-1K episodes (491 cases: every episode has one query case and one or
two support cases). For each case they answered two questions with `yes`, `no` or `unsure`:

- `uniquely_identifiable`: can the case's leaf be uniquely identified from its evidence within the local schema?
- `features_visible`: are the case's attributes visible in the image?

| File | Contents |
|---|---|
| `mati_audit_annotations.csv` | The annotations, one row per case and annotator (982 rows) |
| `compute_audit_stats.py` | Recomputes every number below (standard library only) |

## Columns of `mati_audit_annotations.csv`

| Column | Meaning |
|---|---|
| `episode_id`, `sample_id` | The episode in `data/MATI-1K/combined/` (the same ids as in MATI-Full) |
| `audit_index` | The episode's label in the annotation sheets (`ep_000` to `ep_199`) |
| `source_domain` | Domain of the episode |
| `case`, `case_role` | `S1`, `S2` (support) or `Q` (query) |
| `entity_name` | Pseudonymized entity name of the case, as in the episode record |
| `num_leaves` | Number of leaves in the episode's local schema |
| `annotator` | `A1` or `A2` (anonymized) |
| `uniquely_identifiable`, `features_visible` | `yes`, `no` or `unsure` |

**How the ids were matched.** The annotation sheets identified episodes only by `audit_index`. Each episode was
matched to the MATI records by its domain, the entity names of its support cases (in order), the entity name of its
query case and its number of leaves. Each of the 200 episodes matches exactly one record; `episode_id` and
`sample_id` come from that record. All 200 episodes are in MATI-1K.

**Sample.** Episodes per domain and difficulty (MATI-1K difficulty bins):

| Domain | Episodes | easy | medium | hard |
|:--|--:|--:|--:|--:|
| aircraft | 18 | 8 | 7 | 3 |
| butterfly | 18 | 0 | 17 | 1 |
| cars1000 | 19 | 3 | 11 | 5 |
| compcars | 19 | 4 | 4 | 11 |
| cub | 18 | 9 | 7 | 2 |
| dog | 18 | 0 | 6 | 12 |
| fashion | 18 | 6 | 12 | 0 |
| fish | 18 | 0 | 10 | 8 |
| leafsnap | 18 | 11 | 6 | 1 |
| nabirds | 18 | 1 | 7 | 10 |
| plantnet300k | 18 | 12 | 4 | 2 |
| **Total** | **200** | **54** | **91** | **55** |

## Numbers reported in the paper

```
python audit/compute_audit_stats.py
```

| Quantity | Definition | Value |
|---|---|---|
| Agreement | Share of case-level judgments on which the two annotators give the same label (`yes`/`no`/`unsure`), over both questions: 491 cases × 2 questions | 963 / 982 = **98.1%** |
| Cohen's κ | Cohen's κ over the same 982 paired judgments, three labels | **0.80** (0.7995) |
| Uniquely solvable episodes | An episode is flagged if either annotator marks `uniquely_identifiable` of any of its cases as `no` or `unsure`; share of episodes not flagged | 168 / 200 = **84.0%** (32 flagged) |
| Cases with visible attributes | Cases for which both annotators mark `features_visible` as `yes` | 483 / 491 = **98.4%** |
| Ranking stability | Spearman ρ between the nF1 (Eq. 9) of the 13 MATI-1K models of Table 2 on all 1,000 episodes and on the 968 episodes left after removing the 32 flagged ones | ρ = **1.00** (identical order) |

**Details**
- Agreement per question: `uniquely_identifiable` 479 / 491 = 97.6% (κ = 0.86); `features_visible` 484 / 491 =
  98.6% (κ = 0.22). The low κ of `features_visible` reflects how rarely `no` is used (9 of 982 judgments), not
  disagreement.
- Counting `features_visible` in the flag as well flags no additional episode (still 32).
- Flagged episodes by domain: CompCars 19 (all audited CompCars episodes), Butterfly 3, Fashion 3, Leafsnap 3,
  Cars1000 2, Fish 1, NABirds 1.
- Other counts of visible attributes, for reference: either annotator `yes` 490 / 491 = 99.8%; A1 alone 484 / 491 =
  98.6%; A2 alone 489 / 491 = 99.6%; all 982 judgments 973 / 982 = 99.1%. The paper uses the conservative count
  (both annotators).
- The ranking check uses `predictions/` and `evaluation/`; `--skip-ranking` leaves it out. `--json FILE` writes all
  numbers, including the confusion matrices and the per-model nF1, to a file.
