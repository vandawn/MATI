# Candidate-space scaling (Sec. 6.3, Fig. 6)

MATI-Full episodes are split by their number of candidate hypotheses C (the same buckets as Table 3). Each model's episode-level rF1, random-selection F1 (F1_rand of Eq. 8, with the model's own prediction-set size K) and nF1 (Eq. 9) are averaged within a bucket, then averaged over models.

The numbers in Sec. 6.3 use 8 models: the Table 2 MATI-Full models without Gemma3-12B. The 9-model values are given for completeness. Values the paper prints are shown as printed; the other cells are the exact values rounded to one decimal. Per-model values are in `candidate_buckets_per_model.csv`.

| Models | Bucket | Episodes | rF1 | F1_rand | nF1 |
|:--|:--|--:|--:|--:|--:|
| 8 models | ≤ 10 cand. | 3400 | 57.2 | 49.8 | 12.8 |
| 8 models | 11–15 cand. | 1412 | 45.6 | 31.9 | 19.7 |
| 8 models | 16–25 cand. | 1794 | 40.8 | 19.9 | 25.8 |
| 8 models | ≥ 26 cand. | 2218 | 35.4 | 10.2 | 27.9 |
| 9 models | ≤ 10 cand. | 3400 | 57.2 | 49.9 | 12.5 |
| 9 models | 11–15 cand. | 1412 | 45.6 | 32.1 | 19.5 |
| 9 models | 16–25 cand. | 1794 | 40.7 | 20.3 | 25.4 |
| 9 models | ≥ 26 cand. | 2218 | 35.2 | 10.4 | 27.5 |
