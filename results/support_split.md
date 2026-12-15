# Single- vs multi-support episodes (App. C.3)

Episodes with one support case versus two or more. Episode-level nF1 is computed per model on each subset and averaged over the Table 2 models (9 on MATI-Full, 13 on MATI-1K). The paper prints the episode-level nF1 and states that stage-wise HA and TR nF1 differ by at most 4.0 points between the subsets; the stage columns below are the exact values rounded to one decimal. Per-model values are in `support_split.csv`.

| Dataset | Support cases | nF1 | nHA | nRI | nTR |
|:--|:--|--:|--:|--:|--:|
| MATI-Full | single (6,016 episodes) | 18.6 | 8.5 | 0.0 | 7.8 |
| MATI-Full | multiple (2,808 episodes) | 23.0 | 7.7 | 13.5 | 8.3 |
| MATI-1K | single (652 episodes) | 31.2 | 25.8 | 0.0 | 24.3 |
| MATI-1K | multiple (348 episodes) | 37.4 | 27.3 | 19.2 | 28.3 |
