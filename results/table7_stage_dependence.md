# Table 7: stage dependence (MATI-1K)

Change in nF1 (points) when information is passed forward, for the three open-source models of App. C.1. (a) Label Intervention: the support labels are given correctly or wrongly, compared with the same prompt without labels. (b) Sequential Propagation: the model's own HA answers (then RI answers) are passed to the later calls, compared with calls without them, split by whether the model's HA answer was fully correct. The RI column is the largest absolute RI change over (a) and (b); the paper gives it as an upper bound. Values are the paper's; four-decimal values, the group sizes, and the other numbers of App. C.1 are in `table7_stage_dependence.csv`.

| Model | (a) TR correct | (a) TR wrong | (b) TR HA correct | (b) TR HA wrong | RI |Δ| |
|:--|--:|--:|--:|--:|--:|
| Qwen3-VL-8B | +27.1 | −21.7 | +7.9 | −8.3 | ≤ 0.2 |
| Molmo2-8B | +28.0 | −23.5 | +6.6 | −11.6 | ≤ 0.5 |
| Gemma3-12B | +10.9 | −4.6 | +6.2 | −7.2 | ≤ 0.8 |
