# Table 3: modality ablation (MATI-Full)

rF1/nF1 in percent, simple mean of four open-source models (InternVL3.5-8B, LLaVA-OV-1.5-8B, Molmo2-8B, Qwen3-VL-8B). Full = images and case text; Image = images without case-level text; Text = case text without images. The last two columns name the best setting for rF1 and for nF1. Values are the paper's; four-decimal values are in `table3_modality.csv`, and per-model and per-domain values in `table3_modality_detail.csv`.

| Axis / scope | Full | Image | Text | Best rF1 | Best nF1 |
|:--|--:|--:|--:|--:|--:|
| Overall | 47.2/20.5 | 46.9/17.6 | 43.3/12.3 | Full | Full |
| HA | 30.2/8.1 | 35.4/10.6 | 25.0/0.0 | Image | Image |
| RI | 74.3/4.2 | 68.8/3.8 | 74.4/4.4 | Text | Text |
| TR | 29.5/9.1 | 34.4/12.0 | 23.9/0.2 | Image | Image |
| ≤ 10 cand. | 57.7/11.7 | 59.3/9.3 | 54.4/0.2 | Image | Full |
| 11–15 cand. | 46.0/20.5 | 46.6/18.8 | 42.1/14.0 | Image | Full |
| 16–25 cand. | 41.6/27.1 | 41.2/24.2 | 36.7/19.3 | Full | Full |
| ≥ 26 cand. | 36.2/28.9 | 32.8/24.2 | 32.5/24.0 | Full | Full |
| Domain winners | 4/7 | 6/2 | 1/2 | Image | Full |
| Model winners | 2/3 | 2/1 | 0/0 | Tie | Full |

Domain winners and model winners count, over the 11 domains and the 4 models, the setting with the highest score (rF1/nF1).
