# Table 4: label-revealed ablation (MATI-1K)

HA nF1 (%) for the standard pseudonymized input, the input with each support case's gold leaf appended to its text, and the input without images. The last row is the TR nF1 without images quoted in App. A.2. Values are the paper's; four-decimal values are in `table4_label_revealed.csv`.

| Input | Qwen3-VL-8B | Molmo2-8B | Gemma3-12B |
|:--|--:|--:|--:|
| Pseudonymized (standard) | 12.2 | 7.9 | 4.5 |
| Support labels revealed | 95.5 | 91.7 | 85.4 |
| Text only (no images) | 2.0 | −0.3 | 0.4 |
| Text only (no images), TR nF1 | 1.6 | 3.5 | −1.5 |
