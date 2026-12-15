# Post-training (App. C.4; MATI-Full test split)

InternVL3.5-8B on the 1,742-episode test split of `splits/posttraining/` (6,164 / 918 / 1,742 train / validation / test; episodes that share a world signature or an image file are kept in the same partition). LoRA SFT is trained on the train split; GRPO continues from the SFT checkpoint. The paper quotes the nF1 of the first two rows (21.8% to 53.2%); other cells are the exact values rounded half-up to one decimal. Four-decimal values are in `posttraining.csv`.

| Model | Training | nF1 | rF1 | EM | MiF1 | P | rHA | nHA | rRI | nRI | rTR | nTR |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| InternVL3.5-8B | Zero-shot | 21.8 | 47.3 | 1.1 | 47.2 | 100.0 | 26.8 | 5.7 | 77.4 | 5.0 | 24.2 | 3.8 |
| InternVL3.5-8B | LoRA SFT | 53.2 | 68.9 | 26.9 | 68.9 | 100.0 | 44.7 | 29.0 | 100.0 | 7.8 | 42.7 | 26.6 |
| InternVL3.5-8B | LoRA SFT + GRPO | 53.1 | 68.9 | 26.6 | 68.9 | 100.0 | 44.5 | 28.7 | 100.0 | 7.8 | 42.9 | 26.6 |
