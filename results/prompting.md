# Prompting variants (App. C.4; MATI-Full)

Five open-source models with text-only demonstrations (3-shot, 5-shot), zero-shot chain-of-thought (CoT) and 5-shot CoT, next to their zero-shot results from Table 2. Demonstrations are text-only worked examples taken from other MATI-Full episodes; those episodes are not scored in the run that uses them, so 3-shot runs score 8,821 episodes and 5-shot runs 8,819. Qwen3-VL-8B lost 48 (5-shot), 9 (CoT) and 47 (5-shot CoT) requests to runtime failures; these are not in the denominators. The paper does not print these numbers (App. C.4 refers to the repository); the table shows the exact values rounded half-up to one decimal, and `prompting.csv` has four decimals.

| Model | Setting | Episodes | rF1 | nF1 | EM | MiF1 | P | rHA | nHA | rRI | nRI | rTR | nTR |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| InternVL3.5-8B | zero-shot | 8,824 | 49.0 | 23.6 | 1.5 | 48.7 | 100.0 | 28.8 | 7.1 | 76.9 | 4.4 | 29.8 | 10.2 |
| InternVL3.5-8B | 3-shot | 8,821 | 43.4 | 12.2 | 0.3 | 43.3 | 100.0 | 27.5 | 1.4 | 73.0 | 4.2 | 27.1 | 1.2 |
| InternVL3.5-8B | 5-shot | 8,819 | 42.6 | 16.2 | 0.2 | 42.5 | 100.0 | 23.2 | −0.3 | 73.1 | 4.2 | 24.8 | 1.2 |
| InternVL3.5-8B | CoT | 8,824 | 46.4 | 21.1 | 0.7 | 46.7 | 100.0 | 25.9 | 6.5 | 73.9 | 4.3 | 28.4 | 8.4 |
| InternVL3.5-8B | 5-shot CoT | 8,819 | 43.8 | 15.2 | 0.3 | 43.8 | 100.0 | 25.8 | 0.3 | 74.7 | 4.2 | 25.3 | 1.3 |
| Qwen3-VL-8B | zero-shot | 8,824 | 48.1 | 18.6 | 0.6 | 41.5 | 97.1 | 38.1 | 13.7 | 73.3 | 4.2 | 36.9 | 15.1 |
| Qwen3-VL-8B | 3-shot | 8,821 | 44.5 | 12.9 | 0.2 | 44.5 | 100.0 | 32.7 | 4.1 | 72.9 | 4.2 | 26.5 | 3.1 |
| Qwen3-VL-8B | 5-shot | 8,771 | 48.4 | 19.2 | 0.4 | 48.7 | 100.0 | 30.3 | 2.9 | 82.3 | 4.7 | 25.6 | 1.6 |
| Qwen3-VL-8B | CoT | 8,815 | 50.0 | 25.8 | 1.1 | 49.1 | 91.0 | 37.9 | 18.8 | 70.0 | 4.1 | 38.4 | 20.2 |
| Qwen3-VL-8B | 5-shot CoT | 8,772 | 44.0 | 16.2 | 0.4 | 43.8 | 98.8 | 28.8 | 4.6 | 72.7 | 4.0 | 26.2 | 2.3 |
| Molmo2-8B | zero-shot | 8,824 | 46.7 | 22.7 | 0.8 | 46.8 | 100.0 | 28.9 | 9.1 | 73.6 | 4.2 | 27.5 | 8.1 |
| Molmo2-8B | 3-shot | 8,821 | 44.0 | 15.2 | 0.5 | 43.8 | 100.0 | 29.2 | 3.7 | 73.4 | 4.1 | 26.3 | 2.6 |
| Molmo2-8B | 5-shot | 8,819 | 46.6 | 20.8 | 1.1 | 46.8 | 100.0 | 25.2 | 1.8 | 79.4 | 5.4 | 25.0 | 1.4 |
| Molmo2-8B | CoT | 8,824 | 44.0 | 20.9 | 0.5 | 44.4 | 100.0 | 25.3 | 6.9 | 71.4 | 4.1 | 22.2 | 4.6 |
| Molmo2-8B | 5-shot CoT | 8,819 | 43.7 | 17.7 | 0.3 | 43.8 | 100.0 | 24.7 | 1.6 | 74.4 | 4.6 | 24.9 | 1.4 |
| Gemma3-12B | zero-shot | 8,824 | 45.9 | 17.4 | 1.0 | 44.7 | 99.6 | 29.1 | 5.1 | 75.7 | 5.0 | 29.8 | 5.5 |
| Gemma3-12B | 3-shot | 8,821 | 44.0 | 14.8 | 0.4 | 43.8 | 99.9 | 27.0 | 0.3 | 76.3 | 5.8 | 25.1 | 1.3 |
| Gemma3-12B | 5-shot | 8,819 | 46.8 | 20.4 | 1.5 | 46.8 | 99.8 | 24.7 | −0.0 | 81.6 | 6.1 | 25.2 | 1.7 |
| Gemma3-12B | CoT | 8,824 | 44.6 | 19.2 | 0.6 | 44.4 | 99.9 | 24.6 | 5.0 | 73.1 | 4.3 | 27.1 | 4.0 |
| Gemma3-12B | 5-shot CoT | 8,819 | 43.8 | 17.1 | 0.7 | 43.7 | 100.0 | 24.4 | 0.3 | 76.0 | 5.3 | 24.8 | 1.1 |
| LLaVA-OV-1.5-8B | zero-shot | 8,824 | 44.8 | 17.2 | 0.2 | 45.3 | 100.0 | 25.0 | 2.6 | 73.6 | 4.3 | 23.6 | 3.0 |
| LLaVA-OV-1.5-8B | 3-shot | 8,821 | 43.5 | 13.0 | 0.1 | 43.3 | 100.0 | 28.5 | 0.9 | 72.9 | 4.2 | 25.8 | 2.4 |
| LLaVA-OV-1.5-8B | 5-shot | 8,819 | 43.7 | 16.7 | 0.4 | 43.6 | 100.0 | 24.3 | 0.1 | 73.8 | 4.3 | 24.9 | 1.7 |
| LLaVA-OV-1.5-8B | CoT | 8,824 | 44.3 | 20.5 | 0.1 | 44.7 | 99.9 | 15.3 | 1.2 | 73.9 | 4.2 | 19.5 | 2.1 |
| LLaVA-OV-1.5-8B | 5-shot CoT | 8,819 | 43.2 | 16.5 | 0.5 | 43.2 | 100.0 | 24.1 | 0.4 | 73.3 | 4.2 | 25.0 | 1.5 |
