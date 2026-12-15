# Results by difficulty

The paper does not print these numbers. Values below are the exact results rounded half-up to one decimal; four-decimal values and all eleven metrics are in `by_difficulty.csv`. Produced with `evaluation/evaluate.py --by difficulty` on the released predictions. "Mean" is the simple mean of the model values in the panel.

**MATI-Full, open-source VLMs: nF1**

| Model | easy | medium | hard |
|:--|--:|--:|--:|
| Qwen3-VL-32B | 21.7 | 34.2 | 36.8 |
| InternVL3.5-8B | 11.2 | 27.7 | 32.0 |
| Qwen3-VL-8B | 7.0 | 24.4 | 24.3 |
| Molmo2-8B | 12.9 | 26.2 | 29.1 |
| Gemma3-12B | 7.7 | 20.6 | 24.1 |
| Gemma3-27B | 11.3 | 21.5 | 24.9 |
| LLaVA-OV-1.5-8B | 2.3 | 20.4 | 29.1 |
| Mistral-Small-3.2 | 8.9 | 19.8 | 26.7 |
| LLaVA-Next-Mistral-7B | 3.3 | 14.4 | 18.5 |
| Mean of 9 models | 9.6 | 23.2 | 27.3 |

**MATI-Full, open-source VLMs: rF1**

| Model | easy | medium | hard |
|:--|--:|--:|--:|
| Qwen3-VL-32B | 60.7 | 53.2 | 44.2 |
| InternVL3.5-8B | 58.4 | 48.6 | 39.8 |
| Qwen3-VL-8B | 60.2 | 48.8 | 35.3 |
| Molmo2-8B | 56.6 | 46.3 | 37.0 |
| Gemma3-12B | 57.4 | 45.7 | 34.5 |
| Gemma3-27B | 56.2 | 44.4 | 34.4 |
| LLaVA-OV-1.5-8B | 55.3 | 42.8 | 36.5 |
| Mistral-Small-3.2 | 55.6 | 43.1 | 35.6 |
| LLaVA-Next-Mistral-7B | 55.6 | 40.1 | 28.0 |
| Mean of 9 models | 57.3 | 45.9 | 36.1 |

Episodes per group: easy 2944, medium 2966, hard 2914.

**MATI-1K, API VLMs: nF1**

| Model | easy | medium | hard |
|:--|--:|--:|--:|
| Gemini 3.5 Flash | 51.9 | 64.2 | 61.8 |
| Claude Opus 4.7 | 50.8 | 59.7 | 60.6 |
| GPT-5.5 | 47.0 | 58.0 | 59.4 |
| Gemini 3.1 Flash-Lite | 35.9 | 47.8 | 52.8 |
| Qwen3.6-Plus | 31.2 | 40.5 | 46.4 |
| Qwen3.6-Flash | 25.9 | 35.9 | 42.2 |
| GPT-5.4 mini | 13.5 | 21.9 | 28.0 |
| Claude Haiku 4.5 | 12.0 | 22.2 | 27.9 |
| Mean of 8 models | 33.5 | 43.8 | 47.4 |

**MATI-1K, API VLMs: rF1**

| Model | easy | medium | hard |
|:--|--:|--:|--:|
| Gemini 3.5 Flash | 75.4 | 73.3 | 66.1 |
| Claude Opus 4.7 | 76.2 | 71.4 | 65.4 |
| GPT-5.5 | 75.0 | 70.0 | 64.3 |
| Gemini 3.1 Flash-Lite | 68.5 | 62.7 | 58.5 |
| Qwen3.6-Plus | 66.3 | 57.4 | 52.8 |
| Qwen3.6-Flash | 63.7 | 54.2 | 49.3 |
| GPT-5.4 mini | 57.2 | 44.1 | 36.9 |
| Claude Haiku 4.5 | 55.6 | 44.3 | 36.7 |
| Mean of 8 models | 67.3 | 59.7 | 53.8 |

Episodes per group: easy 327, medium 356, hard 317.

**MATI-1K, open-source reference: nF1**

| Model | easy | medium | hard |
|:--|--:|--:|--:|
| InternVL3.5-8B | 13.3 | 27.9 | 31.6 |
| Qwen3-VL-8B | 10.3 | 22.8 | 24.7 |
| Molmo2-8B | 15.7 | 23.8 | 29.3 |
| Gemma3-12B | 4.3 | 19.5 | 26.5 |
| LLaVA-OV-1.5-8B | 5.1 | 19.7 | 28.0 |
| Mean of 5 models | 9.7 | 22.8 | 28.0 |

**MATI-1K, open-source reference: rF1**

| Model | easy | medium | hard |
|:--|--:|--:|--:|
| InternVL3.5-8B | 59.5 | 48.1 | 39.6 |
| Qwen3-VL-8B | 61.7 | 47.6 | 35.9 |
| Molmo2-8B | 57.9 | 44.5 | 37.4 |
| Gemma3-12B | 56.8 | 44.7 | 36.7 |
| LLaVA-OV-1.5-8B | 57.4 | 41.5 | 35.6 |
| Mean of 5 models | 58.7 | 45.3 | 37.1 |

Episodes per group: easy 327, medium 356, hard 317.
