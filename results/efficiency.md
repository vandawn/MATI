# Inference efficiency (App. D.1)

Accuracy columns are those of Table 2. Exact values, the number of timed episodes and the timed seconds are in
`efficiency_open_models.csv` and `efficiency_api_models.csv`.

**Open-source models, MATI-Full (8,824 episodes).** Time per episode is the inference time divided by the episodes
generated, excluding model loading, on one NVIDIA A100-SXM4-80GB GPU. GPU-h is the time of one MATI-Full
run (s/Ep. × 8,824 / 3,600).

| Model | rF1 | nF1 | s/Ep. | Ep./min | GPU-h |
|:--|--:|--:|--:|--:|--:|
| Qwen3-VL-32B | 52.7 | 30.9 | 47.26 | 1.27 | 115.84 |
| InternVL3.5-8B | 49.0 | 23.6 | 3.51 | 17.11 | 8.60 |
| Qwen3-VL-8B | 48.1 | 18.6 | 2.35 | 25.49 | 5.77 |
| Molmo2-8B | 46.7 | 22.7 | 1.98 | 30.34 | 4.85 |
| Gemma3-27B | 45.0 | 19.2 | 4.85 | 12.38 | 11.88 |
| LLaVA-OV-1.5-8B | 44.8 | 17.2 | 1.95 | 30.73 | 4.79 |
| Mistral-Small-3.2 | 44.8 | 18.4 | 2.25 | 26.72 | 5.50 |
| LLaVA-Next-Mistral-7B | 41.3 | 12.1 | 2.12 | 28.36 | 5.19 |

Gemma3-12B is not listed: it was run on a different machine and is not timed. Mistral-Small-3.2 was served with
vLLM; the other models with Hugging Face Transformers.

**Proprietary models, MATI-1K (1,000 episodes).** Time per episode is the end-to-end API time divided by the
episodes timed; requests were sent one at a time. Cost is the total API cost of one MATI-1K run, computed from the
token usage at each provider's list price at evaluation time.

| Model | rF1 | nF1 | s/Ep. | Ep./min | Cost (USD) |
|:--|--:|--:|--:|--:|--:|
| Gemini 3.5 Flash | 71.7 | 59.4 | 5.22 | 11.50 | 9.72 |
| Claude Opus 4.7 | 71.1 | 57.1 | 3.10 | 19.34 | 16.63 |
| GPT-5.5 | 69.8 | 54.8 | 12.10 | 4.96 | 25.67 |
| Gemini 3.1 Flash-Lite | 63.3 | 45.5 | 4.78 | 12.56 | 1.23 |
| Qwen3.6-Plus | 58.9 | 39.3 | 3.97 | 15.10 | 1.30 |
| Qwen3.6-Flash | 55.8 | 34.6 | 3.08 | 19.51 | 0.68 |
| GPT-5.4 mini | 46.1 | 21.1 | 1.43 | 41.90 | 1.91 |
| Claude Haiku 4.5 | 45.6 | 20.7 | 3.13 | 19.16 | 3.00 |

GPT-5.5: 28 episodes that reached the output limit were rerun with a 2,048-token limit.

**Token usage (MATI-1K, final prediction files).** Totals reported by each API.

| Model | Input tokens | Output tokens | Reasoning tokens | Cached input tokens |
|:--|--:|--:|--:|--:|
| Gemini 3.5 Flash | 3,778,758 | 81,785 | 362,466 | 7,993 |
| Claude Opus 4.7 | 3,002,787 | 64,696 | 0 | 0 |
| GPT-5.5 | 2,298,362 | 424,700 | 381,701 | 0 |
| Gemini 3.1 Flash-Lite | 3,778,758 | 48,918 | 138,030 | n/a |
| Qwen3.6-Plus | 2,219,400 | 61,758 | 0 | n/a |
| Qwen3.6-Flash | 2,219,400 | 80,536 | 0 | n/a |
| GPT-5.4 mini | 2,298,362 | 40,554 | 0 | 0 |
| Claude Haiku 4.5 | 2,683,204 | 63,157 | 0 | 0 |

Reasoning tokens: GPT-5.5 counts them inside its output tokens; Gemini reports them separately from the output
tokens. Qwen3.6 input tokens include 999,800 image tokens.

**Figure** `efficiency_tradeoff.png` / `.pdf`: (a) open-source models, nF1 against seconds per episode;
(b) proprietary models, nF1 against API cost per run (both x axes log scale). Pareto front: a model is dominated if
another model is at least as fast (a) or as cheap (b) and at least as accurate, and strictly better in one of the
two; two x values within 5% of each other count as equal. Front models are filled and joined by a dashed line:
Molmo2-8B, InternVL3.5-8B and Qwen3-VL-32B in (a); Qwen3.6-Flash, Gemini 3.1 Flash-Lite and Gemini 3.5 Flash in (b).
