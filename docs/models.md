# Models and run settings

This page lists the exact model versions and settings behind the zero-shot results (Table 2 and
`results/`).

## Prompt

All models received the same prompt, built by `evaluation/mati_eval.py` (`build_prompt`). The `prompt` field of
`data/*/combined/model_inputs.jsonl` holds exactly this prompt. `evaluation/prepare_prompts.py` exports it together
with the images in order.

- **Open-source models:** each model's chat template was used, with the images placed before the prompt text.
- **API models:** for each image, a short text marker (`image_markers` in the export) was sent just before that image,
  followed by the prompt.
- **Images:** no file name or path was shown to any model.

## Open-source models

| Model (paper name) | Hugging Face repository | Revision |
|---|---|---|
| Qwen3-VL-32B | `Qwen/Qwen3-VL-32B-Instruct` | main branch, downloaded 2026-05-06 and 2026-05-13; file hashes in `model_blob_hashes.csv` |
| InternVL3.5-8B | `OpenGVLab/InternVL3_5-8B` | `9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79` |
| Qwen3-VL-8B | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Molmo2-8B | `allenai/Molmo2-8B` | `e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b` |
| Gemma3-12B | `google/gemma-3-12b-it` | `96b6f1eccf38110c56df3a15bffe176da04bfd80` |
| Gemma3-27B | `google/gemma-3-27b-it` | main branch, downloaded 2026-05-14; file hashes in `model_blob_hashes.csv` |
| LLaVA-OV-1.5-8B | `lmms-lab/LLaVA-OneVision-1.5-8B-Instruct` | `e137910552d616eb0f7305147ca054311a90c542` |
| Mistral-Small-3.2 | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | main branch, downloaded 2026-05-13; file hashes in `model_blob_hashes.csv` |
| LLaVA-Next-Mistral-7B | `llava-hf/llava-v1.6-mistral-7b-hf` | main branch, downloaded 2026-05-13; file hashes in `model_blob_hashes.csv` |

**Revisions**
- Commit hashes are those of the Hugging Face snapshots that the runs loaded.
- For the four models listed as "main branch", `model_blob_hashes.csv` lists the hash of every file that was
  downloaded, with the download date:
  - the SHA-256 of each large (LFS) file, such as the weight shards;
  - the git blob SHA-1 of each small file, such as configs and tokenizers.
- Each file's hash identifies it on the Hub, so these hashes pin the weights that were used.

**Settings (all open-source models)**

| Setting | Value |
|---|---|
| Precision | bfloat16, no quantization |
| Decoding | greedy (`do_sample=False`); Mistral-Small-3.2 was served with vLLM 0.11.2 and called with temperature 0 |
| Output limit | 256 new tokens |
| Image size | longest side resized to at most 1,344 px |
| InternVL3.5-8B | 448 px tiles, at most 6 tiles |
| Attention | PyTorch SDPA; eager for InternVL3.5-8B and Gemma3-27B |
| Library | Hugging Face Transformers, except Mistral-Small-3.2 (vLLM) |
| Hardware | one NVIDIA A100-SXM4-80GB GPU per run |

- **MATI-Full runs:** May 2026.
- **MATI-1K reruns of the five reference models:** same runner, settings and GPU type.

## API models

| Model (paper name) | API model string | Snapshot reported by the API | Provider API |
|---|---|---|---|
| Gemini 3.5 Flash | `gemini-3.5-flash` | `gemini-3.5-flash` | Gemini API (`v1beta`, `generateContent`) |
| Claude Opus 4.7 | `claude-opus-4-7` | `claude-opus-4-7` | Anthropic Messages API (`2023-06-01`) |
| GPT-5.5 | `gpt-5.5` | `gpt-5.5-2026-04-23` | OpenAI Responses API |
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite` | `gemini-3.1-flash-lite` | Gemini API (`v1beta`, `generateContent`) |
| Qwen3.6-Plus | `qwen3.6-plus` | `qwen3.6-plus` | DashScope (international), OpenAI-compatible chat completions |
| Qwen3.6-Flash | `qwen3.6-flash` | `qwen3.6-flash` | DashScope (international), OpenAI-compatible chat completions |
| GPT-5.4 mini | `gpt-5.4-mini` | `gpt-5.4-mini-2026-03-17` | OpenAI Responses API |
| Claude Haiku 4.5 | `claude-haiku-4-5-20251001` | `claude-haiku-4-5-20251001` | Anthropic Messages API (`2023-06-01`) |

- **Call dates:** 2026-05-27/28.
- **Requests:** sent one at a time.
- **Images:** JPEG, quality 85, longest side at most 1,024 px.
- **Data:** each model ran on all 1,000 MATI-1K episodes.

**Per-model settings**

Every API model received the same task content (prompt, images, output schema). Each row shows the three kinds of
setting that were changed from the provider's defaults:
- temperature;
- JSON output mode;
- reasoning setting.

It also shows the output limit. Every other setting was left at the provider's default.

| Model | Temperature | JSON output mode | Output limit | Reasoning setting |
|---|---|---|---|---|
| Gemini 3.5 Flash | not set (provider default) | yes: `responseMimeType: application/json` | not set (provider default; note 2) | `thinkingLevel: low` |
| Gemini 3.1 Flash-Lite | not set (provider default) | yes: `responseMimeType: application/json` | not set (provider default; note 2) | `thinkingLevel: low` |
| Claude Opus 4.7 | not set (provider default) | no (the API has none; the prompt asks for JSON) | 256 tokens | not set (provider default) |
| Claude Haiku 4.5 | 0 | no (the API has none; the prompt asks for JSON) | 256 tokens | not set (provider default) |
| GPT-5.5 | not set (provider default; reasoning model) | yes: `text.format: json_object` | 1,024 tokens; 28 episodes rerun with 2,048 (note 1) | `reasoning.effort: low` |
| GPT-5.4 mini | 0 (top-p was also sent, as 1, the API default) | yes: `text.format: json_object` | 256 tokens | not set (provider default) |
| Qwen3.6-Plus | not set (provider default) | yes: `response_format: json_object` | 256 tokens | `enable_thinking: false` |
| Qwen3.6-Flash | not set (provider default) | yes: `response_format: json_object` | 256 tokens | `enable_thinking: false` |

**Notes**

1. **GPT-5.5.** On the Responses API, reasoning tokens count toward the output limit. The limit was 1,024 tokens;
   28 episodes that reached the output limit were rerun with a 2,048-token limit. The released predictions and
   the token totals in `results/efficiency_api_models.csv` use the rerun answers for these 28 episodes.
2. **Gemini.** The requests set `thinkingLevel: low` and JSON output but no `maxOutputTokens`. 54 responses (Gemini
   3.5 Flash) and 24 (Gemini 3.1 Flash-Lite) ended with `MAX_TOKENS`; they were scored as returned.
3. **Sampling.** No model was sampled more than once per episode. Parse failures were not retried.

## Hardware and timing

- **Open-source models:** one NVIDIA A100-SXM4-80GB GPU per run.
  - Time per episode in `results/efficiency_open_models.csv` is the inference time divided by the episodes
    generated, excluding model loading.
  - Gemma3-12B was run on a different machine and is not timed.
- **API models:** the time is the end-to-end API time per episode, as described in `results/efficiency.md`.
