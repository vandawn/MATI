<div align="center">
  <img src="assets/mati-banner.svg" width="100%" alt="MATI benchmark banner">

  <p>
    <strong>A benchmark for structured, multi-stage reasoning in vision-language models.</strong>
  </p>

  <p>
    <a href="#the-mati-task">Task</a> •
    <a href="#dataset">Dataset</a> •
    <a href="#evaluation">Evaluation</a> •
    <a href="#selected-zero-shot-results">Results</a> •
    <a href="#code">Code</a> •
    <a href="#citation">Citation</a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Episodes-8%2C824-2563eb" alt="8,824 episodes">
    <img src="https://img.shields.io/badge/Domains-11-0f766e" alt="11 domains">
    <img src="https://img.shields.io/badge/Stages-HA%20%E2%86%92%20RI%20%E2%86%92%20TR-6d28d9" alt="HA to RI to TR">
    <img src="https://img.shields.io/badge/Output-Set--valued-334155" alt="Set-valued output">
    <img src="https://img.shields.io/badge/MATI--1K-Available-16a34a" alt="MATI-1K available">
  </p>
</div>

## Overview

**MATI** (**M**ultimodal **A**bduction-to-**T**ransfer through **I**nduction) evaluates whether a vision-language model can complete a dependent reasoning chain instead of solving isolated perception or logic tasks.

Each episode provides a localized ontology, multimodal support cases, a held-out query, and a mixed candidate pool. The model must recover an **unknown-size set of hypotheses** spanning three sequential stages:

1. abduce the hidden categories of the support cases;
2. induce the rules shared by those categories; and
3. transfer the induced rules to resolve the query.

Entity names are structurally pseudonymized to reduce taxonomy memorization and surface-form shortcuts. Because an error at one stage can propagate to later stages, MATI reports both end-to-end performance and stage-level diagnostics.

<p align="center">
  <img src="assets/task-overview.png" width="100%" alt="An illustrative MATI episode showing hypothesis abduction, rule induction, and transfer reasoning">
</p>

## The MATI task

| Stage | Input and context | Required inference |
|:--|:--|:--|
| **HA — Hypothesis Abduction** | Support images, visible text, and a local ontology | Select all hidden categories that explain the support cases |
| **RI — Rule Induction** | The abduced support hypotheses and local schema | Recover the shared properties or relations |
| **TR — Transfer Reasoning** | The induced rules and a held-out multimodal query | Apply the shared rule to identify the query hypothesis |

The three stage-specific candidate pools are merged, deduplicated, shuffled, and re-indexed into one set-valued prediction problem. A model therefore cannot rely on candidate position or assume the size of the gold set.

### What MATI is designed to test

- **Cascading reasoning:** HA errors can distort RI and subsequently misguide TR.
- **Grounded abstraction:** models must connect visual and textual evidence to a localized ontology.
- **Systematic transfer:** an induced rule must be applied to a novel query rather than copied from a support case.
- **Set calibration:** models must avoid both over-selection and under-selection.
- **Search-space robustness:** evaluation controls for candidate count and gold-set density.

## Dataset

MATI contains **8,824 episodes from 11 fine-grained domains**. Every episode includes image input, visible textual facts, support and query cases, a local world model, and a variable-cardinality candidate space.

### At a glance

| Statistic | MATI-Full | MATI-1K |
|:--|--:|--:|
| Combined episodes | **8,824** | **1,000** |
| Domains | 11 | 11 |
| Difficulty split (easy / medium / hard) | 2,944 / 2,966 / 2,914 | 327 / 356 / 317 |
| Episodes requiring images | 8,824 (100%) | 1,000 (100%) |
| Total image references | 20,456 | 2,348 |
| Unique image paths | 18,767 | 2,320 |
| Avg. image references per episode | 2.32 | 2.35 |
| Avg. visible text facts per episode | 5.64 | 5.70 |
| Avg. support cases per episode | 1.32 | 1.35 |
| Avg. ontology leaves | 8.23 | 7.75 |
| Avg. candidate hypotheses | 19.76 | 19.08 |
| Avg. gold hypotheses | 4.15 | 4.19 |
| Avg. candidate-to-gold ratio | 4.82 | 4.59 |

**MATI-1K** is a stratified, cost-controlled subset for hosted/API model evaluation. It retains all 11 domains and closely matches the structural profile of MATI-Full.

### MATI-1K files

The repository provides the primary combined-task view as a minimal, complete annotation package:

| File | Records | Contents |
|:--|--:|:--|
| [`model_inputs.jsonl`](data/MATI-1K/model_inputs.jsonl) | 1,000 | Evaluation-time instructions, local world models, support/query cases, relative image references, candidates, and prediction schema |
| [`labels.jsonl`](data/MATI-1K/labels.jsonl) | 1,000 | Gold option labels, indices, hypotheses, candidate metadata, and answer JSON |

The files are paired by `sample_id`. Stage-specific views, supervised duplicates, generated reports, and internal ID lists are intentionally omitted from this compact release because they are not required to evaluate the primary combined task.

<p align="center">
  <img src="assets/domain-distribution.png" width="82%" alt="Domain distribution of the MATI-Full dataset">
</p>

<details>
<summary><strong>Domain distribution</strong></summary>

| Domain | MATI-Full episodes | Share | MATI-1K episodes |
|:--|--:|--:|--:|
| Aircraft | 84 | 0.95% | 27 |
| Butterfly | 216 | 2.45% | 39 |
| Cars1000 | 2,034 | 23.05% | 200 |
| CompCars | 1,584 | 17.95% | 160 |
| CUB | 888 | 10.06% | 99 |
| Dog | 154 | 1.75% | 34 |
| Fashion | 72 | 0.82% | 26 |
| Fish | 320 | 3.63% | 48 |
| LeafSnap | 840 | 9.52% | 94 |
| NABirds | 1,480 | 16.77% | 151 |
| PlantNet300K | 1,152 | 13.06% | 122 |
| **Total** | **8,824** | **100%** | **1,000** |

</details>

### Construction pipeline

The curation pipeline normalizes heterogeneous source datasets into **Episode-Ready Local Ontology Units (ERLOUs)**, samples diverse support/query instances, removes lexical shortcuts, builds a stage-mixed hypothesis space, and serializes model-ready records with diagnostic task views.

<p align="center">
  <img src="assets/dataset-construction.png" width="100%" alt="MATI dataset construction pipeline">
</p>

### Diagnostic task views

| Task view | MATI-Full | MATI-1K |
|:--|--:|--:|
| Combined episode-level task | 8,824 | 1,000 |
| Hypothesis Abduction (HA) | 10,942 | 1,219 |
| Rule Induction (RI) | 8,824 | 1,000 |
| Transfer Reasoning (TR) | 8,824 | 1,000 |

The combined task is the primary benchmark. HA, RI, and TR views are derived from the same episodes to localize where a reasoning trajectory fails.

## Evaluation

MATI evaluates exact set recovery, partial overlap, chance-corrected selection quality, and output-format compliance.

| Metric | Purpose |
|:--|:--|
| **Set Exact Match (EM)** | Strict success: the predicted and gold hypothesis sets must match exactly |
| **Raw F1 (rF1)** | Episode-level overlap between predicted and gold sets |
| **Micro-F1 (MiF1)** | Global overlap aggregated across all predictions |
| **Chance-normalized F1 (nF1)** | Above-chance selection quality after accounting for candidate and target-set sizes |
| **Parse Success (P)** | Compliance with the required structured output format |

For an episode with candidate count $C_i$, gold-set size $g_i$, and predicted-set size $K_i$, MATI computes:

```math
\mathrm{F1}_{\mathrm{rand},i}
=
\frac{2 K_i g_i}{C_i (K_i + g_i)},
\qquad
\mathrm{nF1}_i
=
\frac{\mathrm{F1}_i - \mathrm{F1}_{\mathrm{rand},i}}
{1 - \mathrm{F1}_{\mathrm{rand},i}}.
```

This maps perfect selection to 1, chance-level selection to 0, and below-chance performance to negative values. Stage-wise scores are reported separately for HA, RI, and TR.

## Selected zero-shot results

The table below highlights representative results. MATI-Full is used for local open-source VLMs; MATI-1K supports cost-controlled comparisons with hosted models.

| Scope | Model | rF1 (%) | nF1 (%) | EM (%) |
|:--|:--|--:|--:|--:|
| MATI-Full | Qwen3-VL-32B | **52.7** | **30.9** | 1.3 |
| MATI-Full | InternVL3.5-8B | 49.0 | 23.6 | **1.5** |
| MATI-1K | Gemini 3.5 Flash | **71.7** | **59.4** | 12.9 |
| MATI-1K | Claude Opus 4.7 | 71.1 | 57.1 | **13.4** |

The large gap between partial-overlap scores and exact match shows that current VLMs often recover pieces of the reasoning trace without completing the full HA → RI → TR chain.

## Code

The repository includes a compact, model-independent evaluation toolkit. Every
public utility uses only the Python standard library and repository-relative
defaults.

| Utility | Purpose |
|:--|:--|
| [`evaluation/prepare_prompts.py`](evaluation/prepare_prompts.py) | Export model-ready prompts plus ordered, relative support/query image references |
| [`evaluation/evaluate.py`](evaluation/evaluate.py) | Compute EM, rF1, nF1, MiF1, and parse success from JSONL predictions |
| [`evaluation/aggregate_results.py`](evaluation/aggregate_results.py) | Combine multiple metric summaries into a CSV and Markdown leaderboard |
| [`scripts/validate_mati1k.py`](scripts/validate_mati1k.py) | Validate alignment, candidate/gold consistency, dataset statistics, paths, and privacy-sensitive patterns |

```bash
# Validate the release.
python scripts/validate_mati1k.py

# Export inference requests without embedding local filesystem paths.
python evaluation/prepare_prompts.py

# Score predictions.
python evaluation/evaluate.py \
  --predictions outputs/my-model/predictions.jsonl \
  --output outputs/my-model/metrics.json
```

See the [evaluation guide](evaluation/README.md) for the prediction format,
optional local image checks, and result aggregation. Model-specific adapters,
cluster scheduler files, checkpoints, credentials, and local cache settings are
intentionally excluded from this portable release.

### Source-image policy

The repository contains MATI-authored model-ready records and annotations. Third-party source images are **not redistributed** because they remain governed by the licenses, attribution requirements, and terms of use of their original datasets. Image references in `model_inputs.jsonl` are relative paths intended for a locally assembled image directory.

## Citation

If MATI is useful in your research, please cite:

```bibtex
@misc{wang2026mati,
  title  = {Decoupling Search-Space Bias in Multimodal Abduction-to-Transfer},
  author = {Wang, Ruofan and Huang, Zijian and Zheng, Xianda and Cheng, Jian
            and Su, Yuchen and Wang, Qiqi and Amor, Robert and Zhao, Kaiqi
            and Chiang, Meng-Fen},
  year   = {2026},
  note   = {Preprint}
}
```

Citation metadata will be updated when the paper is publicly available.

## Contact

For questions, release requests, or benchmark feedback, please [open an issue](https://github.com/vandawn/MATI/issues).
