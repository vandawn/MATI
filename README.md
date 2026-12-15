<div align="center">
  <img src="assets/mati-banner.svg" width="100%" alt="MATI benchmark banner">

  <p>
    <strong>A benchmark for structured, multi-stage reasoning in vision-language models.</strong>
  </p>

  <p>
    <a href="#the-mati-task">Task</a> •
    <a href="#dataset">Dataset</a> •
    <a href="#quick-start">Quick start</a> •
    <a href="#evaluation">Evaluation</a> •
    <a href="#results">Results</a> •
    <a href="#citation">Citation</a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Episodes-8%2C824-2563eb" alt="8,824 episodes">
    <img src="https://img.shields.io/badge/Domains-11-0f766e" alt="11 domains">
    <img src="https://img.shields.io/badge/Stages-HA%20%E2%86%92%20RI%20%E2%86%92%20TR-6d28d9" alt="HA to RI to TR">
    <img src="https://img.shields.io/badge/Output-Set--valued-334155" alt="Set-valued output">
    <img src="https://img.shields.io/badge/KDD-2027-16a34a" alt="KDD 2027">
  </p>
</div>

## Overview

**MATI** (**M**ultimodal **A**bduction-to-**T**ransfer through **I**nduction) evaluates whether a vision-language
model can complete a dependent reasoning chain, instead of solving isolated perception or logic tasks. This is the
official repository of the KDD 2027 paper *Decoupling Search-Space Bias in Multimodal Abduction-to-Transfer*.

Each episode provides a localized ontology, multimodal support cases, a held-out query and a mixed candidate pool.
The model must recover an **unknown-size set of hypotheses** spanning three stages:

1. abduce the hidden categories of the support cases;
2. induce the rules shared by those categories; and
3. transfer the induced rules to resolve the query.

<p align="center">
  <img src="assets/task-overview.png" width="100%" alt="An illustrative MATI episode showing Hypothesis Abduction, Rule Induction and Transfer Reasoning">
</p>

## The MATI task

| Stage | Input and context | Required inference |
|:--|:--|:--|
| **HA: Hypothesis Abduction** | Support images, visible text and a local ontology | Select all hidden categories that explain the support cases |
| **RI: Rule Induction** | The support hypotheses and the local schema | Select the shared properties or relations |
| **TR: Transfer Reasoning** | The induced rules and a held-out multimodal query | Apply the shared rule to identify the query hypothesis |

**Candidate pool**
- The candidates of the three stages are merged, deduplicated, shuffled and re-labelled into one set-valued
  prediction problem.
- A model therefore cannot rely on candidate position or assume the size of the gold set.

### What MATI is designed to test

- **Cascading reasoning:** HA errors propagate to TR, because the query is resolved through the categories and
  rules recovered from the support cases.
- **Evidence use in rule selection:** RI diagnoses whether a model selects rules from textual or from visual
  evidence. Rules stated in the support text are selected far more often than rules visible only in the images.
- **Grounded abstraction:** models must connect visual and textual evidence to a localized ontology.
- **Systematic transfer:** an induced rule must be applied to a new query, not copied from a support case.
- **Set calibration:** models must avoid both over- and under-selection.
- **Search-space robustness:** nF1 corrects for candidate count and gold-set size.

**Pseudonymization**
- Case entities are pseudonymized: each support or query entity receives a made-up name, and its text facts use
  that name.
- This removes direct textual label shortcuts, because an entity's own species or model name is never stated.
- Category names and properties remain visible in the ontology and the candidates, because the task is to reason
  over them.

## Dataset

MATI contains **8,824 episodes from 11 fine-grained domains**. Every episode has image input, visible text facts,
support and query cases, a local world model and a variable-size candidate space.

### At a glance

| Statistic | MATI-Full | MATI-1K |
|:--|--:|--:|
| Combined episodes | **8,824** | **1,000** |
| Domains | 11 | 11 |
| Difficulty split (easy / medium / hard) | 2,944 / 2,966 / 2,914 | 327 / 356 / 317 |
| Total image references | 20,456 | 2,348 |
| Unique images | 18,767 | 2,320 |
| Avg. image references per episode | 2.32 | 2.35 |
| Avg. visible text facts per episode | 5.64 | 5.70 |
| Avg. support cases per episode | 1.32 | 1.35 |
| Avg. leaves in the episode's local ontology (L) | 8.23 | 7.75 |
| Avg. HA/TR candidate pool (gold leaf and its same-parent siblings) | 7.67 | 7.24 |
| Avg. candidate hypotheses (C) | 19.76 | 19.08 |
| Avg. gold hypotheses (g) | 4.15 | 4.19 |
| Avg. candidate-to-gold ratio (C/g) | 4.82 | 4.59 |

**MATI-1K**
- A stratified, cost-controlled subset of MATI-Full used for the API models.
- It keeps all 11 domains and closely matches the structure of MATI-Full.
- Its records are identical to the corresponding MATI-Full records.

<p align="center">
  <img src="assets/domain-distribution.png" width="82%" alt="Domain distribution of MATI-Full">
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

### Construction

The pipeline proceeds in five steps:
1. Normalize heterogeneous source datasets into **Episode-Ready Local Ontology Units (ERLOUs)**.
2. Sample support and query cases.
3. Pseudonymize the case entities.
4. Build a stage-mixed candidate space.
5. Serialize model-ready records with stage views.

The research code is in [`construction/`](construction/README.md). The sources and their licenses are in
[`docs/sources.md`](docs/sources.md).

<p align="center">
  <img src="assets/dataset-construction.png" width="100%" alt="MATI dataset construction pipeline">
</p>

### Stage views

| View | MATI-Full | MATI-1K |
|:--|--:|--:|
| Combined episode-level task | 8,824 | 1,000 |
| Hypothesis Abduction (HA) | 10,942 | 1,227 |
| Rule Induction (RI) | 8,824 | 1,000 |
| Transfer Reasoning (TR) | 8,824 | 1,000 |

- The combined task is the benchmark. All scores in the paper, including the per-stage HA / RI / TR scores, are
  computed on it.
- The HA, RI and TR views are standalone diagnostic tasks derived from the same episodes. Each episode has one or two
  HA records; together they cover all support cases (11,632 in MATI-Full, 1,348 in MATI-1K).

### Files and hosting

```
data/
  MATI-1K/      combined/ ha/ ri/ tr/ supervised/   (in this repository)
  MATI-Full/    same layout                         (GitHub Release asset MATI-Full-v1.0.tar.gz)
  image_manifest.jsonl   provenance and SHA-256 of every image
```

- **MATI-1K and all metadata** are in this repository.
- **MATI-Full** (542 MB uncompressed) is attached to the
  [GitHub Release](https://github.com/vandawn/MATI/releases). Unpack it in the repository root, which creates
  `data/MATI-Full/`:

  ```bash
  sha256sum -c MATI-Full-v1.0.tar.gz.sha256   # optional: check the download
  tar -xzf MATI-Full-v1.0.tar.gz
  ```
- **Images are not redistributed.** They remain under the licenses and terms of their original datasets. Download
  the source datasets and rebuild the image folder with `scripts/rebuild_images.py`
  (see [`docs/IMAGES.md`](docs/IMAGES.md)). The script checks every file against the SHA-256 in the manifest.

Field-level documentation is in [`data/README.md`](data/README.md). The dataset card is in
[`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).

## Quick start

Python 3.8 or later. The tools use only the standard library; `bootstrap_ci.py` also needs NumPy.

```bash
# 1. Rebuild the images from the source datasets (see docs/IMAGES.md for the folders to pass)
python scripts/rebuild_images.py --list-sources
python scripts/rebuild_images.py --subset MATI-1K --source cub=/path/to/CUB_200_2011 --source nabirds=/path/to/nabirds ...

# 2. Export the prompts (the exact zero-shot prompt of the paper) with the ordered image references
python evaluation/prepare_prompts.py --image-root image --output outputs/mati1k_requests.jsonl

# 3. Run your model, write one JSON line per episode ({"sample_id": ..., "raw_response": ...}), then score
python evaluation/evaluate.py --predictions outputs/my-model/predictions.jsonl --model "My VLM" \
    --output outputs/my-model/metrics.json
```

For MATI-Full, pass `--inputs data/MATI-Full/combined/model_inputs.jsonl --labels data/MATI-Full/combined/labels.jsonl`
to `evaluate.py` (`--input` to `prepare_prompts.py`). Do not show image file names or paths to a model: some contain
the class label. The prompts refer to images only as "Image 1", "Image 2", and so on.

To check the release itself:

```bash
python scripts/validate_mati.py
python -m unittest discover -s tests -v
```

Without `data/MATI-Full/`, `validate_mati.py` validates MATI-1K on its own and lists the checks it skipped. Add
`--require-full` to require MATI-Full.

## Evaluation

| Metric | Purpose |
|:--|:--|
| **Set Exact Match (EM)** | Strict success: the predicted and gold sets must match exactly |
| **Raw F1 (rF1)** | Episode-level overlap between predicted and gold sets |
| **Micro-F1 (MiF1)** | Overlap pooled over all episodes |
| **Chance-normalized F1 (nF1)** | Selection quality above chance, given the candidate and set sizes |
| **Parse Success (P)** | Share of outputs with valid structured JSON |

For an episode with $C_i$ candidates, $g_i$ gold hypotheses and $K_i$ predicted hypotheses:

```math
\mathrm{F1}_{\mathrm{rand},i} = \frac{2 K_i g_i}{C_i (K_i + g_i)},
\qquad
\mathrm{nF1}_i =
\begin{cases}
\dfrac{\mathrm{F1}_i - \mathrm{F1}_{\mathrm{rand},i}}{1 - \mathrm{F1}_{\mathrm{rand},i}}, & \mathrm{F1}_{\mathrm{rand},i} < 1,\\[1ex]
0, & \mathrm{F1}_{\mathrm{rand},i} = 1.
\end{cases}
```

**Reading nF1**
- Perfect selection scores 1, chance-level selection 0, and below-chance selection a negative value.
- $\mathrm{F1}_{\mathrm{rand}} = 1$ only when every candidate is gold and all are selected ($K = g = C$). Then any
  selection scores 0.

**Stage scores**
- HA, RI and TR scores apply the same metrics to the candidates of each stage.
- Each candidate's stage is in the `candidate_stage` field of `labels.jsonl`.

Details on the prediction format, the parser and the stage rule are in [`evaluation/README.md`](evaluation/README.md).

## Results

Selected zero-shot results (Table 2). MATI-Full is used for the open-source models; MATI-1K for the API models.

| Scope | Model | rF1 (%) | nF1 (%) | EM (%) |
|:--|:--|--:|--:|--:|
| MATI-Full | Qwen3-VL-32B | **52.7** | **30.9** | 1.3 |
| MATI-Full | InternVL3.5-8B | 49.0 | 23.6 | **1.5** |
| MATI-1K | Gemini 3.5 Flash | **71.7** | **59.4** | 12.9 |
| MATI-1K | Claude Opus 4.7 | 71.1 | 57.1 | **13.4** |

The gap between partial overlap and exact match shows that current VLMs often recover pieces of the reasoning trace
without completing the whole HA → RI → TR chain.

**What is released**
- [`predictions/`](predictions/): the raw outputs of all 22 zero-shot runs.
- [`results/`](results/README.md): every table and analysis of the paper, computed from those outputs:
  - Table 2 with CIs; per-domain and per-difficulty results;
  - the modality ablation (Table 3);
  - candidate-space scaling;
  - stage dependence (Table 7); single- vs multi-support episodes; rule selection;
  - prompting variants; post-training; efficiency.
- [`docs/models.md`](docs/models.md): model versions and run settings.

## Repository layout

```
README.md  CHANGELOG.md  CITATION.cff  LICENSE  LICENSE-DATA
assets/          figures used in this README
data/            MATI-1K, metadata (MATI-Full: Release asset), data/README.md
evaluation/      prompt builder, parser, scoring, CIs, rule-selection analysis
scripts/         rebuild_images.py, validate_mati.py, validate_audit.py
predictions/     raw outputs of the 22 zero-shot runs of Table 2
results/         paper tables and analyses (CSV with four decimals, Markdown as in the paper)
splits/          post-training train/val/test episode ids
construction/    research code that built the episodes
docs/            models.md, sources.md, IMAGES.md, DATASET_CARD.md, APPENDIX.md
audit/           human audit annotations (App. A.3) and the script that computes the audit numbers
tests/           unit tests
```

## Known issues

v1.0 contains the data the paper was evaluated on. Known problems were left unchanged:
- "nan" tokens in some Butterfly-200 texts;
- duplicate or case-variant leaf names;
- a few label leaks in fish/notropis texts;
- image file names that contain the label (never shown to models);
- images without a bounding box;
- the Car-1000 placeholder box `[-1, -1, -1, -1]`.

The two fixes made for v1.0 are described in [`CHANGELOG.md`](CHANGELOG.md):
- the completed MATI-1K stage views;
- the `prompt` fields replaced by the paper's prompt.

## License

- **Code:** [MIT](LICENSE).
- **MATI annotations** (including the human audit in `audit/`): CC BY-NC 4.0, see [`LICENSE-DATA`](LICENSE-DATA).
- **Source images and source annotations:** not covered by these licenses. They remain under the terms of their
  original datasets ([`docs/sources.md`](docs/sources.md)).

MATI is intended for research on multimodal reasoning. It is not designed for biometric identification,
surveillance or decisions about individuals.

## Citation

```bibtex
@inproceedings{wang2027mati,
  title     = {Decoupling Search-Space Bias in Multimodal Abduction-to-Transfer},
  author    = {Wang, Ruofan and Huang, Zijian and Zheng, Xianda and Cheng, Jian and Su, Yuchen and Wang, Qiqi and
               Amor, Robert and Zhao, Kaiqi and Chiang, Meng-Fen},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  month     = aug,
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871543}
}
```

The extended appendix will be added in a later release. [`docs/APPENDIX.md`](docs/APPENDIX.md) lists where each
appendix section is reproduced in this repository.

## Contact

For questions or feedback, please [open an issue](https://github.com/vandawn/MATI/issues).
