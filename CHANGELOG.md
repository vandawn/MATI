# Changelog

## v1.0 (2026-12-15)

The data are those the paper was evaluated on. Known data problems were left unchanged. Fixed:

1. MATI-1K stage views completed: `ha/`, `ri/` and `tr/` now include 8 fish episodes that were previously missing;
   their records are identical to MATI-Full. Combined files and all scores are unchanged.
2. `prompt` fields: combined files now contain the exact prompts used in the paper's runs; stage-view prompts were
   regenerated with the same template. The previous `prompt` field used a different template and included image
   file names; please use v1.0.

Fixed (evaluation toolkit):

- `evaluate.py` scored nF1 = 1 when F1_rand = 1 (K = g = C); it now follows Eq. 9 (nF1 = 0), as in the paper.
- `evaluate.py` scored every prediction as parsed; parse success now follows the paper's parser.
- `prepare_prompts.py` exported the pre-v1.0 `prompt` field; it now builds the paper's prompt.
- Per-stage (HA/RI/TR) scores are now computed.

Added:

- `labels.jsonl` (combined): `candidate_stage`, `difficulty`, `difficulty_score`, `num_leaves`, `prompt_words`,
  `erlou_id`;
- MATI-Full (combined files), and the stage views and `supervised/` files of both datasets;
- `data/image_manifest.jsonl` (provenance and SHA-256 of every image; images are not redistributed);
- `scripts/rebuild_images.py`: rebuilds `image/` from the source datasets and checks the SHA-256 of every file;
- `predictions/`: the 22 zero-shot runs of Table 2;
- `splits/posttraining/`: train/val/test episode ids of the post-training experiments (6,164 / 918 / 1,742);
- evaluation toolkit with the paper's prompt, parser and Eq. 9 nF1, per-stage, per-domain and per-difficulty
  results, CIs and the rule-selection analysis; `scripts/validate_mati.py` and `scripts/validate_audit.py`;
- `results/`: all tables and analyses of the paper with four-decimal values and the printed values (see
  `results/README.md`), the efficiency tables of App. D.1 (time, throughput, GPU-hours, API cost and token usage)
  and the efficiency trade-off figure;
- `audit/`: the human audit of App. A.3 (2 annotators, 200 MATI-1K episodes, 491 cases; one row per case and
  annotator, annotators anonymized as A1/A2), with `compute_audit_stats.py`, which recomputes the audit numbers;
- `docs/`: model versions and run settings (`models.md`, `model_blob_hashes.csv`), sources and licenses
  (`sources.md`), image rebuild guide (`IMAGES.md`), dataset card (`DATASET_CARD.md`), map of the paper's
  appendix to this repository (`APPENDIX.md`);
- `construction/`: the research code that built the episodes (all 11 domains), with local paths replaced by a
  `MATI_ROOT` setting;
- `CITATION.cff`, `LICENSE` (code, MIT), `LICENSE-DATA` (MATI annotations, including the audit: CC BY-NC 4.0),
  `.gitignore`.

Documentation: the top-level README was rewritten to match the paper (stage names, pseudonymization, Eq. 9 nF1,
statistics, stage-view counts 1,227 / 1,000 / 1,000, hosting and citation).

File layout changed: `data/MATI-1K/model_inputs.jsonl` and `data/MATI-1K/labels.jsonl` moved to
`data/MATI-1K/combined/model_inputs.jsonl` and `data/MATI-1K/combined/labels.jsonl`. No copy is kept at the old
paths.
`data/MATI-1K/README.md` was removed (the field documentation is now `data/README.md`), and
`scripts/validate_mati1k.py` was replaced by `scripts/validate_mati.py`, which validates MATI-1K and MATI-Full.
