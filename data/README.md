# MATI data (v1.0)

v1.0 contains the data the paper was evaluated on. Two documented fixes are the only content changes (see
`../CHANGELOG.md`): the MATI-1K stage views were completed, and the `prompt` fields were replaced. Known problems in
the data were not changed. Images are not included (see `image_manifest.jsonl`).

```
data/
  MATI-Full/                      8,824 episodes
  MATI-1K/                        1,000 episodes (a subset of MATI-Full; records identical)
    combined/model_inputs.jsonl   the benchmark task (what models see)
    combined/labels.jsonl         gold answers and per-episode metadata
    ha/  ri/  tr/                 stage views: model_inputs.jsonl + labels.jsonl
    supervised/                   input/label pairs: combined.jsonl, ha.jsonl, ri.jsonl, tr.jsonl
  image_manifest.jsonl            one row per image (provenance, sha256, bbox)
```

| View | MATI-Full | MATI-1K |
|---|---:|---:|
| combined | 8,824 | 1,000 |
| ha (Hypothesis Abduction; one or two records per episode, each covering one or two support cases) | 10,942 | 1,227 |
| ri (Rule Induction) | 8,824 | 1,000 |
| tr (Transfer Reasoning) | 8,824 | 1,000 |

All files are JSON Lines, UTF-8, one record per line, aligned by `sample_id` across `model_inputs.jsonl`,
`labels.jsonl` and `supervised/`.

## combined/model_inputs.jsonl

Fields: `sample_id`, `episode_id`, `schema_version`, `stage`, `source_domain`, `source_dataset`, `requires_image`,
`task_instruction`, `world_model_structured`, `support_cases`, `query_cases`, `candidate_hypotheses`,
`prediction_schema`, `prompt`.

`prompt` is exactly the zero-shot prompt used for the paper's Table 2 runs (built by
`evaluation/mati_eval.build_prompt`). Images are referred to as "Image 1", "Image 2", ... in the order support cases,
then query cases; the prompt contains no image file names. Each case's `image.image_path` is the file to load; never
show it to a model (some file names contain the class label). Models receive whole images; `bbox` is given only as
text in the prompt.

## combined/labels.jsonl

Original fields: `sample_id`, `episode_id`, `schema_version`, `stage`, `source_domain`, `source_dataset`,
`gold_option_labels`, `gold_indices`, `gold_hypotheses`, `num_gold` (g), `answer_json`, `candidate_normalization`,
`candidate_count` (C).

Added in v1.0:

| Field | Meaning |
|---|---|
| `candidate_stage` | list aligned with `candidate_hypotheses`: `HA`, `RI` or `TR` for each candidate. Taken from the stage views; it equals the paper's rule (RI = hypotheses starting with "All/Every/Each/Members of"; HA = about a support entity; TR = about a query entity) for every episode |
| `difficulty` | `easy` / `medium` / `hard`: tertiles of `difficulty_score` over MATI-Full (2,944 / 2,966 / 2,914; MATI-1K 327 / 356 / 317) |
| `difficulty_score` | d_i = z(log(C/g)) + 0.5·z(log(L+1)) + 0.5·z(log(prompt_words+1)), z-scores over MATI-Full |
| `num_leaves` | L, number of leaves in `world_model_structured.leaves` |
| `prompt_words` | the "prompt length" the paper used for d_i: the word count of the record's original serialized prompt (the pre-v1.0 `prompt` field). Kept as computed for the paper; it is not the length of the v1.0 `prompt` field |
| `erlou_id` | the episode's ERLOU (`episode_id` without `::epi::<n>` and the legacy `::uid::<hash>` suffix); the cluster unit of the paper's bootstrap |

## Stage views (ha/, ri/, tr/)

The stage views are independent diagnostic tasks. Paper scores, including the per-stage HA/RI/TR columns of Table 2,
are computed on `combined/` with `candidate_stage`; the views were not used for them.

- `ri/` lists extra distractors of the form "All <group> are <leaf>." in most episodes, so its candidate set is
  larger than the RI candidates of the combined episode.
- The `stage` field uses two spellings (`A` / `stage_a`, `B` / `stage_b`, `C` / `stage_c`).
- For the 40 fish/notropis episodes whose ids carry a `::uid::<hash>` suffix, the hash in the stage views differs
  from the combined record. Link views to episodes by content (base episode id plus entity names, plus `item_id`
  for HA), as `scripts/validate_mati.py` does.
- The paper did not evaluate the stage views, so there is no paper prompt for them. Their `prompt` field was
  regenerated with the same builder and template as the combined prompt (`evaluation/mati_eval.build_prompt`). The
  template's instructions name all three components (support_abduction, rule_induction, query_transfer); each stage
  record lists only the candidates of its own stage. The prompt contains no image file names.

## supervised/

`input` is the corresponding model_inputs record, identical to the record in `combined/` or in the stage view,
including its v1.0 `prompt` field (`supervised/combined.jsonl`: the paper prompt; stage files: the regenerated
prompt). `label` is the corresponding labels record as it was before v1.0 (no added label fields).

## image_manifest.jsonl

One row per image used by MATI-Full (18,767 images; MATI-1K uses 2,320 of them).

| Field | Meaning |
|---|---|
| `image_path` | path used in the records (`image/<file>.jpg`) |
| `domain` | MATI domain |
| `source_dataset` | official dataset name |
| `source_split` | split of the image in the source dataset (see below) |
| `source_path` | path of the original file inside the official dataset package |
| `sha256` | SHA-256 of the original file in the official package (the copy at `image_path` used for the paper's runs is byte-identical) |
| `width`, `height` | image size in pixels |
| `item_id` | item id used in the MATI records |
| `bbox` | box used in the records, or `null` (Car-1000: the placeholder `[-1, -1, -1, -1]`) |
| `bbox_format` | `xywh` = [x, y, width, height] in pixels of the original image; `null` when there is no box |

Boxes come from the official annotations: copied unchanged where the source gives [x, y, w, h] (CUB-200-2011,
NABirds, Fashionpedia) and converted from [x1, y1, x2, y2] as [x1, y1, x2 − x1, y2 − y1] elsewhere (FGVC-Aircraft,
CompCars, Stanford Dogs, Oxford-IIIT Pet). For Oxford-IIIT Pet the official box is the head box. Car-1000 has no
box annotations: its records carry the placeholder [-1, -1, -1, -1], which also appears in the prompt, and the whole
image is used. Butterfly-200, Fish-Vista, Leafsnap and Pl@ntNet-300K have no box (`null`), nor do the 19 Oxford-IIIT
Pet test images (the official head boxes cover trainval only).

`source_split`: official split lists for FGVC-Aircraft (train/val/test), Butterfly-200 (train/val/test), Car-1000
(train/val/test), CompCars classification (train/test), CUB-200-2011 and NABirds (train/test), Oxford-IIIT Pet
(trainval/test), Fashionpedia (train/val) and Pl@ntNet-300K (train/val/test). Fish-Vista: the task split files that
list the image, joined by ";" (e.g. `classification_train;identification_train`). `null` for Leafsnap (no official
split; the lab/field subset is part of `source_path`) and Stanford Dogs (400 images; split left empty).

MATI does not redistribute the images. Obtain each source dataset from its official site under its own terms of use;
`source_dataset`, `source_path` and `sha256` identify every file, and `image_path` is where the records expect it.

To rebuild the image folder from the downloaded datasets:

```
python scripts/rebuild_images.py --list-sources
python scripts/rebuild_images.py --source cub=/path/to/CUB_200_2011 --source nabirds=/path/to/nabirds ...
python evaluation/prepare_prompts.py --image-root image
```

Each `--source KEY=DIR` names the folder in which that dataset's `source_path` values exist; `--list-sources` shows
the keys and how the paths of each dataset begin. A dataset shipped in several archives (for example Fashionpedia,
whose paths begin with `train/` or `test/`) may be given several folders. The script writes each image to
`image/<file>.jpg` at the repository root (change with `--out`), which is the folder `prepare_prompts.py
--image-root` expects. It accepts a file only if its SHA-256 equals the manifest and never modifies the source files.
`--subset MATI-1K` rebuilds only the 2,320 images of MATI-1K; `--mode symlink` or `--mode hardlink` avoids copying;
`--check-only` verifies the source files without writing anything.

## License

MATI-authored annotations: see `../LICENSE-DATA`. Source images and source annotations remain under the terms of
their original datasets.
