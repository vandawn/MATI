# Dataset construction code

This folder holds the research code that built the MATI episodes used in the paper (Sec. 3, App. A). It is
released so the construction can be inspected and adapted. Please keep in mind:

- **It is not a one-step pipeline.** Each domain was built by its own scripts, run by hand, step by step, and
  several steps have domain-specific inputs and options.
- **It needs the source datasets.** You must download the image datasets and the taxonomic and trait resources
  yourself; see `docs/sources.md` and `docs/IMAGES.md`. None of them is included.
- **It is the code as used.** The only changes:
  - local absolute paths were replaced by the `MATI_ROOT` setting;
  - lines that loaded credentials or personal shell settings were removed;
  - the folders were renamed (table below).
- **It is not needed to use the benchmark.** `data/` holds the released episodes, and `evaluation/` scores
  predictions without this code.

## Setup

Python 3.10 or later with `pandas` and `numpy`; some steps also use `scipy`, `openpyxl` (Excel source tables) or `matplotlib` (`step2_analyze_combined_dataset.py`). Set `MATI_ROOT` to the
folder that holds your `data/` tree. The scripts read and write below it in the original layout:

```bash
export MATI_ROOT=/path/to/workdir
# source datasets and reference tables, e.g. $MATI_ROOT/data/raw/... (see each domain's README)
# per-domain outputs:  $MATI_ROOT/data/processed/<domain>_processed_<version>/step01_raw ... step10_audit
# merged outputs:      $MATI_ROOT/data/final_dataset, $MATI_ROOT/data/MATI/...
```

**`MATI_ROOT` setting**
- In the Python scripts, `MATI_ROOT` defaults to `.` when unset.
- The shell scripts stop if it is unset.
- Most scripts also take explicit input and output arguments (`--help`).

**Domain READMEs**
- They describe their own inputs and may name the original folders, for example
  `$MATI_ROOT/data/code/<pipeline folder>`.
- Map those names with this table:

| Folder here | Original folder name | Output folder used for the paper (`source_dataset`) |
|---|---|---|
| `domains/aircraft` | `aircraft_reasoning_pipeline_mm_v2` | `aircraft_processed_mm_v2` |
| `domains/butterfly` | `butterfly_reasoning_pipeline_mm_v1` | `butterfly_mm_v1` |
| `domains/cars1000` | `cars1000_reasoning_pipeline_mm_v1` | `cars1000_mm_v1` |
| `domains/compcars` | `cars_reasoning_pipeline_mm_v1` | `compcars_mm_v1` |
| `domains/cub` | `cub_reasoning_pipeline_mm_v1` | `cub_mm_v1` |
| `domains/dog` | `dog_reasoning_pipeline_mm_v2` | `dog_mm_v2` |
| `domains/fish` | `fish_reasoning_pipeline_mm_v1_fixed` | `fish_mm_v1` (folder `fish_processed_mm_v1`) |
| `domains/fashion` | `fashion_reasoning_pipeline_mm_v1_structured_fixed` | `fashion_mm_v2` |
| `domains/leafsnap` | `leafsnap_reasoning_pipeline_mm_v1` | `leafsnap_mm_v1_ep24` |
| `domains/nabirds` | `nabirds_reasoning_pipeline_mm_v3` | `nabirds_mm_v3_ep40` |
| `domains/plantnet300k` | `plantnet300k_reasoning_pipeline_mm_v1` | `plantnet300k_mm_v1_ep24` |
| `merge_and_serialize` | `merge_and_analysis` | (all domains) |
| `mati_1k_subset` | `MATI_1K_subset_builder` | MATI-1K |

- The last column is the `source_dataset` value of the released records.
- The `_ep24` / `_ep40` suffixes are the per-ERLOU episode budgets chosen with each domain's `step_11` script.

**Fish domain.** `domains/fish` is the pipeline version that produced the released Fish episodes (seed 20260417).

## Per-domain steps

Each domain folder (except `dog/`) has numbered scripts, run in order. `run_<domain>_reasoning_pipeline.sh` runs
steps 01–10. `run_prepare_and_build_<domain>_pipeline.sh` also runs the step-00 preparation.

| Step | Script | What it does | Paper |
|---|---|---|---|
| 00 | `step_00_*.py` | Prepare reference tables from the knowledge sources: taxonomy maps (WFO, AviList), trait tables (TRY, AVONET, LepTraits/HOSTS, FAA/ICAO, FuelEconomy.gov/vPIC), name aliases. Only in domains that use external resources | A.1 |
| 01 | `step_01_extract_*_tables.py` | Read the source dataset into item, image and label tables (image path, bbox, split, leaf label) | A.1 |
| 02 | `step_02_build_ontology_vocabulary.py` | Build the leaf / parent hierarchy and the property vocabulary | A.1 |
| 03 | `step_03_compute_attribute_statistics.py` | Per-leaf and per-group attribute statistics | A.1 |
| 04 | `step_04_select_reasoning_signals.py` | Choose the properties that can serve as rules and as visible facts | A.1 |
| 05 | `step_05_build_reasoning_world_model.py` | Build the domain world model (groups, leaves, rules) | A.1 |
| 06 | `step_06_build_local_units.py` | Build the **ERLOUs** (episode-ready local ontology units) | Sec. 3.2, A.1 |
| 07 | `step_07_sample_base_episodes.py` | Sample support and query cases for each ERLOU (episode sampling) | Sec. 3.2, A.2 |
| 08 | `step_08_instantiate_local_worlds.py` + `name_pool_1200.json` | **Pseudonymization**: give each case entity a made-up name from the name pool and rewrite its text facts with it | Sec. 3.2, A.2 |
| 09 | `step_09_generate_multimodal_hypothesis_tasks.py` | Build the **candidate pools** (gold and distractor hypotheses for HA, RI and TR) and write the combined and stage-specific tasks | Sec. 3.3 |
| 10 | `step_10_audit_dataset_quality.py` | Automatic checks and summary statistics of the built tasks | A.3 |
| 11 | `step_11_compare_sampling_budgets.py` | Compare episode budgets per ERLOU (used to choose `_ep24` / `_ep40`) | A.2 |

**Domain-specific notes**
- `compcars/`: the run script uses `step_06_build_local_units_v2.py` and `step_07_sample_base_episodes_v2.py`.
- `dog/`: a single script, `build_dog_benchmark.py`, implements steps 01–10.
  - It names entities `Entity0001`, `Entity0002`, … instead of drawing from a name pool.
  - `run_prepare_and_build_dog_pipeline.sh` runs it.
- `plantnet300k/`: `prune_plantnet_images.py` keeps only the images that the built tasks use.
- `nabirds/`: `run_prepare_bird_traits_example.sh` shows how the AVONET trait table was prepared.

## Merging and serialization

Run once, after the domains:

| Step | Script | What it does |
|---|---|---|
| 1 | `merge_and_serialize/step1_merge_step09_datasets.py` | Merge the step-09 outputs of all domains (`data/processed/*/step09_tasks/`) into one combined file and one file per stage |
| 2 | `step2_analyze_combined_dataset.py` | Statistics and figures of the merged data (`run_analysis.sh`); not needed for the next steps |
| 3 | `step3_build_mati_dataset.py` | Copy the images the tasks use into `data/MATI/image/` under new file names and rewrite `image_path` (the file names of the released manifest) |
| 4 | `step4_fix_mati_dataset_schema.py` | Fix schema and data problems: NaN values and invalid boxes to null, regenerate unique `sample_id` / `episode_id` |
| 5 | `step5_normalize_mati_schema_step1.py` | Normalize every record to `schema_v1` |
| 6 | `step6_build_mati_model_ready_step2.py` | **Serialization**: write `model_inputs` / `labels` / `supervised` files and the original `prompt` field |

- `run_merge.sh` calls the merge script by its earlier name `merge_step09_datasets.py`. Call
  `step1_merge_step09_datasets.py` directly.
- The `prompt` field written by step 6 is the original (pre-v1.0) field. In v1.0 it was replaced by the prompt the
  paper's runs used; see `CHANGELOG.md` and `evaluation/mati_eval.build_prompt`.

## MATI-1K and difficulty

`mati_1k_subset/build_mati_1k_subsets.py` (`run_build_mati_1k_subsets.sh`) draws MATI-1K from the model-ready
MATI-Full:
- 1,000 episodes, seed 42;
- at least 20 episodes per domain;
- stratified by domain and difficulty.

It also computes the difficulty score:
- `approximate_prompt_words` gives the prompt length.
- `assign_difficulty_bins` computes d_i = z(log(C/g)) + 0.5·z(log(L+1)) + 0.5·z(log(prompt_words+1)) and the
  tertile bins. The released `labels.jsonl` stores these values (`difficulty`, `difficulty_score`, `prompt_words`).
- The paper's MATI-1K is the "representative" subset written by this script.

The released MATI-1K stage views also include 8 fish episodes that this script omits (see `CHANGELOG.md`).

## What is not here

- **Source data:**
  - source datasets, knowledge-source downloads;
  - intermediate outputs (`data/processed/...`).
- **Credentials and machine-specific settings:** the original scripts loaded these; the lines were removed.
