# MATI dataset card

**Version:** v1.0. This card follows the "Datasheets for Datasets" questions in short form. For details, see the
paper; `docs/APPENDIX.md` maps its appendix to this repository.

## Motivation

MATI (Multimodal Abduction-to-Transfer through Induction) tests whether vision-language models can carry out a
dependent, multi-stage reasoning chain over images and text. Existing benchmarks assess abduction, induction and
transfer in isolation; MATI asks for all three in one episode:

1. **Hypothesis Abduction (HA):** which categories explain the support cases.
2. **Rule Induction (RI):** which rules those categories share.
3. **Transfer Reasoning (TR):** what the rules imply for a held-out query.

Candidate spaces differ widely between episodes, so MATI is scored with Chance-normalized F1 (nF1) next to Set
Exact Match and raw F1.

## Composition

- **MATI-Full:** 8,824 episodes from 11 fine-grained domains.
  - Domains: Butterfly, CUB, Dog, Fish, LeafSnap, NABirds, PlantNet300K, Aircraft, Cars1000, CompCars, Fashion.
  - Difficulty: 2,944 easy / 2,966 medium / 2,914 hard.
- **MATI-1K:** a stratified subset of 1,000 episodes (327 / 356 / 317), used for the API models.

**What an episode contains**
- A local ontology (world model) with its leaves, groups and properties.
- Support cases and one query case. Each case has an image, visible text facts and a pseudonymized entity name.
- A mixed pool of candidate hypotheses (19.76 on average); the model must select all true ones (4.15 on average).

**Files**
- `combined/`: the benchmark task.
- `ha/`, `ri/`, `tr/`: stage views for diagnosis.
- `supervised/`: input and label pairs.
- `data/image_manifest.jsonl`: one row per image (18,767), with provenance and SHA-256.

**Splits**
- MATI is an evaluation benchmark with no official train split.
- `splits/posttraining/` lists the train/val/test episode ids used for the paper's post-training experiment (App. C).

**Images:** not included (see "Distribution").

**Personal information**
- The data contain no personal information about people.
- Entity names are made up.
- Images come from public research datasets of animals, plants, vehicles, aircraft and clothing.
  - Some photos (for example Fashionpedia, Stanford Dogs, Oxford-IIIT Pet) show people. MATI does not annotate
    them.

## Collection and construction

**No new data were collected from people.** Episodes were generated from existing datasets and knowledge resources
(`docs/sources.md`).

**Construction** (paper Sec. 3, App. A; code in `construction/`):

1. **Normalization.** Each source was turned into Episode-Ready Local Ontology Units (ERLOUs): small, consistent
   pieces of a domain hierarchy, with properties drawn from taxonomic and trait resources.
2. **Episode sampling.** Support and query cases were sampled from each ERLOU.
3. **Pseudonymization.** Each case entity gets a made-up name, and its text facts are rewritten with that name.
   - This removes direct textual label shortcuts, because the entity's own species or model name never appears.
   - Class names and property names stay visible in the world model and the candidates, because the task is to
     reason over them.
4. **Candidate pools.** Gold and distractor hypotheses for the three stages were generated, merged, deduplicated,
   shuffled and re-labelled into one set-valued task.
5. **Serialization.** Model-ready inputs and labels were written. The v1.0 `prompt` field holds the exact prompt
   used in the paper's runs.

**Preprocessing**
- Images are used as distributed by their sources. Some sources provide bounding boxes; for those, the box is
  given as text in the prompt.
- Automatic checks and a human audit (App. A.3; annotations in `audit/`) were applied. Known problems are
  documented and the data left unchanged; see "Known issues".

## Uses

**Intended use**
- Evaluating and diagnosing multimodal multi-stage reasoning: zero-shot, few-shot, chain-of-thought.
- Analysing where errors occur: HA vs RI vs TR; candidate-space density; text vs image evidence.

**Not suitable for**
- Biometric identification.
- Surveillance.
- Making decisions about individuals.
- Expert identification in the field, such as species or aircraft identification for safety or conservation
  decisions. Labels come from research datasets and contain known errors.
- Training data for production systems: MATI is small and generated from templates.
- Any use that breaks the terms of the source datasets, such as commercial use of non-commercial images.

**Risks of misuse**
- MATI scores measure a specific, templated reasoning task. They should not be read as general claims about a
  model's reasoning or safety.

## Distribution

- **Repository:** https://github.com/vandawn/MATI
  - MATI-1K, metadata, predictions, results and code are in the repository.
  - MATI-Full is attached to the GitHub Release as an archive.
- **Images are not redistributed.** Download each source dataset under its own terms and rebuild the image folder
  with `scripts/rebuild_images.py` (`docs/IMAGES.md`). The manifest's SHA-256 values check that every file matches
  the paper's runs.
- **Licenses**
  - Episode and audit annotations created by MATI: CC BY-NC 4.0 (`LICENSE-DATA`).
  - Code: `LICENSE` (MIT).
  - Source images and source annotations: their original terms (`docs/sources.md`).

## Maintenance

- The authors maintain the dataset through the GitHub repository.
- Problems found after release are recorded in `CHANGELOG.md`.
- Released files are not changed silently. A change to data content gets a new version number.
- **Contact:** open an issue at https://github.com/vandawn/MATI/issues. The corresponding author is listed in the
  paper.

## Known issues (summary)

The data were not changed. The main known problems:

- **Text artifacts:** "nan" tokens in some Butterfly-200 texts; double spaces; duplicate candidates after
  normalization.
- **Ontology problems:**
  - leaves equal to their group (fish/notropis);
  - duplicate leaf names;
  - leaves that differ only in letter case;
  - case-variant label conflicts;
  - null fields in a few world models.
- **Label leaks:** a gold leaf name appears in a visible text fact (fish/notropis).
- **Image file names that contain the label:** this affects only `image_path`. No prompt contains a file name, and
  file names must not be shown to models.
- **Boxes:**
  - Some images have no box (shown as `bbox=None`).
  - Car-1000 has no box annotations and uses the placeholder `[-1, -1, -1, -1]`; the whole image is used.

## Citation

See `CITATION.cff` or the BibTeX entry in `README.md`.
