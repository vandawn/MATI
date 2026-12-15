# fish_reasoning_pipeline_mm_v1

This pipeline builds a fish-domain multimodal abductive-then-inductive benchmark from:

- Fish-Vista (images + family/species + visual morphology traits)
- FishBase occurrence export (taxonomy crosswalk)
- FishTraits (ecology / life history shared-property traits)

## Expected raw paths

### Fish-Vista root
- `classification_train.csv`, `classification_val.csv`, `classification_test.csv`
- `identification_train.csv`, `identification_val.csv`, `identification_test_*.csv`
- `Images/chunk_1 ... chunk_7/*.jpg`

### FishBase root
- `occurrence.txt` (or `occurrence*.txt`)

### FishTraits root
- one `.xls` or `.xlsx` file

## Run

```bash
bash run_prepare_and_build_fish_pipeline.sh \
  $MATI_ROOT/data/rawdata/fish-vista \
  $MATI_ROOT/data/rawdata/Fishbase \
  $MATI_ROOT/data/rawdata/FishTraits \
  $MATI_ROOT/data/processed/fish_processed_mm_v1 \
  20260417
```

## Design choices

- Matching is intentionally somewhat loose to maximize usable coverage:
  - Fish-Vista species are matched to FishBase by normalized binomial names
  - FishTraits uses exact species matching first, then genus-level backoff for shared traits
- `parent_category` is derived from genus when available; otherwise it falls back to the first token of the species name.
- Visual clues come from Fish-Vista identification traits:
  - adipose fin
  - pelvic fin
  - barbel
  - multiple dorsal fin
- Shared properties come from FishTraits:
  - feeding / ecology binaries
  - body-size and life-history buckets
