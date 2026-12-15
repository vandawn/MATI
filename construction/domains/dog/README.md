# dog_reasoning_pipeline_mm_v2

This package builds a dog-domain multimodal abductive-then-inductive benchmark from:

- Stanford Dogs
- Oxford-IIIT Pet (dog subset only)
- AKC breed metadata CSV

It writes step-style outputs under:

- `step00_prepared`
- `step01_raw`
- `step02_ontology`
- `step03_stats`
- `step04_selection`
- `step05_world_model`
- `step06_erlou`
- `step07_episodes`
- `step08_instantiated`
- `step09_tasks`
- `step10_audit`

## Run

```bash
bash run_prepare_and_build_dog_pipeline.sh \
  $MATI_ROOT/data/rawdata/dog/stanford_images \
  $MATI_ROOT/data/rawdata/dog/standford_annotations \
  $MATI_ROOT/data/rawdata/dog/oxford_images \
  $MATI_ROOT/data/rawdata/dog/oxford_annotations \
  /path/to/akc-data-latest.csv \
  $MATI_ROOT/data/processed/dog_processed_mm_v2 \
  20260424
```

## Notes

- Oxford trimaps are ignored in v2.
- Only Oxford dog entries are kept.
- Shared properties are restricted to non-visual metadata to reduce leakage.
- Visual clues use coarse body-size buckets derived from AKC min/max height and weight.
