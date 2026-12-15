
# butterfly_reasoning_pipeline_mm_v1

Prototype butterfly abductive-then-inductive benchmark pipeline built around:
- Butterfly200 (images + hierarchy)
- LepTraits (species traits)
- HOSTS (hostplant ecology)

## Key design
- root_supercategory = butterfly
- parent_category = genus
- leaf_subtype = species
- primary image-groundable clue = wing size bucket (from LepTraits exact species matches)
- primary shared properties = hostplant family, canopy/moisture/edge affinity, voltinism, diapause stage

## Expected raw inputs
1. Butterfly200 root containing:
   - Butterfly200_train_release.txt
   - Butterfly200_val_release.txt
   - Butterfly200_test_release.txt
   - species.txt, genus.txt, subfamily.txt, family.txt
   - images_small/<species_folder>/<image>.jpg
2. LepTraits root containing:
   - consensus/consensus.csv
3. HOSTS root containing:
   - resource.csv

## Run
```bash
bash run_prepare_and_build_butterfly_pipeline.sh   $MATI_ROOT/data/rawdata/Butterfly200   $MATI_ROOT/data/rawdata/LepTraits-main   $MATI_ROOT/data/rawdata/HOSTS   $MATI_ROOT/data/processed/butterfly_processed_mm_v1   20260416
```

## Main outputs
- step00_prepared/
- step01_raw/
- step06_erlou/
- step09_tasks/
- step10_audit/
