# aircraft_reasoning_pipeline_mm_v2

A clean rebuild of the aircraft benchmark pipeline.

## Data sources
- FGVC-Aircraft: image instances + hierarchy
- FAA aircraft_data.csv: structured aircraft traits
- OpenSky doc8643AircraftTypes.csv + doc8643Manufacturers.csv: type normalization
- OpenSky aircraft-database-complete-2025-08.csv: optional alias pool

## Schema choice
This v2 package uses:
- root_supercategory = aircraft
- parent_category = manufacturer
- leaf_subtype = family

This is intentionally coarser than `family -> variant` to reduce homogeneity.

## Main outputs
Step 01 writes:
- categories.csv
- attributes.csv
- images_train_instances.csv
- images_val_instances.csv
- annotations_train_instances.csv
- annotations_val_instances.csv
- species_trait_assignments.csv

`images_*_instances.csv` include:
- image_id
- file_name
- image_path_full
- category_id
- category_name
- super_parent_name
- supercategory
- split
- bbox_x bbox_y bbox_w bbox_h
- original_split
- manufacturer_name
- family_name
- variant_name
- shape_profile

## Run
```bash
bash run_prepare_and_build_aircraft_pipeline.sh   /path/to/fgvc-aircraft-2013b   /path/to/aircraft_data.csv   /path/to/doc8643AircraftTypes.csv   /path/to/doc8643Manufacturers.csv   /path/to/aircraft-database-complete-2025-08.csv   /path/to/output   20260415
```

If you do not want to use the optional OpenSky aircraft database:
```bash
bash run_prepare_and_build_aircraft_pipeline.sh   /path/to/fgvc-aircraft-2013b   /path/to/aircraft_data.csv   /path/to/doc8643AircraftTypes.csv   /path/to/doc8643Manufacturers.csv   ""   /path/to/output   20260415
```
