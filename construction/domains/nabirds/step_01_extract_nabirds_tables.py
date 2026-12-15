from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import (
    build_hierarchy_maps,
    choose_hierarchy_orientation,
    choose_parent_from_hierarchy,
    clean_nabirds_class_name,
    compute_descendant_species_sets,
    ensure_dir,
    lowest_common_ancestor,
    normalize_text,
    read_numeric_table,
    read_whitespace_pairs,
    strip_visual_variant_suffix,
    write_csv,
    write_json,
)


def _load_trait_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ['species_name', 'scientific_name', 'common_name', 'attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source']:
        if col not in df.columns:
            df[col] = ''
    required = {'attribute_group_name', 'attribute_value_name'}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Trait CSV must contain columns {sorted(required)}; missing {missing}')
    if not df['attribute_name'].astype(str).str.strip().any():
        df['attribute_name'] = df['attribute_value_name'].astype(str).str.strip() + ' ' + df['attribute_group_name'].astype(str).str.strip()
    if not df['attribute_source'].astype(str).str.strip().any():
        df['attribute_source'] = 'external_trait_table'
    if 'is_image_groundable' not in df.columns:
        df['is_image_groundable'] = 0
    df['species_name_norm'] = df['species_name'].astype(str).apply(normalize_text)
    df['scientific_name_norm'] = df['scientific_name'].astype(str).apply(normalize_text)
    df['common_name_norm'] = df['common_name'].astype(str).apply(normalize_text)
    df['attribute_group_name'] = df['attribute_group_name'].astype(str).str.strip()
    df['attribute_value_name'] = df['attribute_value_name'].astype(str).str.strip()
    df['attribute_name'] = df['attribute_name'].astype(str).str.strip()
    df['attribute_source'] = df['attribute_source'].astype(str).str.strip()
    df['is_image_groundable'] = pd.to_numeric(df['is_image_groundable'], errors='coerce').fillna(0).astype(int)
    return df.drop_duplicates(subset=['scientific_name_norm', 'common_name_norm', 'species_name_norm', 'attribute_name', 'attribute_source'])


def _load_taxonomy_map(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=['common_name', 'scientific_name', 'order_name', 'family_name', 'genus_name'])
    df = pd.read_csv(path)
    for col in ['common_name', 'scientific_name', 'order_name', 'family_name', 'genus_name']:
        if col not in df.columns:
            df[col] = ''
    df['common_name_norm'] = df['common_name'].astype(str).apply(normalize_text)
    df['scientific_name_norm'] = df['scientific_name'].astype(str).apply(normalize_text)
    return df.drop_duplicates(subset=['common_name_norm', 'scientific_name_norm'])


def _load_alias_map(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame(columns=['nabirds_name', 'external_common_name'])
    df = pd.read_csv(path)
    required = {'nabirds_name', 'external_common_name'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Alias CSV must contain {sorted(required)}; missing {sorted(missing)}')
    df['nabirds_name_norm'] = df['nabirds_name'].astype(str).apply(normalize_text)
    df['external_common_name_norm'] = df['external_common_name'].astype(str).apply(normalize_text)
    return df.drop_duplicates(subset=['nabirds_name_norm'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nabirds-root', required=True)
    parser.add_argument('--trait-long-csv', required=True)
    parser.add_argument('--taxonomy-map-csv', default='')
    parser.add_argument('--name-alias-csv', default='')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--parent-min-descendant-species', type=int, default=2)
    parser.add_argument('--parent-max-descendant-species', type=int, default=25)
    args = parser.parse_args()

    root = Path(args.nabirds_root)
    out = ensure_dir(args.output_dir)

    classes_path = root / 'classes.txt'
    images_path = root / 'images.txt'
    image_class_path = root / 'image_class_labels.txt'
    split_path = root / 'train_test_split.txt'
    bbox_path = root / 'bounding_boxes.txt'
    hierarchy_path = root / 'hierarchy.txt'
    parts_dir = root / 'parts'
    part_locs_path = parts_dir / 'part_locs.txt'
    parts_path = parts_dir / 'parts.txt'
    trait_path = Path(args.trait_long_csv)
    taxonomy_path = Path(args.taxonomy_map_csv) if args.taxonomy_map_csv else None
    alias_path = Path(args.name_alias_csv) if args.name_alias_csv else None

    required = [classes_path, images_path, image_class_path, split_path, bbox_path, hierarchy_path, trait_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f'Missing required NABirds/trait files: {missing}')

    classes = read_whitespace_pairs(classes_path, text_col='raw_class_name', id_col='class_id', id_type='int')
    classes['class_name'] = classes['raw_class_name'].apply(clean_nabirds_class_name)
    class_name_map = classes.set_index('class_id')['class_name'].to_dict()

    images = read_whitespace_pairs(images_path, text_col='file_name', id_col='image_id', id_type='str')
    image_class = read_numeric_table(image_class_path, ['image_id', 'class_id'])
    image_class['image_id'] = image_class['image_id'].astype(str)
    image_class['class_id'] = image_class['class_id'].astype(int)
    split = read_numeric_table(split_path, ['image_id', 'is_train'])
    split['image_id'] = split['image_id'].astype(str)
    split['is_train'] = split['is_train'].astype(int)
    bboxes = read_numeric_table(bbox_path, ['image_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'])
    bboxes['image_id'] = bboxes['image_id'].astype(str)
    hier = read_numeric_table(hierarchy_path, ['a', 'b'])
    pairs = [(int(a), int(b)) for a, b in hier[['a', 'b']].itertuples(index=False, name=None)]

    image_class_ids = image_class['class_id'].dropna().astype(int).unique().tolist()
    orientation = choose_hierarchy_orientation(pairs, image_class_ids)
    parent_of, children_of = build_hierarchy_maps(pairs, orientation)

    visual_classes = classes[classes['class_id'].isin(image_class_ids)].copy()
    visual_classes['base_species_name'] = visual_classes['class_name'].apply(strip_visual_variant_suffix)
    image_class_to_species = visual_classes.set_index('class_id')['base_species_name'].to_dict()
    descendant_species = compute_descendant_species_sets(children_of, image_class_to_species)

    taxonomy = _load_taxonomy_map(taxonomy_path)
    aliases = _load_alias_map(alias_path)

    species_rows = []
    species_id_by_name = {}
    for idx, (species_name, dfsp) in enumerate(sorted(visual_classes.groupby('base_species_name'), key=lambda x: x[0]), start=1):
        member_ids = sorted(dfsp['class_id'].astype(int).tolist())
        lca = lowest_common_ancestor(member_ids, parent_of)
        rep_node_id = int(lca if lca is not None else member_ids[0])
        parent_name = choose_parent_from_hierarchy(
            species_node_id=rep_node_id,
            species_name=species_name,
            parent_of=parent_of,
            descendant_species=descendant_species,
            class_name_map=class_name_map,
            min_desc=args.parent_min_descendant_species,
            max_desc=args.parent_max_descendant_species,
        )
        species_id_by_name[species_name] = idx
        species_rows.append({
            'category_id': idx,
            'category_name': species_name,
            'super_parent_name': parent_name,
            'supercategory': 'bird',
            'raw_class_name': species_name,
            'nabirds_member_class_ids': json.dumps(member_ids),
            'hierarchy_node_id': rep_node_id,
        })
    categories = pd.DataFrame(species_rows)
    categories['common_name_norm'] = categories['category_name'].apply(normalize_text)

    if not aliases.empty:
        categories = categories.merge(aliases[['nabirds_name_norm', 'external_common_name', 'external_common_name_norm']], left_on='common_name_norm', right_on='nabirds_name_norm', how='left')
        categories['taxonomy_join_name'] = categories['external_common_name'].fillna(categories['category_name'])
    else:
        categories['taxonomy_join_name'] = categories['category_name']
    categories['taxonomy_join_name_norm'] = categories['taxonomy_join_name'].apply(normalize_text)

    if not taxonomy.empty:
        categories = categories.merge(
            taxonomy[['common_name', 'scientific_name', 'order_name', 'family_name', 'genus_name', 'common_name_norm', 'scientific_name_norm']].drop_duplicates(subset=['common_name_norm']),
            left_on='taxonomy_join_name_norm', right_on='common_name_norm', how='left', suffixes=('', '_tax')
        )
    else:
        categories['scientific_name'] = ''
        categories['order_name'] = ''
        categories['family_name'] = ''
        categories['genus_name'] = ''
        categories['scientific_name_norm'] = ''

    traits = _load_trait_long(trait_path)
    # Try scientific-name join first when taxonomy mapping exists; fall back to common/species names.
    trait_join = pd.DataFrame()
    if 'scientific_name_norm' in categories.columns and categories['scientific_name'].astype(str).str.strip().any() and traits['scientific_name_norm'].astype(str).str.strip().any():
        tj = traits.merge(categories[['category_id', 'category_name', 'scientific_name', 'scientific_name_norm']], on='scientific_name_norm', how='inner')
        if not tj.empty:
            trait_join = tj
    if trait_join.empty:
        tj = traits.merge(categories[['category_id', 'category_name', 'common_name_norm']], left_on='common_name_norm', right_on='common_name_norm', how='inner')
        if not tj.empty:
            trait_join = tj
    if trait_join.empty:
        tj = traits.merge(categories[['category_id', 'category_name', 'common_name_norm']].rename(columns={'common_name_norm': 'species_name_norm'}), on='species_name_norm', how='inner')
        if not tj.empty:
            trait_join = tj
    if trait_join.empty:
        raise ValueError('Trait table did not match any NABirds species after normalization. Provide taxonomy_map_csv and/or alias CSV, or check trait names.')

    attr_vocab = (
        trait_join[['attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable']]
        .drop_duplicates()
        .sort_values(['is_image_groundable', 'attribute_group_name', 'attribute_name'], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    attr_vocab['attribute_id'] = range(1, len(attr_vocab) + 1)
    attributes = attr_vocab[['attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']].rename(columns={'attribute_group_name': 'supercategory'}).copy()

    trait_join = trait_join.merge(attr_vocab[['attribute_id', 'attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable']], on=['attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable'], how='left')
    species_attr_lists = trait_join.groupby('category_id')['attribute_id'].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name='attribute_ids')

    images = images.merge(image_class, on='image_id', how='left')
    images = images.merge(split, on='image_id', how='left')
    images = images.merge(bboxes, on='image_id', how='left')
    images['split'] = images['is_train'].map({1: 'train', 0: 'val'}).fillna('val')
    images['image_path'] = images['file_name'].apply(lambda x: str((root / 'images' / str(x)).resolve()))
    images = images.merge(visual_classes[['class_id', 'class_name', 'base_species_name']], on='class_id', how='left')
    images['category_name'] = images['base_species_name']
    images = images.merge(categories[['category_id', 'category_name', 'super_parent_name', 'supercategory', 'scientific_name', 'order_name', 'family_name', 'genus_name']], on='category_name', how='left')

    annotations = images[['image_id', 'category_id', 'split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name']].copy()
    annotations['annotation_id'] = annotations['image_id']
    annotations = annotations.merge(species_attr_lists, on='category_id', how='left')
    annotations['attribute_ids'] = annotations['attribute_ids'].fillna('[]')
    annotations = annotations[['annotation_id', 'image_id', 'category_id', 'attribute_ids', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name', 'split']]

    parts_written = []
    if part_locs_path.exists() and parts_path.exists():
        parts = read_whitespace_pairs(parts_path, text_col='part_name', id_col='part_id', id_type='int')
        part_locs = read_numeric_table(part_locs_path, ['image_id', 'part_id', 'part_x', 'part_y', 'visible'])
        part_locs['image_id'] = part_locs['image_id'].astype(str)
        part_locs = part_locs.merge(parts, on='part_id', how='left')
        part_locs = part_locs.merge(images[['image_id', 'split']], on='image_id', how='left')
        write_csv(part_locs[part_locs['split'] == 'train'], out / 'parts_train_instances.csv')
        write_csv(part_locs[part_locs['split'] == 'val'], out / 'parts_val_instances.csv')
        parts_written = ['parts_train_instances.csv', 'parts_val_instances.csv']

    write_csv(categories.drop(columns=[c for c in ['common_name_norm', 'taxonomy_join_name_norm', 'nabirds_name_norm', 'common_name_norm_tax'] if c in categories.columns]), out / 'categories.csv')
    write_csv(attributes, out / 'attributes.csv')
    write_csv(images[images['split'] == 'train'], out / 'images_train_instances.csv')
    write_csv(images[images['split'] == 'val'], out / 'images_val_instances.csv')
    write_csv(annotations[annotations['split'] == 'train'], out / 'annotations_train_instances.csv')
    write_csv(annotations[annotations['split'] == 'val'], out / 'annotations_val_instances.csv')
    write_csv(trait_join[['category_id', 'category_name', 'attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']].drop_duplicates(), out / 'species_trait_assignments.csv')
    write_csv(visual_classes[['class_id', 'class_name', 'base_species_name']].drop_duplicates(), out / 'visual_class_to_species.csv')
    write_csv(pd.DataFrame(pairs, columns=['a', 'b']), out / 'hierarchy_pairs_raw.csv')

    summary = {
        'nabirds_root': str(root),
        'trait_long_csv': str(trait_path),
        'taxonomy_map_csv': str(taxonomy_path) if taxonomy_path else '',
        'output_dir': str(out),
        'hierarchy_orientation': orientation,
        'counts': {
            'species_categories': int(len(categories)),
            'visual_classes_with_images': int(visual_classes['class_id'].nunique()),
            'attributes': int(len(attributes)),
            'train_images': int((images['split'] == 'train').sum()),
            'val_images': int((images['split'] == 'val').sum()),
            'train_annotations': int((annotations['split'] == 'train').sum()),
            'val_annotations': int((annotations['split'] == 'val').sum()),
            'parent_groups': int(categories['super_parent_name'].nunique()),
            'trait_matched_species': int(trait_join['category_id'].nunique()),
            'taxonomy_mapped_species': int(categories['scientific_name'].fillna('').astype(str).str.strip().ne('').sum()) if 'scientific_name' in categories.columns else 0,
        },
        'files_written': sorted([p.name for p in out.glob('*.csv')]),
        'optional_files_written': parts_written,
    }
    write_json(summary, out / 'step01_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
