from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, stable_hash, write_csv, write_json


def _deterministic_split(rel_path: str, holdout_ratio: float) -> str:
    bucket = int(stable_hash(rel_path, length=8), 16) % 100
    return 'val' if bucket < int(holdout_ratio * 100) else 'train'


def _derive_body_archetype(coarse: str, fine: str, model: str) -> str:
    s = ' '.join([str(coarse).lower(), str(fine).lower(), str(model).lower()])
    if any(k in s for k in ['pickup', 'truck', 'light truck']):
        return 'open cargo bed silhouette'
    if any(k in s for k in ['sports car', 'roadster', 'spyder', 'cyberster']):
        return 'low slung performance silhouette'
    if any(k in s for k in ['convertible', 'cabriolet']):
        return 'open top silhouette'
    if any(k in s for k in ['wagon', 'estate']):
        return 'long roof cargo silhouette'
    if any(k in s for k in ['hatchback', 'sportback', 'fastback', 'coupe', 'gt']):
        return 'sloped rear roof silhouette'
    if any(k in s for k in ['suv', 'crossover', 'off road']):
        return 'elevated utility silhouette'
    if any(k in s for k in ['van', 'mpv', 'minibus', 'bus']):
        return 'boxy tall cabin silhouette'
    if any(k in s for k in ['sedan', 'saloon']):
        return 'three box passenger silhouette'
    return 'distinctive passenger body silhouette'


def _derive_roofline_signature(body_archetype: str, fine_type: str) -> str:
    s = ' '.join([str(body_archetype).lower(), str(fine_type).lower()])
    if 'open top silhouette' in s:
        return 'open roof profile'
    if 'sloped rear roof silhouette' in s:
        return 'sloped roof profile'
    if 'long roof cargo silhouette' in s:
        return 'extended roof profile'
    if 'boxy tall cabin silhouette' in s:
        return 'upright roof profile'
    if 'three box passenger silhouette' in s:
        return 'notched rear profile'
    if 'open cargo bed silhouette' in s:
        return 'separate cargo bed profile'
    if 'elevated utility silhouette' in s:
        return 'high roof utility profile'
    return ''


def _derive_cargo_form(coarse: str, fine: str) -> str:
    s = ' '.join([str(coarse).lower(), str(fine).lower()])
    if any(k in s for k in ['pickup', 'truck']):
        return 'external cargo bed'
    if any(k in s for k in ['wagon', 'estate']):
        return 'integrated rear cargo area'
    if any(k in s for k in ['van', 'mpv', 'minibus', 'bus']):
        return 'boxy multi passenger cabin'
    if any(k in s for k in ['suv', 'crossover', 'hatchback']):
        return 'rear hatch cargo access'
    return ''


def _derive_propulsion_hint(model: str) -> str:
    s = str(model).lower()
    if not s:
        return ''
    if 'phev' in s or 'plug in hybrid' in s:
        return 'plug in hybrid propulsion'
    if 'hybrid' in s:
        return 'hybrid propulsion'
    if any(k in s for k in ['ev', 'electric', 'e tron', 'etron']) or re.search(r'\bid\.?\s*\d', s):
        return 'electric propulsion'
    return ''


def _derive_performance_line(model: str) -> str:
    s = str(model).lower()
    if not s:
        return ''
    toks = set(s.split())
    if {'amg', 'rs', 'gti', 'gt'} & toks:
        return 'performance trim line'
    if re.search(r'\bm\d\b', s):
        return 'performance trim line'
    return ''


def _build_attr_rows_for_leaf(rec: dict) -> list[dict]:
    rows = []

    def add(name: str, group: str, source: str, groundable: int) -> None:
        if not str(name or '').strip():
            return
        rows.append({
            'attribute_name': str(name).strip(),
            'attribute_group_name': group,
            'attribute_value_name': str(name).strip(),
            'attribute_source': source,
            'is_image_groundable': int(groundable),
        })

    add(rec.get('coarse_type_name', ''), 'coarse body type', 'cars1000_type_info', 0)
    add(rec.get('fine_type_name', ''), 'fine body segment', 'cars1000_type_info', 0)
    add(rec.get('body_archetype_name', ''), 'body archetype', 'cars1000_derived', 1)
    add(rec.get('roofline_signature_name', ''), 'roofline signature', 'cars1000_derived', 1)
    add(rec.get('cargo_form_name', ''), 'cargo form', 'cars1000_derived', 1)
    add(rec.get('propulsion_hint_name', ''), 'propulsion hint', 'cars1000_model_name_heuristic', 0)
    add(rec.get('performance_line_name', ''), 'trim family', 'cars1000_model_name_heuristic', 0)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cars1000-root', required=True)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--min-images-per-leaf', type=int, default=8)
    parser.add_argument('--holdout-ratio', type=float, default=0.20)
    args = parser.parse_args()

    root = Path(args.cars1000_root)
    prepared = Path(args.prepared_dir)
    out = ensure_dir(args.output_dir)
    all_images_root = root / 'all_images'

    lookup = pd.read_csv(prepared / 'cars1000_class_lookup.csv')
    lookup['class_id'] = lookup['class_id'].astype(str).str.zfill(4)

    image_rows = []
    exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    for class_dir in sorted(all_images_root.iterdir()):
        if not class_dir.is_dir():
            continue
        cid = class_dir.name.zfill(4)
        for p in sorted(class_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            rel_path = str(Path('all_images') / cid / p.name)
            image_rows.append({
                'class_id': cid,
                'file_name': p.name,
                'rel_path': rel_path,
                'image_path_full': str(p.resolve()),
                'image_id': stable_hash(rel_path),
                'original_split': 'all',
                'split': _deterministic_split(rel_path, args.holdout_ratio),
            })

    images_df = pd.DataFrame(image_rows)
    if images_df.empty:
        raise ValueError('No Car-1000 images were found under all_images/<class_id>/*.jpg')

    leaf_counts = images_df.groupby('class_id').size().reset_index(name='num_images')
    leaf_lookup = lookup.merge(leaf_counts, on='class_id', how='left').fillna({'num_images': 0})
    leaf_lookup = leaf_lookup[leaf_lookup['num_images'] >= args.min_images_per_leaf].copy().reset_index(drop=True)
    if leaf_lookup.empty:
        raise ValueError('No Car-1000 classes remain after min-images-per-leaf filtering')

    leaf_lookup['category_id'] = range(1, len(leaf_lookup) + 1)
    leaf_lookup['raw_class_name'] = leaf_lookup['english_name_raw']
    leaf_lookup['super_parent_name'] = leaf_lookup['make_name']
    leaf_lookup['supercategory'] = 'car'
    leaf_lookup['model_id'] = leaf_lookup['class_id'].astype(int)
    leaf_lookup['year'] = pd.Series([pd.NA] * len(leaf_lookup), dtype='Int64')
    leaf_lookup['car_type_id'] = leaf_lookup['fine_type_id']
    leaf_lookup['car_type_name'] = leaf_lookup['fine_type_name']
    leaf_lookup['viewpoint_id'] = pd.Series([pd.NA] * len(leaf_lookup), dtype='Int64')
    leaf_lookup['viewpoint_name'] = ''
    leaf_lookup['body_archetype_name'] = leaf_lookup.apply(lambda r: _derive_body_archetype(r.get('coarse_type_name', ''), r.get('fine_type_name', ''), r.get('model_name', '')), axis=1)
    leaf_lookup['roofline_signature_name'] = leaf_lookup.apply(lambda r: _derive_roofline_signature(r.get('body_archetype_name', ''), r.get('fine_type_name', '')), axis=1)
    leaf_lookup['cargo_form_name'] = leaf_lookup.apply(lambda r: _derive_cargo_form(r.get('coarse_type_name', ''), r.get('fine_type_name', '')), axis=1)
    leaf_lookup['propulsion_hint_name'] = leaf_lookup['model_name'].astype(str).apply(_derive_propulsion_hint)
    leaf_lookup['performance_line_name'] = leaf_lookup['model_name'].astype(str).apply(_derive_performance_line)

    categories = leaf_lookup[[
        'class_id', 'category_id', 'category_name', 'super_parent_name', 'supercategory', 'raw_class_name',
        'make_id', 'make_name', 'model_id', 'model_name', 'year',
        'coarse_type_id', 'coarse_type_name', 'fine_type_id', 'fine_type_name',
        'car_type_id', 'car_type_name',
        'body_archetype_name', 'roofline_signature_name', 'cargo_form_name',
        'propulsion_hint_name', 'performance_line_name', 'num_images'
    ]].copy()

    attr_records = []
    species_attr_records = []
    for rec in categories.to_dict('records'):
        attrs = _build_attr_rows_for_leaf(rec)
        for a in attrs:
            attr_records.append(a)
            species_attr_records.append({
                'category_id': rec['category_id'],
                'category_name': rec['category_name'],
                **a,
            })

    attr_vocab = pd.DataFrame(attr_records).drop_duplicates().sort_values(['is_image_groundable', 'attribute_group_name', 'attribute_name'], ascending=[False, True, True]).reset_index(drop=True)
    attr_vocab['attribute_id'] = range(1, len(attr_vocab) + 1)
    attributes = attr_vocab[['attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']].copy()
    species_attr_df = pd.DataFrame(species_attr_records).drop_duplicates().merge(
        attr_vocab,
        on=['attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable'],
        how='left',
    )

    cat_attr_lists = species_attr_df.groupby('category_id')['attribute_id'].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name='attribute_ids')

    images_df = images_df.merge(categories[[
        'class_id', 'category_id', 'category_name', 'super_parent_name', 'supercategory',
        'make_id', 'make_name', 'model_id', 'model_name', 'year',
        'car_type_id', 'car_type_name'
    ]], on='class_id', how='inner')
    images_df['bbox_x'] = -1.0
    images_df['bbox_y'] = -1.0
    images_df['bbox_w'] = -1.0
    images_df['bbox_h'] = -1.0
    images_df['viewpoint_id'] = 0
    images_df['viewpoint_name'] = ''

    annotations = images_df[['image_id', 'category_id', 'split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name']].copy()
    annotations['annotation_id'] = annotations['image_id']
    annotations = annotations.merge(cat_attr_lists, on='category_id', how='left')
    annotations['attribute_ids'] = annotations['attribute_ids'].fillna('[]')
    annotations = annotations[['annotation_id', 'image_id', 'category_id', 'attribute_ids', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name', 'split']]

    images_out = images_df[[
        'image_id', 'file_name', 'image_path_full', 'make_id', 'make_name', 'model_id', 'model_name', 'year',
        'category_id', 'category_name', 'super_parent_name', 'supercategory', 'split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h',
        'car_type_id', 'car_type_name', 'viewpoint_id', 'viewpoint_name', 'original_split'
    ]].copy()

    write_csv(categories, out / 'categories.csv')
    write_csv(attributes, out / 'attributes.csv')
    write_csv(images_out[images_out['split'] == 'train'], out / 'images_train_instances.csv')
    write_csv(images_out[images_out['split'] == 'val'], out / 'images_val_instances.csv')
    write_csv(annotations[annotations['split'] == 'train'], out / 'annotations_train_instances.csv')
    write_csv(annotations[annotations['split'] == 'val'], out / 'annotations_val_instances.csv')
    write_csv(species_attr_df[[
        'category_id', 'category_name', 'attribute_id', 'attribute_name',
        'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable'
    ]].drop_duplicates(), out / 'species_trait_assignments.csv')

    summary = {
        'cars1000_root': str(root),
        'prepared_dir': str(prepared),
        'output_dir': str(out),
        'counts': {
            'leaf_categories': int(len(categories)),
            'parent_groups': int(categories['super_parent_name'].nunique()),
            'attributes': int(len(attributes)),
            'train_images': int((images_out['split'] == 'train').sum()),
            'val_images': int((images_out['split'] == 'val').sum()),
            'train_annotations': int((annotations['split'] == 'train').sum()),
            'val_annotations': int((annotations['split'] == 'val').sum()),
        },
        'original_split_counts': {'all': int(len(images_out))},
        'files_written': sorted([p.name for p in out.glob('*.csv')]),
    }
    write_json(summary, out / 'step01_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
