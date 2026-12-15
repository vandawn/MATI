
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, make_rng, normalize_text, resolve_plantnet_image_path, write_csv, write_json


def _load_trait_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for col in ['species_name', 'scientific_name', 'common_name', 'attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source']:
        if col not in df.columns:
            df[col] = ''
    if 'is_image_groundable' not in df.columns:
        df['is_image_groundable'] = 0
    df['species_name_norm'] = df['species_name'].astype(str).apply(normalize_text)
    df['scientific_name_norm'] = df['scientific_name'].astype(str).apply(normalize_text)
    df['common_name_norm'] = df['common_name'].astype(str).apply(normalize_text)
    df['attribute_group_name'] = df['attribute_group_name'].astype(str).str.strip()
    df['attribute_value_name'] = df['attribute_value_name'].astype(str).str.strip()
    df['attribute_name'] = df['attribute_name'].astype(str).str.strip()
    df['attribute_source'] = df['attribute_source'].astype(str).str.strip().replace('', 'plant_trait_combined_data')
    df['is_image_groundable'] = pd.to_numeric(df['is_image_groundable'], errors='coerce').fillna(0).astype(int)
    return df.drop_duplicates(subset=['scientific_name_norm', 'species_name_norm', 'attribute_name', 'attribute_source'])


def _load_wfo(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    expected = ['scientific_name', 'scientific_name_norm', 'taxonomic_status', 'accepted_name_usage_id', 'resolved_scientific_name', 'resolved_scientific_name_norm', 'family_name', 'genus_name', 'resolved_family_name', 'resolved_genus_name', 'taxon_id']
    for c in expected:
        if c not in df.columns:
            df[c] = ''
    a = df.copy(); a['join_name_norm'] = a['scientific_name_norm']; a['join_type'] = 'scientific_name'
    b = df.copy(); b['join_name_norm'] = b['resolved_scientific_name_norm']; b['join_type'] = 'resolved_scientific_name'
    exp = pd.concat([a, b], ignore_index=True)
    exp = exp[exp['join_name_norm'].astype(str).str.strip() != '']
    exp['status_priority'] = exp['taxonomic_status'].astype(str).str.lower().map({'accepted':0, 'synonym':1, 'unchecked':2}).fillna(9)
    exp = exp.sort_values(['join_name_norm', 'status_priority', 'taxon_id']).drop_duplicates(subset=['join_name_norm'], keep='first')
    return exp.drop(columns=['status_priority'])


def _load_alias_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception:
        return {}
    if not {'plantnet_species', 'resolved_species'}.issubset(df.columns):
        return {}
    return {
        normalize_text(a): str(b).strip()
        for a, b in df[['plantnet_species', 'resolved_species']].fillna('').itertuples(index=False, name=None)
        if str(a).strip() and str(b).strip()
    }


def _choose_parent_name(genus: str, family: str, genus_counts: dict[str, int], family_counts: dict[str, int]) -> str:
    g = str(genus).strip()
    f = str(family).strip()
    if g and genus_counts.get(g, 0) >= 2:
        return g
    if f and family_counts.get(f, 0) >= 2:
        return f
    if g:
        return g
    if f:
        return f
    return 'plant'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--plantnet-root', required=True)
    parser.add_argument('--trait-long-csv', required=True)
    parser.add_argument('--wfo-taxonomy-csv', required=True)
    parser.add_argument('--name-alias-csv', default='')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=20260403)
    parser.add_argument('--organ-filter', default='leaf', help='Comma-separated organs to keep, or all')
    args = parser.parse_args()

    root = Path(args.plantnet_root)
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)

    meta_path = root / 'plantnet300K_metadata.csv'
    species_path = root / 'species_metadata.csv'
    if not meta_path.exists() or not species_path.exists():
        raise FileNotFoundError('Missing plantnet300K_metadata.csv or species_metadata.csv')

    meta = pd.read_csv(meta_path, low_memory=False)
    species_meta = pd.read_csv(species_path, low_memory=False)
    for c in ['species_id', 'species', 'genus', 'family', 'full_species', 'author']:
        if c not in species_meta.columns:
            species_meta[c] = ''
    species_meta['species_id'] = pd.to_numeric(species_meta['species_id'], errors='coerce').astype('Int64')
    species_meta['species'] = species_meta['species'].astype(str).str.strip()
    species_meta['species_norm'] = species_meta['species'].apply(normalize_text)

    allowed_organs = None
    if str(args.organ_filter).strip().lower() != 'all':
        allowed_organs = {normalize_text(x) for x in str(args.organ_filter).split(',') if str(x).strip()}

    meta['organ_norm'] = meta['organ'].astype(str).apply(normalize_text)
    if allowed_organs is not None:
        meta = meta[meta['organ_norm'].isin(allowed_organs)].copy()

    alias_map = _load_alias_map(Path(args.name_alias_csv)) if args.name_alias_csv else {}
    species_meta['taxonomy_join_name'] = species_meta['species_norm'].map(alias_map).fillna('')
    species_meta['taxonomy_join_name'] = species_meta.apply(lambda r: r['taxonomy_join_name'] if str(r['taxonomy_join_name']).strip() else r['species'], axis=1)
    species_meta['taxonomy_join_name_norm'] = species_meta['taxonomy_join_name'].apply(normalize_text)

    wfo = _load_wfo(Path(args.wfo_taxonomy_csv))
    categories = species_meta[['species_id', 'species', 'species_norm', 'taxonomy_join_name', 'taxonomy_join_name_norm', 'genus', 'family']].drop_duplicates().copy()
    categories = categories.merge(wfo, left_on='taxonomy_join_name_norm', right_on='join_name_norm', how='left')
    categories['resolved_family_name'] = categories['resolved_family_name'].fillna(categories['family'])
    categories['resolved_genus_name'] = categories['resolved_genus_name'].fillna(categories['genus'])
    categories['category_name'] = categories['resolved_scientific_name'].fillna('').replace('', pd.NA).fillna(categories['taxonomy_join_name'])
    categories['category_name_norm'] = categories['category_name'].apply(normalize_text)

    genus_counts = categories['resolved_genus_name'].astype(str).value_counts().to_dict()
    family_counts = categories['resolved_family_name'].astype(str).value_counts().to_dict()
    categories['super_parent_name'] = categories.apply(lambda r: _choose_parent_name(r.get('resolved_genus_name', ''), r.get('resolved_family_name', ''), genus_counts, family_counts), axis=1)
    categories['supercategory'] = 'plant'
    categories = categories.reset_index(drop=True)
    categories['category_id'] = categories.index + 1
    categories['raw_class_name'] = categories['species']
    categories['scientific_name'] = categories['category_name']
    categories['family_name'] = categories['resolved_family_name']
    categories['genus_name'] = categories['resolved_genus_name']
    categories['wfo_taxonomic_status'] = categories['taxonomic_status']
    categories['taxonomy_match_type'] = categories['join_type'].fillna('unmatched')

    traits = _load_trait_long(Path(args.trait_long_csv))
    match_frames = []
    for left_col, right_col in [
        ('category_name_norm', 'scientific_name_norm'),
        ('taxonomy_join_name_norm', 'scientific_name_norm'),
        ('species_norm', 'scientific_name_norm'),
        ('species_norm', 'species_name_norm'),
    ]:
        tmp = categories[['category_id', 'category_name', 'species_norm', 'taxonomy_join_name_norm', 'category_name_norm']].merge(
            traits, left_on=left_col, right_on=right_col, how='inner'
        )
        if not tmp.empty:
            match_frames.append(tmp)
    trait_join = pd.concat(match_frames, ignore_index=True) if match_frames else pd.DataFrame()
    trait_join = trait_join.drop_duplicates(subset=['category_id', 'attribute_name', 'attribute_source']) if not trait_join.empty else trait_join

    attr_vocab = (
        trait_join[['attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable']]
        .drop_duplicates()
        .sort_values(['is_image_groundable', 'attribute_group_name', 'attribute_name'], ascending=[False, True, True])
        .reset_index(drop=True)
    ) if not trait_join.empty else pd.DataFrame(columns=['attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable'])
    if not attr_vocab.empty:
        attr_vocab['attribute_id'] = range(1, len(attr_vocab) + 1)
    else:
        attr_vocab['attribute_id'] = pd.Series(dtype=int)
    attributes = attr_vocab[['attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']].rename(columns={'attribute_group_name': 'supercategory'}).copy()

    if not trait_join.empty:
        trait_join = trait_join.merge(attr_vocab[['attribute_id', 'attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable']], on=['attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source', 'is_image_groundable'], how='left')
        species_attr_lists = trait_join.groupby('category_id')['attribute_id'].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name='attribute_ids')
    else:
        species_attr_lists = pd.DataFrame(columns=['category_id', 'attribute_ids'])

    meta['species_id'] = pd.to_numeric(meta['species_id'], errors='coerce').astype('Int64')
    images = meta.merge(categories[['species_id', 'category_id', 'category_name', 'super_parent_name', 'supercategory', 'scientific_name', 'family_name', 'genus_name']], on='species_id', how='inner')
    images['image_id'] = images['PN_hash'].astype(str)
    images['species_folder'] = images['species_id'].apply(lambda x: f'{int(x):04d}')
    images['file_name'] = images.apply(lambda r: f"images/{r['split']}/{r['species_folder']}/{r['PN_hash']}.jpg", axis=1)
    images['image_path_full'] = images.apply(lambda r: resolve_plantnet_image_path(root, str(r['split']), r['species_id'], str(r['PN_hash']), str(r['file_name'])) or '', axis=1)
    images['original_split'] = images['split']

    split_values = []
    for _, grp in images.groupby('category_id'):
        idxs = list(grp.index)
        rng.shuffle(idxs)
        n = len(idxs)
        val_n = max(1, int(round(n * args.val_ratio)))
        if n - val_n < 1:
            val_n = max(0, n - 1)
        val_idx = set(idxs[:val_n])
        for i in idxs:
            split_values.append((i, 'val' if i in val_idx else 'train'))
    split_map = dict(split_values)
    images['split'] = images.index.map(split_map)
    images['bbox_x'] = pd.NA
    images['bbox_y'] = pd.NA
    images['bbox_w'] = pd.NA
    images['bbox_h'] = pd.NA

    annotations = images[['image_id', 'category_id', 'split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name']].copy()
    annotations['annotation_id'] = annotations['image_id']
    annotations = annotations.merge(species_attr_lists, on='category_id', how='left')
    annotations['attribute_ids'] = annotations['attribute_ids'].fillna('[]')
    annotations = annotations[['annotation_id', 'image_id', 'category_id', 'attribute_ids', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name', 'split']]

    images_train = images[images['split'] == 'train'].copy()
    images_val = images[images['split'] == 'val'].copy()
    ann_train = annotations[annotations['split'] == 'train'].copy()
    ann_val = annotations[annotations['split'] == 'val'].copy()

    write_csv(categories[['category_id', 'category_name', 'super_parent_name', 'supercategory', 'raw_class_name', 'scientific_name', 'family_name', 'genus_name', 'wfo_taxonomic_status', 'taxonomy_match_type', 'species_id']], out / 'categories.csv')
    write_csv(attributes, out / 'attributes.csv')
    img_cols = ['image_id', 'file_name', 'image_path_full', 'organ', 'original_split', 'species_id', 'category_id', 'category_name', 'super_parent_name', 'supercategory', 'scientific_name', 'family_name', 'genus_name', 'split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'author', 'license', 'PN_observation_id']
    write_csv(images_train[img_cols], out / 'images_train_instances.csv')
    write_csv(images_val[img_cols], out / 'images_val_instances.csv')
    write_csv(ann_train, out / 'annotations_train_instances.csv')
    write_csv(ann_val, out / 'annotations_val_instances.csv')
    assign_cols = ['category_id', 'category_name', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']
    write_csv(trait_join[assign_cols].drop_duplicates() if not trait_join.empty else pd.DataFrame(columns=assign_cols), out / 'species_trait_assignments.csv')

    summary = {
        'plantnet_root': str(root),
        'trait_long_csv': str(args.trait_long_csv),
        'wfo_taxonomy_csv': str(args.wfo_taxonomy_csv),
        'output_dir': str(out),
        'organ_filter': str(args.organ_filter),
        'counts': {
            'species_categories': int(categories['category_id'].nunique()),
            'attributes': int(len(attributes)),
            'train_images': int(len(images_train)),
            'val_images': int(len(images_val)),
            'train_annotations': int(len(ann_train)),
            'val_annotations': int(len(ann_val)),
            'parent_groups': int(categories['super_parent_name'].nunique()),
            'trait_matched_species': int(trait_join['category_id'].nunique()) if not trait_join.empty else 0,
            'taxonomy_mapped_species': int((categories['taxonomy_match_type'] != 'unmatched').sum()),
            'organs_used': sorted(images['organ'].dropna().astype(str).unique().tolist()),
        },
        'files_written': [
            'annotations_train_instances.csv', 'annotations_val_instances.csv', 'attributes.csv', 'categories.csv',
            'images_train_instances.csv', 'images_val_instances.csv', 'species_trait_assignments.csv'
        ],
    }
    write_json(summary, out / 'step01_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
