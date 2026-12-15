
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, write_csv, write_json


def _safe_text(x) -> str:
    if x is None:
        return ''
    try:
        if pd.isna(x):
            return ''
    except Exception:
        pass
    s = str(x).strip()
    if not s or s.lower() == 'nan':
        return ''
    return s


def _add_attr(rows, category_id, category_name, name, group, source, groundable):
    name = _safe_text(name)
    if not name:
        return
    rows.append({
        'category_id': category_id,
        'category_name': category_name,
        'attribute_name': name,
        'attribute_group_name': group,
        'attribute_value_name': name,
        'attribute_source': source,
        'is_image_groundable': int(groundable),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--butterfly200-root', required=True)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    prepared = Path(args.prepared_dir)
    out = ensure_dir(args.output_dir)

    img = pd.read_csv(prepared / 'butterfly200_image_labels.csv', low_memory=False)
    lep = pd.read_csv(prepared / 'leptraits_exact_species_traits.csv', low_memory=False)
    hosts = pd.read_csv(prepared / 'hosts_species_summary.csv', low_memory=False)

    categories = img[[
        'species_id', 'species_name', 'species_folder_name', 'genus_name', 'subfamily_name', 'family_name', 'species_name_norm'
    ]].drop_duplicates().copy().rename(columns={
        'species_id': 'category_id',
        'species_name': 'category_name',
        'species_folder_name': 'raw_class_name',
        'genus_name': 'super_parent_name',
    })
    categories['supercategory'] = 'butterfly'

    trait_rows = []
    lep_map = {r['species_name_norm']: r for r in lep.to_dict('records')}
    hosts_map = {r['species_name_norm']: r for r in hosts.to_dict('records')}

    for rec in categories.to_dict('records'):
        cid = int(rec['category_id'])
        cname = rec['category_name']
        sp_norm = rec['species_name_norm']
        l = lep_map.get(sp_norm)
        h = hosts_map.get(sp_norm)
        if l:
            _add_attr(trait_rows, cid, cname, l.get('wing_size_bucket'), 'wing size', 'leptraits', 1)
            _add_attr(trait_rows, cid, cname, l.get('voltinism_norm'), 'voltinism', 'leptraits', 0)
            _add_attr(trait_rows, cid, cname, l.get('diapause_stage_norm'), 'diapause stage', 'leptraits', 0)
            _add_attr(trait_rows, cid, cname, l.get('CanopyAffinity_norm'), 'canopy affinity', 'leptraits', 0)
            _add_attr(trait_rows, cid, cname, l.get('EdgeAffinity_norm'), 'edge affinity', 'leptraits', 0)
            _add_attr(trait_rows, cid, cname, l.get('MoistureAffinity_norm'), 'moisture affinity', 'leptraits', 0)
            _add_attr(trait_rows, cid, cname, l.get('PrimaryHostplantFamily_norm'), 'hostplant family', 'leptraits', 0)
        if h:
            try:
                fams = json.loads(h.get('top_hostplant_families_json', '[]'))
            except Exception:
                fams = []
            for fam in fams[:2]:
                _add_attr(trait_rows, cid, cname, fam.get('name'), 'hostplant family', 'hosts', 0)
            try:
                gens = json.loads(h.get('top_hostplant_genera_json', '[]'))
            except Exception:
                gens = []
            for gen in gens[:1]:
                _add_attr(trait_rows, cid, cname, gen.get('name'), 'hostplant genus', 'hosts', 0)

    trait_df = pd.DataFrame(trait_rows).drop_duplicates()
    attr_vocab = trait_df[[
        'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable'
    ]].drop_duplicates().reset_index(drop=True)
    attr_vocab['attribute_id'] = range(1, len(attr_vocab) + 1)
    attributes = attr_vocab[[
        'attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable'
    ]].rename(columns={'attribute_group_name': 'supercategory'})

    species_trait_assignments = trait_df.merge(
        attr_vocab,
        on=['attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable'],
        how='left',
    )

    img2 = img.copy()
    img2['category_id'] = img2['species_id']
    img2['category_name'] = img2['species_name']
    img2['super_parent_name'] = img2['genus_name']
    img2['supercategory'] = 'butterfly'
    img2['raw_class_name'] = img2['species_folder_name']
    img2['split'] = img2['original_split'].apply(lambda x: 'train' if x == 'train' else 'val')
    img2['bbox_x'] = None
    img2['bbox_y'] = None
    img2['bbox_w'] = None
    img2['bbox_h'] = None

    images = img2[[
        'image_id', 'file_name', 'image_path_full', 'category_id', 'category_name', 'super_parent_name', 'supercategory',
        'split', 'original_split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'genus_name', 'subfamily_name', 'family_name'
    ]].copy()

    cat_attr_lists = species_trait_assignments.groupby('category_id')['attribute_id'].apply(
        lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))
    ).reset_index(name='attribute_ids') if not species_trait_assignments.empty else pd.DataFrame(columns=['category_id','attribute_ids'])

    annotations = images[['image_id', 'category_id', 'split', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name']].copy()
    annotations['annotation_id'] = annotations['image_id']
    annotations = annotations.merge(cat_attr_lists, on='category_id', how='left')
    annotations['attribute_ids'] = annotations['attribute_ids'].fillna('[]')
    annotations = annotations[['annotation_id', 'image_id', 'category_id', 'attribute_ids', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'file_name', 'split']]

    write_csv(categories[['category_id', 'category_name', 'super_parent_name', 'supercategory', 'raw_class_name', 'subfamily_name', 'family_name']], out / 'categories.csv')
    write_csv(attributes, out / 'attributes.csv')
    write_csv(images[images['split'] == 'train'], out / 'images_train_instances.csv')
    write_csv(images[images['split'] == 'val'], out / 'images_val_instances.csv')
    write_csv(annotations[annotations['split'] == 'train'], out / 'annotations_train_instances.csv')
    write_csv(annotations[annotations['split'] == 'val'], out / 'annotations_val_instances.csv')
    write_csv(species_trait_assignments[['category_id', 'category_name', 'attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']], out / 'species_trait_assignments.csv')

    summary = {
        'prepared_dir': str(prepared),
        'output_dir': str(out),
        'counts': {
            'leaf_categories': int(len(categories)),
            'parent_groups': int(categories['super_parent_name'].nunique()),
            'attributes': int(len(attributes)),
            'train_images': int((images['split'] == 'train').sum()),
            'val_images': int((images['split'] == 'val').sum()),
            'trait_rows': int(len(species_trait_assignments)),
            'leptraits_species_matched': int(categories['species_name_norm'].isin(set(lep['species_name_norm'])).sum()) if not lep.empty else 0,
            'hosts_species_matched': int(categories['species_name_norm'].isin(set(hosts['species_name_norm'])).sum()) if not hosts.empty else 0,
        },
        'files_written': sorted([p.name for p in out.glob('*.csv')]),
    }
    write_json(summary, out / 'step01_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
