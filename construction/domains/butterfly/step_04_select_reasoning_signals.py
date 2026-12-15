
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stats-dir', required=True)
    parser.add_argument('--ontology-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--shared-min-support', type=int, default=2)
    parser.add_argument('--shared-min-prevalence', type=float, default=0.60)
    parser.add_argument('--shared-max-per-parent', type=int, default=2)
    parser.add_argument('--leaf-min-images', type=int, default=20)
    args = parser.parse_args()

    stats = Path(args.stats_dir)
    out = ensure_dir(args.output_dir)
    parent_attr = pd.read_csv(stats / 'parent_attribute_stats.csv')
    leaf_attr = pd.read_csv(stats / 'leaf_attribute_stats.csv')

    # shared properties: non-image-groundable, common within genus
    shared = parent_attr[
        (parent_attr['is_image_groundable'] == 0)
        & (parent_attr['support_leafs'] >= args.shared_min_support)
        & (parent_attr['prevalence'] >= args.shared_min_prevalence)
    ].copy()
    shared = shared.sort_values(['super_parent_name', 'prevalence', 'support_leafs', 'attribute_name'], ascending=[True, False, False, True])
    shared = shared.groupby('super_parent_name').head(args.shared_max_per_parent).reset_index(drop=True)

    # image-groundable leaf clues, prefer attributes not universal in parent
    parent_prev = parent_attr[['super_parent_name', 'attribute_id', 'prevalence']].rename(columns={'prevalence': 'parent_prevalence'})
    leaf_img = leaf_attr[leaf_attr['is_image_groundable'] == 1].copy()
    leaf_img = leaf_img.merge(parent_prev, on=['super_parent_name', 'attribute_id'], how='left')
    leaf_img['parent_prevalence'] = leaf_img['parent_prevalence'].fillna(1.0)
    leaf_img = leaf_img[leaf_img['parent_prevalence'] < 1.0].copy()
    leaf_img = leaf_img.sort_values(['category_id', 'parent_prevalence', 'attribute_name'], ascending=[True, True, True])
    selected_visual = leaf_img.groupby('category_id').head(1).reset_index(drop=True)

    # selected leaves: enough images, have visual clue, parent has >=2 leaves and >=1 shared property
    leaf_counts = leaf_attr[['category_id', 'category_name', 'super_parent_name', 'num_images']].drop_duplicates()
    leaf_counts = leaf_counts[leaf_counts['num_images'] >= args.leaf_min_images].copy()
    leaf_counts = leaf_counts.merge(selected_visual[['category_id']].drop_duplicates(), on='category_id', how='inner')
    valid_parents = shared['super_parent_name'].drop_duplicates().tolist()
    leaf_counts = leaf_counts[leaf_counts['super_parent_name'].isin(valid_parents)].copy()
    parent_leafs = leaf_counts.groupby('super_parent_name')['category_id'].nunique().reset_index(name='num_selected_leaves_under_parent')
    valid_parents2 = parent_leafs[parent_leafs['num_selected_leaves_under_parent'] >= 2]['super_parent_name'].tolist()
    selected_leaves = leaf_counts[leaf_counts['super_parent_name'].isin(valid_parents2)].copy().reset_index(drop=True)

    # filter shared and visual to final selected parents/leaves
    shared = shared[shared['super_parent_name'].isin(valid_parents2)].copy().reset_index(drop=True)
    selected_visual = selected_visual[selected_visual['category_id'].isin(set(selected_leaves['category_id']))].copy().reset_index(drop=True)

    write_csv(shared, out / 'selected_shared_properties.csv')
    write_csv(selected_visual, out / 'selected_visual_clues.csv')
    write_csv(selected_leaves, out / 'selected_leaves.csv')
    summary = {
        'num_parent_categories': int(len(set(valid_parents2))),
        'num_shared_properties': int(len(shared)),
        'num_selected_leaves': int(len(selected_leaves)),
        'num_selected_visual_clues': int(len(selected_visual)),
    }
    write_json(summary, out / 'step04_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
