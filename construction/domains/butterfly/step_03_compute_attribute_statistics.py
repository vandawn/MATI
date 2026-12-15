
from __future__ import annotations

import argparse
import pandas as pd
from pathlib import Path

from common_utils import ensure_dir, write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--ontology-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    inp = Path(args.input_dir)
    out = ensure_dir(args.output_dir)
    categories = pd.read_csv(inp / 'categories.csv')
    traits = pd.read_csv(inp / 'species_trait_assignments.csv')
    images_train = pd.read_csv(inp / 'images_train_instances.csv')
    images_val = pd.read_csv(inp / 'images_val_instances.csv')
    images = pd.concat([images_train, images_val], ignore_index=True)
    image_counts = images.groupby('category_id').size().reset_index(name='num_images')

    traits = traits.merge(categories[['category_id', 'super_parent_name', 'category_name']], on=['category_id', 'category_name'], how='left')
    traits = traits.merge(image_counts, on='category_id', how='left')
    traits['num_images'] = traits['num_images'].fillna(0).astype(int)

    parent_sizes = categories.groupby('super_parent_name').size().reset_index(name='num_leafs_under_parent')
    parent_attr = traits.groupby(['super_parent_name', 'attribute_id', 'attribute_name', 'attribute_group_name', 'attribute_value_name', 'attribute_source', 'is_image_groundable']).agg(
        support_leafs=('category_id', 'nunique')
    ).reset_index()
    parent_attr = parent_attr.merge(parent_sizes, on='super_parent_name', how='left')
    parent_attr['prevalence'] = parent_attr['support_leafs'] / parent_attr['num_leafs_under_parent']

    leaf_attr = traits.copy()
    leaf_attr['support_leafs'] = 1
    leaf_attr['prevalence'] = 1.0

    write_csv(parent_attr, out / 'parent_attribute_stats.csv')
    write_csv(leaf_attr, out / 'leaf_attribute_stats.csv')
    summary = {
        'num_parent_attribute_rows': int(len(parent_attr)),
        'num_leaf_attribute_rows': int(len(leaf_attr)),
        'num_leafs': int(categories['category_id'].nunique()),
    }
    write_json(summary, out / 'step03_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
