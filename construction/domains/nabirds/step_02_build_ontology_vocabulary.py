from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, slugify, write_csv, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--domain-name', default='birds')
    parser.add_argument('--root-supercategory-name', default='bird')
    args = parser.parse_args()

    inp = Path(args.input_dir)
    out = ensure_dir(args.output_dir)
    categories = pd.read_csv(inp / 'categories.csv')
    attributes = pd.read_csv(inp / 'attributes.csv')

    domain_node_id = f'domain::{slugify(args.domain_name)}'
    root_super_name = args.root_supercategory_name
    root_super_id = f'supercat::{slugify(root_super_name)}'

    nodes = [{'node_id': domain_node_id, 'node_type': 'domain', 'name': args.domain_name}]
    edges = []

    nodes.append({'node_id': root_super_id, 'node_type': 'supercategory', 'name': root_super_name})
    edges.append({'edge_type': 'subclass_of', 'child_id': root_super_id, 'parent_id': domain_node_id})

    parent_rows = []
    for idx, parent_name in enumerate(sorted(categories['super_parent_name'].dropna().astype(str).unique().tolist()), start=1):
        node_id = f'parent::{slugify(parent_name)}'
        nodes.append({
            'node_id': node_id,
            'node_type': 'parent_category',
            'name': parent_name,
            'parent_category_id': idx,
            'root_supercategory_name': root_super_name,
        })
        edges.append({'edge_type': 'subclass_of', 'child_id': node_id, 'parent_id': root_super_id})
        parent_rows.append({
            'parent_category_id': idx,
            'parent_category_name': parent_name,
            'parent_category_node_id': node_id,
            'root_supercategory_name': root_super_name,
            'root_supercategory_node_id': root_super_id,
            'normalized_parent_category_name': normalize_text(parent_name),
        })
    parent_df = pd.DataFrame(parent_rows)

    cat_rows = []
    for rec in categories.to_dict('records'):
        category_id = int(rec['category_id'])
        category_name = str(rec['category_name'])
        parent_name = str(rec['super_parent_name'])
        parent_row = parent_df[parent_df['parent_category_name'] == parent_name].iloc[0]
        node_id = f'leaf::{slugify(category_name)}'
        nodes.append({
            'node_id': node_id,
            'node_type': 'category',
            'name': category_name,
            'category_id': category_id,
            'parent_category_name': parent_name,
            'root_supercategory_name': root_super_name,
            'raw_class_name': rec.get('raw_class_name'),
            'scientific_name': rec.get('scientific_name', ''),
            'order_name': rec.get('order_name', ''),
            'family_name': rec.get('family_name', ''),
            'genus_name': rec.get('genus_name', ''),
        })
        edges.append({'edge_type': 'subclass_of', 'child_id': node_id, 'parent_id': parent_row['parent_category_node_id']})
        cat_rows.append({
            'category_id': category_id,
            'category_name': category_name,
            'category_node_id': node_id,
            'parent_category_id': int(parent_row['parent_category_id']),
            'parent_category_name': parent_name,
            'parent_category_node_id': parent_row['parent_category_node_id'],
            'supercategory_name': root_super_name,
            'supercategory_node_id': root_super_id,
            'normalized_category_name': normalize_text(category_name),
            'scientific_name': rec.get('scientific_name', ''),
            'order_name': rec.get('order_name', ''),
            'family_name': rec.get('family_name', ''),
            'genus_name': rec.get('genus_name', ''),
        })

    attr_group_rows = []
    for ag in sorted(attributes['supercategory'].dropna().astype(str).unique().tolist()):
        node_id = f'attrgroup::{slugify(ag)}'
        nodes.append({'node_id': node_id, 'node_type': 'attribute_group', 'name': ag})
        edges.append({'edge_type': 'subclass_of', 'child_id': node_id, 'parent_id': domain_node_id})
        attr_group_rows.append({'attribute_group_node_id': node_id, 'attribute_group_name': ag})

    attr_rows = []
    for rec in attributes.to_dict('records'):
        attr_id = int(rec['attribute_id'])
        name = str(rec['attribute_name'])
        ag = str(rec.get('supercategory', 'attribute'))
        parent_id = f'attrgroup::{slugify(ag)}'
        node_id = f'attr::{slugify(name)}'
        nodes.append({
            'node_id': node_id,
            'node_type': 'attribute',
            'name': name,
            'attribute_id': attr_id,
            'attribute_group_name': ag,
            'attribute_value_name': rec.get('attribute_value_name'),
            'raw_attribute_name': rec.get('raw_attribute_name'),
            'is_image_groundable': int(rec.get('is_image_groundable', 0)),
            'attribute_source': rec.get('attribute_source', ''),
        })
        edges.append({'edge_type': 'subclass_of', 'child_id': node_id, 'parent_id': parent_id})
        attr_rows.append({
            'attribute_id': attr_id,
            'attribute_name': name,
            'attribute_node_id': node_id,
            'attribute_group_name': ag,
            'attribute_group_node_id': parent_id,
            'attribute_value_name': rec.get('attribute_value_name'),
            'raw_attribute_name': rec.get('raw_attribute_name'),
            'normalized_attribute_name': normalize_text(name),
            'is_image_groundable': int(rec.get('is_image_groundable', 0)),
            'attribute_source': rec.get('attribute_source', ''),
        })

    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=['node_id'])
    edges_df = pd.DataFrame(edges).drop_duplicates(subset=['edge_type', 'child_id', 'parent_id'])

    write_csv(pd.DataFrame([{'supercategory_node_id': root_super_id, 'supercategory_name': root_super_name}]), out / 'supercategories.csv')
    write_csv(parent_df, out / 'parent_groups.csv')
    write_csv(pd.DataFrame(attr_group_rows), out / 'attribute_groups.csv')
    write_csv(pd.DataFrame(cat_rows), out / 'category_vocab.csv')
    write_csv(pd.DataFrame(attr_rows), out / 'attribute_vocab.csv')
    write_jsonl(nodes_df.to_dict('records'), out / 'ontology_nodes.jsonl')
    write_jsonl(edges_df.to_dict('records'), out / 'ontology_edges.jsonl')

    summary = {
        'domain_node_id': domain_node_id,
        'root_supercategory_node_id': root_super_id,
        'num_parent_groups': int(len(parent_df)),
        'num_categories': int(len(cat_rows)),
        'num_attribute_groups': int(len(attr_group_rows)),
        'num_attributes': int(len(attr_rows)),
        'num_nodes': int(len(nodes_df)),
        'num_edges': int(len(edges_df)),
    }
    write_json(summary, out / 'step02_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
