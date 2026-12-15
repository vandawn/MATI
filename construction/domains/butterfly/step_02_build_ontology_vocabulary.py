
from __future__ import annotations

import argparse
import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json


def _node_id(prefix: str, name: str) -> str:
    return f"{prefix}::{normalize_text(name).replace(' ', '_')}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--domain-name', required=True)
    parser.add_argument('--root-supercategory-name', required=True)
    args = parser.parse_args()

    inp = Path(args.input_dir)
    out = ensure_dir(args.output_dir)
    categories = pd.read_csv(inp / 'categories.csv')
    attributes = pd.read_csv(inp / 'attributes.csv')

    nodes = []
    edges = []

    domain_node_id = f"domain::{normalize_text(args.domain_name)}"
    root_node_id = f"supercat::{normalize_text(args.root_supercategory_name)}"
    nodes.append({'node_id': domain_node_id, 'node_type': 'domain', 'node_name': args.domain_name})
    nodes.append({'node_id': root_node_id, 'node_type': 'root_supercategory', 'node_name': args.root_supercategory_name})
    edges.append({'source_node_id': domain_node_id, 'target_node_id': root_node_id, 'edge_type': 'contains_root'})

    for parent_name in sorted(categories['super_parent_name'].dropna().unique()):
        pid = _node_id('parent', parent_name)
        nodes.append({'node_id': pid, 'node_type': 'parent_category', 'node_name': parent_name})
        edges.append({'source_node_id': root_node_id, 'target_node_id': pid, 'edge_type': 'has_parent'})

    for rec in categories.to_dict('records'):
        lid = _node_id('leaf', rec['category_name'])
        nodes.append({'node_id': lid, 'node_type': 'leaf_category', 'node_name': rec['category_name'], 'category_id': rec['category_id']})
        edges.append({'source_node_id': _node_id('parent', rec['super_parent_name']), 'target_node_id': lid, 'edge_type': 'has_leaf'})

    attr_groups = sorted(attributes['supercategory'].dropna().unique())
    for g in attr_groups:
        gid = _node_id('attrgroup', g)
        nodes.append({'node_id': gid, 'node_type': 'attribute_group', 'node_name': g})
        edges.append({'source_node_id': root_node_id, 'target_node_id': gid, 'edge_type': 'has_attribute_group'})
    for rec in attributes.to_dict('records'):
        aid = _node_id('attr', rec['attribute_name'])
        nodes.append({'node_id': aid, 'node_type': 'attribute', 'node_name': rec['attribute_name'], 'attribute_id': rec['attribute_id'], 'is_image_groundable': rec['is_image_groundable']})
        edges.append({'source_node_id': _node_id('attrgroup', rec['supercategory']), 'target_node_id': aid, 'edge_type': 'has_attribute'})

    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=['node_id'])
    edges_df = pd.DataFrame(edges).drop_duplicates()
    write_csv(nodes_df, out / 'nodes.csv')
    write_csv(edges_df, out / 'edges.csv')
    summary = {
        'domain_node_id': domain_node_id,
        'root_supercategory_node_id': root_node_id,
        'num_parent_groups': int(categories['super_parent_name'].nunique()),
        'num_categories': int(len(categories)),
        'num_attribute_groups': int(len(attr_groups)),
        'num_attributes': int(len(attributes)),
        'num_nodes': int(len(nodes_df)),
        'num_edges': int(len(edges_df)),
    }
    write_json(summary, out / 'step02_summary.json')
    print(summary)


if __name__ == '__main__':
    from pathlib import Path
    main()
