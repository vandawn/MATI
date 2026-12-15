
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json, write_jsonl


def _safe_int01(x) -> int:
    try:
        if pd.isna(x):
            return 0
    except Exception:
        pass
    try:
        return int(float(x))
    except Exception:
        return 0


def _leaf_node_id(name: str) -> str:
    return f"leaf::{normalize_text(name).replace(' ', '_')}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--step01-dir', required=True)
    parser.add_argument('--step02-dir', required=True)
    parser.add_argument('--step04-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--domain-name', required=True)
    parser.add_argument('--root-supercategory-name', required=True)
    parser.add_argument('--min-clues-per-instance', type=int, default=1)
    args = parser.parse_args()

    s1 = Path(args.step01_dir)
    s4 = Path(args.step04_dir)
    out = ensure_dir(args.output_dir)

    categories = pd.read_csv(s1 / 'categories.csv')
    images = pd.concat([
        pd.read_csv(s1 / 'images_train_instances.csv'),
        pd.read_csv(s1 / 'images_val_instances.csv')
    ], ignore_index=True)
    selected_leaves = pd.read_csv(s4 / 'selected_leaves.csv')
    selected_visual = pd.read_csv(s4 / 'selected_visual_clues.csv')
    shared = pd.read_csv(s4 / 'selected_shared_properties.csv')

    leaf_keep = set(selected_leaves['category_id'].tolist())
    categories = categories[categories['category_id'].isin(leaf_keep)].copy()
    images = images[images['category_id'].isin(leaf_keep)].copy()

    clue_map = selected_visual.groupby('category_id').apply(
        lambda g: list(dict.fromkeys(g['attribute_name'].astype(str).tolist()))
    ).to_dict()

    bindings_rows = []
    for rec in images.to_dict('records'):
        clue_names = clue_map.get(rec['category_id'], [])
        if len(clue_names) < args.min_clues_per_instance:
            continue
        bindings_rows.append({
            'leaf_node_id': _leaf_node_id(rec['category_name']),
            'leaf_name': rec['category_name'],
            'parent_category_name': rec['super_parent_name'],
            'item_id': rec['image_id'],
            'image_path': rec['image_path_full'],
            'bbox': json.dumps([]),
            'visual_clue_attribute_names': json.dumps(clue_names, ensure_ascii=False),
            'viewpoint_name': '',
        })
    bindings_df = pd.DataFrame(bindings_rows)

    shared_rows = []
    for rec in shared.to_dict('records'):
        shared_rows.append({
            'parent_category_name': rec['super_parent_name'],
            'attribute_name': rec['attribute_name'],
            'attribute_group_name': rec['attribute_group_name'],
            'attribute_node_id': f"attr::{normalize_text(rec['attribute_name']).replace(' ', '_')}",
            'is_image_groundable': _safe_int01(rec.get('is_image_groundable', 0)),
        })
    shared_df = pd.DataFrame(shared_rows).drop_duplicates()

    leaf_rows = []
    vis_group = selected_visual.groupby('category_id')
    for rec in categories.to_dict('records'):
        clues = []
        if rec['category_id'] in vis_group.groups:
            sub = vis_group.get_group(rec['category_id'])
            for _, r in sub.iterrows():
                clues.append({
                    'attribute_name': r['attribute_name'],
                    'attribute_group_name': r['attribute_group_name'],
                    'attribute_node_id': f"attr::{normalize_text(str(r['attribute_name'])).replace(' ', '_')}",
                    'is_image_groundable': _safe_int01(r.get('is_image_groundable', 0)),
                })
        leaf_rows.append({
            'leaf_node_id': _leaf_node_id(rec['category_name']),
            'leaf_name': rec['category_name'],
            'parent_category_name': rec['super_parent_name'],
            'family_name': rec.get('family_name', ''),
            'subfamily_name': rec.get('subfamily_name', ''),
            'visual_clues': json.dumps(clues, ensure_ascii=False),
        })
    leaf_df = pd.DataFrame(leaf_rows)

    # minimal world model node/edge/rule exports
    nodes = [{'node_id': f"domain::{args.domain_name}", 'node_type': 'domain', 'node_name': args.domain_name},
             {'node_id': f"supercat::{normalize_text(args.root_supercategory_name)}", 'node_type': 'root_supercategory', 'node_name': args.root_supercategory_name}]
    edges = []
    rules = []
    for parent_name in sorted(categories['super_parent_name'].unique()):
        pid = f"parent::{normalize_text(parent_name).replace(' ', '_')}"
        nodes.append({'node_id': pid, 'node_type': 'parent_category', 'node_name': parent_name})
        edges.append({'source_node_id': f"supercat::{normalize_text(args.root_supercategory_name)}", 'target_node_id': pid, 'edge_type': 'has_parent'})
        rules.append({'rule_type': 'root_rule', 'text': f'All {parent_name} are {args.root_supercategory_name}.'})
    for rec in leaf_df.to_dict('records'):
        nodes.append({'node_id': rec['leaf_node_id'], 'node_type': 'leaf_category', 'node_name': rec['leaf_name']})
        edges.append({'source_node_id': f"parent::{normalize_text(rec['parent_category_name']).replace(' ', '_')}", 'target_node_id': rec['leaf_node_id'], 'edge_type': 'has_leaf'})
        rules.append({'rule_type': 'leaf_rule', 'text': f"{rec['leaf_name']} belongs to {rec['parent_category_name']}."})

    write_csv(pd.DataFrame(nodes).drop_duplicates(subset=['node_id']), out / 'world_model_nodes.csv')
    write_csv(pd.DataFrame(edges).drop_duplicates(), out / 'world_model_edges.csv')
    write_jsonl(rules, out / 'world_model_rules.jsonl')
    write_csv(bindings_df, out / 'leaf_instance_bindings.csv')
    write_csv(shared_df, out / 'parent_shared_properties.csv')
    write_csv(leaf_df, out / 'leaf_visual_clues.csv')
    summary = {
        'num_nodes': int(pd.DataFrame(nodes).drop_duplicates(subset=['node_id']).shape[0]),
        'num_edges': int(pd.DataFrame(edges).drop_duplicates().shape[0]),
        'num_attributes': int(shared_df['attribute_name'].nunique() if not shared_df.empty else 0),
        'num_rules': int(len(rules)),
        'num_leaf_instance_bindings': int(len(bindings_df)),
    }
    write_json(summary, out / 'step05_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
