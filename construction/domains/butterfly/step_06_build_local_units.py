
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, iter_jsonl, normalize_text, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--world-model-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--domain-name', required=True)
    parser.add_argument('--group-mode', default='genus')
    parser.add_argument('--min-support-leaves', type=int, default=2)
    parser.add_argument('--min-query-leaves', type=int, default=1)
    parser.add_argument('--min-images-per-leaf', type=int, default=20)
    parser.add_argument('--max-leaves-per-erlou', type=int, default=8)
    args = parser.parse_args()

    wd = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)
    bindings = pd.read_csv(wd / 'leaf_instance_bindings.csv')
    shared = pd.read_csv(wd / 'parent_shared_properties.csv')
    leaves = pd.read_csv(wd / 'leaf_visual_clues.csv')

    leaf_img_counts = bindings.groupby('leaf_node_id').size().reset_index(name='num_images')
    leaves = leaves.merge(leaf_img_counts, on='leaf_node_id', how='left')
    leaves['num_images'] = leaves['num_images'].fillna(0).astype(int)
    leaves = leaves[leaves['num_images'] >= args.min_images_per_leaf].copy()

    shared_by_parent = defaultdict(list)
    if not shared.empty:
        for rec in shared.to_dict('records'):
            shared_by_parent[rec['parent_category_name']].append(rec)

    erlous = []
    for parent_name, sub in leaves.groupby('parent_category_name'):
        leaf_records = sub.to_dict('records')
        if len(leaf_records) < args.min_support_leaves + args.min_query_leaves:
            continue
        leaf_records = sorted(leaf_records, key=lambda x: (-x['num_images'], x['leaf_name']))[:args.max_leaves_per_erlou]
        if len(leaf_records) < args.min_support_leaves + args.min_query_leaves:
            continue
        all_clues = []
        formatted_leaves = []
        for rec in leaf_records:
            try:
                clues = json.loads(rec['visual_clues']) if rec.get('visual_clues') else []
            except Exception:
                clues = []
            all_clues.extend([c.get('attribute_name', '') for c in clues if isinstance(c, dict)])
            formatted_leaves.append({
                'leaf_node_id': rec['leaf_node_id'],
                'leaf_name': rec['leaf_name'],
                'model_family': rec['leaf_name'],
                'type_name': rec.get('family_name', ''),
                'visual_clues': clues,
            })
        shared_props = shared_by_parent.get(parent_name, [])
        if not shared_props:
            continue
        anchor_visual_clue = Counter([x for x in all_clues if x]).most_common(1)[0][0] if any(all_clues) else ''
        erlou = {
            'erlou_id': f"erlou::{normalize_text(parent_name).replace(' ', '_')}",
            'domain': args.domain_name,
            'root_supercategory_name': 'butterfly',
            'parent_category_name': parent_name,
            'local_group_name': parent_name,
            'anchor_visual_clue': anchor_visual_clue,
            'shared_properties': shared_props,
            'leaves': formatted_leaves,
        }
        erlous.append(erlou)

    write_jsonl(erlous, out / 'erlous.jsonl')
    summary = {'num_erlous': int(len(erlous))}
    write_json(summary, out / 'step06_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
