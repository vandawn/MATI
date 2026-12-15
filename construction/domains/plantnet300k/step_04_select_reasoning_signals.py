from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, write_csv, write_json


def _safe_num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors='coerce').fillna(default)
    return pd.Series([default] * len(df), index=df.index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stats-dir', required=True)
    parser.add_argument('--ontology-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--shared-min-support', type=int, default=6)
    parser.add_argument('--shared-min-prevalence', type=float, default=0.25)
    parser.add_argument('--shared-min-leaf-coverage', type=float, default=0.40)
    parser.add_argument('--shared-min-lift', type=float, default=1.00)
    parser.add_argument('--shared-max-per-parent', type=int, default=2)
    parser.add_argument('--leaf-min-images', type=int, default=10)
    parser.add_argument('--leaf-min-clue-candidates', type=int, default=1)
    parser.add_argument('--clue-min-support', type=int, default=2)
    parser.add_argument('--clue-min-prevalence', type=float, default=0.20)
    parser.add_argument('--clue-min-gap', type=float, default=0.10)
    parser.add_argument('--clue-min-wilson-lower', type=float, default=0.10)
    parser.add_argument('--clue-max-parent-prevalence', type=float, default=0.85)
    parser.add_argument('--clue-max-per-leaf', type=int, default=3)
    args = parser.parse_args()

    stats_dir = Path(args.stats_dir)
    ont_dir = Path(args.ontology_dir)
    out = ensure_dir(args.output_dir)

    shared_stats = pd.read_csv(stats_dir / 'category_attribute_stats.csv')
    leaf_stats = pd.read_csv(stats_dir / 'leaf_attribute_clue_stats.csv')
    leaf_support = pd.read_csv(stats_dir / 'leaf_support.csv')
    categories = pd.read_csv(ont_dir / 'category_vocab.csv')

    shared_mask = (
        (_safe_num(shared_stats, 'pair_instance_support') >= args.shared_min_support)
        & (_safe_num(shared_stats, 'prevalence_in_category') >= args.shared_min_prevalence)
        & (_safe_num(shared_stats, 'leaf_coverage') >= args.shared_min_leaf_coverage)
        & (_safe_num(shared_stats, 'lift', 1.0) >= args.shared_min_lift)
    )
    shared = shared_stats.loc[shared_mask].copy()
    shared = shared.sort_values(['category_id', 'leaf_coverage', 'prevalence_in_category', 'pair_instance_support'], ascending=[True, False, False, False])
    shared = shared.groupby('category_id').head(args.shared_max_per_parent).copy()
    shared['selection_type'] = 'shared_property'

    strict_parent_ids = set(shared['category_id'].tolist()) if not shared.empty else set()
    fallback_candidates = shared_stats[
        (_safe_num(shared_stats, 'pair_instance_support') >= 1)
        & (_safe_num(shared_stats, 'prevalence_in_category') >= max(0.10, args.shared_min_prevalence * 0.4))
        & (_safe_num(shared_stats, 'leaf_coverage') >= max(0.25, args.shared_min_leaf_coverage * 0.5))
    ].copy()
    if not fallback_candidates.empty:
        fallback_candidates = fallback_candidates.sort_values(['category_id', 'leaf_coverage', 'prevalence_in_category', 'pair_instance_support'], ascending=[True, False, False, False])
        fallback = fallback_candidates.groupby('category_id').head(1).copy()
        fallback = fallback[~fallback['category_id'].isin(strict_parent_ids)].copy()
        fallback['selection_type'] = 'shared_property_fallback'
        shared = pd.concat([shared, fallback], ignore_index=True)

    subtype = leaf_support[
        (_safe_num(leaf_support, 'leaf_image_count') >= args.leaf_min_images)
        & (_safe_num(leaf_support, 'num_candidate_clues') >= args.leaf_min_clue_candidates)
    ].copy()

    # leaf_support from step03 already carries parent/category metadata.
    # Only backfill from category_vocab if any of these fields are missing.
    required_cols = ['category_name', 'category_node_id', 'parent_category_id', 'parent_category_name']
    missing_cols = [c for c in required_cols if c not in subtype.columns]
    if missing_cols:
        subtype = subtype.merge(
            categories[['category_id', 'category_name', 'category_node_id', 'parent_category_id', 'parent_category_name']],
            on='category_id',
            how='left'
        )

    # Normalize possible pandas suffixes after merge (e.g. parent_category_id_x/_y).
    for base in required_cols:
        if base not in subtype.columns:
            left = f'{base}_x'
            right = f'{base}_y'
            if left in subtype.columns and right in subtype.columns:
                subtype[base] = subtype[left].combine_first(subtype[right])
            elif left in subtype.columns:
                subtype[base] = subtype[left]
            elif right in subtype.columns:
                subtype[base] = subtype[right]

    subtype = subtype.rename(columns={
        'category_id': 'leaf_category_id',
        'category_name': 'leaf_name',
        'category_node_id': 'leaf_node_id',
    })
    subtype['category_id'] = subtype['parent_category_id']
    subtype['category_name'] = subtype['parent_category_name']
    subtype['selection_type'] = 'subtype_leaf'

    selected_leaf_ids = set(subtype['leaf_category_id'].tolist()) if not subtype.empty else set()
    shared_pairs = set(zip(shared['category_id'], shared['attribute_id'])) if not shared.empty else set()

    clue_mask = (
        (_safe_num(leaf_stats, 'leaf_pair_instance_support') >= args.clue_min_support)
        & (_safe_num(leaf_stats, 'prevalence_in_leaf') >= args.clue_min_prevalence)
        & (_safe_num(leaf_stats, 'sibling_gap') >= args.clue_min_gap)
        & (_safe_num(leaf_stats, 'wilson_lower') >= args.clue_min_wilson_lower)
        & (_safe_num(leaf_stats, 'prevalence_in_parent') <= args.clue_max_parent_prevalence)
        & (_safe_num(leaf_stats, 'contains_leaf_or_parent_token') == 0)
        & (_safe_num(leaf_stats, 'is_image_groundable') == 1)
        & (leaf_stats['category_id'].isin(selected_leaf_ids))
        & (~pd.Series(list(zip(leaf_stats['parent_category_id'], leaf_stats['attribute_id']))).isin(shared_pairs))
    )
    clues = leaf_stats.loc[clue_mask].copy()
    clues = clues.sort_values(['parent_category_id', 'category_id', 'sibling_gap', 'prevalence_in_leaf', 'leaf_pair_instance_support'], ascending=[True, True, False, False, False])
    clues = clues.groupby(['parent_category_id', 'category_id']).head(args.clue_max_per_leaf).copy()
    clues = clues.rename(columns={
        'leaf_category_id': 'leaf_category_id',
        'category_id': 'leaf_category_id',
        'category_name': 'leaf_name',
        'attribute_id': 'clue_attribute_id',
        'attribute_name': 'clue_attribute_name',
        'attribute_node_id': 'clue_attribute_node_id',
    })
    clues['selection_type'] = 'visual_clue'

    selected_leaf_pairs = set(zip(clues['parent_category_id'], clues['leaf_category_id'])) if not clues.empty else set()
    fallback_leaf_pool = leaf_stats[
        (_safe_num(leaf_stats, 'leaf_pair_instance_support') >= 1)
        & (_safe_num(leaf_stats, 'prevalence_in_leaf') >= 0.10)
        & (_safe_num(leaf_stats, 'contains_leaf_or_parent_token') == 0)
        & (_safe_num(leaf_stats, 'is_image_groundable') == 1)
        & (leaf_stats['category_id'].isin(selected_leaf_ids))
    ].copy()
    if not fallback_leaf_pool.empty:
        fallback_leaf_pool = fallback_leaf_pool.sort_values(['parent_category_id', 'category_id', 'sibling_gap', 'prevalence_in_leaf', 'leaf_pair_instance_support'], ascending=[True, True, False, False, False])
        fallback_leaf = fallback_leaf_pool.groupby(['parent_category_id', 'category_id']).head(1).copy()
        fallback_leaf = fallback_leaf.rename(columns={
            'category_id': 'leaf_category_id',
            'category_name': 'leaf_name',
            'attribute_id': 'clue_attribute_id',
            'attribute_name': 'clue_attribute_name',
            'attribute_node_id': 'clue_attribute_node_id',
        })
        fallback_leaf['selection_type'] = 'visual_clue_fallback'
        fallback_leaf = fallback_leaf[[
            'parent_category_id', 'parent_category_name', 'leaf_category_id', 'leaf_name',
            'clue_attribute_id', 'clue_attribute_name', 'clue_attribute_node_id', 'is_image_groundable',
            'leaf_pair_instance_support', 'prevalence_in_leaf', 'prevalence_in_parent', 'sibling_gap', 'wilson_lower', 'selection_type'
        ]]
        fallback_leaf = fallback_leaf[[pair not in selected_leaf_pairs for pair in zip(fallback_leaf['parent_category_id'], fallback_leaf['leaf_category_id'])]].copy()
        clues = pd.concat([clues, fallback_leaf], ignore_index=True)

    parents_with_shared = set(shared['category_id'].tolist()) if not shared.empty else set()
    leaf_counts_per_parent = clues.groupby('parent_category_id')['leaf_category_id'].nunique().to_dict() if not clues.empty else {}
    valid_parent_ids = {pid for pid, n in leaf_counts_per_parent.items() if n >= 2} & parents_with_shared

    shared = shared[shared['category_id'].isin(valid_parent_ids)].copy()
    subtype = subtype[subtype['category_id'].isin(valid_parent_ids)].copy()
    clues = clues[clues['parent_category_id'].isin(valid_parent_ids)].copy()

    write_csv(shared, out / 'selected_shared_properties.csv')
    write_csv(subtype, out / 'selected_subtype_candidates.csv')
    write_csv(clues, out / 'selected_visual_clue_attributes.csv')

    parent_summary = pd.DataFrame({'category_id': sorted(valid_parent_ids)})
    if not parent_summary.empty:
        parent_summary = parent_summary.merge(shared[['category_id', 'category_name']].drop_duplicates(), on='category_id', how='left')
        parent_summary['num_shared_properties'] = parent_summary['category_id'].map(shared.groupby('category_id').size()).fillna(0).astype(int)
        parent_summary['num_selected_leaves'] = parent_summary['category_id'].map(subtype.groupby('category_id').size()).fillna(0).astype(int)
        parent_summary['num_visual_clues'] = parent_summary['category_id'].map(clues.groupby('parent_category_id').size()).fillna(0).astype(int)
    write_csv(parent_summary, out / 'category_selection_summary.csv')

    summary = {
        'num_parent_categories': int(len(valid_parent_ids)),
        'num_shared_properties': int(len(shared)),
        'num_selected_leaves': int(len(subtype)),
        'num_selected_visual_clues': int(len(clues)),
    }
    write_json(summary, out / 'step04_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
