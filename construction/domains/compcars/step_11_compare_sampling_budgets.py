from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def iter_jsonl(path: str | Path):
    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def _get_case_leaf(case: dict) -> str | None:
    return case.get('gold_leaf') or case.get('leaf_name') or case.get('target_leaf')


def _get_case_item(case: dict) -> str | None:
    return case.get('item_id') or case.get('annotation_id') or case.get('image_id')


def _load_erlous(root: Path) -> tuple[dict[str, dict], pd.DataFrame]:
    erlou_path = root / 'step06_erlou' / 'erlous.jsonl'
    erlou_summary_path = root / 'step06_erlou' / 'erlou_summary.csv'

    erlou_records = list(iter_jsonl(erlou_path)) if erlou_path.exists() else []
    erlou_df = pd.read_csv(erlou_summary_path) if erlou_summary_path.exists() else pd.DataFrame()

    erlou_map: dict[str, dict] = {}
    for rec in erlou_records:
        leaves = rec.get('leaves', []) or []
        erlou_map[rec['erlou_id']] = {
            'erlou_id': rec['erlou_id'],
            'parent_category_name': rec.get('parent_category_name'),
            'root_supercategory_name': rec.get('root_supercategory_name'),
            'num_available_leaves': len(leaves),
            'available_leaves': [x.get('leaf_name') for x in leaves if x.get('leaf_name')],
            'num_shared_properties': len(rec.get('shared_properties', []) or []),
        }

    if erlou_df is not None and not erlou_df.empty:
        for rec in erlou_df.to_dict('records'):
            erlou_id = rec.get('erlou_id')
            if not erlou_id:
                continue
            cur = erlou_map.setdefault(erlou_id, {'erlou_id': erlou_id, 'available_leaves': []})
            for k in ['parent_category_name', 'root_supercategory_name', 'num_shared_properties']:
                if cur.get(k) in (None, '', []):
                    cur[k] = rec.get(k)
            if not cur.get('num_available_leaves'):
                if 'num_leaves' in rec and pd.notna(rec['num_leaves']):
                    cur['num_available_leaves'] = int(rec['num_leaves'])
    return erlou_map, erlou_df


def _episode_to_erlou_id(ep: dict) -> str:
    if ep.get('erlou_id'):
        return ep['erlou_id']
    eid = str(ep.get('episode_id', ''))
    if '::epi::' in eid:
        return eid.split('::epi::')[0]
    return ep.get('world_model_id') or eid


def analyze_run(run_root: Path, label: str) -> dict[str, Any]:
    episodes_path = run_root / 'step07_episodes' / 'episodes.jsonl'
    if not episodes_path.exists():
        raise FileNotFoundError(f'Missing episodes file: {episodes_path}')

    erlou_map, _ = _load_erlous(run_root)
    episodes = list(iter_jsonl(episodes_path))

    erlou_stats: dict[str, dict[str, Any]] = {}
    global_leaf_pair_counter: Counter[tuple[str | None, str | None]] = Counter()
    global_item_pair_counter: Counter[tuple[str | None, str | None]] = Counter()

    for ep in episodes:
        erlou_id = _episode_to_erlou_id(ep)
        parent_name = ep.get('world_model_structured', {}).get('parent_category_name')
        available = erlou_map.get(erlou_id, {})

        st = erlou_stats.setdefault(
            erlou_id,
            {
                'erlou_id': erlou_id,
                'parent_category_name': available.get('parent_category_name') or parent_name,
                'root_supercategory_name': available.get('root_supercategory_name'),
                'num_available_leaves': int(available.get('num_available_leaves') or len(ep.get('world_model_structured', {}).get('leaves', []) or [])),
                'available_leaves': set(available.get('available_leaves', []) or [x.get('leaf_name') for x in ep.get('world_model_structured', {}).get('leaves', []) if x.get('leaf_name')]),
                'num_shared_properties': int(available.get('num_shared_properties') or len(ep.get('world_model_structured', {}).get('shared_property_hypotheses', []) or [])),
                'num_episodes': 0,
                'support_leaves_seen': set(),
                'query_leaves_seen': set(),
                'union_leaves_seen': set(),
                'support_items_seen': set(),
                'query_items_seen': set(),
                'ordered_leaf_pairs': Counter(),
                'unordered_leaf_pairs': Counter(),
                'ordered_item_pairs': Counter(),
            },
        )
        st['num_episodes'] += 1

        support_cases = ep.get('support_cases', []) or []
        query_cases = ep.get('query_cases', []) or []
        if not support_cases or not query_cases:
            continue

        # Current pipeline uses support_k=1 and query_k=1, but we keep the loop robust.
        for s in support_cases:
            s_leaf = _get_case_leaf(s)
            s_item = _get_case_item(s)
            if s_leaf:
                st['support_leaves_seen'].add(s_leaf)
                st['union_leaves_seen'].add(s_leaf)
            if s_item:
                st['support_items_seen'].add(str(s_item))

            for q in query_cases:
                q_leaf = _get_case_leaf(q)
                q_item = _get_case_item(q)
                if q_leaf:
                    st['query_leaves_seen'].add(q_leaf)
                    st['union_leaves_seen'].add(q_leaf)
                if q_item:
                    st['query_items_seen'].add(str(q_item))

                ordered_leaf_pair = (s_leaf, q_leaf)
                unordered_leaf_pair = tuple(sorted([x for x in [s_leaf, q_leaf] if x is not None]))
                ordered_item_pair = (str(s_item) if s_item is not None else None, str(q_item) if q_item is not None else None)

                st['ordered_leaf_pairs'][ordered_leaf_pair] += 1
                st['ordered_item_pairs'][ordered_item_pair] += 1
                if unordered_leaf_pair:
                    st['unordered_leaf_pairs'][unordered_leaf_pair] += 1

                global_leaf_pair_counter[ordered_leaf_pair] += 1
                global_item_pair_counter[ordered_item_pair] += 1

    erlou_rows = []
    for erlou_id, st in erlou_stats.items():
        total_eps = int(st['num_episodes'])
        num_available_leaves = int(st['num_available_leaves'] or len(st['available_leaves']))
        support_cov = len(st['support_leaves_seen']) / num_available_leaves if num_available_leaves else 0.0
        query_cov = len(st['query_leaves_seen']) / num_available_leaves if num_available_leaves else 0.0
        union_cov = len(st['union_leaves_seen']) / num_available_leaves if num_available_leaves else 0.0

        unique_ordered_leaf_pairs = len(st['ordered_leaf_pairs'])
        unique_ordered_item_pairs = len(st['ordered_item_pairs'])
        leaf_pair_repeat_rate = 1.0 - (unique_ordered_leaf_pairs / total_eps) if total_eps else 0.0
        item_pair_repeat_rate = 1.0 - (unique_ordered_item_pairs / total_eps) if total_eps else 0.0

        top_leaf_pair, top_leaf_pair_count = (None, 0)
        if st['ordered_leaf_pairs']:
            top_leaf_pair, top_leaf_pair_count = st['ordered_leaf_pairs'].most_common(1)[0]

        top_item_pair, top_item_pair_count = (None, 0)
        if st['ordered_item_pairs']:
            top_item_pair, top_item_pair_count = st['ordered_item_pairs'].most_common(1)[0]

        erlou_rows.append({
            'label': label,
            'erlou_id': erlou_id,
            'parent_category_name': st.get('parent_category_name'),
            'root_supercategory_name': st.get('root_supercategory_name'),
            'num_shared_properties': st.get('num_shared_properties', 0),
            'num_available_leaves': num_available_leaves,
            'num_episodes': total_eps,
            'unique_support_leaves': len(st['support_leaves_seen']),
            'unique_query_leaves': len(st['query_leaves_seen']),
            'unique_union_leaves': len(st['union_leaves_seen']),
            'support_leaf_coverage': round(support_cov, 6),
            'query_leaf_coverage': round(query_cov, 6),
            'union_leaf_coverage': round(union_cov, 6),
            'unique_support_items': len(st['support_items_seen']),
            'unique_query_items': len(st['query_items_seen']),
            'unique_ordered_leaf_pairs': unique_ordered_leaf_pairs,
            'unique_ordered_item_pairs': unique_ordered_item_pairs,
            'leaf_pair_repeat_rate': round(leaf_pair_repeat_rate, 6),
            'item_pair_repeat_rate': round(item_pair_repeat_rate, 6),
            'top_leaf_pair': ' || '.join([x for x in top_leaf_pair if x]) if top_leaf_pair else None,
            'top_leaf_pair_count': top_leaf_pair_count,
            'top_item_pair': ' || '.join([x for x in top_item_pair if x]) if top_item_pair else None,
            'top_item_pair_count': top_item_pair_count,
        })

    erlou_df = pd.DataFrame(erlou_rows).sort_values(['parent_category_name', 'erlou_id']).reset_index(drop=True)

    num_episodes = len(episodes)
    num_erlous = len(erlou_df)
    episodes_per_erlou_mean = float(erlou_df['num_episodes'].mean()) if not erlou_df.empty else 0.0
    episodes_per_erlou_min = int(erlou_df['num_episodes'].min()) if not erlou_df.empty else 0
    episodes_per_erlou_max = int(erlou_df['num_episodes'].max()) if not erlou_df.empty else 0
    unique_leaf_pairs_global = len(global_leaf_pair_counter)
    unique_item_pairs_global = len(global_item_pair_counter)

    run_summary = {
        'label': label,
        'run_root': str(run_root),
        'num_episodes': num_episodes,
        'num_erlous': num_erlous,
        'episodes_per_erlou_mean': round(episodes_per_erlou_mean, 6),
        'episodes_per_erlou_min': episodes_per_erlou_min,
        'episodes_per_erlou_max': episodes_per_erlou_max,
        'unique_leaf_pairs_global': unique_leaf_pairs_global,
        'unique_item_pairs_global': unique_item_pairs_global,
        'leaf_pair_repeat_rate_global': round(1.0 - (unique_leaf_pairs_global / num_episodes), 6) if num_episodes else 0.0,
        'item_pair_repeat_rate_global': round(1.0 - (unique_item_pairs_global / num_episodes), 6) if num_episodes else 0.0,
        'support_leaf_coverage_mean': round(float(erlou_df['support_leaf_coverage'].mean()), 6) if not erlou_df.empty else 0.0,
        'query_leaf_coverage_mean': round(float(erlou_df['query_leaf_coverage'].mean()), 6) if not erlou_df.empty else 0.0,
        'union_leaf_coverage_mean': round(float(erlou_df['union_leaf_coverage'].mean()), 6) if not erlou_df.empty else 0.0,
        'num_erlous_full_union_coverage': int((erlou_df['union_leaf_coverage'] >= 0.999999).sum()) if not erlou_df.empty else 0,
        'num_erlous_full_support_coverage': int((erlou_df['support_leaf_coverage'] >= 0.999999).sum()) if not erlou_df.empty else 0,
        'num_erlous_full_query_coverage': int((erlou_df['query_leaf_coverage'] >= 0.999999).sum()) if not erlou_df.empty else 0,
    }

    top_leaf_pair_rows = []
    for (s_leaf, q_leaf), cnt in global_leaf_pair_counter.most_common(50):
        top_leaf_pair_rows.append({
            'label': label,
            'support_leaf': s_leaf,
            'query_leaf': q_leaf,
            'count': cnt,
        })

    top_item_pair_rows = []
    for (s_item, q_item), cnt in global_item_pair_counter.most_common(50):
        top_item_pair_rows.append({
            'label': label,
            'support_item_id': s_item,
            'query_item_id': q_item,
            'count': cnt,
        })

    return {
        'summary': run_summary,
        'erlou_df': erlou_df,
        'top_leaf_pair_df': pd.DataFrame(top_leaf_pair_rows),
        'top_item_pair_df': pd.DataFrame(top_item_pair_rows),
    }


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    summary_df = pd.DataFrame([a['summary'], b['summary']])

    erlou_df = pd.concat([a['erlou_df'], b['erlou_df']], ignore_index=True)
    wide = erlou_df.pivot_table(
        index=['erlou_id', 'parent_category_name', 'root_supercategory_name', 'num_available_leaves', 'num_shared_properties'],
        columns='label',
        values=['num_episodes', 'unique_support_leaves', 'unique_query_leaves', 'unique_union_leaves', 'support_leaf_coverage', 'query_leaf_coverage', 'union_leaf_coverage', 'unique_support_items', 'unique_query_items', 'unique_ordered_leaf_pairs', 'unique_ordered_item_pairs', 'leaf_pair_repeat_rate', 'item_pair_repeat_rate'],
        aggfunc='first'
    )
    wide.columns = ['__'.join(map(str, col)) for col in wide.columns]
    wide = wide.reset_index()

    a_label = a['summary']['label']
    b_label = b['summary']['label']
    for base_col in ['num_episodes', 'support_leaf_coverage', 'query_leaf_coverage', 'union_leaf_coverage', 'unique_ordered_leaf_pairs', 'unique_ordered_item_pairs', 'leaf_pair_repeat_rate', 'item_pair_repeat_rate']:
        col_a = f'{base_col}__{a_label}'
        col_b = f'{base_col}__{b_label}'
        if col_a in wide.columns and col_b in wide.columns:
            wide[f'delta__{base_col}__{b_label}_minus_{a_label}'] = wide[col_b] - wide[col_a]

    compare_json = {
        'run_a': a['summary'],
        'run_b': b['summary'],
        'delta': {},
    }
    for key in [
        'num_episodes',
        'unique_leaf_pairs_global',
        'unique_item_pairs_global',
        'support_leaf_coverage_mean',
        'query_leaf_coverage_mean',
        'union_leaf_coverage_mean',
        'leaf_pair_repeat_rate_global',
        'item_pair_repeat_rate_global',
    ]:
        compare_json['delta'][key] = round(float(b['summary'][key]) - float(a['summary'][key]), 6)

    top_leaf_pairs = pd.concat([a['top_leaf_pair_df'], b['top_leaf_pair_df']], ignore_index=True)
    top_item_pairs = pd.concat([a['top_item_pair_df'], b['top_item_pair_df']], ignore_index=True)
    return summary_df, wide, top_leaf_pairs, compare_json, top_item_pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-a-root', required=True, help='Processed output root for budget/config A')
    parser.add_argument('--run-b-root', required=True, help='Processed output root for budget/config B')
    parser.add_argument('--label-a', default='run_a')
    parser.add_argument('--label-b', default='run_b')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    run_a_root = Path(args.run_a_root)
    run_b_root = Path(args.run_b_root)
    out = ensure_dir(args.output_dir)

    a = analyze_run(run_a_root, args.label_a)
    b = analyze_run(run_b_root, args.label_b)

    summary_df, erlou_compare_df, top_leaf_pairs_df, compare_json, top_item_pairs_df = compare_runs(a, b)

    write_csv(summary_df, out / 'step11_run_level_summary.csv')
    write_csv(pd.concat([a['erlou_df'], b['erlou_df']], ignore_index=True), out / 'step11_per_run_erlou_metrics.csv')
    write_csv(erlou_compare_df, out / 'step11_erlou_comparison_wide.csv')
    write_csv(top_leaf_pairs_df, out / 'step11_top_leaf_pairs.csv')
    write_csv(top_item_pairs_df, out / 'step11_top_item_pairs.csv')
    write_json(compare_json, out / 'step11_summary.json')

    print({
        'run_a_label': args.label_a,
        'run_b_label': args.label_b,
        'run_a_num_episodes': a['summary']['num_episodes'],
        'run_b_num_episodes': b['summary']['num_episodes'],
        'run_a_unique_leaf_pairs_global': a['summary']['unique_leaf_pairs_global'],
        'run_b_unique_leaf_pairs_global': b['summary']['unique_leaf_pairs_global'],
        'run_a_union_leaf_coverage_mean': a['summary']['union_leaf_coverage_mean'],
        'run_b_union_leaf_coverage_mean': b['summary']['union_leaf_coverage_mean'],
        'output_dir': str(out),
    })


if __name__ == '__main__':
    main()
