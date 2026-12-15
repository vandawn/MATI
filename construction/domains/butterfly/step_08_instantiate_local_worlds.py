
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common_utils import add_common_seed_arg, ensure_dir, iter_jsonl, make_rng, write_json, write_jsonl


def _load_name_pool(path: Path) -> list[str]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x) for x in data]
    return [str(x) for x in data.get('names', [])]


def _replace_subject(text: str, new_subject: str) -> str:
    return text.replace('This item', new_subject)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--name-pool-file', required=True)
    parser.add_argument('--background-members-per-episode', type=int, default=3)
    add_common_seed_arg(parser)
    args = parser.parse_args()

    episodes = list(iter_jsonl(Path(args.episodes_dir) / 'episodes.jsonl'))
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)
    name_pool = _load_name_pool(Path(args.name_pool_file))
    idx = 0
    out_rows = []

    for ep in episodes:
        all_cases = ep['support_cases'] + ep['query_cases']
        if idx + len(all_cases) >= len(name_pool):
            idx = 0
            rng.shuffle(name_pool)
        assigned_names = name_pool[idx: idx + len(all_cases)]
        idx += len(all_cases)
        name_map = {case['item_id']: assigned_names[i] for i, case in enumerate(all_cases)}

        support_inputs = []
        for case in ep['support_cases']:
            nm = name_map[case['item_id']]
            support_inputs.append({
                'entity_name': nm,
                'item_id': case['item_id'],
                'image_path': case['image_path'],
                'bbox': case['bbox'],
            })
            case['entity_name'] = nm
            case['visible_text_facts_named'] = [_replace_subject(x, nm) for x in case['visible_text_facts']]

        query_inputs = []
        for case in ep['query_cases']:
            nm = name_map[case['item_id']]
            query_inputs.append({
                'entity_name': nm,
                'item_id': case['item_id'],
                'image_path': case['image_path'],
                'bbox': case['bbox'],
            })
            case['entity_name'] = nm
            case['visible_text_facts_named'] = [_replace_subject(x, nm) for x in case['visible_text_facts']]

        observation_text = []
        for case in ep['support_cases']:
            observation_text.extend(case['visible_text_facts_named'])
        for case in ep['query_cases']:
            observation_text.extend(case['visible_text_facts_named'])

        ep['support_image_inputs'] = support_inputs
        ep['query_image_inputs'] = query_inputs
        ep['observation_text'] = ' '.join(observation_text)
        ep['requires_image'] = True
        out_rows.append(ep)

    write_jsonl(out_rows, out / 'instantiated_episodes.jsonl')
    summary = {'num_instantiated_episodes': int(len(out_rows))}
    write_json(summary, out / 'step08_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
