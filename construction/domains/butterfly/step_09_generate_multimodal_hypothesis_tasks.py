
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common_utils import add_common_seed_arg, ensure_dir, iter_jsonl, make_rng, write_json, write_jsonl


def _leaf_hyp(entity_name: str, leaf_name: str) -> str:
    return f"{entity_name} is {leaf_name}."


def _shared_hyp(parent_name: str, attr_name: str) -> str:
    return f"Members of {parent_name} tend to have {attr_name}."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--instantiated-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--shuffle-hypotheses', action='store_true')
    add_common_seed_arg(parser)
    args = parser.parse_args()

    episodes = list(iter_jsonl(Path(args.instantiated_dir) / 'instantiated_episodes.jsonl'))
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)

    all_shared_candidates = []
    for ep in episodes:
        all_shared_candidates.extend(ep.get('gold_stage_b', {}).get('induced_shared_hypotheses', []))
    all_shared_candidates = list(dict.fromkeys([x for x in all_shared_candidates if x]))

    stage_a_rows, stage_b_rows, stage_c_rows, combined_rows = [], [], [], []

    for ep in episodes:
        parent_name = ep['world_model_structured']['parent_category_name']
        local_leaves = [x['leaf_name'] for x in ep['world_model_structured']['leaves']]
        support_cases = ep['support_cases']
        query_cases = ep['query_cases']
        support_inputs = ep['support_image_inputs']
        query_inputs = ep['query_image_inputs']

        stage_a_candidates = []
        stage_a_gold = []
        for case in support_cases:
            stage_a_gold.append(_leaf_hyp(case['entity_name'], case['gold_leaf']))
            for leaf in local_leaves:
                stage_a_candidates.append(_leaf_hyp(case['entity_name'], leaf))
        stage_a_candidates = list(dict.fromkeys(stage_a_candidates))
        if args.shuffle_hypotheses:
            rng.shuffle(stage_a_candidates)
        stage_a_gold_indices = [stage_a_candidates.index(x) for x in stage_a_gold]
        stage_a_rows.append({
            'sample_id': ep['episode_id'] + '::stage_a',
            'episode_id': ep['episode_id'],
            'stage': 'stage_a',
            'parent_category_name': parent_name,
            'world_model_text': ep['world_model_text'],
            'world_model_structured': ep['world_model_structured'],
            'observation_text': ' '.join(sum([c['visible_text_facts_named'] for c in support_cases], [])),
            'observation_structured': {'support_cases': support_cases},
            'support_image_inputs': support_inputs,
            'query_image_inputs': [],
            'requires_image': True,
            'candidate_hypotheses': stage_a_candidates,
            'gold_hypotheses': stage_a_gold,
            'gold_indices': stage_a_gold_indices,
        })

        stage_b_gold = ep.get('gold_stage_b', {}).get('induced_shared_hypotheses', [])
        stage_b_candidates = list(dict.fromkeys(stage_b_gold + [x for x in all_shared_candidates if x not in stage_b_gold][: max(2, len(stage_b_gold))]))
        if args.shuffle_hypotheses:
            rng.shuffle(stage_b_candidates)
        stage_b_gold_indices = [stage_b_candidates.index(x) for x in stage_b_gold]
        stage_b_rows.append({
            'sample_id': ep['episode_id'] + '::stage_b',
            'episode_id': ep['episode_id'],
            'stage': 'stage_b',
            'parent_category_name': parent_name,
            'world_model_text': ep['world_model_text'],
            'world_model_structured': ep['world_model_structured'],
            'observation_text': ' '.join(sum([c['visible_text_facts_named'] for c in support_cases], [])),
            'observation_structured': {'support_cases': support_cases},
            'support_image_inputs': support_inputs,
            'query_image_inputs': [],
            'requires_image': True,
            'candidate_hypotheses': stage_b_candidates,
            'gold_hypotheses': stage_b_gold,
            'gold_indices': stage_b_gold_indices,
        })

        stage_c_candidates = []
        stage_c_gold = []
        for case in query_cases:
            stage_c_gold.append(_leaf_hyp(case['entity_name'], case['gold_leaf']))
            for leaf in local_leaves:
                stage_c_candidates.append(_leaf_hyp(case['entity_name'], leaf))
        stage_c_candidates = list(dict.fromkeys(stage_c_candidates))
        if args.shuffle_hypotheses:
            rng.shuffle(stage_c_candidates)
        stage_c_gold_indices = [stage_c_candidates.index(x) for x in stage_c_gold]
        stage_c_rows.append({
            'sample_id': ep['episode_id'] + '::stage_c',
            'episode_id': ep['episode_id'],
            'stage': 'stage_c',
            'parent_category_name': parent_name,
            'world_model_text': ep['world_model_text'],
            'world_model_structured': ep['world_model_structured'],
            'observation_text': ' '.join(sum([c['visible_text_facts_named'] for c in support_cases + query_cases], [])),
            'observation_structured': {'support_cases': support_cases, 'query_cases': query_cases},
            'support_image_inputs': support_inputs,
            'query_image_inputs': query_inputs,
            'requires_image': True,
            'candidate_hypotheses': stage_c_candidates,
            'gold_hypotheses': stage_c_gold,
            'gold_indices': stage_c_gold_indices,
        })

        combined_candidates = list(dict.fromkeys(stage_a_candidates + stage_b_candidates + stage_c_candidates))
        if args.shuffle_hypotheses:
            rng.shuffle(combined_candidates)
        combined_gold = list(dict.fromkeys(stage_a_gold + stage_b_gold + stage_c_gold))
        combined_gold_indices = [combined_candidates.index(x) for x in combined_gold]
        combined_rows.append({
            'sample_id': ep['episode_id'] + '::combined',
            'episode_id': ep['episode_id'],
            'stage': 'combined',
            'parent_category_name': parent_name,
            'world_model_text': ep['world_model_text'],
            'world_model_structured': ep['world_model_structured'],
            'observation_text': ' '.join(sum([c['visible_text_facts_named'] for c in support_cases + query_cases], [])),
            'observation_structured': {'support_cases': support_cases, 'query_cases': query_cases},
            'support_image_inputs': support_inputs,
            'query_image_inputs': query_inputs,
            'requires_image': True,
            'candidate_hypotheses': combined_candidates,
            'gold_hypotheses': combined_gold,
            'gold_indices': combined_gold_indices,
        })

    write_jsonl(stage_a_rows, out / 'stage_a_hypothesis_tasks.jsonl')
    write_jsonl(stage_b_rows, out / 'stage_b_hypothesis_tasks.jsonl')
    write_jsonl(stage_c_rows, out / 'stage_c_hypothesis_tasks.jsonl')
    write_jsonl(combined_rows, out / 'combined_hypothesis_tasks.jsonl')
    summary = {
        'num_stage_a': len(stage_a_rows),
        'num_stage_b': len(stage_b_rows),
        'num_stage_c': len(stage_c_rows),
        'num_combined': len(combined_rows),
    }
    write_json(summary, out / 'step09_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
