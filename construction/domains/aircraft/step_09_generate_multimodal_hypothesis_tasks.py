from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import iter_jsonl, make_rng, make_shared_hypothesis, make_target_leaf_hypothesis, write_csv, write_json, write_jsonl


def make_entity_leaf_candidates(entity_names, leaves):
    out = []
    for ent in entity_names:
        for leaf in leaves:
            out.append(make_target_leaf_hypothesis(ent, leaf))
    return out


def _normalize_image_attr_name(x: str) -> str:
    return str(x).replace("_", " ").strip()


def _extract_case_image_input(case: dict) -> dict:
    return {
        "entity_name": case.get("entity_name"),
        "item_id": case.get("item_id"),
        "image_path": case.get("image_path"),
        "bbox": case.get("bbox"),
        "image_revealed_attributes": [
            _normalize_image_attr_name(a) for a in case.get("hidden_visual_clue_attributes", case.get("image_revealed_attributes", []))
        ],
        "gold_leaf": case.get("gold_leaf"),
        "gold_parent": case.get("gold_parent"),
    }


def _has_any_real_image_inputs(image_inputs: list[dict]) -> bool:
    for x in image_inputs:
        if x.get("image_path"):
            return True
    return False


def _text_only_copy(rec: dict) -> dict:
    r = dict(rec)
    r["support_image_inputs"] = []
    r["query_image_inputs"] = []
    r["requires_image"] = False
    return r


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instantiated-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shuffle-hypotheses", action="store_true")
    parser.add_argument("--export-text-only-ablation", action="store_true")
    parser.add_argument("--seed", type=int, default=20260403)
    args = parser.parse_args()

    inp = Path(args.instantiated_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = make_rng(args.seed)

    rows = list(iter_jsonl(inp / "instantiated_episodes.jsonl"))

    stage_a = []
    stage_b = []
    stage_c = []
    combined = []

    for ep in rows:
        parent_name = ep["world_model_structured"]["parent_category_name"]
        leaves = [x["leaf_name"] for x in ep["world_model_structured"]["leaves"]]
        shared = ep.get("gold_stage_b", {}).get("induced_shared_properties", [])
        shared_hyps = [make_shared_hypothesis(parent_name, sp) for sp in shared]

        support_cases = ep.get("support_cases_instantiated", [])
        query_cases = ep.get("query_cases_instantiated", [])
        support_entities = [x.get("entity_name") for x in support_cases if x.get("entity_name")]
        query_entities = [x.get("entity_name") for x in query_cases if x.get("entity_name")]
        all_entities = support_entities + query_entities

        support_image_inputs = [_extract_case_image_input(c) for c in support_cases]
        query_image_inputs = [_extract_case_image_input(c) for c in query_cases]
        requires_image_combined = _has_any_real_image_inputs(support_image_inputs) or _has_any_real_image_inputs(query_image_inputs)

        for case in support_cases:
            entity_name = case["entity_name"]
            cands = [make_target_leaf_hypothesis(entity_name, leaf) for leaf in leaves]
            gold = [make_target_leaf_hypothesis(entity_name, case['gold_leaf'])]
            if args.shuffle_hypotheses:
                rng.shuffle(cands)
            img_input = _extract_case_image_input(case)
            requires_image_a = bool(img_input.get("image_path"))
            stage_a.append({
                "sample_id": f"{ep['episode_id']}::{entity_name}::stage_a",
                "episode_id": ep["episode_id"],
                "stage": "A",
                "parent_category_name": parent_name,
                "world_model_text": ep["world_model_text_instantiated"],
                "world_model_structured": ep["world_model_structured"],
                "observation_text": " ".join(case.get("visible_text_facts_instantiated", [])),
                "observation_structured": [{
                    "entity_name": entity_name,
                    "item_id": case.get("item_id"),
                    "text_facts": case.get("visible_text_facts_instantiated", []),
                    "image_path": case.get("image_path"),
                    "bbox": case.get("bbox"),
                    "image_revealed_attributes": img_input["image_revealed_attributes"],
                    "target_leaf_hypothesis": gold[0],
                }],
                "support_image_inputs": [img_input] if requires_image_a else [],
                "query_image_inputs": [],
                "requires_image": requires_image_a,
                "candidate_hypotheses": cands,
                "gold_hypotheses": gold,
                "gold_indices": [cands.index(gold[0])],
            })

        if shared_hyps:
            shared_candidates = list(dict.fromkeys(shared_hyps))
            distractors = [f"All {parent_name} are {leaf}." for leaf in leaves[: min(3, len(leaves))]]
            cands = list(dict.fromkeys(shared_candidates + distractors))
            if args.shuffle_hypotheses:
                rng.shuffle(cands)
            requires_image_b = _has_any_real_image_inputs(support_image_inputs)
            stage_b.append({
                "sample_id": f"{ep['episode_id']}::stage_b",
                "episode_id": ep["episode_id"],
                "stage": "B",
                "parent_category_name": parent_name,
                "world_model_text": ep["world_model_text_instantiated"],
                "world_model_structured": ep["world_model_structured"],
                "observation_text": ep.get("observation_text_instantiated", ""),
                "observation_structured": ep.get("observation_structured", []),
                "support_image_inputs": support_image_inputs,
                "query_image_inputs": [],
                "requires_image": requires_image_b,
                "candidate_hypotheses": cands,
                "gold_hypotheses": shared_hyps,
                "gold_indices": [cands.index(x) for x in shared_hyps],
            })

        for case in query_cases:
            entity_name = case["entity_name"]
            cands = [make_target_leaf_hypothesis(entity_name, leaf) for leaf in leaves]
            gold = [make_target_leaf_hypothesis(entity_name, case['gold_leaf'])]
            if args.shuffle_hypotheses:
                rng.shuffle(cands)
            q_img = _extract_case_image_input(case)
            requires_image_c = _has_any_real_image_inputs(support_image_inputs) or bool(q_img.get("image_path"))
            stage_c.append({
                "sample_id": f"{ep['episode_id']}::{entity_name}::stage_c",
                "episode_id": ep["episode_id"],
                "stage": "C",
                "parent_category_name": parent_name,
                "world_model_text": ep["world_model_text_instantiated"],
                "world_model_structured": ep["world_model_structured"],
                "observation_text": ep.get("observation_text_instantiated", ""),
                "observation_structured": ep.get("observation_structured", []),
                "support_image_inputs": support_image_inputs,
                "query_image_inputs": [q_img] if q_img.get("image_path") else [],
                "requires_image": requires_image_c,
                "candidate_hypotheses": cands,
                "gold_hypotheses": gold,
                "gold_indices": [cands.index(gold[0])],
            })

        instance_candidates = make_entity_leaf_candidates(all_entities, leaves)
        cands = list(dict.fromkeys(instance_candidates + shared_hyps))
        gold = [make_target_leaf_hypothesis(c['entity_name'], c['gold_leaf']) for c in support_cases]
        gold.extend(shared_hyps)
        gold.extend([make_target_leaf_hypothesis(c['entity_name'], c['gold_leaf']) for c in query_cases])
        gold = list(dict.fromkeys(gold))
        if args.shuffle_hypotheses:
            rng.shuffle(cands)
        combined.append({
            "sample_id": f"{ep['episode_id']}::combined",
            "episode_id": ep["episode_id"],
            "stage": "combined",
            "parent_category_name": parent_name,
            "world_model_text": ep["world_model_text_instantiated"],
            "world_model_structured": ep["world_model_structured"],
            "observation_text": ep.get("observation_text_instantiated", ""),
            "observation_structured": ep.get("observation_structured", []),
            "support_image_inputs": support_image_inputs,
            "query_image_inputs": query_image_inputs,
            "requires_image": requires_image_combined,
            "candidate_hypotheses": cands,
            "gold_hypotheses": gold,
            "gold_indices": [cands.index(x) for x in gold],
        })

    write_jsonl(stage_a, out / "stage_a_samples.jsonl")
    write_jsonl(stage_b, out / "stage_b_samples.jsonl")
    write_jsonl(stage_c, out / "stage_c_samples.jsonl")
    write_jsonl(combined, out / "combined_hypothesis_tasks.jsonl")

    if args.export_text_only_ablation:
        write_jsonl([_text_only_copy(x) for x in stage_a], out / "stage_a_samples_text_only.jsonl")
        write_jsonl([_text_only_copy(x) for x in stage_b], out / "stage_b_samples_text_only.jsonl")
        write_jsonl([_text_only_copy(x) for x in stage_c], out / "stage_c_samples_text_only.jsonl")
        write_jsonl([_text_only_copy(x) for x in combined], out / "combined_hypothesis_tasks_text_only.jsonl")

    summary_df = pd.DataFrame([
        {"stage": "A", "num_samples": len(stage_a)},
        {"stage": "B", "num_samples": len(stage_b)},
        {"stage": "C", "num_samples": len(stage_c)},
        {"stage": "combined", "num_samples": len(combined)},
    ])
    write_csv(summary_df, out / "hypothesis_task_summary.csv")
    summary = {
        "num_stage_a": len(stage_a),
        "num_stage_b": len(stage_b),
        "num_stage_c": len(stage_c),
        "num_combined": len(combined),
    }
    write_json(summary, out / "step09_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
