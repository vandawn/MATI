from __future__ import annotations

import argparse
from pathlib import Path

from common_utils import ensure_dir, iter_jsonl, make_rng, write_json, write_jsonl


def _case_to_hyp(ent, leaf):
    return f"{ent} is {leaf}."


def _shared_to_hyp(parent, sp):
    return f"Members of {parent} tend to have {sp}."


def _safe_parent(ep: dict) -> str:
    if "parent_category_name" in ep and ep["parent_category_name"]:
        return ep["parent_category_name"]
    wm = ep.get("world_model_structured", {}) or {}
    return wm.get("parent_category_name", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instantiated-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shuffle-hypotheses", action="store_true")
    parser.add_argument("--seed", type=int, default=20260417)
    args = parser.parse_args()

    inp = Path(args.instantiated_dir)
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)

    episodes = list(iter_jsonl(inp / "instantiated_episodes.jsonl"))
    all_shared = []
    for ep in episodes:
        parent = _safe_parent(ep)
        for sp in ep.get("world_model_structured", {}).get("shared_property_hypotheses", []):
            all_shared.append((parent, sp))
    all_shared = list(dict.fromkeys(all_shared))

    stage_a, stage_b, stage_c, combined = [], [], [], []

    for ep in episodes:
        parent = _safe_parent(ep)
        leaves = [x["leaf_name"] for x in ep["world_model_structured"]["leaves"]]
        shared_props = ep["world_model_structured"].get("shared_property_hypotheses", [])
        support_cases = ep["support_cases"]
        query_cases = ep["query_cases"]
        distractors = [_shared_to_hyp(p, sp) for p, sp in all_shared if p != parent][: max(2, len(shared_props))]

        cand_a, gold_a = [], []
        for case in support_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand_a.append(_case_to_hyp(ent, leaf))
            gold_a.append(_case_to_hyp(ent, case["gold_leaf"]))
        cand_a = list(dict.fromkeys(cand_a))
        stage_a.append(
            {
                "sample_id": f"{ep['episode_id']}::stage_a",
                "episode_id": ep["episode_id"],
                "stage": "stage_a",
                "parent_category_name": parent,
                "world_model_text": ep["world_model_text"],
                "observation_text": ep["observation_text"],
                "observation_structured": ep["observation_structured"],
                "support_image_inputs": [
                    {"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]}
                    for x in support_cases
                ],
                "query_image_inputs": [],
                "requires_image": True,
                "candidate_hypotheses": cand_a,
                "gold_hypotheses": gold_a,
                "gold_indices": [cand_a.index(x) for x in gold_a],
            }
        )

        cand_b = list(dict.fromkeys([_shared_to_hyp(parent, sp) for sp in shared_props] + distractors))
        gold_b = [_shared_to_hyp(parent, sp) for sp in shared_props]
        stage_b.append(
            {
                "sample_id": f"{ep['episode_id']}::stage_b",
                "episode_id": ep["episode_id"],
                "stage": "stage_b",
                "parent_category_name": parent,
                "world_model_text": ep["world_model_text"],
                "observation_text": ep["observation_text"],
                "observation_structured": ep["observation_structured"],
                "support_image_inputs": [
                    {"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]}
                    for x in support_cases
                ],
                "query_image_inputs": [],
                "requires_image": True,
                "candidate_hypotheses": cand_b,
                "gold_hypotheses": gold_b,
                "gold_indices": [cand_b.index(x) for x in gold_b],
            }
        )

        cand_c, gold_c = [], []
        for case in query_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand_c.append(_case_to_hyp(ent, leaf))
            gold_c.append(_case_to_hyp(ent, case["gold_leaf"]))
        cand_c = list(dict.fromkeys(cand_c))
        stage_c.append(
            {
                "sample_id": f"{ep['episode_id']}::stage_c",
                "episode_id": ep["episode_id"],
                "stage": "stage_c",
                "parent_category_name": parent,
                "world_model_text": ep["world_model_text"],
                "observation_text": ep["observation_text"],
                "observation_structured": ep["observation_structured"],
                "support_image_inputs": [
                    {"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]}
                    for x in support_cases
                ],
                "query_image_inputs": [
                    {"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]}
                    for x in query_cases
                ],
                "requires_image": True,
                "candidate_hypotheses": cand_c,
                "gold_hypotheses": gold_c,
                "gold_indices": [cand_c.index(x) for x in gold_c],
            }
        )

        cand, gold = [], []
        for case in support_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand.append(_case_to_hyp(ent, leaf))
            gold.append(_case_to_hyp(ent, case["gold_leaf"]))
        for sp in shared_props:
            cand.append(_shared_to_hyp(parent, sp))
            gold.append(_shared_to_hyp(parent, sp))
        cand.extend(distractors[:2])
        for case in query_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand.append(_case_to_hyp(ent, leaf))
            gold.append(_case_to_hyp(ent, case["gold_leaf"]))
        cand = list(dict.fromkeys(cand))
        if args.shuffle_hypotheses:
            rng.shuffle(cand)
        combined.append(
            {
                "sample_id": f"{ep['episode_id']}::combined",
                "episode_id": ep["episode_id"],
                "stage": "combined",
                "parent_category_name": parent,
                "world_model_text": ep["world_model_text"],
                "world_model_structured": ep["world_model_structured"],
                "observation_text": ep["observation_text"],
                "observation_structured": ep["observation_structured"],
                "support_image_inputs": [
                    {"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]}
                    for x in support_cases
                ],
                "query_image_inputs": [
                    {"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]}
                    for x in query_cases
                ],
                "requires_image": True,
                "candidate_hypotheses": cand,
                "gold_hypotheses": gold,
                "gold_indices": [cand.index(x) for x in gold],
            }
        )

    write_jsonl(stage_a, out / "stage_a_hypothesis_tasks.jsonl")
    write_jsonl(stage_b, out / "stage_b_hypothesis_tasks.jsonl")
    write_jsonl(stage_c, out / "stage_c_hypothesis_tasks.jsonl")
    write_jsonl(combined, out / "combined_hypothesis_tasks.jsonl")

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
