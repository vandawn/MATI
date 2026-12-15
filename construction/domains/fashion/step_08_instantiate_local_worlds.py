from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import (
    build_name_pool,
    ensure_dir,
    iter_jsonl,
    make_rng,
    sample_without_replacement,
    write_csv,
    write_json,
    write_jsonl,
)


def instantiate_case(case: dict, entity_name: str) -> dict:
    text_facts = [fact.replace("This item", entity_name) for fact in case["visible_text_facts"]]
    return {
        **case,
        "entity_name": entity_name,
        # Canonical field name used by the later fish-style pipeline.
        "visible_text_facts_named": text_facts,
        # Backward-compatible alias used by the earlier fashion code.
        "visible_text_facts_instantiated": text_facts,
    }


def structured_case(case: dict) -> dict:
    """Return one structured observation row for a support/query case.

    The schema intentionally mirrors the later fish pipeline while retaining the
    image-related fields needed by multimodal evaluation.
    """
    text_facts = case.get("visible_text_facts_named") or case.get("visible_text_facts_instantiated") or []
    image_attrs = case.get("hidden_visual_clue_attributes", case.get("image_revealed_attributes", [])) or []
    return {
        "entity_name": case.get("entity_name"),
        "item_id": case.get("item_id"),
        "text_facts": text_facts,
        "image_path": case.get("image_path"),
        "bbox": case.get("bbox"),
        "image_revealed_attributes": image_attrs,
        "gold_leaf": case.get("gold_leaf"),
        "gold_parent": case.get("gold_parent"),
        "target_leaf_hypothesis": f"{case.get('entity_name')} is a {case.get('gold_leaf')}.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--name-pool-file", default="")
    parser.add_argument("--background-members-per-episode", type=int, default=3)
    parser.add_argument("--shuffle-sentences", action="store_true")
    parser.add_argument("--seed", type=int, default=20260403)
    args = parser.parse_args()

    ed = Path(args.episodes_dir)
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)

    if args.name_pool_file:
        with open(args.name_pool_file, "r", encoding="utf-8") as f:
            name_pool = json.load(f)
    else:
        name_pool = build_name_pool()

    episodes = list(iter_jsonl(ed / "episodes.jsonl"))
    inst_rows = []
    name_map_rows = []
    summary_rows = []

    for ep in episodes:
        need_names = len(ep["support_cases"]) + len(ep["query_cases"]) + args.background_members_per_episode
        names = sample_without_replacement(name_pool, need_names, rng)
        support_names = names[: len(ep["support_cases"])]
        query_names = names[len(ep["support_cases"]): len(ep["support_cases"]) + len(ep["query_cases"])]
        bg_names = names[len(ep["support_cases"]) + len(ep["query_cases"]):]

        support_cases = [instantiate_case(c, nm) for c, nm in zip(ep["support_cases"], support_names)]
        query_cases = [instantiate_case(c, nm) for c, nm in zip(ep["query_cases"], query_names)]

        leaves = [l["leaf_name"] for l in ep["world_model_structured"]["leaves"]]
        rng.shuffle(leaves)
        background_members = []
        for nm, leaf in zip(bg_names, leaves[: len(bg_names)]):
            background_members.append({"entity_name": nm, "leaf_name": leaf})

        world_model_sentences = ep["world_model_text"].split(". ") if ep.get("world_model_text") else []
        world_model_sentences = [s.strip().rstrip(".") + "." for s in world_model_sentences if s.strip()]
        world_model_sentences.extend([f"{x['entity_name']} is a {x['leaf_name']}." for x in background_members])
        if args.shuffle_sentences:
            rng.shuffle(world_model_sentences)

        observation_sentences = []
        for case in support_cases + query_cases:
            observation_sentences.extend(case["visible_text_facts_named"])
        if args.shuffle_sentences:
            rng.shuffle(observation_sentences)

        # Canonical fish-style structured observation.
        observation_structured = {
            "support_cases": [structured_case(c) for c in support_cases],
            "query_cases": [structured_case(c) for c in query_cases],
        }

        # Backward-compatible legacy list used by the earliest fashion code.
        observations_structured_legacy = observation_structured["support_cases"] + observation_structured["query_cases"]

        world_model_text_instantiated = " ".join(world_model_sentences)
        observation_text = " ".join(observation_sentences)

        instantiated = {
            **ep,
            "world_model_text_instantiated": world_model_text_instantiated,
            "support_cases_instantiated": support_cases,
            "query_cases_instantiated": query_cases,
            "background_members": background_members,
            # Canonical fish-style fields.
            "observation_text": observation_text,
            "observation_structured": observation_structured,
            # Backward-compatible aliases.
            "observations_text_instantiated": observation_text,
            "observations_structured": observations_structured_legacy,
        }
        inst_rows.append(instantiated)

        for case in support_cases + query_cases:
            name_map_rows.append({
                "episode_id": ep["episode_id"],
                "item_id": case["item_id"],
                "entity_name": case["entity_name"],
                "gold_leaf": case["gold_leaf"],
            })
        for x in background_members:
            name_map_rows.append({
                "episode_id": ep["episode_id"],
                "item_id": None,
                "entity_name": x["entity_name"],
                "gold_leaf": x["leaf_name"],
            })
        summary_rows.append({
            "episode_id": ep["episode_id"],
            "world_model_id": ep["world_model_id"],
            "parent_category_name": ep["world_model_structured"]["parent_category_name"],
            "num_support_cases": len(support_cases),
            "num_query_cases": len(query_cases),
            "num_background_members": len(background_members),
        })

    write_jsonl(inst_rows, out / "instantiated_episodes.jsonl")
    write_jsonl(name_map_rows, out / "entity_name_map.jsonl")
    write_csv(pd.DataFrame(summary_rows), out / "instantiated_episode_summary.csv")
    write_json({"num_instantiated_episodes": len(inst_rows)}, out / "step08_summary.json")
    print({"num_instantiated_episodes": len(inst_rows)})


if __name__ == "__main__":
    main()
