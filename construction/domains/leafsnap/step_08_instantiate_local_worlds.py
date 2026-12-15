from __future__ import annotations

import argparse
import json
from pathlib import Path

from common_utils import build_name_pool, ensure_dir, iter_jsonl, make_rng, make_target_leaf_hypothesis, sample_without_replacement, write_csv, write_json, write_jsonl
import pandas as pd


def instantiate_case(case: dict, entity_name: str) -> dict:
    text_facts = []
    for fact in case["visible_text_facts"]:
        text_facts.append(fact.replace("This item", entity_name))
    return {
        **case,
        "entity_name": entity_name,
        "visible_text_facts_instantiated": text_facts,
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

        world_model_sentences = ep["world_model_text"].split(". ") if ep["world_model_text"] else []
        world_model_sentences = [s.strip().rstrip(".") + "." for s in world_model_sentences if s.strip()]
        world_model_sentences.extend([make_target_leaf_hypothesis(x['entity_name'], x['leaf_name']) for x in background_members])
        if args.shuffle_sentences:
            rng.shuffle(world_model_sentences)

        observation_sentences = []
        observation_structured = []
        for case in support_cases + query_cases:
            observation_sentences.extend(case["visible_text_facts_instantiated"])
            observation_structured.append({
                "entity_name": case["entity_name"],
                "item_id": case["item_id"],
                "text_facts": case["visible_text_facts_instantiated"],
                "image_path": case["image_path"],
                "bbox": case["bbox"],
                "image_revealed_attributes": case["hidden_visual_clue_attributes"],
                "target_leaf_hypothesis": make_target_leaf_hypothesis(case["entity_name"], case["gold_leaf"]),
            })
        if args.shuffle_sentences:
            rng.shuffle(observation_sentences)

        record = {
            **ep,
            "world_model_text_instantiated": " ".join(world_model_sentences),
            "support_cases_instantiated": support_cases,
            "query_cases_instantiated": query_cases,
            "background_members": background_members,
            "observation_text_instantiated": " ".join(observation_sentences),
            "observation_structured": observation_structured,
        }
        inst_rows.append(record)

        for case in support_cases + query_cases:
            name_map_rows.append({
                "episode_id": ep["episode_id"],
                "item_id": case["item_id"],
                "entity_name": case["entity_name"],
                "gold_leaf": case["gold_leaf"],
                "split": "support" if case in support_cases else "query",
            })

        summary_rows.append({
            "episode_id": ep["episode_id"],
            "num_support": len(support_cases),
            "num_query": len(query_cases),
            "num_background_members": len(background_members),
        })

    write_jsonl(inst_rows, out / "instantiated_episodes.jsonl")
    write_jsonl(name_map_rows, out / "entity_name_map.jsonl")
    write_csv(pd.DataFrame(summary_rows), out / "instantiated_episode_summary.csv")
    summary = {"num_instantiated_episodes": int(len(inst_rows))}
    write_json(summary, out / "step08_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
