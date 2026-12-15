from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common_utils import (
    add_common_seed_arg,
    ensure_dir,
    iter_jsonl,
    make_clue_rule,
    make_leaf_rule,
    make_parent_fact,
    make_rng,
    make_root_rule,
    make_shared_fact,
    make_shared_hypothesis,
    sample_without_replacement,
    write_csv,
    write_json,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--erlou-dir", required=True)
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--support-k", type=int, default=1)
    parser.add_argument("--query-k", type=int, default=1)
    parser.add_argument("--episodes-per-erlou", type=int, default=12)
    add_common_seed_arg(parser)
    args = parser.parse_args()

    ed = Path(args.erlou_dir)
    wd = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)

    erlous = list(iter_jsonl(ed / "erlous.jsonl"))
    try:
        bindings = pd.read_csv(wd / "leaf_instance_bindings.csv")
    except Exception:
        bindings = pd.DataFrame(columns=['leaf_node_id','bbox','visual_clue_attribute_names'])

    by_leaf = defaultdict(list)
    for rec in bindings.to_dict("records"):
        rec["bbox"] = json.loads(rec["bbox"])
        rec["visual_clue_attribute_names"] = json.loads(rec["visual_clue_attribute_names"])
        by_leaf[rec["leaf_node_id"]].append(rec)

    episodes = []
    summary_rows = []

    for erlou in erlous:
        leaves = [l for l in erlou["leaves"] if len(by_leaf[l["leaf_node_id"]]) >= 2]
        if len(leaves) < args.support_k + args.query_k:
            continue

        parent_name = erlou["parent_category_name"]
        root_super = erlou["root_supercategory_name"]
        shared_props = erlou.get("shared_properties", [])
        parent_shared_names = [str(x.get("attribute_name", x.get("attribute_node_id", "")).replace("attr::", "").replace("_", " ")) for x in shared_props]
        parent_shared_names = [x for x in parent_shared_names if x]

        local_rules = [make_root_rule(parent_name, root_super)]
        for leaf in leaves:
            local_rules.append(make_leaf_rule(leaf['leaf_name'], parent_name))
            clue_names = [str(v.get("attribute_name", v.get("attribute_node_id", "")).replace("attr::", "").replace("_", " ")) for v in leaf.get("visual_clues", [])]
            for clue in clue_names[:2]:
                local_rules.append(make_clue_rule(leaf['leaf_name'], clue))
        local_rules = list(dict.fromkeys(local_rules))

        for epi_idx in range(args.episodes_per_erlou):
            chosen_leaves = sample_without_replacement(leaves, args.support_k + args.query_k, rng)
            support_leaves = chosen_leaves[: args.support_k]
            query_leaves = chosen_leaves[args.support_k : args.support_k + args.query_k]
            support_cases = []
            query_cases = []

            for leaf in support_leaves:
                item = rng.choice(by_leaf[leaf["leaf_node_id"]])
                visible_text = [make_parent_fact("This item", parent_name)]
                if parent_shared_names:
                    visible_text.extend([make_shared_fact("This item", sp) for sp in parent_shared_names[:1]])
                support_cases.append({
                    "item_id": item["item_id"],
                    "image_path": item["image_path"],
                    "bbox": item["bbox"],
                    "visible_text_facts": visible_text,
                    "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                    "gold_leaf": leaf["leaf_name"],
                    "gold_parent": parent_name,
                })

            for leaf in query_leaves:
                item = rng.choice(by_leaf[leaf["leaf_node_id"]])
                visible_text = ["This item belongs to the same local world as the support cases.", make_parent_fact("This item", parent_name)]
                if parent_shared_names:
                    visible_text.extend([make_shared_fact("This item", sp) for sp in parent_shared_names[:1]])
                query_cases.append({
                    "item_id": item["item_id"],
                    "image_path": item["image_path"],
                    "bbox": item["bbox"],
                    "visible_text_facts": visible_text,
                    "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                    "gold_leaf": leaf["leaf_name"],
                    "gold_parent": parent_name,
                })

            ep = {
                "episode_id": f"{erlou['erlou_id']}::epi::{epi_idx}",
                "world_model_id": erlou["erlou_id"],
                "domain": erlou["domain"],
                "world_model_text": " ".join(local_rules),
                "world_model_structured": {
                    "root_supercategory_name": root_super,
                    "parent_category_name": parent_name,
                    "shared_property_hypotheses": parent_shared_names,
                    "leaves": [{"leaf_name": x["leaf_name"]} for x in leaves],
                },
                "support_cases": support_cases,
                "query_cases": query_cases,
                "gold_stage_a": [{"item_id": x["item_id"], "gold_leaf": x["gold_leaf"]} for x in support_cases],
                "gold_stage_b": {
                    "induced_parent_category": parent_name,
                    "induced_shared_properties": parent_shared_names,
                    "induced_shared_hypotheses": [make_shared_hypothesis(parent_name, x) for x in parent_shared_names],
                },
                "gold_stage_c": [{"item_id": x["item_id"], "gold_leaf": x["gold_leaf"], "gold_parent": x["gold_parent"]} for x in query_cases],
                "multimodal_pattern": "text_missing_visual_clue_attribute",
            }
            episodes.append(ep)
            summary_rows.append({
                "episode_id": ep["episode_id"],
                "parent_category_name": parent_name,
                "num_support": len(support_cases),
                "num_query": len(query_cases),
                "num_shared_properties": len(parent_shared_names),
                "num_leaves": len(leaves),
            })

    write_jsonl(episodes, out / "episodes.jsonl")
    write_csv(pd.DataFrame(summary_rows), out / "episode_summary.csv")
    summary = {"num_episodes": int(len(episodes))}
    write_json(summary, out / "step07_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
