from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common_utils import add_common_seed_arg, ensure_dir, iter_jsonl, make_rng, sample_without_replacement, safe_json_loads, write_csv, write_json, write_jsonl


"""
Leak-clean version.

Main changes:
1. observation_text only uses NON-visual shared properties (already enforced by step_04)
2. extra guard: shared properties whose text accidentally contains a leaf name are filtered out
3. support/query visible facts remain generic and do not mention leaf names
"""


def _safe_text(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip()
    return "" if (not s or s.lower() == "nan") else s


def _attr_name_from_obj(x: dict) -> str:
    if not isinstance(x, dict):
        return ""
    for k in ["attribute_name", "attribute_node_id"]:
        s = _safe_text(x.get(k))
        if s:
            return s.replace("attr::", "").replace("_", " ")
    return ""


def _select_episode_leaves(leaves, support_k, query_k, rng):
    total = support_k + query_k
    if len(leaves) < total:
        raise ValueError("not enough leaves")
    chosen = sample_without_replacement(leaves, total, rng)
    return chosen[:support_k], chosen[support_k:]


def _choose_item(records, used_item_ids, rng):
    cands = [r for r in records if r.get("item_id") not in used_item_ids]
    if not cands:
        cands = list(records)
    return rng.choice(cands)


def _normalize_text_for_leak_check(x: str) -> str:
    return " ".join(str(x).lower().replace("_", " ").split())


def _filter_shared_props(shared_names, leaf_names):
    """Drop shared-property strings that accidentally contain a full leaf name."""
    leaf_norms = {_normalize_text_for_leak_check(x) for x in leaf_names}
    kept = []
    for sp in shared_names:
        sp_norm = _normalize_text_for_leak_check(sp)
        bad = False
        for leaf_norm in leaf_norms:
            if leaf_norm and leaf_norm in sp_norm:
                bad = True
                break
        if not bad:
            kept.append(sp)
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--erlou-dir", required=True)
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--support-k", type=int, default=2)
    parser.add_argument("--query-k", type=int, default=1)
    parser.add_argument("--episodes-per-erlou", type=int, default=18)
    add_common_seed_arg(parser)
    args = parser.parse_args()

    ed = Path(args.erlou_dir)
    wd = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)
    rng = make_rng(args.seed)

    erlous = list(iter_jsonl(ed / "erlous.jsonl"))
    bindings = pd.read_csv(wd / "leaf_instance_bindings.csv", keep_default_na=False)
    bindings["image_path"] = bindings["image_path"].fillna("").astype(str).str.strip()
    bindings = bindings[~bindings["image_path"].str.lower().isin(["", "nan", "none", "null"])].copy()
    bindings["bbox"] = bindings["bbox"].map(lambda x: safe_json_loads(x, []))
    bindings["visual_clue_attribute_names"] = bindings["visual_clue_attribute_names"].map(lambda x: safe_json_loads(x, []))

    by_leaf = defaultdict(list)
    for rec in bindings.to_dict("records"):
        by_leaf[rec["leaf_node_id"]].append(rec)

    episodes = []
    rows = []

    for erlou in erlous:
        leaves = [l for l in erlou["leaves"] if len(by_leaf.get(l["leaf_node_id"], [])) >= 2]
        if len(leaves) < args.support_k + args.query_k:
            continue

        leaf_names = [x["leaf_name"] for x in leaves]
        shared_names = [_attr_name_from_obj(x) for x in erlou.get("shared_properties", [])]
        shared_names = [x for x in shared_names if x]
        shared_names = _filter_shared_props(shared_names, leaf_names)
        anchor_visual_clue = _safe_text(erlou.get("anchor_visual_clue"))

        for epi_idx in range(args.episodes_per_erlou):
            support_leaves, query_leaves = _select_episode_leaves(leaves, args.support_k, args.query_k, rng)
            used = set()
            support_cases, query_cases = [], []

            # choose at most one non-visual shared property for observation text
            chosen_shared = shared_names[:1] if shared_names else []

            for leaf in support_leaves:
                item = _choose_item(by_leaf[leaf["leaf_node_id"]], used, rng)
                used.add(item["item_id"])
                visible_text_facts = [f"This item belongs to {erlou['parent_category_name']}." ]
                visible_text_facts += [f"This item has {sp}." for sp in chosen_shared]
                support_cases.append(
                    {
                        "item_id": item["item_id"],
                        "image_path": item["image_path"],
                        "bbox": item["bbox"],
                        "visible_text_facts": visible_text_facts,
                        "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                        "gold_leaf": leaf["leaf_name"],
                        "gold_parent": erlou["parent_category_name"],
                        "model_family": leaf["model_family"],
                        "viewpoint_name": "",
                    }
                )

            for leaf in query_leaves:
                item = _choose_item(by_leaf[leaf["leaf_node_id"]], used, rng)
                used.add(item["item_id"])
                visible_text_facts = [
                    "This item belongs to the same local world as the support cases.",
                    f"This item belongs to {erlou['parent_category_name']}.",
                ]
                visible_text_facts += [f"This item has {sp}." for sp in chosen_shared]
                query_cases.append(
                    {
                        "item_id": item["item_id"],
                        "image_path": item["image_path"],
                        "bbox": item["bbox"],
                        "visible_text_facts": visible_text_facts,
                        "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                        "gold_leaf": leaf["leaf_name"],
                        "gold_parent": erlou["parent_category_name"],
                        "model_family": leaf["model_family"],
                        "viewpoint_name": "",
                    }
                )

            world_model_text = " ".join(
                [f"All {erlou['parent_category_name']} are {erlou['root_supercategory_name']}."]
                + [f"{leaf['leaf_name']} belongs to {erlou['parent_category_name']}." for leaf in leaves]
                + ([f"{support_leaves[0]['leaf_name']} is associated with {anchor_visual_clue}."] if anchor_visual_clue else [])
            )
            ep = {
                "episode_id": f"{erlou['erlou_id']}::epi::{epi_idx}",
                "world_model_id": erlou["erlou_id"],
                "domain": erlou["domain"],
                "world_model_text": world_model_text,
                "world_model_structured": {
                    "root_supercategory_name": erlou["root_supercategory_name"],
                    "parent_category_name": erlou["parent_category_name"],
                    "local_group_name": erlou["local_group_name"],
                    "anchor_visual_clue": anchor_visual_clue,
                    "shared_property_hypotheses": shared_names,
                    "leaves": [
                        {"leaf_name": x["leaf_name"], "model_family": x["model_family"], "type_name": x.get("type_name", "")}
                        for x in leaves
                    ],
                },
                "support_cases": support_cases,
                "query_cases": query_cases,
                "gold_stage_a": [{"item_id": x["item_id"], "gold_leaf": x["gold_leaf"]} for x in support_cases],
                "gold_stage_b": {
                    "induced_parent_category": erlou["parent_category_name"],
                    "induced_shared_properties": shared_names,
                    "induced_shared_hypotheses": [f"Members of {erlou['parent_category_name']} tend to have {x}." for x in shared_names],
                },
                "gold_stage_c": [{"item_id": x["item_id"], "gold_leaf": x["gold_leaf"], "gold_parent": x["gold_parent"]} for x in query_cases],
                "multimodal_pattern": "text_missing_visual_clue_attribute",
            }
            episodes.append(ep)
            rows.append(
                {
                    "episode_id": ep["episode_id"],
                    "parent_category_name": erlou["parent_category_name"],
                    "num_support": len(support_cases),
                    "num_query": len(query_cases),
                    "num_shared_properties": len(shared_names),
                    "num_leaves": len(leaves),
                }
            )

    write_jsonl(episodes, out / "episodes.jsonl")
    write_csv(pd.DataFrame(rows), out / "episode_summary.csv")
    summary = {"num_episodes": int(len(episodes))}
    write_json(summary, out / "step07_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
