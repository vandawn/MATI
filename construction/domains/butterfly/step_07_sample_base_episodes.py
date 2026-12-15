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


def _safe_json_list(x):
    if isinstance(x, list):
        return x
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    try:
        return json.loads(x)
    except Exception:
        return []


def _safe_text(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return ""
    return s


def _clean_attr_name(val) -> str:
    s = _safe_text(val)
    if not s:
        return ""
    return s.replace("attr::", "").replace("_", " ").strip()


def _attr_name_from_obj(x: dict) -> str:
    if not isinstance(x, dict):
        return ""
    return _clean_attr_name(x.get("attribute_name")) or _clean_attr_name(x.get("attribute_node_id"))


def _select_diverse_episode_leaves(leaves: list[dict], support_k: int, query_k: int, rng) -> tuple[list[dict], list[dict]]:
    total_needed = support_k + query_k
    by_family: dict[str, list[dict]] = defaultdict(list)
    for leaf in leaves:
        fam = _safe_text(leaf.get("model_family")) or _safe_text(leaf.get("leaf_name"))
        by_family[fam].append(leaf)
    families = list(by_family.keys())
    rng.shuffle(families)

    chosen = []
    for fam in families:
        if len(chosen) >= total_needed:
            break
        chosen.append(rng.choice(by_family[fam]))

    if len(chosen) < total_needed:
        remaining = [x for x in leaves if x not in chosen]
        if len(remaining) >= total_needed - len(chosen):
            chosen.extend(sample_without_replacement(remaining, total_needed - len(chosen), rng))
        else:
            chosen.extend(remaining)

    if len(chosen) < total_needed:
        raise ValueError(f"Cannot sample {total_needed} leaves from only {len(leaves)} valid leaf candidates")

    rng.shuffle(chosen)
    support = chosen[:support_k]
    query = chosen[support_k:support_k + query_k]
    return support, query


def _choose_item(records: list[dict], used_item_ids: set[str], preferred_viewpoint: str | None, rng):
    candidates = [r for r in records if r.get("item_id") not in used_item_ids]
    if preferred_viewpoint:
        vp_candidates = [r for r in candidates if _safe_text(r.get("viewpoint_name")) == preferred_viewpoint]
        if vp_candidates:
            candidates = vp_candidates
    if not candidates:
        candidates = list(records)
    return rng.choice(candidates)


def main() -> None:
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
    try:
        bindings = pd.read_csv(wd / "leaf_instance_bindings.csv")
    except Exception:
        bindings = pd.DataFrame(columns=["leaf_node_id", "bbox", "visual_clue_attribute_names", "viewpoint_name"])

    by_leaf = defaultdict(list)
    for rec in bindings.to_dict("records"):
        rec["bbox"] = _safe_json_list(rec.get("bbox"))
        rec["visual_clue_attribute_names"] = _safe_json_list(rec.get("visual_clue_attribute_names"))
        rec["viewpoint_name"] = _safe_text(rec.get("viewpoint_name"))
        by_leaf[rec["leaf_node_id"]].append(rec)

    episodes = []
    summary_rows = []

    for erlou in erlous:
        leaves = [l for l in erlou.get("leaves", []) if len(by_leaf.get(l.get("leaf_node_id"), [])) >= 2]
        if len(leaves) < args.support_k + args.query_k:
            continue
        model_families = {_safe_text(x.get("model_family")) or _safe_text(x.get("leaf_name")) for x in leaves}
        if len(model_families) < min(2, args.support_k + args.query_k):
            continue

        parent_name = _safe_text(erlou.get("parent_category_name"))
        root_super = _safe_text(erlou.get("root_supercategory_name"))
        anchor_visual_clue = _safe_text(erlou.get("anchor_visual_clue"))
        shared_props = erlou.get("shared_properties", []) or []
        parent_shared_names = [_attr_name_from_obj(x) for x in shared_props]
        parent_shared_names = [x for x in parent_shared_names if x]
        parent_shared_names = list(dict.fromkeys(parent_shared_names))

        local_rules = [make_root_rule(parent_name, root_super)]
        for leaf in leaves:
            leaf_name = _safe_text(leaf.get("leaf_name"))
            local_rules.append(make_leaf_rule(leaf_name, parent_name))
            clue_names = [_attr_name_from_obj(v) for v in (leaf.get("visual_clues", []) or [])]
            clue_names = [x for x in clue_names if x and x != anchor_visual_clue]
            for clue in clue_names[:1]:
                local_rules.append(make_clue_rule(leaf_name, clue))
        local_rules = list(dict.fromkeys(local_rules))

        for epi_idx in range(args.episodes_per_erlou):
            try:
                support_leaves, query_leaves = _select_diverse_episode_leaves(leaves, args.support_k, args.query_k, rng)
            except ValueError:
                continue

            support_cases = []
            query_cases = []
            used_item_ids: set[str] = set()

            shared_for_episode = list(parent_shared_names)
            rng.shuffle(shared_for_episode)
            shared_for_episode = shared_for_episode[:2]

            preferred_support_view = None
            if epi_idx % 3 == 0:
                preferred_support_view = "front_side"
            elif epi_idx % 3 == 1:
                preferred_support_view = "side"

            for idx, leaf in enumerate(support_leaves):
                preferred_view = preferred_support_view if idx == 0 else None
                item = _choose_item(by_leaf[leaf["leaf_node_id"]], used_item_ids, preferred_view, rng)
                used_item_ids.add(item["item_id"])
                visible_text = [make_parent_fact("This item", parent_name)]
                if shared_for_episode:
                    visible_text.extend([make_shared_fact("This item", sp) for sp in shared_for_episode[:1]])
                support_cases.append({
                    "item_id": item["item_id"],
                    "image_path": item["image_path"],
                    "bbox": item["bbox"],
                    "visible_text_facts": visible_text,
                    "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                    "gold_leaf": _safe_text(leaf.get("leaf_name")),
                    "gold_parent": parent_name,
                    "model_family": _safe_text(leaf.get("model_family")),
                    "viewpoint_name": _safe_text(item.get("viewpoint_name")),
                })

            for idx, leaf in enumerate(query_leaves):
                if idx == 0 and support_cases:
                    support_vp = _safe_text(support_cases[0].get("viewpoint_name"))
                    alt_candidates = [r for r in by_leaf[leaf["leaf_node_id"]] if _safe_text(r.get("viewpoint_name")) != support_vp]
                    if alt_candidates:
                        item = _choose_item(alt_candidates, used_item_ids, None, rng)
                    else:
                        item = _choose_item(by_leaf[leaf["leaf_node_id"]], used_item_ids, None, rng)
                else:
                    item = _choose_item(by_leaf[leaf["leaf_node_id"]], used_item_ids, None, rng)
                used_item_ids.add(item["item_id"])
                visible_text = [
                    "This item belongs to the same local world as the support cases.",
                    make_parent_fact("This item", parent_name),
                ]
                if shared_for_episode:
                    visible_text.extend([make_shared_fact("This item", sp) for sp in shared_for_episode[:1]])
                query_cases.append({
                    "item_id": item["item_id"],
                    "image_path": item["image_path"],
                    "bbox": item["bbox"],
                    "visible_text_facts": visible_text,
                    "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                    "gold_leaf": _safe_text(leaf.get("leaf_name")),
                    "gold_parent": parent_name,
                    "model_family": _safe_text(leaf.get("model_family")),
                    "viewpoint_name": _safe_text(item.get("viewpoint_name")),
                })

            ep = {
                "episode_id": f"{erlou['erlou_id']}::epi::{epi_idx}",
                "world_model_id": erlou["erlou_id"],
                "domain": erlou["domain"],
                "world_model_text": " ".join(local_rules),
                "world_model_structured": {
                    "root_supercategory_name": root_super,
                    "parent_category_name": parent_name,
                    "local_group_name": _safe_text(erlou.get("local_group_name")) or parent_name,
                    "anchor_visual_clue": anchor_visual_clue,
                    "shared_property_hypotheses": parent_shared_names,
                    "leaves": [
                        {
                            "leaf_name": _safe_text(x.get("leaf_name")),
                            "model_family": _safe_text(x.get("model_family")),
                            "type_name": _safe_text(x.get("type_name")),
                        }
                        for x in leaves
                    ],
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
                "local_group_name": _safe_text(erlou.get("local_group_name")) or parent_name,
                "anchor_visual_clue": anchor_visual_clue,
                "num_support": len(support_cases),
                "num_query": len(query_cases),
                "num_shared_properties": len(parent_shared_names),
                "num_leaves": len(leaves),
                "num_unique_model_families": len({_safe_text(x.get("model_family")) or _safe_text(x.get("leaf_name")) for x in leaves}),
            })

    write_jsonl(episodes, out / "episodes.jsonl")
    write_csv(pd.DataFrame(summary_rows), out / "episode_summary.csv")
    summary = {"num_episodes": int(len(episodes))}
    write_json(summary, out / "step07_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
