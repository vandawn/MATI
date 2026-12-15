from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, iter_jsonl, write_csv, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="cars")
    parser.add_argument("--min-support-leaves", type=int, default=1)
    parser.add_argument("--min-query-leaves", type=int, default=1)
    parser.add_argument("--min-images-per-leaf", type=int, default=3)
    args = parser.parse_args()

    wdir = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)

    try:
        bindings = pd.read_csv(wdir / "leaf_instance_bindings.csv")
    except Exception:
        bindings = pd.DataFrame(columns=["parent_category_name", "leaf_node_id", "leaf_name", "root_supercategory_name"])
    links = pd.DataFrame(list(iter_jsonl(wdir / "node_attribute_links.jsonl")))
    nodes = pd.DataFrame(list(iter_jsonl(wdir / "nodes.jsonl")))

    erlous = []
    for parent_name, group in bindings.groupby("parent_category_name"):
        leaf_counts = group.groupby(["leaf_node_id", "leaf_name"]).size().reset_index(name="num_items")
        valid_leafs = leaf_counts[leaf_counts["num_items"] >= args.min_images_per_leaf].copy()
        if len(valid_leafs) < args.min_support_leaves + args.min_query_leaves:
            continue
        parent_rows = group[group["parent_category_name"] == parent_name]
        root_super = str(parent_rows.iloc[0]["root_supercategory_name"])
        parent_node_id = nodes[(nodes["node_type"] == "parent_category") & (nodes["name"] == parent_name)].iloc[0]["node_id"]
        shared = links[(links["node_id"] == parent_node_id) & (links["attribute_role"] == "shared_property")].to_dict("records") if not links.empty else []
        if not shared:
            continue
        leaf_entries = []
        for _, leaf in valid_leafs.iterrows():
            clue_links = links[(links["node_id"] == leaf["leaf_node_id"]) & (links["attribute_role"] == "visual_clue")].to_dict("records") if not links.empty else []
            if not clue_links:
                continue
            leaf_entries.append({
                "leaf_node_id": leaf["leaf_node_id"],
                "leaf_name": leaf["leaf_name"],
                "num_items": int(leaf["num_items"]),
                "visual_clues": clue_links,
            })
        if len(leaf_entries) < args.min_support_leaves + args.min_query_leaves:
            continue
        erlous.append({
            "erlou_id": f"erlou::{parent_node_id}",
            "domain": args.domain_name,
            "root_supercategory_name": root_super,
            "parent_category_name": parent_name,
            "parent_node_id": parent_node_id,
            "shared_properties": shared,
            "leaves": leaf_entries,
            "min_support_leaves": args.min_support_leaves,
            "min_query_leaves": args.min_query_leaves,
            "min_images_per_leaf": args.min_images_per_leaf,
        })

    write_jsonl(erlous, out / "erlous.jsonl")
    summary_df = pd.DataFrame([
        {
            "erlou_id": e["erlou_id"],
            "domain": e["domain"],
            "parent_category_name": e["parent_category_name"],
            "num_leaves": len(e["leaves"]),
            "num_shared_properties": len(e["shared_properties"]),
        }
        for e in erlous
    ])
    write_csv(summary_df, out / "erlou_summary.csv")
    summary = {"num_erlous": int(len(erlous))}
    write_json(summary, out / "step06_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
