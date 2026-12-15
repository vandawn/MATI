from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, iter_jsonl, write_csv, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-support-leaves", type=int, default=1)
    parser.add_argument("--min-query-leaves", type=int, default=1)
    parser.add_argument("--min-images-per-leaf", type=int, default=3)
    args = parser.parse_args()

    wdir = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)

    bindings = pd.read_csv(wdir / "leaf_instance_bindings.csv")
    rules = pd.DataFrame(list(iter_jsonl(wdir / "rules.jsonl")))
    links = pd.DataFrame(list(iter_jsonl(wdir / "node_attribute_links.jsonl")))
    nodes = pd.DataFrame(list(iter_jsonl(wdir / "nodes.jsonl")))

    cat_lookup = nodes[nodes["node_type"] == "category"].set_index("category_id") if "category_id" in nodes.columns else pd.DataFrame()

    erlous = []
    for parent_name, group in bindings.groupby("parent_category_name"):
        leaf_counts = group.groupby(["leaf_node_id", "leaf_name"]).size().reset_index(name="num_items")
        valid_leafs = leaf_counts[leaf_counts["num_items"] >= args.min_images_per_leaf]
        if len(valid_leafs) < args.min_support_leaves + args.min_query_leaves:
            continue
        parent_rows = group[group["parent_category_name"] == parent_name]
        root_super = str(parent_rows.iloc[0]["root_supercategory_name"])
        parent_node_id = f"cat::{parent_name.lower().replace(' ', '_').replace(',', '').replace('/', '_')}"
        shared = links[(links["node_id"] == parent_node_id) & (links["attribute_role"] == "shared_property")].to_dict("records") if not links.empty else []
        leaf_entries = []
        for _, leaf in valid_leafs.iterrows():
            leaf_node_id = leaf["leaf_node_id"]
            clue_links = links[(links["node_id"] == leaf_node_id) & (links["attribute_role"] == "visual_clue")].to_dict("records") if not links.empty else []
            leaf_entries.append({
                "leaf_node_id": leaf_node_id,
                "leaf_name": leaf["leaf_name"],
                "num_items": int(leaf["num_items"]),
                "visual_clues": clue_links,
            })
        erlous.append({
            "erlou_id": f"erlou::cat::{parent_name.lower().replace(' ', '_').replace(',', '').replace('/', '_')}",
            "domain": "fashion",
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
    write_csv(pd.DataFrame([{"erlou_id": e["erlou_id"], "parent_category_name": e["parent_category_name"], "num_leaves": len(e["leaves"])} for e in erlous]), out / "erlou_summary.csv")
    summary = {"num_erlous": len(erlous)}
    write_json(summary, out / "step06_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
