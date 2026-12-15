from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, iter_jsonl, normalize_text, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="fish")
    parser.add_argument("--group-mode", default="parent")
    parser.add_argument("--min-support-leaves", type=int, default=2)
    parser.add_argument("--min-query-leaves", type=int, default=1)
    parser.add_argument("--min-images-per-leaf", type=int, default=8)
    parser.add_argument("--max-leaves-per-erlou", type=int, default=8)
    args = parser.parse_args()

    wd = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)

    parent_worlds = list(iter_jsonl(wd / "parent_worlds.jsonl"))
    bindings = pd.read_csv(wd / "leaf_instance_bindings.csv", keep_default_na=False)
    bindings["image_path"] = bindings["image_path"].fillna("").astype(str).str.strip()
    bindings = bindings[~bindings["image_path"].str.lower().isin(["", "nan", "none", "null"])].copy()
    leaf_img_counts = bindings.groupby("leaf_name")["item_id"].nunique().to_dict()

    erlous = []
    for pw in parent_worlds:
        leaves = [x for x in pw["leaves"] if leaf_img_counts.get(x["leaf_name"], 0) >= args.min_images_per_leaf]
        if len(leaves) < args.min_support_leaves + args.min_query_leaves:
            continue
        leaves = leaves[: args.max_leaves_per_erlou]
        clue_counter = Counter()
        for leaf in leaves:
            for c in leaf.get("visual_clues", []):
                if c.get("attribute_name"):
                    clue_counter[c["attribute_name"]] += 1
        anchor = clue_counter.most_common(1)[0][0] if clue_counter else ""
        erlous.append({
            "erlou_id": f"erlou::{normalize_text(pw['parent_category_name'])}",
            "domain": args.domain_name,
            "parent_category_name": pw["parent_category_name"],
            "root_supercategory_name": pw["root_supercategory_name"],
            "local_group_name": pw["parent_category_name"],
            "anchor_visual_clue": anchor,
            "shared_properties": pw.get("shared_properties", []),
            "leaves": leaves,
        })

    write_jsonl(erlous, out / "erlous.jsonl")
    summary = {"num_erlous": int(len(erlous))}
    write_json(summary, out / "step06_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
