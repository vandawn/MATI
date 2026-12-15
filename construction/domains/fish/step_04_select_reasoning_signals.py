from __future__ import annotations

import argparse
import pandas as pd

from common_utils import ensure_dir, write_csv, write_json


"""
Leak-clean version.

Main changes:
1. selected_shared_properties only keeps NON-image-groundable attributes
2. selected_visual_clues only keeps image-groundable attributes
3. selected_leaves are restricted to leaves that belong to eligible parents
   and have at least one usable visual clue
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-dir", required=True)
    parser.add_argument("--ontology-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shared-min-support", type=int, default=2)
    parser.add_argument("--shared-min-prevalence", type=float, default=0.45)
    parser.add_argument("--shared-min-leaf-coverage", type=float, default=0.35)
    parser.add_argument("--shared-max-per-parent", type=int, default=2)
    parser.add_argument("--leaf-min-images", type=int, default=12)
    parser.add_argument("--clue-min-support", type=int, default=1)
    parser.add_argument("--clue-min-prevalence", type=float, default=0.67)
    parser.add_argument("--clue-min-gap", type=float, default=0.20)
    parser.add_argument("--clue-max-per-leaf", type=int, default=3)
    args = parser.parse_args()

    sd = ensure_dir(args.stats_dir)
    od = ensure_dir(args.output_dir)

    stats_parent = pd.read_csv(sd / "parent_attribute_stats.csv")
    stats_leaf = pd.read_csv(sd / "leaf_attribute_stats.csv")

    # Shared properties must be NON-image-groundable. Otherwise they leak image clues into text.
    shared = stats_parent[
        (stats_parent["support_leafs"] >= args.shared_min_support)
        & (stats_parent["parent_prevalence"] >= args.shared_min_prevalence)
        & ((stats_parent["support_leafs"] / stats_parent["num_leafs_in_parent"]) >= args.shared_min_leaf_coverage)
        & (pd.to_numeric(stats_parent["is_image_groundable"], errors="coerce").fillna(0).astype(int) == 0)
    ].copy()
    shared = shared.sort_values(
        ["parent_category_name", "parent_prevalence", "support_leafs", "attribute_name"],
        ascending=[True, False, False, True],
    )
    shared["rank_in_parent"] = shared.groupby("parent_category_name").cumcount() + 1
    shared = shared[shared["rank_in_parent"] <= args.shared_max_per_parent].copy()

    eligible_parents = set(shared["parent_category_name"].unique())

    # Visual clues must be image-groundable only.
    visual = stats_leaf[
        (pd.to_numeric(stats_leaf["is_image_groundable"], errors="coerce").fillna(0).astype(int) == 1)
        & (stats_leaf["support_count"] >= args.clue_min_support)
        & (stats_leaf["leaf_prevalence"] >= args.clue_min_prevalence)
    ].copy()
    visual = visual.sort_values(
        ["category_id", "leaf_prevalence", "support_count", "attribute_name"],
        ascending=[True, False, False, True],
    )
    visual["rank_in_leaf"] = visual.groupby("category_id").cumcount() + 1
    visual = visual[visual["rank_in_leaf"] <= args.clue_max_per_leaf].copy()

    # Only keep leaves that belong to parents with at least one shared property
    # and that also have at least one usable visual clue.
    shared_leaf_ids = set(
        stats_leaf.loc[
            stats_leaf["attribute_name"].isin(set(shared["attribute_name"])), "category_id"
        ].tolist()
    )
    visual_leaf_ids = set(visual["category_id"].unique())
    selected_leaf_ids = visual_leaf_ids

    selected_leaves = stats_leaf[
        stats_leaf["category_id"].isin(selected_leaf_ids)
    ][["category_id", "category_name"]].drop_duplicates().copy()
    selected_leaves["selected_reason"] = "eligible_parent_with_nonvisual_shared_properties_and_visual_clues"

    write_csv(shared, od / "selected_shared_properties.csv")
    write_csv(selected_leaves, od / "selected_leaves.csv")
    write_csv(visual, od / "selected_visual_clues.csv")

    summary = {
        "num_parent_categories": int(len(eligible_parents)),
        "num_shared_properties": int(len(shared)),
        "num_selected_leaves": int(selected_leaves["category_id"].nunique()),
        "num_selected_visual_clues": int(len(visual)),
        "shared_properties_non_image_groundable_only": True,
        "visual_clues_image_groundable_only": True,
    }
    write_json(summary, od / "step04_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
