from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json


def _safe_num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-dir", required=True)
    parser.add_argument("--ontology-dir", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--shared-min-support", type=int, default=6)
    parser.add_argument("--shared-min-prevalence", type=float, default=0.25)
    parser.add_argument("--shared-min-leaf-coverage", type=float, default=0.40)
    parser.add_argument("--shared-min-lift", type=float, default=1.00)
    parser.add_argument("--shared-max-per-parent", type=int, default=2)

    parser.add_argument("--leaf-min-images", type=int, default=10)
    parser.add_argument("--leaf-min-clue-candidates", type=int, default=1)

    parser.add_argument("--clue-min-support", type=int, default=2)
    parser.add_argument("--clue-min-prevalence", type=float, default=0.20)
    parser.add_argument("--clue-min-gap", type=float, default=0.10)
    parser.add_argument("--clue-min-wilson-lower", type=float, default=0.10)
    parser.add_argument("--clue-max-parent-prevalence", type=float, default=0.85)
    parser.add_argument("--clue-max-per-leaf", type=int, default=3)
    args = parser.parse_args()

    stats_dir = Path(args.stats_dir)
    ont_dir = Path(args.ontology_dir)
    out = ensure_dir(args.output_dir)

    shared_stats = pd.read_csv(stats_dir / "category_attribute_stats.csv")
    leaf_stats = pd.read_csv(stats_dir / "leaf_attribute_clue_stats.csv")
    leaf_support = pd.read_csv(stats_dir / "leaf_support.csv")
    categories = pd.read_csv(ont_dir / "category_vocab.csv")

    shared_mask = (
        (_safe_num(shared_stats, "pair_instance_support") >= args.shared_min_support)
        & (_safe_num(shared_stats, "prevalence_in_category") >= args.shared_min_prevalence)
        & (_safe_num(shared_stats, "leaf_coverage") >= args.shared_min_leaf_coverage)
        & (_safe_num(shared_stats, "lift", 1.0) >= args.shared_min_lift)
    )
    shared = shared_stats.loc[shared_mask].copy()
    shared = shared.sort_values(["category_id", "leaf_coverage", "prevalence_in_category", "pair_instance_support"], ascending=[True, False, False, False])
    shared = shared.groupby("category_id").head(args.shared_max_per_parent).copy()
    shared["selection_type"] = "shared_property"

    # Fallback: if a parent has no shared property under strict thresholds, keep the best reasonable one.
    strict_parent_ids = set(shared["category_id"].tolist()) if not shared.empty else set()
    fallback_candidates = shared_stats[
        (_safe_num(shared_stats, "pair_instance_support") >= 1)
        & (_safe_num(shared_stats, "prevalence_in_category") >= max(0.10, args.shared_min_prevalence * 0.4))
        & (_safe_num(shared_stats, "leaf_coverage") >= max(0.25, args.shared_min_leaf_coverage * 0.5))
    ].copy()
    if not fallback_candidates.empty:
        fallback_candidates = fallback_candidates.sort_values(["category_id", "leaf_coverage", "prevalence_in_category", "pair_instance_support"], ascending=[True, False, False, False])
        fallback = fallback_candidates.groupby("category_id").head(1).copy()
        fallback = fallback[~fallback["category_id"].isin(strict_parent_ids)].copy()
        fallback["selection_type"] = "shared_property_fallback"
        shared = pd.concat([shared, fallback], ignore_index=True)

    subtype = leaf_support[
        (_safe_num(leaf_support, "leaf_image_count") >= args.leaf_min_images)
        & (_safe_num(leaf_support, "num_candidate_clues") >= args.leaf_min_clue_candidates)
    ].copy()
    subtype = subtype.merge(categories[["category_id", "category_node_id"]], on="category_id", how="left")
    subtype = subtype.rename(columns={
        "parent_category_id": "category_id",
        "parent_category_name": "category_name",
        "category_id": "leaf_category_id",
        "category_name": "leaf_name",
        "category_node_id": "leaf_node_id",
    })
    subtype["selection_type"] = "subtype_leaf"

    selected_leaf_ids = set(subtype["leaf_category_id"].tolist()) if not subtype.empty else set()
    shared_pairs = set(zip(shared["category_id"], shared["attribute_id"])) if not shared.empty else set()

    clue_mask = (
        (_safe_num(leaf_stats, "leaf_pair_instance_support") >= args.clue_min_support)
        & (_safe_num(leaf_stats, "prevalence_in_leaf") >= args.clue_min_prevalence)
        & (_safe_num(leaf_stats, "sibling_gap") >= args.clue_min_gap)
        & (_safe_num(leaf_stats, "wilson_lower") >= args.clue_min_wilson_lower)
        & (_safe_num(leaf_stats, "prevalence_in_parent") <= args.clue_max_parent_prevalence)
        & (_safe_num(leaf_stats, "contains_leaf_or_parent_token") == 0)
        & (leaf_stats["category_id"].isin(selected_leaf_ids))
        & (~pd.Series(list(zip(leaf_stats["parent_category_id"], leaf_stats["attribute_id"]))).isin(shared_pairs))
    )
    clues = leaf_stats.loc[clue_mask].copy()
    clues = clues.sort_values(["parent_category_id", "category_id", "sibling_gap", "prevalence_in_leaf", "leaf_pair_instance_support"], ascending=[True, True, False, False, False])
    clues = clues.groupby(["parent_category_id", "category_id"]).head(args.clue_max_per_leaf).copy()
    clues = clues.rename(columns={
        "parent_category_id": "parent_category_id",
        "parent_category_name": "parent_category_name",
        "category_id": "leaf_category_id",
        "category_name": "leaf_name",
        "attribute_id": "clue_attribute_id",
        "attribute_name": "clue_attribute_name",
        "attribute_node_id": "clue_attribute_node_id",
    })
    clues["selection_type"] = "visual_clue"

    # Fallback: ensure every selected leaf has at least one clue.
    selected_leaf_pairs = set(zip(clues["parent_category_id"], clues["leaf_category_id"])) if not clues.empty else set()
    fallback_leaf_pool = leaf_stats[
        (_safe_num(leaf_stats, "leaf_pair_instance_support") >= 1)
        & (_safe_num(leaf_stats, "prevalence_in_leaf") >= 0.10)
        & (_safe_num(leaf_stats, "contains_leaf_or_parent_token") == 0)
        & (leaf_stats["category_id"].isin(selected_leaf_ids))
    ].copy()
    if not fallback_leaf_pool.empty:
        fallback_leaf_pool = fallback_leaf_pool.sort_values(["parent_category_id", "category_id", "sibling_gap", "prevalence_in_leaf", "leaf_pair_instance_support"], ascending=[True, True, False, False, False])
        fallback_leaf = fallback_leaf_pool.groupby(["parent_category_id", "category_id"]).head(1).copy()
        fallback_leaf = fallback_leaf.rename(columns={
            "category_id": "leaf_category_id",
            "category_name": "leaf_name",
            "attribute_id": "clue_attribute_id",
            "attribute_name": "clue_attribute_name",
            "attribute_node_id": "clue_attribute_node_id",
        })
        fallback_leaf["selection_type"] = "visual_clue_fallback"
        fallback_leaf = fallback_leaf[[
            "parent_category_id", "parent_category_name", "leaf_category_id", "leaf_name",
            "clue_attribute_id", "clue_attribute_name", "clue_attribute_node_id",
            "leaf_pair_instance_support", "prevalence_in_leaf", "prevalence_in_parent", "sibling_gap", "wilson_lower", "selection_type"
        ]]
        fallback_leaf = fallback_leaf[[pair not in selected_leaf_pairs for pair in zip(fallback_leaf["parent_category_id"], fallback_leaf["leaf_category_id"])]].copy()
        clues = pd.concat([clues, fallback_leaf], ignore_index=True)

    # Keep only parents that now have >=2 leaves and >=1 shared property.
    parents_with_shared = set(shared["category_id"].tolist()) if not shared.empty else set()
    leaf_counts = subtype.groupby("category_id")["leaf_category_id"].nunique().reset_index(name="num_selected_leaves")
    good_parent_ids = set(leaf_counts[leaf_counts["num_selected_leaves"] >= 2]["category_id"].tolist()) & parents_with_shared
    shared = shared[shared["category_id"].isin(good_parent_ids)].copy()
    subtype = subtype[subtype["category_id"].isin(good_parent_ids)].copy()
    clues = clues[clues["parent_category_id"].isin(good_parent_ids)].copy()

    cat_summary = subtype.groupby(["category_id", "category_name"]).agg(num_leaves=("leaf_category_id", "nunique")).reset_index()
    if not shared.empty:
        sh_counts = shared.groupby("category_id").size().reset_index(name="num_shared_properties")
        cat_summary = cat_summary.merge(sh_counts, on="category_id", how="left")
    else:
        cat_summary["num_shared_properties"] = 0
    if not clues.empty:
        clue_counts = clues.groupby(["parent_category_id", "leaf_category_id"]).size().reset_index(name="num_clues")
        clue_per_parent = clue_counts.groupby("parent_category_id")["num_clues"].sum().reset_index(name="num_total_leaf_clues")
        cat_summary = cat_summary.merge(clue_per_parent, left_on="category_id", right_on="parent_category_id", how="left").drop(columns=["parent_category_id"])
    else:
        cat_summary["num_total_leaf_clues"] = 0
    cat_summary = cat_summary.fillna(0)

    borderline = leaf_stats[
        (_safe_num(leaf_stats, "contains_leaf_or_parent_token") == 1)
        | ((_safe_num(leaf_stats, "prevalence_in_leaf") >= max(0.10, args.clue_min_prevalence * 0.8)) & (_safe_num(leaf_stats, "sibling_gap") >= max(0.0, args.clue_min_gap * 0.7)))
    ].copy()
    manual_review = borderline.sort_values(["parent_category_id", "category_id", "sibling_gap", "prevalence_in_leaf"], ascending=[True, True, False, False]).groupby(["parent_category_id", "category_id"]).head(5)

    write_csv(shared, out / "selected_shared_properties.csv")
    write_csv(subtype, out / "selected_subtype_candidates.csv")
    write_csv(clues, out / "selected_visual_clue_attributes.csv")
    write_csv(manual_review, out / "manual_review_queue.csv")
    write_csv(cat_summary, out / "category_selection_summary.csv")

    summary = {
        "num_parent_categories": int(cat_summary["category_id"].nunique()) if not cat_summary.empty else 0,
        "num_shared_properties": int(len(shared)),
        "num_selected_leaves": int(len(subtype)),
        "num_selected_visual_clues": int(len(clues)),
    }
    write_json(summary, out / "step04_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
