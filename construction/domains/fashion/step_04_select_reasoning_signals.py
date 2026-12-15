from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import contains_leakage, ensure_dir, normalize_text, write_csv, write_json


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--stats-dir", required=True)
    p.add_argument("--ontology-dir", required=True)
    p.add_argument("--output-dir", required=True)
    # shared property thresholds
    p.add_argument("--min-support", type=int, default=10)
    p.add_argument("--min-image-support", type=int, default=6)
    p.add_argument("--min-prevalence", type=float, default=0.20)
    p.add_argument("--min-image-prevalence", type=float, default=0.15)
    p.add_argument("--min-wilson-lower", type=float, default=0.15)
    p.add_argument("--min-dominance-gap", type=float, default=0.03)
    p.add_argument("--min-lift", type=float, default=1.05)
    # subtype thresholds
    p.add_argument("--subtype-min-support", type=int, default=2)
    p.add_argument("--subtype-min-prevalence", type=float, default=0.015)
    p.add_argument("--subtype-min-gap", type=float, default=0.0)
    p.add_argument("--max-subtypes-per-parent", type=int, default=12)
    # clue thresholds (leaf-level)
    p.add_argument("--clue-min-support", type=int, default=2)
    p.add_argument("--clue-min-prevalence", type=float, default=0.12)
    p.add_argument("--clue-min-gap", type=float, default=0.06)
    p.add_argument("--clue-min-wilson-lower", type=float, default=0.08)
    p.add_argument("--clue-max-parent-prevalence", type=float, default=0.85)
    p.add_argument("--clue-max-per-leaf", type=int, default=3)
    p.add_argument("--exclude-attribute-groups", default="nickname")
    p.add_argument("--review-margin", type=float, default=0.10)
    return p.parse_args()


def _safe_num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index)


def main() -> None:
    args = _parse_args()
    stats_dir = Path(args.stats_dir)
    ont_dir = Path(args.ontology_dir)
    out = ensure_dir(args.output_dir)

    stats = pd.read_csv(stats_dir / "category_attribute_stats.csv")
    leaf_stats_path = stats_dir / "leaf_attribute_clue_stats.csv"
    leaf_stats = pd.read_csv(leaf_stats_path) if leaf_stats_path.exists() else pd.DataFrame()
    cat_vocab = pd.read_csv(ont_dir / "category_vocab.csv")

    exclude_groups = {normalize_text(x) for x in args.exclude_attribute_groups.split(",") if x.strip()}

    shared_mask = (
        (_safe_num(stats, "pair_instance_support") >= args.min_support)
        & (_safe_num(stats, "pair_image_support") >= args.min_image_support)
        & (_safe_num(stats, "prevalence_in_category") >= args.min_prevalence)
        & (_safe_num(stats, "image_prevalence_in_category") >= args.min_image_prevalence)
        & (_safe_num(stats, "wilson_lower") >= args.min_wilson_lower)
        & (_safe_num(stats, "dominance_gap") >= args.min_dominance_gap)
        & (_safe_num(stats, "lift", 1.0) >= args.min_lift)
        & (_safe_num(stats, "is_explicit_subtype_name") == 0)
    )
    shared = stats.loc[shared_mask].copy()
    shared = shared.sort_values(["category_id", "wilson_lower", "pair_instance_support"], ascending=[True, False, False])
    shared = shared.groupby("category_id").head(3).copy()
    shared["selection_type"] = "shared_property"

    subtype_mask = (
        (_safe_num(stats, "pair_instance_support") >= args.subtype_min_support)
        & (_safe_num(stats, "prevalence_in_category") >= args.subtype_min_prevalence)
        & (_safe_num(stats, "dominance_gap") >= args.subtype_min_gap)
        & (_safe_num(stats, "is_explicit_subtype_name") == 1)
        & (_safe_num(stats, "matches_parent_hint") == 1)
    )
    subtype = stats.loc[subtype_mask].copy()
    subtype = subtype.sort_values(["category_id", "prevalence_in_category", "pair_instance_support"], ascending=[True, False, False])
    subtype = subtype.groupby("category_id").head(args.max_subtypes_per_parent).copy()
    subtype["leaf_name"] = subtype["attribute_name"]
    subtype["leaf_node_id"] = subtype["attribute_name"].apply(lambda x: f"leaf::{normalize_text(x).replace(' ', '_')}")
    subtype["selection_type"] = "subtype_leaf"

    if leaf_stats.empty or subtype.empty:
        clues = pd.DataFrame()
    else:
        selected_leafs = subtype[["category_id", "attribute_id", "leaf_name", "leaf_node_id", "category_name"]].rename(
            columns={"attribute_id": "leaf_attribute_id", "category_name": "parent_category_name"}
        )
        cand = leaf_stats.merge(selected_leafs, on=["category_id", "leaf_attribute_id", "leaf_name"], how="inner")
        cand = cand[cand["clue_attribute_id"] != cand["leaf_attribute_id"]].copy()
        cand = cand[_safe_num(cand, "clue_is_explicit_subtype_name") == 0].copy()
        cand = cand[~cand["clue_attribute_group_name"].fillna("").map(normalize_text).isin(exclude_groups)].copy()
        cand = cand[
            ~cand.apply(
                lambda r: contains_leakage(str(r.get("clue_attribute_name", "")), str(r.get("leaf_name", "")), str(r.get("parent_category_name", ""))),
                axis=1,
            )
        ].copy()
        cand = cand[
            (_safe_num(cand, "leaf_clue_instance_support") >= args.clue_min_support)
            & (_safe_num(cand, "clue_prevalence_in_leaf") >= args.clue_min_prevalence)
            & (_safe_num(cand, "leaf_specific_gap") >= args.clue_min_gap)
            & (_safe_num(cand, "clue_wilson_lower") >= args.clue_min_wilson_lower)
            & (_safe_num(cand, "clue_prevalence_in_category") <= args.clue_max_parent_prevalence)
        ].copy()

        if cand.empty:
            clues = pd.DataFrame()
        else:
            cand["clue_score"] = (
                0.45 * _safe_num(cand, "clue_prevalence_in_leaf")
                + 0.35 * _safe_num(cand, "leaf_specific_gap")
                + 0.10 * _safe_num(cand, "clue_wilson_lower")
                + 0.10 * (1.0 / _safe_num(cand, "clue_global_prevalence", 1e-6).clip(lower=1e-6))
            )
            cand = cand.sort_values(["category_id", "leaf_attribute_id", "clue_score", "leaf_clue_instance_support"], ascending=[True, True, False, False])
            cand = cand.groupby(["category_id", "leaf_attribute_id"]).head(args.clue_max_per_leaf).copy()
            clues = cand.rename(columns={
                "category_id": "parent_category_id",
                "leaf_clue_instance_support": "pair_instance_support",
                "clue_prevalence_in_leaf": "prevalence_in_leaf",
                "clue_prevalence_in_category": "prevalence_in_parent",
                "leaf_specific_gap": "dominance_gap",
                "clue_wilson_lower": "wilson_lower",
            })[
                [
                    "parent_category_id",
                    "parent_category_name",
                    "leaf_attribute_id",
                    "leaf_name",
                    "leaf_node_id",
                    "clue_attribute_id",
                    "clue_attribute_name",
                    "clue_attribute_group_name",
                    "pair_instance_support",
                    "prevalence_in_leaf",
                    "prevalence_in_parent",
                    "dominance_gap",
                    "wilson_lower",
                    "clue_score",
                ]
            ]

    review_mask = (
        (_safe_num(stats, "is_explicit_subtype_name") == 1)
        & (_safe_num(stats, "matches_parent_hint") == 1)
        & (
            (_safe_num(stats, "prevalence_in_category") >= max(0.0, args.subtype_min_prevalence - args.review_margin))
            | (_safe_num(stats, "dominance_gap") >= max(0.0, args.subtype_min_gap - args.review_margin))
        )
    )
    review = stats.loc[review_mask].copy().sort_values(["category_id", "prevalence_in_category"], ascending=[True, False])

    summary_rows = cat_vocab[["category_id", "category_name"]].copy()
    shared_counts = shared.groupby("category_id").size().reset_index(name="selected_shared_attrs") if not shared.empty else pd.DataFrame(columns=["category_id", "selected_shared_attrs"])
    subtype_counts = subtype.groupby("category_id").size().reset_index(name="selected_subtypes") if not subtype.empty else pd.DataFrame(columns=["category_id", "selected_subtypes"])
    clue_counts = clues.groupby("parent_category_id").size().reset_index(name="selected_visual_clues") if not clues.empty else pd.DataFrame(columns=["parent_category_id", "selected_visual_clues"])
    summary_rows = summary_rows.merge(shared_counts, on="category_id", how="left")
    summary_rows = summary_rows.merge(subtype_counts, on="category_id", how="left")
    summary_rows = summary_rows.merge(clue_counts.rename(columns={"parent_category_id": "category_id"}), on="category_id", how="left")
    summary_rows = summary_rows.fillna(0)
    for col in ["selected_shared_attrs", "selected_subtypes", "selected_visual_clues"]:
        summary_rows[col] = summary_rows[col].astype(int)

    write_csv(shared, out / "selected_shared_properties.csv")
    write_csv(subtype, out / "selected_subtype_candidates.csv")
    write_csv(clues, out / "selected_visual_clue_attributes.csv")
    write_csv(review, out / "manual_review_queue.csv")
    write_csv(summary_rows.sort_values(["selected_subtypes", "selected_visual_clues", "selected_shared_attrs"], ascending=[False, False, False]), out / "category_selection_summary.csv")

    summary = {
        "selected_shared_properties": int(len(shared)),
        "selected_subtypes": int(len(subtype)),
        "selected_visual_clues": int(len(clues)),
        "manual_review_items": int(len(review)),
    }
    write_json(summary, out / "step04_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
