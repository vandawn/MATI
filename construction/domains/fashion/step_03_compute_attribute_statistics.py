from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, expand_attribute_lists, parse_parent_hint, wilson_lower_bound, write_csv, write_json


def _compute_top2_gap(df: pd.DataFrame, group_cols: list[str], value_col: str, out_best: str, out_second: str, out_gap: str) -> pd.DataFrame:
    top2 = (
        df.sort_values(group_cols + [value_col], ascending=[True] * len(group_cols) + [False])
        .groupby(group_cols)[value_col]
        .apply(lambda s: list(s.values)[:2])
        .reset_index(name="_top2")
    )
    top2[out_best] = top2["_top2"].apply(lambda x: x[0] if len(x) > 0 else 0.0)
    top2[out_second] = top2["_top2"].apply(lambda x: x[1] if len(x) > 1 else 0.0)
    df = df.merge(top2[group_cols + [out_best, out_second]], on=group_cols, how="left")
    df[out_gap] = df.apply(
        lambda r: (r[value_col] - r[out_second]) if abs(r[value_col] - r[out_best]) < 1e-12 else (r[value_col] - r[out_best]),
        axis=1,
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--ontology-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    inp = Path(args.input_dir)
    ont = Path(args.ontology_dir)
    out = ensure_dir(args.output_dir)

    ann = pd.read_csv(inp / "annotations_train_instances.csv")
    categories = pd.read_csv(ont / "category_vocab.csv")
    attributes = pd.read_csv(ont / "attribute_vocab.csv")

    ann = ann[["annotation_id", "image_id", "category_id", "attribute_ids", "split"]].copy()
    ann_exp = expand_attribute_lists(ann, "attribute_ids")

    # ---------- Category-level stats ----------
    cat_counts = ann.groupby("category_id").agg(
        category_instance_count=("annotation_id", "nunique"),
        category_image_count=("image_id", "nunique"),
    ).reset_index()
    attr_counts = ann_exp.groupby("attribute_id").agg(
        attribute_instance_count=("annotation_id", "nunique"),
        attribute_image_count=("image_id", "nunique"),
    ).reset_index()
    pair_counts = ann_exp.groupby(["category_id", "attribute_id"]).agg(
        pair_instance_support=("annotation_id", "nunique"),
        pair_image_support=("image_id", "nunique"),
    ).reset_index()

    total_instances = int(ann["annotation_id"].nunique())

    stats = pair_counts.merge(cat_counts, on="category_id", how="left").merge(attr_counts, on="attribute_id", how="left")
    stats["prevalence_in_category"] = stats["pair_instance_support"] / stats["category_instance_count"].clip(lower=1)
    stats["image_prevalence_in_category"] = stats["pair_image_support"] / stats["category_image_count"].clip(lower=1)
    stats["global_prevalence"] = stats["attribute_instance_count"] / max(total_instances, 1)
    stats["lift"] = stats["prevalence_in_category"] / stats["global_prevalence"].clip(lower=1e-12)
    stats["wilson_lower"] = stats.apply(
        lambda r: wilson_lower_bound(int(r["pair_instance_support"]), int(r["category_instance_count"])),
        axis=1,
    )
    stats = _compute_top2_gap(
        stats,
        group_cols=["attribute_id"],
        value_col="prevalence_in_category",
        out_best="best_prev",
        out_second="second_prev",
        out_gap="dominance_gap",
    )

    stats = stats.merge(categories[["category_id", "category_name", "normalized_category_name"]], on="category_id", how="left")
    stats = stats.merge(attributes[["attribute_id", "attribute_name", "attribute_group_name", "normalized_attribute_name"]], on="attribute_id", how="left")
    stats["explicit_parent_hint"] = stats["attribute_name"].apply(parse_parent_hint)
    stats["matches_parent_hint"] = stats.apply(
        lambda r: int(bool(r["explicit_parent_hint"]) and str(r["explicit_parent_hint"]) == str(r["normalized_category_name"])),
        axis=1,
    )
    stats["is_explicit_subtype_name"] = stats["explicit_parent_hint"].apply(lambda x: int(isinstance(x, str) and x != ""))

    write_csv(stats.sort_values(["category_id", "pair_instance_support"], ascending=[True, False]), out / "category_attribute_stats.csv")
    write_csv(
        stats.sort_values(["category_id", "pair_instance_support"], ascending=[True, False]).groupby("category_id").head(15),
        out / "category_attribute_top15.csv",
    )

    # ---------- Leaf-level clue stats ----------
    ann_exp_cat = ann_exp.merge(categories[["category_id", "category_name", "normalized_category_name"]], on="category_id", how="left")
    attr_meta = attributes[["attribute_id", "attribute_name", "attribute_group_name", "normalized_attribute_name"]].copy()
    attr_meta["explicit_parent_hint"] = attr_meta["attribute_name"].apply(parse_parent_hint)
    attr_meta["is_explicit_subtype_name"] = attr_meta["explicit_parent_hint"].apply(lambda x: int(isinstance(x, str) and x != ""))

    subtype_ann = ann_exp_cat.merge(attr_meta, on="attribute_id", how="left")
    subtype_ann["matches_parent_hint"] = subtype_ann.apply(
        lambda r: int(bool(r["explicit_parent_hint"]) and str(r["explicit_parent_hint"]) == str(r["normalized_category_name"])),
        axis=1,
    )
    subtype_ann = subtype_ann[
        (subtype_ann["is_explicit_subtype_name"] == 1)
        & (subtype_ann["matches_parent_hint"] == 1)
    ].copy()

    if subtype_ann.empty:
        leaf_stats = pd.DataFrame()
        leaf_counts = pd.DataFrame()
    else:
        subtype_ann = subtype_ann.rename(
            columns={
                "attribute_id": "leaf_attribute_id",
                "attribute_name": "leaf_name",
                "attribute_group_name": "leaf_attribute_group_name",
                "normalized_attribute_name": "normalized_leaf_name",
            }
        )

        leaf_counts = subtype_ann.groupby(["category_id", "leaf_attribute_id", "leaf_name"]).agg(
            leaf_instance_count=("annotation_id", "nunique"),
            leaf_image_count=("image_id", "nunique"),
        ).reset_index()

        leaf_clue_pairs = subtype_ann[["annotation_id", "image_id", "category_id", "leaf_attribute_id", "leaf_name", "category_name", "normalized_category_name"]].merge(
            ann_exp[["annotation_id", "image_id", "attribute_id"]].rename(columns={"attribute_id": "clue_attribute_id"}),
            on=["annotation_id", "image_id"],
            how="inner",
        )

        leaf_pair_counts = leaf_clue_pairs.groupby(["category_id", "leaf_attribute_id", "leaf_name", "clue_attribute_id"]).agg(
            leaf_clue_instance_support=("annotation_id", "nunique"),
            leaf_clue_image_support=("image_id", "nunique"),
        ).reset_index()

        leaf_stats = leaf_pair_counts.merge(leaf_counts, on=["category_id", "leaf_attribute_id", "leaf_name"], how="left")
        leaf_stats = leaf_stats.merge(
            attr_counts.rename(columns={
                "attribute_id": "clue_attribute_id",
                "attribute_instance_count": "clue_attribute_instance_count",
                "attribute_image_count": "clue_attribute_image_count",
            }),
            on="clue_attribute_id",
            how="left",
        )
        leaf_stats = leaf_stats.merge(
            attr_meta.rename(columns={
                "attribute_id": "clue_attribute_id",
                "attribute_name": "clue_attribute_name",
                "attribute_group_name": "clue_attribute_group_name",
                "normalized_attribute_name": "normalized_clue_attribute_name",
                "explicit_parent_hint": "clue_explicit_parent_hint",
                "is_explicit_subtype_name": "clue_is_explicit_subtype_name",
            })[
                [
                    "clue_attribute_id",
                    "clue_attribute_name",
                    "clue_attribute_group_name",
                    "normalized_clue_attribute_name",
                    "clue_explicit_parent_hint",
                    "clue_is_explicit_subtype_name",
                ]
            ],
            on="clue_attribute_id",
            how="left",
        )
        leaf_stats = leaf_stats.merge(categories[["category_id", "category_name", "normalized_category_name"]], on="category_id", how="left")
        leaf_stats = leaf_stats.merge(
            stats[["category_id", "attribute_id", "prevalence_in_category", "image_prevalence_in_category"]].rename(columns={
                "attribute_id": "clue_attribute_id",
                "prevalence_in_category": "clue_prevalence_in_category",
                "image_prevalence_in_category": "clue_image_prevalence_in_category",
            }),
            on=["category_id", "clue_attribute_id"],
            how="left",
        )

        leaf_stats["clue_prevalence_in_leaf"] = leaf_stats["leaf_clue_instance_support"] / leaf_stats["leaf_instance_count"].clip(lower=1)
        leaf_stats["clue_image_prevalence_in_leaf"] = leaf_stats["leaf_clue_image_support"] / leaf_stats["leaf_image_count"].clip(lower=1)
        leaf_stats["clue_global_prevalence"] = leaf_stats["clue_attribute_instance_count"] / max(total_instances, 1)
        leaf_stats["clue_lift_in_leaf"] = leaf_stats["clue_prevalence_in_leaf"] / leaf_stats["clue_global_prevalence"].clip(lower=1e-12)
        leaf_stats["clue_wilson_lower"] = leaf_stats.apply(
            lambda r: wilson_lower_bound(int(r["leaf_clue_instance_support"]), int(r["leaf_instance_count"])),
            axis=1,
        )
        leaf_stats = _compute_top2_gap(
            leaf_stats,
            group_cols=["category_id", "clue_attribute_id"],
            value_col="clue_prevalence_in_leaf",
            out_best="best_leaf_prev",
            out_second="second_leaf_prev",
            out_gap="leaf_specific_gap",
        )
        leaf_stats["clue_matches_parent_hint"] = leaf_stats.apply(
            lambda r: int(bool(r["clue_explicit_parent_hint"]) and str(r["clue_explicit_parent_hint"]) == str(r["normalized_category_name"])),
            axis=1,
        )

        write_csv(
            leaf_stats.sort_values(["category_id", "leaf_attribute_id", "leaf_clue_instance_support"], ascending=[True, True, False]),
            out / "leaf_attribute_clue_stats.csv",
        )
        write_csv(
            leaf_stats.sort_values(["category_id", "leaf_attribute_id", "leaf_clue_instance_support"], ascending=[True, True, False]).groupby(["category_id", "leaf_attribute_id"]).head(15),
            out / "leaf_attribute_clue_top15.csv",
        )

    summary = {
        "num_rows": int(len(stats)),
        "num_categories_observed": int(stats["category_id"].nunique()),
        "num_attributes_observed": int(stats["attribute_id"].nunique()),
        "train_instances": total_instances,
        "num_leaf_clue_rows": int(0 if subtype_ann.empty else len(leaf_stats)),
        "num_leaf_candidates_observed": int(0 if subtype_ann.empty else leaf_counts["leaf_attribute_id"].nunique()),
    }
    write_json(summary, out / "step03_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
