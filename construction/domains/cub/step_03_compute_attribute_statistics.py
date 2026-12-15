from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import contains_leakage, ensure_dir, expand_attribute_lists, wilson_lower_bound, write_csv, write_json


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
    parents = pd.read_csv(ont / "parent_groups.csv")
    attributes = pd.read_csv(ont / "attribute_vocab.csv")

    ann = ann[["annotation_id", "image_id", "category_id", "attribute_ids", "split"]].copy()
    ann_exp = expand_attribute_lists(ann, "attribute_ids")
    ann_exp = ann_exp.merge(categories[["category_id", "category_name", "parent_category_id", "parent_category_name"]], on="category_id", how="left")

    # ---------- Parent-category (shared property) stats ----------
    parent_counts = ann_exp.groupby(["parent_category_id", "parent_category_name"]).agg(
        category_instance_count=("annotation_id", "nunique"),
        category_image_count=("image_id", "nunique"),
        parent_leaf_count=("category_id", "nunique"),
    ).reset_index()

    attr_counts = ann_exp.groupby("attribute_id").agg(
        attribute_instance_count=("annotation_id", "nunique"),
        attribute_image_count=("image_id", "nunique"),
    ).reset_index()

    pair_counts = ann_exp.groupby(["parent_category_id", "parent_category_name", "attribute_id"]).agg(
        pair_instance_support=("annotation_id", "nunique"),
        pair_image_support=("image_id", "nunique"),
        pair_leaf_support=("category_id", "nunique"),
    ).reset_index()

    total_instances = int(ann["annotation_id"].nunique())

    stats = pair_counts.merge(parent_counts, on=["parent_category_id", "parent_category_name"], how="left")
    stats = stats.merge(attr_counts, on="attribute_id", how="left")
    stats["prevalence_in_category"] = stats["pair_instance_support"] / stats["category_instance_count"].clip(lower=1)
    stats["image_prevalence_in_category"] = stats["pair_image_support"] / stats["category_image_count"].clip(lower=1)
    stats["leaf_coverage"] = stats["pair_leaf_support"] / stats["parent_leaf_count"].clip(lower=1)
    stats["global_prevalence"] = stats["attribute_instance_count"] / max(total_instances, 1)
    stats["lift"] = stats["prevalence_in_category"] / stats["global_prevalence"].clip(lower=1e-12)
    stats["wilson_lower"] = stats.apply(lambda r: wilson_lower_bound(int(r["pair_instance_support"]), int(r["category_instance_count"])), axis=1)
    stats = _compute_top2_gap(stats, ["attribute_id"], "prevalence_in_category", "best_prev", "second_prev", "dominance_gap")
    stats = stats.merge(parents[["parent_category_id", "normalized_parent_category_name"]], on="parent_category_id", how="left")
    stats = stats.merge(attributes, on="attribute_id", how="left")
    stats = stats.rename(columns={
        "parent_category_id": "category_id",
        "parent_category_name": "category_name",
        "normalized_parent_category_name": "normalized_category_name",
    })

    write_csv(stats.sort_values(["category_id", "pair_instance_support"], ascending=[True, False]), out / "category_attribute_stats.csv")
    write_csv(stats.sort_values(["category_id", "pair_instance_support"], ascending=[True, False]).groupby("category_id").head(15), out / "category_attribute_top15.csv")

    # ---------- Leaf support ----------
    leaf_counts = ann_exp.groupby(["parent_category_id", "parent_category_name", "category_id", "category_name"]).agg(
        leaf_instance_count=("annotation_id", "nunique"),
        leaf_image_count=("image_id", "nunique"),
    ).reset_index()

    # ---------- Leaf-level clue stats ----------
    leaf_pair = ann_exp.groupby(["parent_category_id", "parent_category_name", "category_id", "category_name", "attribute_id"]).agg(
        leaf_pair_instance_support=("annotation_id", "nunique"),
        leaf_pair_image_support=("image_id", "nunique"),
    ).reset_index()
    leaf_pair = leaf_pair.merge(leaf_counts, on=["parent_category_id", "parent_category_name", "category_id", "category_name"], how="left")
    leaf_pair["prevalence_in_leaf"] = leaf_pair["leaf_pair_instance_support"] / leaf_pair["leaf_instance_count"].clip(lower=1)
    leaf_pair["image_prevalence_in_leaf"] = leaf_pair["leaf_pair_image_support"] / leaf_pair["leaf_image_count"].clip(lower=1)
    leaf_pair = leaf_pair.merge(
        stats[["category_id", "attribute_id", "prevalence_in_category", "image_prevalence_in_category"]].rename(columns={
            "category_id": "parent_category_id",
            "prevalence_in_category": "prevalence_in_parent",
            "image_prevalence_in_category": "image_prevalence_in_parent",
        }),
        on=["parent_category_id", "attribute_id"], how="left"
    )

    sibling_max = (
        leaf_pair.groupby(["parent_category_id", "attribute_id"])["prevalence_in_leaf"]
        .apply(lambda s: sorted(list(s), reverse=True)[:2])
        .reset_index(name="top2")
    )
    sibling_max["best_prev"] = sibling_max["top2"].apply(lambda x: x[0] if len(x) > 0 else 0.0)
    sibling_max["second_prev"] = sibling_max["top2"].apply(lambda x: x[1] if len(x) > 1 else 0.0)
    leaf_pair = leaf_pair.merge(sibling_max[["parent_category_id", "attribute_id", "best_prev", "second_prev"]], on=["parent_category_id", "attribute_id"], how="left")
    leaf_pair["sibling_gap"] = leaf_pair.apply(
        lambda r: (r["prevalence_in_leaf"] - r["second_prev"]) if abs(r["prevalence_in_leaf"] - r["best_prev"]) < 1e-12 else (r["prevalence_in_leaf"] - r["best_prev"]),
        axis=1,
    )
    leaf_pair["wilson_lower"] = leaf_pair.apply(lambda r: wilson_lower_bound(int(r["leaf_pair_instance_support"]), int(r["leaf_instance_count"])), axis=1)
    leaf_pair = leaf_pair.merge(attributes, on="attribute_id", how="left")
    leaf_pair["contains_leaf_or_parent_token"] = leaf_pair.apply(
        lambda r: int(contains_leakage(str(r["attribute_name"]), str(r["category_name"]), str(r["parent_category_name"]))),
        axis=1,
    )

    write_csv(leaf_pair.sort_values(["parent_category_id", "category_id", "prevalence_in_leaf"], ascending=[True, True, False]), out / "leaf_attribute_clue_stats.csv")
    write_csv(leaf_pair.sort_values(["parent_category_id", "category_id", "prevalence_in_leaf"], ascending=[True, True, False]).groupby(["parent_category_id", "category_id"]).head(15), out / "leaf_attribute_clue_top15.csv")

    # ---------- Leaf support file ----------
    clue_counts = leaf_pair[leaf_pair["contains_leaf_or_parent_token"] == 0].groupby(["parent_category_id", "category_id"]).size().reset_index(name="num_candidate_clues")
    leaf_support = leaf_counts.merge(clue_counts, on=["parent_category_id", "category_id"], how="left")
    leaf_support["num_candidate_clues"] = leaf_support["num_candidate_clues"].fillna(0).astype(int)
    write_csv(leaf_support, out / "leaf_support.csv")

    summary = {
        "num_parent_attribute_rows": int(len(stats)),
        "num_leaf_attribute_rows": int(len(leaf_pair)),
        "num_leafs": int(len(leaf_support)),
    }
    write_json(summary, out / "step03_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
