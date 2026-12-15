from __future__ import annotations

import argparse
import pandas as pd

from common_utils import ensure_dir, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--ontology-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    inp = ensure_dir(args.input_dir)
    out = ensure_dir(args.output_dir)
    cats = pd.read_csv(inp / "categories.csv")
    traits = pd.read_csv(inp / "species_trait_assignments.csv")

    parent_sizes = cats.groupby("parent_category_name")["category_id"].nunique().reset_index(name="num_leafs_in_parent")
    leaf_stats = traits.groupby(["category_id", "category_name", "attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]).size().reset_index(name="support_count")
    leaf_stats["leaf_prevalence"] = 1.0

    merged = traits.merge(cats[["category_id", "parent_category_name"]], on="category_id", how="left")
    parent_stats = merged.groupby(["parent_category_name", "attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]).agg(support_leafs=("category_id", "nunique")).reset_index()
    parent_stats = parent_stats.merge(parent_sizes, on="parent_category_name", how="left")
    parent_stats["parent_prevalence"] = parent_stats["support_leafs"] / parent_stats["num_leafs_in_parent"]

    write_csv(parent_stats, out / "parent_attribute_stats.csv")
    write_csv(leaf_stats, out / "leaf_attribute_stats.csv")
    summary = {
        "num_parent_attribute_rows": int(len(parent_stats)),
        "num_leaf_attribute_rows": int(len(leaf_stats)),
        "num_leafs": int(cats["category_id"].nunique()),
    }
    write_json(summary, out / "step03_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
