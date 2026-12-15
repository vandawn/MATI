from __future__ import annotations

import argparse
import json
from collections import defaultdict

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json, write_jsonl


def _safe_parent_name(rec: dict) -> str:
    for k in ["parent_category_name", "parent_category_name_x", "parent_category_name_y"]:
        v = rec.get(k, "")
        try:
            if pd.isna(v):
                continue
        except Exception:
            pass
        s = str(v).strip()
        if s and s.lower() != "nan":
            return s
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step01-dir", required=True)
    parser.add_argument("--step02-dir", required=True)
    parser.add_argument("--step04-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="fish")
    parser.add_argument("--root-supercategory-name", default="fish")
    args = parser.parse_args()

    d1 = ensure_dir(args.step01_dir)
    d4 = ensure_dir(args.step04_dir)
    out = ensure_dir(args.output_dir)

    cats = pd.read_csv(d1 / "categories.csv", keep_default_na=False)
    images = pd.concat(
        [
            pd.read_csv(d1 / "images_train_instances.csv", keep_default_na=False),
            pd.read_csv(d1 / "images_val_instances.csv", keep_default_na=False),
        ],
        ignore_index=True,
    )
    images["image_path"] = images["image_path"].fillna("").astype(str).str.strip()
    images = images[~images["image_path"].str.lower().isin(["", "nan", "none", "null"])].copy()
    shared = pd.read_csv(d4 / "selected_shared_properties.csv", keep_default_na=False)
    visual = pd.read_csv(d4 / "selected_visual_clues.csv", keep_default_na=False)

    visual = visual.merge(
        cats[["category_id", "parent_category_name", "category_name"]],
        on=["category_id", "category_name"],
        how="left",
    )

    visual_parent_prev = (
        shared[["parent_category_name", "attribute_name", "parent_prevalence"]]
        if len(shared)
        else pd.DataFrame(columns=["parent_category_name", "attribute_name", "parent_prevalence"])
    )

    if len(visual_parent_prev):
        visual = visual.merge(
            visual_parent_prev,
            on=["parent_category_name", "attribute_name"],
            how="left",
        )
        visual["parent_prevalence"] = visual["parent_prevalence"].fillna(0.0)
        visual = visual[visual["parent_prevalence"] <= 0.80].copy()

    selected_parents = set(shared["parent_category_name"].unique())
    cats_sel = cats[cats["parent_category_name"].isin(selected_parents)].copy()

    leaf_visual_map = defaultdict(list)
    for rec in visual.sort_values(["category_id", "support_count"], ascending=[True, False]).to_dict("records"):
        if len(leaf_visual_map[int(rec["category_id"])]) < 3:
            is_groundable = rec.get("is_image_groundable", 0)
            try:
                if pd.isna(is_groundable):
                    is_groundable = 0
            except Exception:
                pass
            leaf_visual_map[int(rec["category_id"])].append(
                {
                    "attribute_name": rec["attribute_name"],
                    "attribute_node_id": f"attr::{normalize_text(rec['attribute_name'])}",
                    "is_image_groundable": int(float(is_groundable)),
                }
            )

    shared_map = defaultdict(list)
    for rec in shared.to_dict("records"):
        shared_map[rec["parent_category_name"]].append(
            {
                "attribute_name": rec["attribute_name"],
                "attribute_node_id": f"attr::{normalize_text(rec['attribute_name'])}",
                "attribute_group_name": rec["attribute_group_name"],
            }
        )

    parent_worlds = []
    for parent, g in cats_sel.groupby("parent_category_name"):
        leaves = []
        for rec in g.to_dict("records"):
            leaves.append(
                {
                    "leaf_node_id": f"leaf::{normalize_text(rec['category_name'])}",
                    "leaf_name": rec["category_name"],
                    "category_id": int(rec["category_id"]),
                    "model_family": rec["category_name"],
                    "type_name": rec.get("family_name", ""),
                    "visual_clues": leaf_visual_map.get(int(rec["category_id"]), []),
                }
            )
        parent_worlds.append(
            {
                "parent_category_name": parent,
                "root_supercategory_name": args.root_supercategory_name,
                "shared_properties": shared_map.get(parent, []),
                "leaves": leaves,
            }
        )

    leaf_instance_rows = []
    species_to_visual = {
        rec["category_name"]: [x["attribute_name"] for x in leaf_visual_map.get(int(rec["category_id"]), [])]
        for rec in cats_sel.to_dict("records")
    }

    merged_images = images.merge(
        cats_sel[["category_id", "category_name", "parent_category_name"]],
        on=["category_id", "category_name"],
        how="inner",
    )

    for rec in merged_images.to_dict("records"):
        leaf_instance_rows.append(
            {
                "item_id": rec["image_id"],
                "leaf_node_id": f"leaf::{normalize_text(rec['category_name'])}",
                "leaf_name": rec["category_name"],
                "parent_category_name": _safe_parent_name(rec),
                "image_path": rec["image_path"],
                "bbox": json.dumps([]),
                "viewpoint_name": "",
                "visual_clue_attribute_names": json.dumps(species_to_visual.get(rec["category_name"], [])),
            }
        )

    write_jsonl(parent_worlds, out / "parent_worlds.jsonl")
    write_csv(pd.DataFrame(leaf_instance_rows), out / "leaf_instance_bindings.csv")

    summary = {
        "num_nodes": int(len(parent_worlds)),
        "num_edges": int(sum(len(x["leaves"]) for x in parent_worlds)),
        "num_attributes": int(shared["attribute_name"].nunique()),
        "num_rules": int(sum(1 + len(x["leaves"]) + len(x["shared_properties"]) for x in parent_worlds)),
        "num_leaf_instance_bindings": int(len(leaf_instance_rows)),
    }
    write_json(summary, out / "step05_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
