from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import (
    ensure_dir,
    make_clue_rule,
    make_leaf_rule,
    make_root_rule,
    parse_int_list,
    slugify,
    write_csv,
    write_json,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step01-dir", required=True)
    parser.add_argument("--step02-dir", required=True)
    parser.add_argument("--step04-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="cars")
    parser.add_argument("--root-supercategory-name", default="car")
    parser.add_argument("--min-clues-per-instance", type=int, default=1)
    args = parser.parse_args()

    s1 = Path(args.step01_dir)
    s2 = Path(args.step02_dir)
    s4 = Path(args.step04_dir)
    out = ensure_dir(args.output_dir)

    categories = pd.read_csv(s2 / "category_vocab.csv")
    attributes = pd.read_csv(s2 / "attribute_vocab.csv")
    parents = pd.read_csv(s2 / "parent_groups.csv")
    ann_train = pd.read_csv(s1 / "annotations_train_instances.csv")
    ann_val = pd.read_csv(s1 / "annotations_val_instances.csv")
    img_train = pd.read_csv(s1 / "images_train_instances.csv")
    img_val = pd.read_csv(s1 / "images_val_instances.csv")
    ann = pd.concat([ann_train, ann_val], ignore_index=True)
    images = pd.concat([img_train, img_val], ignore_index=True)

    shared = pd.read_csv(s4 / "selected_shared_properties.csv") if (s4 / "selected_shared_properties.csv").exists() else pd.DataFrame()
    subtype = pd.read_csv(s4 / "selected_subtype_candidates.csv") if (s4 / "selected_subtype_candidates.csv").exists() else pd.DataFrame()
    clues = pd.read_csv(s4 / "selected_visual_clue_attributes.csv") if (s4 / "selected_visual_clue_attributes.csv").exists() else pd.DataFrame()

    ann["image_id"] = ann["image_id"].astype(str)
    images["image_id"] = images["image_id"].astype(str)
    merge_cols = [
        "image_id", "file_name", "image_path_full", "split", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "make_id", "make_name", "model_id", "model_name", "year", "car_type_id", "car_type_name", "viewpoint_id", "viewpoint_name",
    ]
    ann = ann.merge(images[merge_cols], on=["image_id", "split", "file_name", "bbox_x", "bbox_y", "bbox_w", "bbox_h"], how="left", suffixes=("", "_img"))
    ann["attribute_id_list"] = ann["attribute_ids"].apply(parse_int_list)

    selected_leaf_ids = set(subtype["leaf_category_id"].tolist()) if not subtype.empty else set()
    clue_pairs = clues.groupby(["parent_category_id", "leaf_category_id"])["clue_attribute_id"].apply(list).to_dict() if not clues.empty else {}
    attr_name_map = attributes.set_index("attribute_id")["attribute_name"].to_dict()
    leaf_map = categories.set_index("category_id").to_dict("index")

    bindings = []
    for rec in ann.to_dict("records"):
        leaf_id = int(rec["category_id"])
        if leaf_id not in selected_leaf_ids:
            continue
        leaf_meta = leaf_map[leaf_id]
        parent_id = int(leaf_meta["parent_category_id"])
        attr_ids = set(rec["attribute_id_list"])
        clue_attr_ids = [aid for aid in clue_pairs.get((parent_id, leaf_id), []) if aid in attr_ids]
        if len(clue_attr_ids) < args.min_clues_per_instance:
            continue
        image_path = str(rec.get("image_path_full") or "").strip()
        if not image_path:
            continue
        item_id = f"{rec['split']}::img::{str(rec['image_id'])}"
        bindings.append({
            "item_id": item_id,
            "annotation_id": str(rec["annotation_id"]),
            "image_id": str(rec["image_id"]),
            "split": rec["split"],
            "image_path": image_path,
            "file_name": rec.get("file_name", ""),
            "bbox": json.dumps([rec.get("bbox_x"), rec.get("bbox_y"), rec.get("bbox_w"), rec.get("bbox_h")]),
            "parent_category_id": parent_id,
            "parent_category_name": leaf_meta["parent_category_name"],
            "root_supercategory_name": leaf_meta["supercategory_name"],
            "leaf_category_id": leaf_id,
            "leaf_name": leaf_meta["category_name"],
            "leaf_node_id": leaf_meta["category_node_id"],
            "all_attribute_ids": json.dumps(sorted(list(attr_ids))),
            "visual_clue_attribute_ids": json.dumps(clue_attr_ids),
            "visual_clue_attribute_names": json.dumps([attr_name_map[aid] for aid in clue_attr_ids]),
            "make_name": rec.get("make_name", ""),
            "model_name": rec.get("model_name", ""),
            "year": rec.get("year", ""),
            "car_type_name": rec.get("car_type_name", ""),
            "viewpoint_name": rec.get("viewpoint_name", ""),
        })
    binding_cols = [
        "item_id", "annotation_id", "image_id", "split", "image_path", "file_name", "bbox",
        "parent_category_id", "parent_category_name", "root_supercategory_name",
        "leaf_category_id", "leaf_name", "leaf_node_id", "all_attribute_ids",
        "visual_clue_attribute_ids", "visual_clue_attribute_names",
        "make_name", "model_name", "year", "car_type_name", "viewpoint_name",
    ]
    bindings_df = pd.DataFrame(bindings, columns=binding_cols)

    nodes = [
        {"node_id": f"domain::{slugify(args.domain_name)}", "node_type": "domain", "name": args.domain_name},
        {"node_id": f"supercat::{slugify(args.root_supercategory_name)}", "node_type": "supercategory", "name": args.root_supercategory_name},
    ]
    edges = [{"edge_type": "subclass_of", "child_id": f"supercat::{slugify(args.root_supercategory_name)}", "parent_id": f"domain::{slugify(args.domain_name)}"}]
    attrs_rows = []
    node_attr_links = []
    rules = []

    selected_parent_ids = sorted(set(shared["category_id"].tolist()) | set(subtype["category_id"].tolist())) if not shared.empty or not subtype.empty else []

    for rec in parents[parents["parent_category_id"].isin(selected_parent_ids)].to_dict("records"):
        node_id = rec["parent_category_node_id"]
        nodes.append({
            "node_id": node_id,
            "node_type": "parent_category",
            "name": rec["parent_category_name"],
            "parent_category_id": int(rec["parent_category_id"]),
            "root_supercategory_name": rec["root_supercategory_name"],
        })
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": rec["root_supercategory_node_id"]})
        rules.append({
            "rule_id": f"rule::{slugify(rec['parent_category_name'])}::root",
            "rule_type": "taxonomy",
            "premise": rec["parent_category_name"],
            "conclusion": rec["root_supercategory_name"],
            "rule_scope": "parent_to_root",
            "rule_text": make_root_rule(rec["parent_category_name"], rec["root_supercategory_name"]),
        })

    if not subtype.empty:
        for rec in subtype.to_dict("records"):
            nodes.append({
                "node_id": rec["leaf_node_id"],
                "node_type": "category",
                "name": rec["leaf_name"],
                "leaf_category_id": int(rec["leaf_category_id"]),
                "parent_category_name": rec["category_name"],
            })
            parent_node = parents[parents["parent_category_id"] == int(rec["category_id"])]
            if not parent_node.empty:
                parent_node_id = parent_node.iloc[0]["parent_category_node_id"]
                edges.append({"edge_type": "subclass_of", "child_id": rec["leaf_node_id"], "parent_id": parent_node_id})
            rules.append({
                "rule_id": f"rule::{slugify(rec['leaf_name'])}::parent",
                "rule_type": "subtype_relation",
                "premise": rec["leaf_name"],
                "conclusion": rec["category_name"],
                "rule_scope": "leaf_to_parent",
                "rule_text": make_leaf_rule(rec["leaf_name"], rec["category_name"]),
            })

    attr_added = set()
    if not shared.empty:
        for rec in shared.to_dict("records"):
            attr_node = rec["attribute_node_id"]
            if attr_node not in attr_added:
                attrs_rows.append({
                    "attribute_id": int(rec["attribute_id"]),
                    "attribute_node_id": attr_node,
                    "attribute_name": rec["attribute_name"],
                    "attribute_group_name": rec.get("attribute_group_name", "attribute"),
                    "attribute_role": "shared_property",
                    "is_image_groundable": int(rec.get("is_image_groundable", 0)),
                })
                attr_added.add(attr_node)
            parent_node = parents[parents["parent_category_id"] == int(rec["category_id"])]
            if parent_node.empty:
                continue
            node_attr_links.append({
                "node_id": parent_node.iloc[0]["parent_category_node_id"],
                "attribute_node_id": attr_node,
                "attribute_name": rec["attribute_name"],
                "attribute_role": "shared_property",
                "support": int(rec["pair_instance_support"]),
                "prevalence": float(rec["prevalence_in_category"]),
            })
            rules.append({
                "rule_id": f"rule::{slugify(str(parent_node.iloc[0]['parent_category_name']))}::{slugify(rec['attribute_name'])}::shared",
                "rule_type": "parent_shared",
                "premise": parent_node.iloc[0]["parent_category_name"],
                "conclusion": rec["attribute_name"],
                "rule_scope": "parent_shared",
                "rule_text": f"All {parent_node.iloc[0]['parent_category_name']} are {rec['attribute_name']}.",
            })

    if not clues.empty:
        for rec in clues.to_dict("records"):
            attr_node = rec["clue_attribute_node_id"]
            if attr_node not in attr_added:
                attrs_rows.append({
                    "attribute_id": int(rec["clue_attribute_id"]),
                    "attribute_node_id": attr_node,
                    "attribute_name": rec["clue_attribute_name"],
                    "attribute_group_name": rec.get("attribute_group_name", "attribute"),
                    "attribute_role": "visual_clue",
                    "is_image_groundable": 1,
                })
                attr_added.add(attr_node)
            leaf_node = categories[categories["category_id"] == int(rec["leaf_category_id"])]
            if leaf_node.empty:
                continue
            leaf_node_id = leaf_node.iloc[0]["category_node_id"]
            node_attr_links.append({
                "node_id": leaf_node_id,
                "attribute_node_id": attr_node,
                "attribute_name": rec["clue_attribute_name"],
                "attribute_role": "visual_clue",
                "support": int(rec["leaf_pair_instance_support"]),
                "prevalence": float(rec["prevalence_in_leaf"]),
            })
            rules.append({
                "rule_id": f"rule::{slugify(str(leaf_node.iloc[0]['category_name']))}::{slugify(rec['clue_attribute_name'])}::clue",
                "rule_type": "leaf_to_clue",
                "premise": leaf_node.iloc[0]["category_name"],
                "conclusion": rec["clue_attribute_name"],
                "rule_scope": "leaf_to_clue",
                "rule_text": make_clue_rule(leaf_node.iloc[0]["category_name"], rec["clue_attribute_name"]),
            })

    provenance = [
        {"source_type": "image_dataset", "source_name": "CompCars"},
        {"source_type": "tabular_dataset", "source_name": "FuelEconomy"},
        {"source_type": "tabular_dataset", "source_name": "vPIC"},
    ]

    write_jsonl(nodes, out / "nodes.jsonl")
    write_jsonl(edges, out / "edges.jsonl")
    write_jsonl(attrs_rows, out / "attributes.jsonl")
    write_jsonl(node_attr_links, out / "node_attribute_links.jsonl")
    write_jsonl(rules, out / "rules.jsonl")
    write_csv(bindings_df, out / "leaf_instance_bindings.csv")
    write_jsonl(provenance, out / "provenance.jsonl")

    summary = {
        "num_nodes": int(len(nodes)),
        "num_edges": int(len(edges)),
        "num_attributes": int(len(attrs_rows)),
        "num_rules": int(len(rules)),
        "num_leaf_instance_bindings": int(len(bindings_df)),
    }
    write_json(summary, out / "step05_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
