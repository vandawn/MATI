from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, parse_attr_id_list, resolve_image_path, slugify, write_csv, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step01-dir", required=True)
    parser.add_argument("--step02-dir", required=True)
    parser.add_argument("--step04-dir", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-clues-per-instance", type=int, default=1)
    args = parser.parse_args()

    s1 = Path(args.step01_dir)
    s2 = Path(args.step02_dir)
    s4 = Path(args.step04_dir)
    out = ensure_dir(args.output_dir)

    categories = pd.read_csv(s2 / "category_vocab.csv")
    attributes = pd.read_csv(s2 / "attribute_vocab.csv")
    supercats = pd.read_csv(s2 / "supercategories.csv")
    ann_train = pd.read_csv(s1 / "annotations_train_instances.csv")
    ann_val = pd.read_csv(s1 / "annotations_val_instances.csv")
    img_train = pd.read_csv(s1 / "images_train_instances.csv")
    img_val = pd.read_csv(s1 / "images_val_instances.csv")
    ann = pd.concat([ann_train, ann_val], ignore_index=True)
    images = pd.concat([img_train, img_val], ignore_index=True)

    shared = pd.read_csv(s4 / "selected_shared_properties.csv") if (s4 / "selected_shared_properties.csv").exists() else pd.DataFrame()
    subtype = pd.read_csv(s4 / "selected_subtype_candidates.csv") if (s4 / "selected_subtype_candidates.csv").exists() else pd.DataFrame()
    clues = pd.read_csv(s4 / "selected_visual_clue_attributes.csv") if (s4 / "selected_visual_clue_attributes.csv").exists() else pd.DataFrame()

    ann = ann.merge(images[["image_id", "file_name", "height", "width", "split"]], on=["image_id", "split"], how="left")
    ann["attribute_id_list"] = ann["attribute_ids"].apply(parse_attr_id_list)

    selected_parent_ids = sorted(set(subtype["category_id"].tolist()) | set(shared["category_id"].tolist())) if not subtype.empty or not shared.empty else []

    # Build leaf assignment: exactly one selected subtype attr present for this parent category.
    bindings = []
    if not subtype.empty:
        subtype_by_parent = {pid: df for pid, df in subtype.groupby("category_id")}
        clue_pairs = clues.groupby(["parent_category_id", "leaf_attribute_id"])["clue_attribute_id"].apply(list).to_dict() if not clues.empty else {}
        attr_name_map = attributes.set_index("attribute_id")["attribute_name"].to_dict()
        cat_name_map = categories.set_index("category_id")["category_name"].to_dict()
        cat_super_map = categories.set_index("category_id")["supercategory_name"].to_dict()

        for rec in ann.to_dict("records"):
            parent_id = int(rec["category_id"])
            if parent_id not in subtype_by_parent:
                continue
            attr_ids = set(rec["attribute_id_list"])
            local_subs = subtype_by_parent[parent_id]
            matched = local_subs[local_subs["attribute_id"].isin(attr_ids)]
            if len(matched) != 1:
                continue
            leaf = matched.iloc[0]
            leaf_attr_id = int(leaf["attribute_id"])
            clue_attr_ids = [aid for aid in clue_pairs.get((parent_id, leaf_attr_id), []) if aid in attr_ids]
            if len(clue_attr_ids) < args.min_clues_per_instance:
                continue
            image_path = resolve_image_path(args.images_root, str(rec["file_name"]))
            if image_path is None:
                continue
            item_id = f"{rec['split']}::ann::{int(rec['annotation_id'])}"
            bindings.append({
                "item_id": item_id,
                "annotation_id": int(rec["annotation_id"]),
                "image_id": int(rec["image_id"]),
                "split": rec["split"],
                "image_path": image_path,
                "file_name": rec["file_name"],
                "bbox": json.dumps([rec.get("bbox_x"), rec.get("bbox_y"), rec.get("bbox_w"), rec.get("bbox_h")]),
                "parent_category_id": parent_id,
                "parent_category_name": cat_name_map[parent_id],
                "root_supercategory_name": cat_super_map[parent_id],
                "leaf_attribute_id": leaf_attr_id,
                "leaf_name": str(leaf["attribute_name"]),
                "leaf_node_id": str(leaf["leaf_node_id"]),
                "all_attribute_ids": json.dumps(sorted(list(attr_ids))),
                "visual_clue_attribute_ids": json.dumps(clue_attr_ids),
                "visual_clue_attribute_names": json.dumps([attr_name_map[aid] for aid in clue_attr_ids]),
            })
    bindings_df = pd.DataFrame(bindings)

    # World model nodes/edges/attributes/rules.
    nodes = [{"node_id": "domain::fashion", "node_type": "domain", "name": "fashion"}]
    edges = []
    attrs_rows = []
    node_attr_links = []
    rules = []

    if selected_parent_ids:
        parent_rows = categories[categories["category_id"].isin(selected_parent_ids)].copy()
        for rec in parent_rows.to_dict("records"):
            parent_node = rec["category_node_id"]
            nodes.append({"node_id": parent_node, "node_type": "category", "name": rec["category_name"], "category_id": int(rec["category_id"])})
            super_node = rec["supercategory_node_id"]
            nodes.append({"node_id": super_node, "node_type": "supercategory", "name": rec["supercategory_name"]})
            edges.append({"edge_type": "subclass_of", "child_id": parent_node, "parent_id": super_node})
            rules.append({
                "rule_id": f"rule::{slugify(rec['category_name'])}::is_a::{slugify(rec['supercategory_name'])}",
                "rule_type": "taxonomy",
                "rule_text": f"All {rec['category_name']} are {rec['supercategory_name']}.",
                "head_predicate": rec['supercategory_name'],
                "body_predicate": rec['category_name'],
            })

    if not subtype.empty:
        for rec in subtype.to_dict("records"):
            parent_node = categories.set_index("category_id").loc[int(rec["category_id"]), "category_node_id"]
            nodes.append({"node_id": rec["leaf_node_id"], "node_type": "leaf_subtype", "name": rec["leaf_name"], "parent_category_id": int(rec["category_id"]), "parent_category_name": rec["category_name"]})
            edges.append({"edge_type": "subclass_of", "child_id": rec["leaf_node_id"], "parent_id": parent_node})
            rules.append({
                "rule_id": f"rule::{slugify(rec['leaf_name'])}::is_a::{slugify(rec['category_name'])}",
                "rule_type": "leaf_to_parent",
                "rule_text": f"Each {rec['leaf_name']} is a {rec['category_name']}.",
                "head_predicate": rec['category_name'],
                "body_predicate": rec['leaf_name'],
            })

    if not shared.empty:
        for rec in shared.to_dict("records"):
            attr_node_id = f"attr::{slugify(rec['attribute_name'])}"
            attrs_rows.append({"attribute_node_id": attr_node_id, "attribute_id": int(rec["attribute_id"]), "attribute_name": rec["attribute_name"], "attribute_group_name": rec.get("attribute_group_name"), "attribute_role": "shared_property"})
            parent_node = categories.set_index("category_id").loc[int(rec["category_id"]), "category_node_id"]
            node_attr_links.append({
                "node_id": parent_node,
                "attribute_node_id": attr_node_id,
                "attribute_role": "shared_property",
                "support": int(rec["pair_instance_support"]),
                "prevalence": float(rec["prevalence_in_category"]),
            })
            rules.append({
                "rule_id": f"rule::{slugify(rec['category_name'])}::has::{slugify(rec['attribute_name'])}",
                "rule_type": "parent_shared_property",
                "rule_text": f"All {rec['category_name']} are {rec['attribute_name']}.",
                "head_predicate": rec['attribute_name'],
                "body_predicate": rec['category_name'],
            })

    if not clues.empty:
        for rec in clues.to_dict("records"):
            attr_node_id = f"attr::{slugify(rec['clue_attribute_name'])}"
            attrs_rows.append({"attribute_node_id": attr_node_id, "attribute_id": int(rec['clue_attribute_id']), "attribute_name": rec['clue_attribute_name'], "attribute_group_name": rec.get('clue_attribute_group_name'), "attribute_role": "visual_clue"})
            node_attr_links.append({
                "node_id": rec['leaf_node_id'],
                "attribute_node_id": attr_node_id,
                "attribute_role": "visual_clue",
                "support": int(rec['pair_instance_support']),
                "prevalence": float(rec['prevalence_in_parent']),
            })
            rules.append({
                "rule_id": f"rule::{slugify(rec['leaf_name'])}::has::{slugify(rec['clue_attribute_name'])}",
                "rule_type": "leaf_visual_clue",
                "rule_text": f"Each {rec['leaf_name']} has {rec['clue_attribute_name']}.",
                "head_predicate": rec['clue_attribute_name'],
                "body_predicate": rec['leaf_name'],
            })

    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["node_id"])
    edges_df = pd.DataFrame(edges).drop_duplicates(subset=["edge_type", "child_id", "parent_id"])
    attrs_df = pd.DataFrame(attrs_rows).drop_duplicates(subset=["attribute_node_id", "attribute_role"])
    links_df = pd.DataFrame(node_attr_links).drop_duplicates(subset=["node_id", "attribute_node_id", "attribute_role"])
    rules_df = pd.DataFrame(rules).drop_duplicates(subset=["rule_id"])

    write_csv(bindings_df, out / "leaf_instance_bindings.csv")
    write_jsonl(nodes_df.to_dict("records"), out / "nodes.jsonl")
    write_jsonl(edges_df.to_dict("records"), out / "edges.jsonl")
    write_jsonl(attrs_df.to_dict("records"), out / "attributes.jsonl")
    write_jsonl(links_df.to_dict("records"), out / "node_attribute_links.jsonl")
    write_jsonl(rules_df.to_dict("records"), out / "rules.jsonl")
    write_jsonl(bindings_df.to_dict("records"), out / "images.jsonl")
    write_jsonl([
        {"source": "Fashionpedia", "path": str(s1), "note": "raw annotation tables"},
        {"source": "selection", "path": str(s4), "note": "selected shared/subtype/clue signals"},
    ], out / "provenance.jsonl")

    summary = {
        "num_nodes": int(len(nodes_df)),
        "num_edges": int(len(edges_df)),
        "num_attributes": int(len(attrs_df)),
        "num_node_attribute_links": int(len(links_df)),
        "num_rules": int(len(rules_df)),
        "num_image_items": int(len(bindings_df)),
        "num_subtype_leaf_nodes": int(subtype["leaf_node_id"].nunique()) if not subtype.empty else 0,
        "num_resolved_images": int(bindings_df["image_path"].notna().sum()) if not bindings_df.empty else 0,
    }
    write_json(summary, out / "step05_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
