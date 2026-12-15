from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, slugify, write_csv, write_json, write_jsonl


def _pick_first_existing(df: pd.DataFrame, candidates: list[str], default: str | None = None) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return default


def _safe_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="plants")
    parser.add_argument("--root-supercategory-name", default="plant")
    args = parser.parse_args()

    inp = Path(args.input_dir)
    out = ensure_dir(args.output_dir)

    categories = pd.read_csv(inp / "categories.csv")
    attributes = pd.read_csv(inp / "attributes.csv")

    domain_node_id = f"domain::{slugify(args.domain_name)}"
    root_super_name = args.root_supercategory_name
    root_super_id = f"supercat::{slugify(root_super_name)}"

    nodes: list[dict] = [
        {"node_id": domain_node_id, "node_type": "domain", "name": args.domain_name},
        {"node_id": root_super_id, "node_type": "supercategory", "name": root_super_name},
    ]
    edges: list[dict] = [
        {"edge_type": "subclass_of", "child_id": root_super_id, "parent_id": domain_node_id}
    ]

    parent_names = (
        categories["super_parent_name"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    parent_names = [x for x in sorted(parent_names.unique().tolist()) if x]

    parent_rows: list[dict] = []
    parent_map: dict[str, dict] = {}

    for idx, parent_name in enumerate(parent_names, start=1):
        node_id = f"parent::{slugify(parent_name)}"
        rec = {
            "parent_category_id": idx,
            "parent_category_name": parent_name,
            "parent_category_node_id": node_id,
            "root_supercategory_name": root_super_name,
            "root_supercategory_node_id": root_super_id,
            "normalized_parent_category_name": normalize_text(parent_name),
        }
        parent_rows.append(rec)
        parent_map[normalize_text(parent_name)] = rec
        nodes.append({
            "node_id": node_id,
            "node_type": "parent_category",
            "name": parent_name,
            "parent_category_id": idx,
            "root_supercategory_name": root_super_name,
        })
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": root_super_id})

    next_parent_id = len(parent_rows) + 1

    cat_rows: list[dict] = []
    for rec in categories.to_dict("records"):
        category_id = int(rec["category_id"])
        category_name = _safe_str(rec.get("category_name")) or _safe_str(rec.get("scientific_name")) or _safe_str(rec.get("raw_class_name"))
        parent_name = _safe_str(rec.get("super_parent_name")) or _safe_str(rec.get("genus_name")) or _safe_str(rec.get("family_name")) or "unknown_parent"
        parent_key = normalize_text(parent_name)

        if parent_key not in parent_map:
            parent_node_id = f"parent::{slugify(parent_name)}"
            parent_rec = {
                "parent_category_id": next_parent_id,
                "parent_category_name": parent_name,
                "parent_category_node_id": parent_node_id,
                "root_supercategory_name": root_super_name,
                "root_supercategory_node_id": root_super_id,
                "normalized_parent_category_name": parent_key,
            }
            next_parent_id += 1
            parent_rows.append(parent_rec)
            parent_map[parent_key] = parent_rec
            nodes.append({
                "node_id": parent_node_id,
                "node_type": "parent_category",
                "name": parent_name,
                "parent_category_id": parent_rec["parent_category_id"],
                "root_supercategory_name": root_super_name,
            })
            edges.append({"edge_type": "subclass_of", "child_id": parent_node_id, "parent_id": root_super_id})

        parent_row = parent_map[parent_key]
        category_node_id = f"cat::{category_id}::{slugify(category_name)}"

        nodes.append({
            "node_id": category_node_id,
            "node_type": "category",
            "name": category_name,
            "category_id": category_id,
            "parent_category_name": parent_name,
            "root_supercategory_name": root_super_name,
            "raw_class_name": rec.get("raw_class_name"),
            "scientific_name": rec.get("scientific_name", ""),
            "family_name": rec.get("family_name", ""),
            "genus_name": rec.get("genus_name", ""),
            "wfo_taxonomic_status": rec.get("wfo_taxonomic_status", ""),
            "taxonomy_match_type": rec.get("taxonomy_match_type", ""),
        })
        edges.append({
            "edge_type": "subclass_of",
            "child_id": category_node_id,
            "parent_id": parent_row["parent_category_node_id"],
        })

        cat_rows.append({
            "category_id": category_id,
            "category_name": category_name,
            "category_node_id": category_node_id,
            "parent_category_id": int(parent_row["parent_category_id"]),
            "parent_category_name": parent_name,
            "parent_category_node_id": parent_row["parent_category_node_id"],
            "supercategory_name": root_super_name,
            "supercategory_node_id": root_super_id,
            "normalized_category_name": normalize_text(category_name),
            "raw_class_name": rec.get("raw_class_name", ""),
            "scientific_name": rec.get("scientific_name", ""),
            "family_name": rec.get("family_name", ""),
            "genus_name": rec.get("genus_name", ""),
            "wfo_taxonomic_status": rec.get("wfo_taxonomic_status", ""),
            "taxonomy_match_type": rec.get("taxonomy_match_type", ""),
        })

    attr_group_col = _pick_first_existing(attributes, ["attribute_group_name", "supercategory", "attribute_group"], None)
    attr_name_col = _pick_first_existing(attributes, ["attribute_name"], "attribute_name")

    if attr_group_col is None:
        attributes["attribute_group_name"] = "attribute"
        attr_group_col = "attribute_group_name"

    attr_group_rows: list[dict] = []
    for ag in sorted(attributes[attr_group_col].fillna("attribute").astype(str).str.strip().unique().tolist()):
        if not ag:
            ag = "attribute"
        node_id = f"attrgroup::{slugify(ag)}"
        nodes.append({"node_id": node_id, "node_type": "attribute_group", "name": ag})
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": domain_node_id})
        attr_group_rows.append({
            "attribute_group_node_id": node_id,
            "attribute_group_name": ag,
        })

    attr_rows: list[dict] = []
    for rec in attributes.to_dict("records"):
        attr_id = int(rec["attribute_id"])
        name = _safe_str(rec.get(attr_name_col)) or f"attribute_{attr_id}"
        ag = _safe_str(rec.get(attr_group_col)) or "attribute"
        parent_id = f"attrgroup::{slugify(ag)}"
        node_id = f"attr::{slugify(name)}"

        nodes.append({
            "node_id": node_id,
            "node_type": "attribute",
            "name": name,
            "attribute_id": attr_id,
            "attribute_group_name": ag,
            "attribute_value_name": rec.get("attribute_value_name", ""),
            "raw_attribute_name": rec.get("raw_attribute_name", ""),
            "is_image_groundable": int(rec.get("is_image_groundable", 0)),
            "attribute_source": rec.get("attribute_source", ""),
        })
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": parent_id})

        attr_rows.append({
            "attribute_id": attr_id,
            "attribute_name": name,
            "attribute_node_id": node_id,
            "attribute_group_name": ag,
            "attribute_group_node_id": parent_id,
            "attribute_value_name": rec.get("attribute_value_name", ""),
            "raw_attribute_name": rec.get("raw_attribute_name", ""),
            "normalized_attribute_name": normalize_text(name),
            "is_image_groundable": int(rec.get("is_image_groundable", 0)),
            "attribute_source": rec.get("attribute_source", ""),
        })

    parent_df = pd.DataFrame(parent_rows).drop_duplicates(subset=["parent_category_node_id"])
    cat_df = pd.DataFrame(cat_rows).drop_duplicates(subset=["category_node_id"])
    attr_group_df = pd.DataFrame(attr_group_rows).drop_duplicates(subset=["attribute_group_node_id"])
    attr_df = pd.DataFrame(attr_rows).drop_duplicates(subset=["attribute_node_id"])

    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["node_id"])
    edges_df = pd.DataFrame(edges).drop_duplicates(subset=["edge_type", "child_id", "parent_id"])

    write_csv(pd.DataFrame([{
        "supercategory_node_id": root_super_id,
        "supercategory_name": root_super_name,
    }]), out / "supercategories.csv")
    write_csv(parent_df, out / "parent_groups.csv")
    write_csv(attr_group_df, out / "attribute_groups.csv")
    write_csv(cat_df, out / "category_vocab.csv")
    write_csv(attr_df, out / "attribute_vocab.csv")
    write_jsonl(nodes_df.to_dict("records"), out / "ontology_nodes.jsonl")
    write_jsonl(edges_df.to_dict("records"), out / "ontology_edges.jsonl")

    summary = {
        "domain_node_id": domain_node_id,
        "root_supercategory_node_id": root_super_id,
        "num_parent_groups": int(len(parent_df)),
        "num_categories": int(len(cat_df)),
        "num_attribute_groups": int(len(attr_group_df)),
        "num_attributes": int(len(attr_df)),
        "num_nodes": int(len(nodes_df)),
        "num_edges": int(len(edges_df)),
    }
    write_json(summary, out / "step02_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
