from __future__ import annotations

import argparse
import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="fish")
    parser.add_argument("--root-supercategory-name", default="fish")
    args = parser.parse_args()

    inp = ensure_dir(args.input_dir)
    out = ensure_dir(args.output_dir)
    categories = pd.read_csv(inp / "categories.csv")
    attributes = pd.read_csv(inp / "attributes.csv")

    nodes, edges = [], []
    domain_id = f"domain::{normalize_text(args.domain_name)}"
    root_id = f"supercat::{normalize_text(args.root_supercategory_name)}"
    nodes.append({"node_id": domain_id, "node_type": "domain", "node_name": args.domain_name})
    nodes.append({"node_id": root_id, "node_type": "supercategory", "node_name": args.root_supercategory_name})
    edges.append({"src_node_id": domain_id, "dst_node_id": root_id, "edge_type": "has_supercategory"})

    parent_map = {}
    for parent in sorted(categories["parent_category_name"].dropna().astype(str).unique()):
        pid = f"parent::{normalize_text(parent)}"
        parent_map[parent] = pid
        nodes.append({"node_id": pid, "node_type": "parent_category", "node_name": parent})
        edges.append({"src_node_id": root_id, "dst_node_id": pid, "edge_type": "has_parent_category"})

    for rec in categories.to_dict("records"):
        cid = f"leaf::{normalize_text(rec['category_name'])}"
        nodes.append({"node_id": cid, "node_type": "leaf_category", "node_name": rec["category_name"], "category_id": rec["category_id"]})
        edges.append({"src_node_id": parent_map[rec["parent_category_name"]], "dst_node_id": cid, "edge_type": "has_leaf_category"})

    group_map = {}
    for grp in sorted(attributes["supercategory"].dropna().astype(str).unique()):
        gid = f"attrgroup::{normalize_text(grp)}"
        group_map[grp] = gid
        nodes.append({"node_id": gid, "node_type": "attribute_group", "node_name": grp})
        edges.append({"src_node_id": root_id, "dst_node_id": gid, "edge_type": "has_attribute_group"})
    for rec in attributes.to_dict("records"):
        aid = f"attr::{normalize_text(rec['attribute_name'])}"
        nodes.append({"node_id": aid, "node_type": "attribute", "node_name": rec["attribute_name"], "attribute_id": rec["attribute_id"], "is_image_groundable": rec.get("is_image_groundable", 0)})
        edges.append({"src_node_id": group_map[rec["supercategory"]], "dst_node_id": aid, "edge_type": "has_attribute"})

    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["node_id"])
    edges_df = pd.DataFrame(edges).drop_duplicates()
    write_csv(nodes_df, out / "ontology_nodes.csv")
    write_csv(edges_df, out / "ontology_edges.csv")
    summary = {
        "domain_node_id": domain_id,
        "root_supercategory_node_id": root_id,
        "num_parent_groups": int(categories["parent_category_name"].nunique()),
        "num_categories": int(len(categories)),
        "num_attribute_groups": int(attributes["supercategory"].nunique()),
        "num_attributes": int(len(attributes)),
        "num_nodes": int(len(nodes_df)),
        "num_edges": int(len(edges_df)),
    }
    write_json(summary, out / "step02_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
