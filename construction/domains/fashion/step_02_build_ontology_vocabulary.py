from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, slugify, write_csv, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    inp = Path(args.input_dir)
    out = ensure_dir(args.output_dir)
    categories = pd.read_csv(inp / "categories.csv")
    attributes = pd.read_csv(inp / "attributes.csv")

    domain_node = {"node_id": "domain::fashion", "node_type": "domain", "name": "fashion"}
    nodes = [domain_node]
    edges = []

    supercats = sorted({str(x).strip() for x in categories["supercategory"].dropna().tolist() if str(x).strip()})
    attr_groups = sorted({str(x).strip() for x in attributes["supercategory"].dropna().tolist() if str(x).strip()})

    supercat_rows = []
    for sc in supercats:
        node_id = f"supercat::{slugify(sc)}"
        nodes.append({"node_id": node_id, "node_type": "supercategory", "name": sc})
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": "domain::fashion"})
        supercat_rows.append({"supercategory_node_id": node_id, "supercategory_name": sc})

    attr_group_rows = []
    for ag in attr_groups:
        node_id = f"attrgroup::{slugify(ag)}"
        nodes.append({"node_id": node_id, "node_type": "attribute_group", "name": ag})
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": "domain::fashion"})
        attr_group_rows.append({"attribute_group_node_id": node_id, "attribute_group_name": ag})

    cat_rows = []
    for rec in categories.to_dict("records"):
        cat_id = int(rec["id"])
        name = str(rec["name"])
        supercat = str(rec.get("supercategory", ""))
        node_id = f"cat::{slugify(name)}"
        parent_id = f"supercat::{slugify(supercat)}" if supercat else "domain::fashion"
        nodes.append({
            "node_id": node_id,
            "node_type": "category",
            "name": name,
            "category_id": cat_id,
            "level": rec.get("level"),
            "taxonomy_id": rec.get("taxonomy_id"),
            "supercategory_name": supercat,
        })
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": parent_id})
        cat_rows.append({
            "category_id": cat_id,
            "category_name": name,
            "category_node_id": node_id,
            "supercategory_name": supercat,
            "supercategory_node_id": parent_id,
            "normalized_category_name": normalize_text(name),
        })

    attr_rows = []
    for rec in attributes.to_dict("records"):
        attr_id = int(rec["id"])
        name = str(rec["name"])
        supercat = str(rec.get("supercategory", ""))
        node_id = f"attr::{slugify(name)}"
        parent_id = f"attrgroup::{slugify(supercat)}" if supercat else "domain::fashion"
        nodes.append({
            "node_id": node_id,
            "node_type": "attribute",
            "name": name,
            "attribute_id": attr_id,
            "level": rec.get("level"),
            "taxonomy_id": rec.get("taxonomy_id"),
            "attribute_group_name": supercat,
        })
        edges.append({"edge_type": "subclass_of", "child_id": node_id, "parent_id": parent_id})
        attr_rows.append({
            "attribute_id": attr_id,
            "attribute_name": name,
            "attribute_node_id": node_id,
            "attribute_group_name": supercat,
            "attribute_group_node_id": parent_id,
            "normalized_attribute_name": normalize_text(name),
        })

    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["node_id"])
    edges_df = pd.DataFrame(edges).drop_duplicates(subset=["edge_type", "child_id", "parent_id"])
    write_csv(pd.DataFrame(supercat_rows), out / "supercategories.csv")
    write_csv(pd.DataFrame(attr_group_rows), out / "attribute_groups.csv")
    write_csv(pd.DataFrame(cat_rows), out / "category_vocab.csv")
    write_csv(pd.DataFrame(attr_rows), out / "attribute_vocab.csv")
    write_jsonl(nodes_df.to_dict("records"), out / "ontology_nodes.jsonl")
    write_jsonl(edges_df.to_dict("records"), out / "ontology_edges.jsonl")

    summary = {
        "domain_node_id": "domain::fashion",
        "num_supercategories": int(len(supercat_rows)),
        "num_categories": int(len(cat_rows)),
        "num_attribute_groups": int(len(attr_group_rows)),
        "num_attributes": int(len(attr_rows)),
        "num_nodes": int(len(nodes_df)),
        "num_edges": int(len(edges_df)),
    }
    write_json(summary, out / "step02_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
