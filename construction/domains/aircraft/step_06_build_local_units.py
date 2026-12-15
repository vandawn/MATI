from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, iter_jsonl, normalize_text, slugify, write_csv, write_json, write_jsonl


def _safe_json_list(x):
    if isinstance(x, list):
        return x
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    try:
        return json.loads(x)
    except Exception:
        return []


def _shape_profile(rec: dict) -> str:
    cues = _safe_json_list(rec.get("visual_clue_attribute_names"))
    if cues:
        return " | ".join(sorted(set(str(x) for x in cues if str(x).strip())))
    return str(rec.get("shape_profile", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="aircraft")
    parser.add_argument("--group-mode", default="family", choices=["family"])  # reserved for future extension
    parser.add_argument("--min-support-leaves", type=int, default=2)
    parser.add_argument("--min-query-leaves", type=int, default=1)
    parser.add_argument("--min-images-per-leaf", type=int, default=20)
    parser.add_argument("--min-unique-shape_profiles", type=int, default=2)
    parser.add_argument("--max-leaves-per-erlou", type=int, default=8)
    args = parser.parse_args()

    wdir = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)

    try:
        bindings = pd.read_csv(wdir / "leaf_instance_bindings.csv")
    except Exception:
        bindings = pd.DataFrame()
    links = pd.DataFrame(list(iter_jsonl(wdir / "node_attribute_links.jsonl"))) if (wdir / "node_attribute_links.jsonl").exists() else pd.DataFrame()
    nodes = pd.DataFrame(list(iter_jsonl(wdir / "nodes.jsonl"))) if (wdir / "nodes.jsonl").exists() else pd.DataFrame()

    if bindings.empty:
        write_jsonl([], out / "erlous.jsonl")
        write_csv(pd.DataFrame(), out / "erlou_summary.csv")
        write_json({"num_erlous": 0, "note": "No bindings found"}, out / "step06_summary.json")
        print({"num_erlous": 0})
        return

    # Leaf-level metadata.
    def _first_nonempty(series: pd.Series) -> str:
        for x in series.tolist():
            if pd.notna(x) and str(x).strip():
                return str(x)
        return ""

    leaf_meta = (
        bindings.groupby(["parent_category_name", "leaf_node_id", "leaf_name", "root_supercategory_name"], dropna=False)
        .agg(
            num_items=("item_id", "count"),
            manufacturer_name=("manufacturer_name", _first_nonempty),
            family_name=("family_name", _first_nonempty),
            variant_name=("variant_name", _first_nonempty),
            shape_profile=("shape_profile", _first_nonempty),
        )
        .reset_index()
    )
    leaf_meta = leaf_meta[leaf_meta["num_items"] >= args.min_images_per_leaf].copy()
    if leaf_meta.empty:
        write_jsonl([], out / "erlous.jsonl")
        write_csv(pd.DataFrame(), out / "erlou_summary.csv")
        write_json({"num_erlous": 0, "note": "No valid leaves after image filter"}, out / "step06_summary.json")
        print({"num_erlous": 0})
        return

    visual_links = links[links["attribute_role"] == "visual_clue"].copy() if not links.empty else pd.DataFrame()
    by_leaf_clues: dict[str, list[dict]] = defaultdict(list)
    if not visual_links.empty:
        for rec in visual_links.to_dict("records"):
            by_leaf_clues[str(rec["node_id"])].append(rec)
        for k in by_leaf_clues:
            by_leaf_clues[k] = sorted(by_leaf_clues[k], key=lambda r: (-int(r.get("support", 0)), -float(r.get("prevalence", 0.0)), str(r.get("attribute_name", ""))))

    parent_node_by_name = {}
    if not nodes.empty:
        parent_nodes = nodes[nodes["node_type"] == "parent_category"]
        parent_node_by_name = dict(zip(parent_nodes["name"].astype(str), parent_nodes["node_id"].astype(str)))

    parent_shared_by_name: dict[str, list[dict]] = defaultdict(list)
    if not links.empty:
        shared_links = links[links["attribute_role"] == "shared_property"].copy()
        for parent_name, parent_node_id in parent_node_by_name.items():
            sub = shared_links[shared_links["node_id"] == parent_node_id].copy()
            if sub.empty:
                continue
            sub = sub.sort_values(["support", "prevalence", "attribute_name"], ascending=[False, False, True])
            parent_shared_by_name[parent_name] = sub.to_dict("records")

    leaf_rows = []
    for rec in leaf_meta.to_dict("records"):
        leaf_node_id = str(rec["leaf_node_id"])
        clue_links = by_leaf_clues.get(leaf_node_id, [])
        if not clue_links:
            continue
        anchor_clue = str(clue_links[0].get("attribute_name", "")).strip()
        shape_profile = rec.get("shape_profile", "") or " | ".join([str(x.get("attribute_name", "")) for x in clue_links[:2]])
        leaf_rows.append({
            **rec,
            "anchor_visual_clue": anchor_clue,
            "shape_profile": shape_profile,
            "model_family": shape_profile or normalize_text(rec.get("variant_name", rec.get("leaf_name", ""))),
            "visual_clues": clue_links,
        })

    if not leaf_rows:
        write_jsonl([], out / "erlous.jsonl")
        write_csv(pd.DataFrame(), out / "erlou_summary.csv")
        write_json({"num_erlous": 0, "note": "No leaves retained with visual clues"}, out / "step06_summary.json")
        print({"num_erlous": 0})
        return

    leaf_df = pd.DataFrame(leaf_rows)

    erlous = []
    summary_rows = []
    for family_name, sub in leaf_df.groupby("parent_category_name"):
        sub = sub.sort_values(["num_items", "leaf_name"], ascending=[False, True]).copy()
        if len(sub) < args.min_support_leaves + args.min_query_leaves:
            continue
        unique_profiles = sub["shape_profile"].fillna("").astype(str)
        unique_profiles = {x for x in unique_profiles.tolist() if x}
        if len(unique_profiles) < args.min_unique_shape_profiles:
            continue

        # Select leaves with coverage across different shape profiles first.
        selected = []
        used_profiles = set()
        for rec in sub.to_dict("records"):
            sp = str(rec.get("shape_profile", ""))
            if sp and sp not in used_profiles:
                selected.append(rec)
                used_profiles.add(sp)
            if len(selected) >= args.max_leaves_per_erlou:
                break
        if len(selected) < args.max_leaves_per_erlou:
            for rec in sub.to_dict("records"):
                if rec in selected:
                    continue
                selected.append(rec)
                if len(selected) >= args.max_leaves_per_erlou:
                    break
        if len(selected) < args.min_support_leaves + args.min_query_leaves:
            continue

        shared_props = parent_shared_by_name.get(family_name, [])[:2]
        anchor_visual_clues = sorted({str(x.get("anchor_visual_clue", "")) for x in selected if str(x.get("anchor_visual_clue", "")).strip()})
        local_group_name = family_name
        erlou_id = f"erlou::family::{slugify(family_name)}"
        erlou = {
            "erlou_id": erlou_id,
            "domain": args.domain_name,
            "root_supercategory_name": str(selected[0]["root_supercategory_name"]),
            "parent_category_name": family_name,
            "parent_category_node_id": parent_node_by_name.get(family_name, f"parent::{slugify(family_name)}"),
            "local_group_name": local_group_name,
            "anchor_visual_clue": anchor_visual_clues[0] if anchor_visual_clues else "",
            "anchor_visual_clues": anchor_visual_clues,
            "shared_properties": shared_props,
            "leaves": [
                {
                    "leaf_node_id": rec["leaf_node_id"],
                    "leaf_name": rec["leaf_name"],
                    "num_items": int(rec["num_items"]),
                    "manufacturer_name": rec.get("manufacturer_name", ""),
                    "family_name": rec.get("family_name", ""),
                    "variant_name": rec.get("variant_name", ""),
                    "shape_profile": rec.get("shape_profile", ""),
                    "model_family": rec.get("model_family", ""),
                    "visual_clues": rec.get("visual_clues", []),
                }
                for rec in selected
            ],
        }
        erlous.append(erlou)
        summary_rows.append({
            "erlou_id": erlou_id,
            "parent_category_name": family_name,
            "local_group_name": local_group_name,
            "num_leaves": len(selected),
            "num_shared_properties": len(shared_props),
            "num_anchor_visual_clues": len(anchor_visual_clues),
            "num_unique_shape_profiles": len({str(x.get('shape_profile', '')) for x in selected if str(x.get('shape_profile', '')).strip()}),
        })

    write_jsonl(erlous, out / "erlous.jsonl")
    write_csv(pd.DataFrame(summary_rows), out / "erlou_summary.csv")
    summary = {"num_erlous": int(len(erlous))}
    write_json(summary, out / "step06_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
