from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, iter_jsonl, normalize_text, slugify, write_csv, write_json, write_jsonl


BODY_TOKENS = {
    "sedan", "hatchback", "wagon", "estate", "coupe", "convertible", "cabriolet", "roadster",
    "sportback", "sportsback", "suv", "crossover", "mpv", "minibus", "pickup", "van", "awd",
    "fwd", "rwd", "4wd", "2wd", "4matic", "quattro", "turbo", "turbocharged", "sport", "sports",
}


def _model_family(model_name: str, make_name: str) -> str:
    s = normalize_text(model_name)
    m = normalize_text(make_name)
    if m and s.startswith(m + " "):
        s = s[len(m) + 1 :]
    toks = [t for t in s.split() if t not in BODY_TOKENS and not re.fullmatch(r"\d+", t)]
    if not toks:
        toks = [t for t in normalize_text(model_name).split() if not re.fullmatch(r"\d+", t)]
    return " ".join(toks[:3]).strip() or normalize_text(model_name)


def _select_diverse_leaf_entries(leaf_entries: list[dict], max_leaves: int, max_years_per_family: int) -> list[dict]:
    by_family: dict[str, list[dict]] = defaultdict(list)
    for x in leaf_entries:
        by_family[x["model_family"]].append(x)
    for fam in by_family:
        by_family[fam] = sorted(by_family[fam], key=lambda r: (-int(r.get("num_items", 0)), str(r.get("leaf_name", ""))))

    ordered_families = sorted(
        by_family.keys(),
        key=lambda fam: (
            -len(by_family[fam]),
            -max(int(x.get("num_items", 0)) for x in by_family[fam]),
            fam,
        ),
    )

    selected: list[dict] = []
    family_counts: dict[str, int] = defaultdict(int)

    # First pass: one leaf per family.
    for fam in ordered_families:
        if len(selected) >= max_leaves:
            break
        selected.append(by_family[fam][0])
        family_counts[fam] += 1

    # Second pass: fill remaining capacity, but cap years per family.
    if len(selected) < max_leaves:
        round_idx = 1
        while len(selected) < max_leaves:
            added = False
            for fam in ordered_families:
                if family_counts[fam] >= max_years_per_family:
                    continue
                if round_idx >= len(by_family[fam]):
                    continue
                selected.append(by_family[fam][round_idx])
                family_counts[fam] += 1
                added = True
                if len(selected) >= max_leaves:
                    break
            if not added:
                break
            round_idx += 1

    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--domain-name", default="cars")
    parser.add_argument("--min-support-leaves", type=int, default=2)
    parser.add_argument("--min-query-leaves", type=int, default=1)
    parser.add_argument("--min-images-per-leaf", type=int, default=6)
    parser.add_argument("--min-unique-model-families", type=int, default=3)
    parser.add_argument("--max-leaves-per-erlou", type=int, default=12)
    parser.add_argument("--max-years-per-model-family", type=int, default=2)
    parser.add_argument("--group-mode", default="brand_anchor_clue", choices=["brand_anchor_clue", "brand_car_type"])
    args = parser.parse_args()

    wdir = Path(args.world_model_dir)
    out = ensure_dir(args.output_dir)

    try:
        bindings = pd.read_csv(wdir / "leaf_instance_bindings.csv")
    except Exception:
        bindings = pd.DataFrame(columns=[
            "parent_category_name", "leaf_node_id", "leaf_name", "root_supercategory_name",
            "make_name", "model_name", "year", "car_type_name",
        ])
    links = pd.DataFrame(list(iter_jsonl(wdir / "node_attribute_links.jsonl")))
    nodes = pd.DataFrame(list(iter_jsonl(wdir / "nodes.jsonl")))

    if bindings.empty:
        write_jsonl([], out / "erlous.jsonl")
        write_csv(pd.DataFrame(), out / "erlou_summary.csv")
        write_json({"num_erlous": 0, "note": "No bindings found"}, out / "step06_summary.json")
        print({"num_erlous": 0})
        return

    # Aggregate leaf-level metadata from image bindings.
    def _first_nonempty(series: pd.Series) -> str:
        for x in series.tolist():
            if pd.notna(x) and str(x).strip():
                return str(x)
        return ""

    leaf_meta = (
        bindings.groupby(["parent_category_name", "leaf_node_id", "leaf_name", "root_supercategory_name"], dropna=False)
        .agg(
            num_items=("item_id", "count"),
            make_name=("make_name", _first_nonempty),
            model_name=("model_name", _first_nonempty),
            year=("year", "first"),
            car_type_name=("car_type_name", _first_nonempty),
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

    # Gather visual clues per leaf.
    visual_links = links[links["attribute_role"] == "visual_clue"].copy() if not links.empty else pd.DataFrame()
    by_leaf_clues: dict[str, list[dict]] = defaultdict(list)
    if not visual_links.empty:
        for rec in visual_links.to_dict("records"):
            by_leaf_clues[str(rec["node_id"])].append(rec)
        for k in by_leaf_clues:
            by_leaf_clues[k] = sorted(
                by_leaf_clues[k],
                key=lambda r: (-int(r.get("support", 0)), -float(r.get("prevalence", 0.0)), str(r.get("attribute_name", ""))),
            )

    # Brand-level shared properties, reused for subgroup ERLOUs.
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

    leaf_rows: list[dict] = []
    for rec in leaf_meta.to_dict("records"):
        leaf_node_id = str(rec["leaf_node_id"])
        clue_links = by_leaf_clues.get(leaf_node_id, [])
        if not clue_links:
            continue
        clue_names = [str(x.get("attribute_name", "")) for x in clue_links if str(x.get("attribute_name", "")).strip()]
        if not clue_names:
            continue
        anchor_clue = clue_names[0]
        model_family = _model_family(str(rec.get("model_name", "")), str(rec.get("make_name", "")))
        leaf_rows.append({
            **rec,
            "anchor_visual_clue": anchor_clue,
            "model_family": model_family,
            "visual_clues": clue_links,
        })

    if not leaf_rows:
        write_jsonl([], out / "erlous.jsonl")
        write_csv(pd.DataFrame(), out / "erlou_summary.csv")
        write_json({"num_erlous": 0, "note": "No leaves retained with visual clues"}, out / "step06_summary.json")
        print({"num_erlous": 0})
        return

    leaf_df = pd.DataFrame(leaf_rows)
    leaf_df["group_key"] = leaf_df.apply(
        lambda r: f"{normalize_text(r['parent_category_name'])}||{normalize_text(r['anchor_visual_clue'])}"
        if args.group_mode == "brand_anchor_clue"
        else f"{normalize_text(r['parent_category_name'])}||{normalize_text(r['car_type_name'])}",
        axis=1,
    )

    erlous = []
    summary_rows = []
    skipped_single_family = 0
    skipped_too_small = 0

    for group_key, group in leaf_df.groupby("group_key"):
        parent_name = str(group.iloc[0]["parent_category_name"])
        root_super = str(group.iloc[0]["root_supercategory_name"])
        anchor_visual_clue = str(group.iloc[0]["anchor_visual_clue"])
        car_type_name = str(group.iloc[0].get("car_type_name", ""))
        num_families = int(group["model_family"].nunique())
        if num_families < args.min_unique_model_families:
            skipped_single_family += 1
            continue
        if len(group) < args.min_support_leaves + args.min_query_leaves:
            skipped_too_small += 1
            continue

        leaf_entries_all = []
        for rec in group.sort_values(["model_family", "year", "num_items"], ascending=[True, True, False]).to_dict("records"):
            clue_links = rec["visual_clues"]
            leaf_entries_all.append({
                "leaf_node_id": rec["leaf_node_id"],
                "leaf_name": rec["leaf_name"],
                "num_items": int(rec["num_items"]),
                "model_family": rec["model_family"],
                "make_name": rec["make_name"],
                "model_name": rec["model_name"],
                "year": int(rec["year"]) if pd.notna(rec["year"]) else None,
                "car_type_name": rec.get("car_type_name", ""),
                "visual_clues": clue_links,
            })

        leaf_entries = _select_diverse_leaf_entries(
            leaf_entries_all,
            max_leaves=args.max_leaves_per_erlou,
            max_years_per_family=args.max_years_per_model_family,
        )
        if len(leaf_entries) < args.min_support_leaves + args.min_query_leaves:
            skipped_too_small += 1
            continue
        if len({x["model_family"] for x in leaf_entries}) < args.min_unique_model_families:
            skipped_single_family += 1
            continue

        shared = []
        for rec in parent_shared_by_name.get(parent_name, []):
            attr_name = str(rec.get("attribute_name", ""))
            if not attr_name or normalize_text(attr_name) == normalize_text(anchor_visual_clue):
                continue
            shared.append(rec)
        shared = shared[:2]

        parent_node_id = parent_node_by_name.get(parent_name, f"parent::{slugify(parent_name)}")
        erlou_id = f"erlou::{parent_node_id}::anchor::{slugify(anchor_visual_clue)}"
        local_group_name = f"{parent_name}::{anchor_visual_clue}"

        erlous.append({
            "erlou_id": erlou_id,
            "domain": args.domain_name,
            "root_supercategory_name": root_super,
            "parent_category_name": parent_name,
            "parent_node_id": parent_node_id,
            "local_group_name": local_group_name,
            "anchor_visual_clue": anchor_visual_clue,
            "anchor_car_type_name": car_type_name,
            "shared_properties": shared,
            "leaves": leaf_entries,
            "num_unique_model_families": len({x["model_family"] for x in leaf_entries}),
            "min_support_leaves": args.min_support_leaves,
            "min_query_leaves": args.min_query_leaves,
            "min_images_per_leaf": args.min_images_per_leaf,
        })
        summary_rows.append({
            "erlou_id": erlou_id,
            "domain": args.domain_name,
            "parent_category_name": parent_name,
            "local_group_name": local_group_name,
            "anchor_visual_clue": anchor_visual_clue,
            "anchor_car_type_name": car_type_name,
            "num_leaves": len(leaf_entries),
            "num_unique_model_families": len({x["model_family"] for x in leaf_entries}),
            "num_shared_properties": len(shared),
        })

    write_jsonl(erlous, out / "erlous.jsonl")
    write_csv(pd.DataFrame(summary_rows), out / "erlou_summary.csv")
    summary = {
        "num_erlous": int(len(erlous)),
        "group_mode": args.group_mode,
        "skipped_single_family_or_low_diversity_groups": int(skipped_single_family),
        "skipped_too_small_groups": int(skipped_too_small),
    }
    write_json(summary, out / "step06_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
