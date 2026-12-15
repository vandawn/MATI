from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, stable_hash, write_csv, write_json


VIEWPOINT_MAP = {
    1: "front",
    2: "rear",
    3: "side",
    4: "front_side",
    5: "rear_side",
}

BODY_ARCHETYPE_MAP = {
    "mpv": "tall cabin people mover silhouette",
    "suv": "elevated utility silhouette",
    "sedan": "three box passenger silhouette",
    "hatchback": "short rear hatch silhouette",
    "minibus": "boxy people mover silhouette",
    "fastback": "sloped rear roof silhouette",
    "estate": "long roof cargo silhouette",
    "pickup": "open cargo bed silhouette",
    "sports": "low slung performance silhouette",
    "crossover": "elevated utility silhouette",
    "convertible": "open top silhouette",
    "hardtop convertible": "open top silhouette",
}

BODY_TOKENS = {
    "sedan", "hatchback", "wagon", "estate", "coupe", "convertible", "cabriolet", "roadster",
    "sportback", "sportsback", "suv", "crossover", "mpv", "minibus", "pickup", "van", "awd",
    "fwd", "rwd", "4wd", "2wd", "4matic", "quattro", "turbo", "turbocharged",
}


def _parse_split_file(path: Path, split_name: str) -> tuple[list[dict], dict]:
    rows = []
    stats = {
        "total_lines": 0,
        "parsed_rows": 0,
        "skipped_bad_format": 0,
        "skipped_non_numeric_make_or_model": 0,
        "skipped_unknown_year": 0,
        "skipped_non_numeric_year": 0,
    }
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if not rel:
                continue
            stats["total_lines"] += 1
            parts = rel.split("/")
            if len(parts) < 4:
                stats["skipped_bad_format"] += 1
                continue
            if not parts[0].isdigit() or not parts[1].isdigit():
                stats["skipped_non_numeric_make_or_model"] += 1
                continue
            year_token = parts[2].strip()
            if year_token.lower() in {"unknown", "unk", "na", "n/a", "none", "null", ""}:
                stats["skipped_unknown_year"] += 1
                continue
            if not year_token.isdigit():
                stats["skipped_non_numeric_year"] += 1
                continue
            make_id = int(parts[0])
            model_id = int(parts[1])
            year = int(year_token)
            file_name = parts[3]
            rows.append({
                "split": split_name,
                "rel_path": rel,
                "make_id": make_id,
                "model_id": model_id,
                "year": year,
                "file_name": file_name,
            })
            stats["parsed_rows"] += 1
    return rows, stats


def _parse_label_file(path: Path) -> dict:
    if not path.exists():
        return {"car_type_id": None, "viewpoint_id": None, "bbox_x": None, "bbox_y": None, "bbox_w": None, "bbox_h": None}
    lines = [x.strip() for x in open(path, "r", encoding="utf-8").read().splitlines() if x.strip()]
    car_type_id = int(lines[0]) if len(lines) >= 1 and lines[0].isdigit() else None
    viewpoint_id = int(lines[1]) if len(lines) >= 2 and lines[1].isdigit() else None
    bbox_x = bbox_y = bbox_w = bbox_h = None
    if len(lines) >= 3:
        try:
            x1, y1, x2, y2 = [float(x) for x in lines[2].split()[:4]]
            bbox_x, bbox_y, bbox_w, bbox_h = x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)
        except Exception:
            pass
    return {
        "car_type_id": car_type_id,
        "viewpoint_id": viewpoint_id,
        "bbox_x": bbox_x,
        "bbox_y": bbox_y,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
    }


def _clean_model_core(make_name: str, model_name: str) -> str:
    s = normalize_text(model_name)
    m = normalize_text(make_name)
    if m and s.startswith(m + " "):
        s = s[len(m) + 1 :]
    toks = [t for t in s.split() if t not in BODY_TOKENS and not t.isdigit()]
    return " ".join(toks) if toks else normalize_text(model_name)


def _door_layout_name(v) -> str:
    try:
        n = int(float(v))
    except Exception:
        return ""
    mapping = {
        2: "two door side layout",
        3: "three door side layout",
        4: "four door side layout",
        5: "five door side layout",
    }
    return mapping.get(n, f"{n} door side layout")


def _seat_layout_name(v) -> str:
    try:
        n = int(float(v))
    except Exception:
        return ""
    return f"{n} seat cabin"


def _speed_tier(v) -> str:
    try:
        x = float(v)
    except Exception:
        return ""
    if x < 180:
        return "everyday speed tier"
    if x < 230:
        return "high speed tier"
    return "very high speed tier"


def _normalize_atv(x: str) -> str:
    s = normalize_text(x)
    if not s:
        return ""
    if "hybrid" in s:
        return "hybrid propulsion"
    if "electric" in s or s == "ev":
        return "electric propulsion"
    if "diesel" in s:
        return "diesel propulsion"
    return s


def _best_fueleconomy_match(comp_make: str, comp_model: str, year: int, fe: pd.DataFrame) -> dict | None:
    make_norm = normalize_text(comp_make)
    model_core = _clean_model_core(comp_make, comp_model)
    candidates = fe[(fe["make_name_norm"] == make_norm) & (fe["year"] == year)].copy()
    if candidates.empty:
        return None

    def score_row(r) -> int:
        score = 0
        base = str(r.get("basemodel_norm", ""))
        core = str(r.get("model_core_norm", ""))
        model_norm = str(r.get("model_name_norm", ""))
        if model_core and base == model_core:
            score += 120
        if model_core and core == model_core:
            score += 100
        if model_core and (model_core in core or core in model_core):
            score += 40
        if model_core and (model_core in model_norm or model_norm in model_core):
            score += 25
        c_toks = set(model_core.split())
        if c_toks:
            score += 5 * len(c_toks & set(core.split()))
            score += 3 * len(c_toks & set(base.split()))
        return score

    candidates["match_score"] = candidates.apply(score_row, axis=1)
    candidates = candidates.sort_values(["match_score", "id"], ascending=[False, True])
    top = candidates.iloc[0].to_dict()
    if int(top.get("match_score", 0)) < 20:
        return None
    return top


def _build_attribute_rows_for_leaf(leaf: dict) -> list[dict]:
    attrs = []

    def add(name: str, group: str, source: str, groundable: int) -> None:
        if not name:
            return
        attrs.append({
            "attribute_name": name,
            "attribute_group_name": group,
            "attribute_value_name": name,
            "attribute_source": source,
            "is_image_groundable": int(groundable),
        })

    body_archetype = str(leaf.get("body_archetype_name") or "")
    door_layout = str(leaf.get("door_layout_name") or "")
    footprint = str(leaf.get("vclass_abstract") or "")
    seat_layout = str(leaf.get("seat_layout_name") or "")

    add(body_archetype, "body archetype", "compcars_derived", 1)
    add(door_layout, "door layout", "compcars_derived", 1)
    add(footprint, "vehicle footprint", "fueleconomy_derived", 1)
    add(str(leaf.get("drive_norm") or ""), "drive type", "fueleconomy_derived", 0)
    add(str(leaf.get("fuel_norm") or ""), "fuel type", "fueleconomy_derived", 0)
    add(str(leaf.get("transmission_family") or ""), "transmission family", "fueleconomy_derived", 0)
    add(str(leaf.get("cylinder_bucket") or ""), "engine cylinders", "fueleconomy_derived", 0)
    add(str(leaf.get("displacement_bucket") or ""), "engine displacement", "fueleconomy_derived", 0)
    add(str(leaf.get("speed_tier") or ""), "speed tier", "compcars_derived", 0)
    add(seat_layout, "seat layout", "compcars_derived", 0)
    add(str(leaf.get("atv_norm") or ""), "propulsion technology", "fueleconomy_derived", 0)
    return attrs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compcars-root", required=True)
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-images-per-leaf", type=int, default=3)
    args = parser.parse_args()

    root = Path(args.compcars_root)
    prepared = Path(args.prepared_dir)
    out = ensure_dir(args.output_dir)

    make_lookup = pd.read_csv(prepared / "compcars_make_lookup.csv")
    model_lookup = pd.read_csv(prepared / "compcars_model_lookup.csv")
    type_lookup = pd.read_csv(prepared / "compcars_car_type_lookup.csv")
    model_attr = pd.read_csv(prepared / "compcars_model_attributes.csv")
    fe_path = prepared / "fueleconomy_vehicle_norm.csv"
    fe = pd.read_csv(fe_path, low_memory=False) if fe_path.exists() else pd.DataFrame()

    split_dir = root / "train_test_split" / "classification"
    train_rows, train_stats = _parse_split_file(split_dir / "train.txt", "train")
    val_rows, val_stats = _parse_split_file(split_dir / "test.txt", "val")
    images_df = pd.DataFrame(train_rows + val_rows)
    if images_df.empty:
        raise ValueError("No CompCars classification split rows were parsed")

    images_df["image_id"] = images_df["rel_path"].apply(stable_hash)
    images_df["file_name"] = images_df["rel_path"]
    images_df["image_path_full"] = images_df["rel_path"].apply(lambda x: str((root / "image" / x).resolve()))

    images_df = images_df.merge(make_lookup, on="make_id", how="left")
    images_df = images_df.merge(model_lookup, on="model_id", how="left")
    images_df = images_df.merge(model_attr, on="model_id", how="left", suffixes=("", "_model"))

    label_rows = []
    for rec in images_df[["rel_path"]].drop_duplicates().to_dict("records"):
        rel = rec["rel_path"]
        label_path = root / "label" / rel.replace(".jpg", ".txt").replace(".jpeg", ".txt")
        parsed = _parse_label_file(label_path)
        parsed["rel_path"] = rel
        label_rows.append(parsed)
    label_df = pd.DataFrame(label_rows)
    images_df = images_df.merge(label_df, on="rel_path", how="left")
    images_df = images_df.merge(type_lookup.add_suffix("_label"), left_on="car_type_id", right_on="type_id_label", how="left")
    images_df["viewpoint_name"] = images_df["viewpoint_id"].map(VIEWPOINT_MAP)

    images_df["type_name"] = images_df["type_name"].fillna(images_df["type_name_label"])
    images_df["car_type_name"] = images_df["type_name"].astype(str)
    images_df["category_name"] = images_df.apply(lambda r: f"{r['model_name']} {int(r['year'])}", axis=1)
    images_df["raw_class_name"] = images_df["category_name"]
    images_df["super_parent_name"] = images_df["make_name"]
    images_df["supercategory"] = "car"
    images_df["model_core_norm"] = images_df.apply(lambda r: _clean_model_core(str(r["make_name"]), str(r["model_name"])), axis=1)

    leaf_columns = [
        "make_id", "make_name", "model_id", "model_name", "year", "category_name", "raw_class_name",
        "super_parent_name", "supercategory", "car_type_name", "type_id",
        "maximum_speed", "displacement", "door_number", "seat_number",
    ]
    existing_leaf_columns = [c for c in leaf_columns if c in images_df.columns]
    leaf_df = images_df[existing_leaf_columns].drop_duplicates().copy()
    counts_df = images_df.groupby(["make_id", "model_id", "year"]).size().reset_index(name="num_images")
    leaf_df = leaf_df.merge(counts_df, on=["make_id", "model_id", "year"], how="left")
    leaf_df = leaf_df[leaf_df["num_images"] >= args.min_images_per_leaf].copy().reset_index(drop=True)
    leaf_df["category_id"] = range(1, len(leaf_df) + 1)

    for missing_col in ["maximum_speed", "displacement", "door_number", "seat_number", "type_id"]:
        if missing_col not in leaf_df.columns:
            leaf_df[missing_col] = pd.NA

    if not fe.empty:
        match_rows = []
        for rec in leaf_df.to_dict("records"):
            m = _best_fueleconomy_match(rec["make_name"], rec["model_name"], int(rec["year"]), fe)
            row = {
                "make_id": rec["make_id"],
                "model_id": rec["model_id"],
                "year": rec["year"],
                "category_name": rec["category_name"],
                "fuel_match_found": int(m is not None),
            }
            if m:
                for k in [
                    "id", "make", "model", "baseModel", "VClass", "cylinders", "displ", "drive", "trany",
                    "fuelType", "fuelType1", "atvType", "drive_norm", "fuel_norm", "transmission_family",
                    "displacement_bucket", "cylinder_bucket", "vclass_abstract", "model_core_norm", "basemodel_norm",
                ]:
                    row[k] = m.get(k)
                row["match_score"] = m.get("match_score", 0)
            match_rows.append(row)
        fe_match_df = pd.DataFrame(match_rows)
    else:
        fe_match_df = pd.DataFrame(columns=["make_id", "model_id", "year", "category_name", "fuel_match_found"])

    leaf_df = leaf_df.merge(fe_match_df, on=["make_id", "model_id", "year", "category_name"], how="left")
    leaf_df["body_archetype_name"] = leaf_df["car_type_name"].astype(str).apply(lambda x: BODY_ARCHETYPE_MAP.get(normalize_text(x), "distinctive passenger body silhouette"))
    leaf_df["door_layout_name"] = leaf_df["door_number"].apply(_door_layout_name)
    leaf_df["seat_layout_name"] = leaf_df["seat_number"].apply(_seat_layout_name)
    leaf_df["speed_tier"] = leaf_df["maximum_speed"].apply(_speed_tier)
    leaf_df["atv_norm"] = leaf_df["atvType"].astype(str).apply(_normalize_atv) if "atvType" in leaf_df.columns else ""

    categories = leaf_df[[
        "category_id", "category_name", "super_parent_name", "supercategory", "raw_class_name",
        "make_id", "make_name", "model_id", "model_name", "year", "car_type_name",
        "fuel_match_found",
    ]].copy()

    attr_records = []
    species_attr = []
    for rec in leaf_df.to_dict("records"):
        attrs = _build_attribute_rows_for_leaf(rec)
        for a in attrs:
            attr_records.append(a)
            species_attr.append({
                "category_id": rec["category_id"],
                "category_name": rec["category_name"],
                **a,
            })

    attr_vocab = pd.DataFrame(attr_records).drop_duplicates().sort_values(["is_image_groundable", "attribute_group_name", "attribute_name"], ascending=[False, True, True]).reset_index(drop=True)
    attr_vocab["attribute_id"] = range(1, len(attr_vocab) + 1)
    attributes = attr_vocab[["attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]].rename(columns={"attribute_group_name": "supercategory"})

    species_attr_df = pd.DataFrame(species_attr).drop_duplicates()
    species_attr_df = species_attr_df.merge(attr_vocab, on=["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"], how="left")

    images_df = images_df.merge(categories[["make_id", "model_id", "year", "category_id", "category_name", "super_parent_name", "supercategory"]], on=["make_id", "model_id", "year", "category_name", "super_parent_name", "supercategory"], how="inner")
    images_df = images_df.merge(leaf_df[["make_id", "model_id", "year", "body_archetype_name", "door_layout_name", "seat_layout_name"]].drop_duplicates(), on=["make_id", "model_id", "year"], how="left")

    cat_attr_lists = species_attr_df.groupby("category_id")["attribute_id"].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name="attribute_ids")
    annotations = images_df[["image_id", "category_id", "split", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name"]].copy()
    annotations["annotation_id"] = annotations["image_id"]
    annotations = annotations.merge(cat_attr_lists, on="category_id", how="left")
    annotations["attribute_ids"] = annotations["attribute_ids"].fillna("[]")
    annotations = annotations[["annotation_id", "image_id", "category_id", "attribute_ids", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name", "split"]]

    images_out = images_df[[
        "image_id", "file_name", "image_path_full", "make_id", "make_name", "model_id", "model_name", "year",
        "category_id", "category_name", "super_parent_name", "supercategory", "split", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "car_type_id", "car_type_name", "viewpoint_id", "viewpoint_name"
    ]].copy()
    images_out["original_split"] = images_out["split"]

    write_csv(categories, out / "categories.csv")
    write_csv(attributes, out / "attributes.csv")
    write_csv(images_out[images_out["split"] == "train"], out / "images_train_instances.csv")
    write_csv(images_out[images_out["split"] == "val"], out / "images_val_instances.csv")
    write_csv(annotations[annotations["split"] == "train"], out / "annotations_train_instances.csv")
    write_csv(annotations[annotations["split"] == "val"], out / "annotations_val_instances.csv")
    write_csv(species_attr_df[["category_id", "category_name", "attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]].drop_duplicates(), out / "species_trait_assignments.csv")
    write_csv(fe_match_df, out / "fueleconomy_leaf_matches.csv")

    summary = {
        "compcars_root": str(root),
        "prepared_dir": str(prepared),
        "output_dir": str(out),
        "counts": {
            "leaf_categories": int(len(categories)),
            "parent_groups": int(categories["super_parent_name"].nunique()),
            "attributes": int(len(attributes)),
            "train_images": int((images_out["split"] == "train").sum()),
            "val_images": int((images_out["split"] == "val").sum()),
            "train_annotations": int((annotations["split"] == "train").sum()),
            "val_annotations": int((annotations["split"] == "val").sum()),
            "fueleconomy_matched_leafs": int(leaf_df["fuel_match_found"].fillna(0).astype(int).sum()) if "fuel_match_found" in leaf_df.columns else 0,
        },
        "split_parse_stats": {
            "train": train_stats,
            "val": val_stats,
        },
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
    }
    write_json(summary, out / "step01_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
