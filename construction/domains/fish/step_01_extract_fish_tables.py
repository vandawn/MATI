from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_species_name, normalize_text, stable_hash, write_csv, write_json

KNOWN_VISUAL_TRAITS = ["adipose_fin", "pelvic_fin", "barbel", "multiple_dorsal_fin"]


def _safe_num(x):
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return None


def _body_size_bucket(max_tl):
    x = _safe_num(max_tl)
    if x is None:
        return ""
    if x < 15:
        return "small body size"
    if x < 40:
        return "medium body size"
    if x < 100:
        return "large body size"
    return "very large body size"


def _maturity_bucket(matuage):
    x = _safe_num(matuage)
    if x is None:
        return ""
    if x < 2:
        return "early maturity"
    if x < 5:
        return "intermediate maturity"
    return "late maturity"


def _longevity_bucket(val):
    x = _safe_num(val)
    if x is None:
        return ""
    if x < 3:
        return "short lived"
    if x < 10:
        return "medium longevity"
    return "long lived"


def _fecundity_bucket(val):
    x = _safe_num(val)
    if x is None:
        return ""
    if x < 100:
        return "low fecundity"
    if x < 10000:
        return "medium fecundity"
    return "high fecundity"


def _clean_bool(v):
    x = _safe_num(v)
    return int(x == 1) if x is not None else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    pre = Path(args.prepared_dir)
    out = ensure_dir(args.output_dir)

    cls = pd.read_csv(pre / "fishvista_classification_all.csv", dtype=str, low_memory=False, keep_default_na=False)
    ident = pd.read_csv(pre / "fishvista_identification_all.csv", dtype=str, low_memory=False, keep_default_na=False)
    tax = pd.read_csv(pre / "fishbase_taxonomy_crosswalk.csv", dtype=str, low_memory=False, keep_default_na=False)
    ft = pd.read_csv(pre / "fishtraits_clean.csv", dtype=str, low_memory=False, keep_default_na=False)

    for df in [cls, ident]:
        df["species_norm"] = df["species_norm"].map(normalize_species_name)
        df["family_norm"] = df["family_norm"].map(normalize_text)
        for trait in KNOWN_VISUAL_TRAITS:
            if trait in df.columns:
                df[trait] = pd.to_numeric(df[trait], errors="coerce")
            else:
                df[trait] = pd.NA

    tax["species_norm"] = tax["species_norm"].map(normalize_species_name)
    union = pd.concat([cls, ident], ignore_index=True, sort=False)
    union = union.sort_values(["file_name", "task_name"]).drop_duplicates(subset=["file_name"], keep="first").copy()

    if len(ident):
        ident_agg = ident.groupby("file_name")[KNOWN_VISUAL_TRAITS].max(min_count=1).reset_index()
        union = union.merge(ident_agg, on="file_name", how="left", suffixes=("", "_ident"))
        for trait in KNOWN_VISUAL_TRAITS:
            if f"{trait}_ident" in union.columns:
                union[trait] = union[trait].fillna(union[f"{trait}_ident"])
                union = union.drop(columns=[f"{trait}_ident"])

    union = union.merge(tax, on="species_norm", how="left")
    union["genus_name"] = union["genus_name"].fillna("").astype(str).str.strip()
    union["family_name"] = union["family_name"].fillna("").astype(str).str.strip()
    union["order_name"] = union["order_name"].fillna("").astype(str).str.strip()
    union["class_name"] = union["class_name"].fillna("").astype(str).str.strip()
    union["genus_name"] = union.apply(lambda r: r["genus_name"] if normalize_text(r["genus_name"]) else str(r["standardized_species"]).split()[0], axis=1)
    union["family_name"] = union.apply(lambda r: r["family_name"] if normalize_text(r["family_name"]) else r.get("family", ""), axis=1)

    ft["species_norm"] = ft["species_norm"].map(normalize_species_name)
    ft["GENUS"] = ft["GENUS"].fillna("").astype(str).str.strip() if "GENUS" in ft.columns else ""
    ft["genus_norm"] = ft["GENUS"].map(normalize_text) if "GENUS" in ft.columns else ""
    ft_exact = ft.drop_duplicates(subset=["species_norm"]).copy()

    genus_backoff = {}
    ft_trait_cols = [c for c in ft.columns if c not in {"SID", "GENUS", "SPECIES", "FAMILY", "COMMONNAME", "species_full", "species_norm", "family_norm", "genus_norm"}]
    for genus, g in ft.groupby("genus_norm"):
        if not genus:
            continue
        entry = {}
        for c in ft_trait_cols:
            vals = g[c].dropna().astype(str)
            if vals.empty:
                continue
            num = pd.to_numeric(vals, errors="coerce")
            if num.notna().sum() >= max(2, len(g) // 4):
                meanv = num.dropna().mean()
                if meanv >= 0.67:
                    entry[c] = "1"
                elif meanv <= 0.33:
                    entry[c] = "0"
                continue
            mode = vals.mode()
            if not mode.empty:
                entry[c] = str(mode.iloc[0])
        genus_backoff[genus] = entry

    categories = union[["standardized_species", "species_norm", "genus_name", "family_name", "order_name", "class_name"]].drop_duplicates().copy()
    categories = categories.sort_values(["family_name", "genus_name", "standardized_species"]).reset_index(drop=True)
    categories["category_id"] = range(1, len(categories) + 1)
    categories["category_name"] = categories["standardized_species"]
    categories["parent_category_name"] = categories["genus_name"]
    categories["supercategory"] = "fish"
    categories["raw_class_name"] = categories["standardized_species"]
    union = union.merge(categories[["category_id", "category_name", "species_norm"]], on="species_norm", how="left")

    attr_rows = []
    ident2 = ident.merge(categories[["category_id", "species_norm", "category_name"]], on="species_norm", how="left")
    for trait in KNOWN_VISUAL_TRAITS:
        if trait in ident2.columns:
            grp = ident2.groupby("category_id")[trait].agg(["count", "mean"]).reset_index()
            for _, r in grp.iterrows():
                if pd.isna(r["mean"]) or int(r["count"]) < 3:
                    continue
                if float(r["mean"]) >= 0.67:
                    attr_rows.append({
                        "category_id": int(r["category_id"]),
                        "attribute_name": trait.replace("_", " "),
                        "attribute_group_name": "visual morphology",
                        "attribute_value_name": trait.replace("_", " "),
                        "attribute_source": "fishvista_identification",
                        "is_image_groundable": 1,
                    })

    fishtrait_binary_map = {
        "BENTHIC": "benthic feeder",
        "SURWCOL": "surface or water column feeder",
        "ALGPHYTO": "algae or phytoplankton diet",
        "MACVASCU": "vascular plant diet",
        "DETRITUS": "detritus diet",
        "INVLVFSH": "invertebrate diet",
        "FSHCRCRB": "fish or crustacean diet",
        "EGGS": "egg feeding",
        "BLOOD": "blood feeding",
        "SERIAL": "serial spawner",
        "NATIVE": "native species",
    }

    for rec in categories.to_dict("records"):
        sp = rec["species_norm"]
        genus_norm = normalize_text(rec["genus_name"])
        ft_row = ft_exact[ft_exact["species_norm"] == sp]
        source = "fishtraits_exact" if not ft_row.empty else "fishtraits_genus_backoff"
        row = ft_row.iloc[0].to_dict() if not ft_row.empty else genus_backoff.get(genus_norm, {})
        if not row:
            continue
        for col, human in fishtrait_binary_map.items():
            if col in row and _clean_bool(row[col]) == 1:
                attr_rows.append({
                    "category_id": rec["category_id"],
                    "attribute_name": human,
                    "attribute_group_name": "ecology and life history",
                    "attribute_value_name": human,
                    "attribute_source": source,
                    "is_image_groundable": 0,
                })
        for col, fn, group in [
            ("MAXTL", _body_size_bucket, "body size"),
            ("MATUAGE", _maturity_bucket, "life history"),
            ("LONGEVITY", _longevity_bucket, "life history"),
            ("FECUNDITY", _fecundity_bucket, "life history"),
        ]:
            if col in row:
                name = fn(row[col])
                if name:
                    attr_rows.append({
                        "category_id": rec["category_id"],
                        "attribute_name": name,
                        "attribute_group_name": group,
                        "attribute_value_name": name,
                        "attribute_source": source,
                        "is_image_groundable": 1 if group == "body size" else 0,
                    })

    species_trait_assignments = pd.DataFrame(attr_rows).drop_duplicates()
    if species_trait_assignments.empty:
        species_trait_assignments = pd.DataFrame(columns=["category_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"])
    species_trait_assignments = species_trait_assignments.merge(categories[["category_id", "category_name"]], on="category_id", how="left")

    attr_vocab = species_trait_assignments[["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]].drop_duplicates().reset_index(drop=True)
    attr_vocab["attribute_id"] = range(1, len(attr_vocab) + 1)
    attributes = attr_vocab[["attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]].rename(columns={"attribute_group_name": "supercategory"})
    species_trait_assignments = species_trait_assignments.merge(attr_vocab, on=["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"], how="left")

    union = union[union["category_id"].notna()].copy()
    union["category_id"] = union["category_id"].astype(int)
    union = union.sort_values(["category_id", "file_name"]).reset_index(drop=True)
    union["rank_in_class"] = union.groupby("category_id").cumcount()
    union["class_count"] = union.groupby("category_id")["file_name"].transform("count")
    train_ratio = max(0.0, min(1.0, 1.0 - float(args.val_ratio)))
    union["split"] = union.apply(lambda r: "val" if r["rank_in_class"] >= max(1, int(round(train_ratio * r["class_count"]))) else "train", axis=1)

    images = union[["file_name", "image_path", "original_split", "category_id", "category_name", "standardized_species", "genus_name", "family_name", "order_name", "class_name"]].copy()
    images["image_id"] = images["file_name"].map(lambda x: stable_hash(str(x)))
    images["parent_category_name"] = images["genus_name"]
    images["supercategory"] = "fish"
    images["bbox_x"] = None
    images["bbox_y"] = None
    images["bbox_w"] = None
    images["bbox_h"] = None
    images["split"] = union["split"].values

    if len(species_trait_assignments):
        cat_attr_lists = species_trait_assignments.groupby("category_id")["attribute_id"].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name="attribute_ids")
    else:
        cat_attr_lists = pd.DataFrame(columns=["category_id", "attribute_ids"])

    annotations = images[["image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name", "split"]].copy()
    annotations["annotation_id"] = annotations["image_id"]
    annotations = annotations.merge(cat_attr_lists, on="category_id", how="left")
    annotations["attribute_ids"] = annotations["attribute_ids"].fillna("[]")

    write_csv(categories[["category_id", "category_name", "parent_category_name", "supercategory", "raw_class_name", "genus_name", "family_name", "order_name", "class_name"]], out / "categories.csv")
    write_csv(attributes, out / "attributes.csv")
    write_csv(images[images["split"] == "train"], out / "images_train_instances.csv")
    write_csv(images[images["split"] == "val"], out / "images_val_instances.csv")
    write_csv(annotations[annotations["split"] == "train"], out / "annotations_train_instances.csv")
    write_csv(annotations[annotations["split"] == "val"], out / "annotations_val_instances.csv")
    write_csv(species_trait_assignments[["category_id", "category_name", "attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]], out / "species_trait_assignments.csv")

    summary = {
        "prepared_dir": str(pre),
        "output_dir": str(out),
        "counts": {
            "leaf_categories": int(len(categories)),
            "parent_groups": int(categories["parent_category_name"].nunique()),
            "attributes": int(len(attributes)),
            "train_images": int((images["split"] == "train").sum()),
            "val_images": int((images["split"] == "val").sum()),
            "trait_rows": int(len(species_trait_assignments)),
            "fishbase_species_matched": int(categories["species_norm"].isin(set(tax["species_norm"])).sum()),
            "fishtraits_species_matched": int(categories["species_norm"].isin(set(ft_exact["species_norm"])).sum()),
        },
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
    }
    write_json(summary, out / "step01_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
