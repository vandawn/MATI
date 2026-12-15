from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json


TRAIT_COLS = [
    "category_id",
    "category_name",
    "attribute_name",
    "attribute_group_name",
    "attribute_value_name",
    "attribute_source",
    "is_image_groundable",
]


def _safe_norm(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return ""
    return normalize_text(s)


def _family_key(name: str) -> str:
    s = _safe_norm(name)
    s = s.replace(" mcdonnell douglas ", " md ")
    return s


def _read_loose(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, low_memory=False)


def _manufacturer_compatible(a: str, b: str) -> bool:
    a = _safe_norm(a)
    b = _safe_norm(b)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _family_model_match_score(family_name: str, cand_text: str) -> int:
    fam = _family_key(family_name)
    txt = _safe_norm(cand_text)
    if not fam or not txt:
        return 0
    score = 0
    if fam == txt:
        score += 200
    if fam in txt or txt in fam:
        score += 80
    ft = set(fam.split())
    tt = set(txt.split())
    score += 10 * len(ft & tt)
    # emphasize numeric aircraft series tokens like 737, a320, il 76
    nums = re.findall(r"[a-z]*\d+[a-z\-]*", fam.replace(" ", ""))
    for n in nums:
        if n and n in txt.replace(" ", ""):
            score += 70
    return score


def _best_doc_match(family_name: str, manufacturer_name: str, doc: pd.DataFrame) -> dict | None:
    if doc.empty:
        return None
    sub = doc.copy()
    manu = _safe_norm(manufacturer_name)
    if manu and "manufacturer_name_norm" in sub.columns:
        sub2 = sub[sub["manufacturer_name_norm"].fillna("").astype(str).str.contains(manu, na=False)]
        if not sub2.empty:
            sub = sub2
    if sub.empty:
        return None
    sub = sub.copy()
    sub["_score"] = sub.apply(
        lambda r: max(
            _family_model_match_score(family_name, r.get("model_full_name_norm", "")),
            _family_model_match_score(family_name, r.get("description_norm", "")),
            _family_model_match_score(family_name, r.get("aircraft_description_norm", "")),
            _family_model_match_score(family_name, r.get("designator_norm", "")),
        ) + (40 if _manufacturer_compatible(manufacturer_name, r.get("manufacturer_name_norm", "")) else 0),
        axis=1,
    )
    sub = sub.sort_values(["_score"], ascending=[False])
    top = sub.iloc[0].to_dict()
    return top if int(top.get("_score", 0)) >= 70 else None


def _best_faa_match(family_name: str, manufacturer_name: str, faa: pd.DataFrame, doc_match: dict | None) -> dict | None:
    if faa.empty:
        return None
    sub = faa.copy()
    manu = _safe_norm(manufacturer_name)
    if manu and "manufacturer_name_norm" in sub.columns:
        sub2 = sub[sub["manufacturer_name_norm"].fillna("").astype(str).str.contains(manu, na=False)]
        if not sub2.empty:
            sub = sub2
    designator = _safe_norm((doc_match or {}).get("designator_norm", ""))
    if designator and "icao_code_norm" in sub.columns:
        exact = sub[sub["icao_code_norm"] == designator]
        if not exact.empty:
            return exact.iloc[0].to_dict()
    sub = sub.copy()
    sub["_score"] = sub.apply(
        lambda r: max(
            _family_model_match_score(family_name, r.get("model_faa_norm", "")),
            _family_model_match_score(family_name, r.get("model_bada_norm", "")),
            _family_model_match_score(family_name, r.get("icao_code_norm", "")),
            _family_model_match_score(family_name, r.get("faa_designator_norm", "")),
        ) + (40 if _manufacturer_compatible(manufacturer_name, r.get("manufacturer_name_norm", "")) else 0),
        axis=1,
    )
    sub = sub.sort_values(["_score"], ascending=[False])
    top = sub.iloc[0].to_dict()
    return top if int(top.get("_score", 0)) >= 60 else None


def _bucket_num_engines(v) -> str:
    s = _safe_norm(v)
    if not s:
        return ""
    try:
        n = int(float(s))
    except Exception:
        return ""
    return {1: "single engine", 2: "twin engine", 3: "three engine", 4: "four engine"}.get(n, f"{n} engines")


def _bucket_engine_type(v) -> str:
    s = _safe_norm(v)
    if not s:
        return ""
    if "turboprop" in s:
        return "turboprop engine"
    if "jet" in s:
        return "jet engine"
    if "piston" in s or "prop" in s:
        return "propeller aircraft"
    return s


def _bucket_wtc(v) -> str:
    s = _safe_norm(v)
    mapping = {"l": "light wake turbulence", "m": "medium wake turbulence", "h": "heavy wake turbulence", "j": "super wake turbulence", "light": "light wake turbulence", "medium": "medium wake turbulence", "heavy": "heavy wake turbulence", "super": "super wake turbulence"}
    return mapping.get(s, s)


def _bucket_range(v, bins):
    s = _safe_norm(v)
    if not s:
        return ""
    try:
        x = float(str(v).replace(",", ""))
    except Exception:
        return ""
    for upper, label in bins:
        if x < upper:
            return label
    return bins[-1][1]


def _heuristic_profile(family: str, manufacturer: str) -> dict:
    fam = _family_key(family)
    man = _safe_norm(manufacturer)

    traits = {
        "airframe_archetype": "fixed wing transport silhouette",
        "engine_type": "",
        "engine_count": "",
        "size_signature": "",
        "shape_profile": "",
        "approach_profile": "",
    }

    # family-specific heuristics
    if "airbus a3" in fam or any(x in fam for x in ["boeing 707", "boeing 727", "boeing 737", "boeing 757"]):
        traits["airframe_archetype"] = "narrow body jet silhouette"
        traits["engine_type"] = "jet engine"
        traits["engine_count"] = "twin engine"
        traits["size_signature"] = "medium wingspan"
        traits["approach_profile"] = "medium approach speed"
    if any(x in fam for x in ["boeing 747", "boeing 767", "boeing 777", "boeing 787", "a300", "a310", "a330", "a340", "a380", "il-76", "md-11", "dc-10", "l-1011"]):
        traits["airframe_archetype"] = "wide body jet silhouette"
        traits["engine_type"] = "jet engine"
        traits["engine_count"] = "twin engine"
        traits["size_signature"] = "large wingspan"
        traits["approach_profile"] = "higher approach speed"
    if any(x in fam for x in ["boeing 707", "boeing 747", "a340", "a380", "il-76"]):
        traits["engine_count"] = "four engine"
    if "boeing 727" in fam or "tu-154" in fam:
        traits["engine_count"] = "three engine"
    if any(x in fam for x in ["atr-42", "atr-72", "dash 8", "beechcraft 1900", "fokker 50", "saab 340", "embraer emb-120", "an-12", "dornier 328"]):
        traits["airframe_archetype"] = "regional turboprop silhouette"
        traits["engine_type"] = "turboprop engine"
        traits["engine_count"] = "twin engine" if not traits["engine_count"] else traits["engine_count"]
        traits["size_signature"] = "medium wingspan"
        traits["approach_profile"] = "lower approach speed"
    if any(x in fam for x in ["cessna 172", "cirrus sr20", "pa-28"]):
        traits["airframe_archetype"] = "small propeller silhouette"
        traits["engine_type"] = "propeller aircraft"
        traits["engine_count"] = "single engine"
        traits["size_signature"] = "small wingspan"
        traits["approach_profile"] = "lower approach speed"
    if any(x in fam for x in ["challenger", "falcon", "gulfstream", "learjet", "embraer legacy", "embraer lineage", "cessna 560"]):
        traits["airframe_archetype"] = "business jet silhouette"
        traits["engine_type"] = "jet engine"
        traits["engine_count"] = "twin engine"
        traits["size_signature"] = "medium wingspan"
        traits["approach_profile"] = "medium approach speed"
    if any(x in fam for x in ["eurofighter", "f-16", "f-18", "mig-29", "a-10"]):
        traits["airframe_archetype"] = "fighter jet silhouette"
        traits["engine_type"] = "jet engine"
        traits["engine_count"] = "twin engine" if "a-10" in fam or "eurofighter" in fam else traits["engine_count"] or "single engine"
        traits["size_signature"] = "medium wingspan"
        traits["approach_profile"] = "higher approach speed"

    if not traits["shape_profile"]:
        traits["shape_profile"] = traits["airframe_archetype"]
    return traits


def _add_attr(rows: list[dict], category_id: int, category_name: str, name: str, group: str, source: str, groundable: int) -> None:
    if not name:
        return
    rows.append({
        "category_id": category_id,
        "category_name": category_name,
        "attribute_name": name,
        "attribute_group_name": group,
        "attribute_value_name": name,
        "attribute_source": source,
        "is_image_groundable": int(groundable),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    prepared = Path(args.prepared_dir)
    out = ensure_dir(args.output_dir)

    fgvc = _read_loose(prepared / "fgvc_image_labels.csv")
    doc = _read_loose(prepared / "doc8643_types_norm.csv")
    faa = _read_loose(prepared / "faa_aircraft_norm.csv")

    families = fgvc[["family_name", "manufacturer_name"]].drop_duplicates().sort_values(["manufacturer_name", "family_name"]).reset_index(drop=True)
    families["category_id"] = range(1, len(families) + 1)
    families["category_name"] = families["family_name"]
    families["raw_class_name"] = families["family_name"]
    families["super_parent_name"] = families["manufacturer_name"]
    families["supercategory"] = "aircraft"

    family_to_id = dict(zip(families["family_name"], families["category_id"]))

    doc_rows = []
    faa_rows = []
    trait_rows = []
    shape_profiles = {}

    for rec in families.to_dict("records"):
        family_name = rec["family_name"]
        manufacturer_name = rec["manufacturer_name"]
        doc_match = _best_doc_match(family_name, manufacturer_name, doc)
        faa_match = _best_faa_match(family_name, manufacturer_name, faa, doc_match)
        heur = _heuristic_profile(family_name, manufacturer_name)

        doc_rows.append({
            "category_id": rec["category_id"],
            "category_name": family_name,
            "doc_match_found": int(doc_match is not None),
            **({k: doc_match.get(k) for k in doc_match.keys()} if doc_match else {}),
        })
        faa_rows.append({
            "category_id": rec["category_id"],
            "category_name": family_name,
            "faa_match_found": int(faa_match is not None),
            **({k: faa_match.get(k) for k in faa_match.keys()} if faa_match else {}),
        })

        engine_type = _bucket_engine_type((doc_match or {}).get("engine_type_norm")) or _bucket_engine_type((faa_match or {}).get("physical_class_engine_norm")) or heur["engine_type"]
        engine_count = _bucket_num_engines((doc_match or {}).get("engine_count")) or _bucket_num_engines((faa_match or {}).get("num_engines")) or heur["engine_count"]
        wake = _bucket_wtc((doc_match or {}).get("wtc_norm")) or _bucket_wtc((faa_match or {}).get("icao_wtc_norm"))
        wingspan = _bucket_range((faa_match or {}).get("wingspan_ft", ""), [(50, "small wingspan"), (120, "medium wingspan"), (180, "large wingspan"), (10**9, "very large wingspan")]) or heur["size_signature"]
        fuselage = _bucket_range((faa_match or {}).get("length_ft", ""), [(50, "short fuselage"), (120, "medium fuselage"), (180, "long fuselage"), (10**9, "very long fuselage")])
        approach = _bucket_range((faa_match or {}).get("approach_speed_knot", ""), [(120, "lower approach speed"), (150, "medium approach speed"), (10**9, "higher approach speed")]) or heur["approach_profile"]
        archetype = heur["airframe_archetype"]
        shape_profile = archetype or wingspan or engine_count or "fixed wing transport silhouette"
        shape_profiles[rec["category_id"]] = shape_profile

        _add_attr(trait_rows, rec["category_id"], family_name, archetype, "airframe archetype", "heuristic", 1)
        _add_attr(trait_rows, rec["category_id"], family_name, shape_profile, "shape profile", "heuristic", 1)
        _add_attr(trait_rows, rec["category_id"], family_name, engine_type, "engine type", "doc_faa_heuristic", 0)
        _add_attr(trait_rows, rec["category_id"], family_name, engine_count, "engine count", "doc_faa_heuristic", 1)
        _add_attr(trait_rows, rec["category_id"], family_name, wingspan, "wingspan", "faa_heuristic", 1)
        _add_attr(trait_rows, rec["category_id"], family_name, fuselage, "fuselage length", "faa", 1)
        _add_attr(trait_rows, rec["category_id"], family_name, approach, "approach profile", "faa_heuristic", 0)
        _add_attr(trait_rows, rec["category_id"], family_name, wake, "wake turbulence", "doc_faa", 0)

    trait_df = pd.DataFrame(trait_rows, columns=TRAIT_COLS).drop_duplicates()
    attr_vocab = trait_df[["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]].drop_duplicates().reset_index(drop=True)
    attr_vocab["attribute_id"] = range(1, len(attr_vocab) + 1)
    attributes = attr_vocab[["attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]].rename(columns={"attribute_group_name": "supercategory"})
    species_trait_assignments = trait_df.merge(attr_vocab, on=["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"], how="left")

    fgvc["category_id"] = fgvc["family_name"].map(family_to_id)
    fgvc["category_name"] = fgvc["family_name"]
    fgvc["shape_profile"] = fgvc["category_id"].map(shape_profiles).fillna("fixed wing transport silhouette")
    fgvc["split"] = fgvc["original_split"].replace({"test": "val", "train": "train", "val": "train"})
    fgvc["bbox_x"] = fgvc["x1"]
    fgvc["bbox_y"] = fgvc["y1"]
    fgvc["bbox_w"] = fgvc["x2"].astype(float) - fgvc["x1"].astype(float)
    fgvc["bbox_h"] = fgvc["y2"].astype(float) - fgvc["y1"].astype(float)
    fgvc["file_name"] = fgvc["image_id"].astype(str).str.zfill(7) + ".jpg"

    cat_attr_lists = species_trait_assignments.groupby("category_id")["attribute_id"].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name="attribute_ids")

    images = fgvc[[
        "image_id", "file_name", "image_path_full", "category_id", "category_name",
        "manufacturer_name", "family_name", "variant_name", "split", "original_split",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h", "shape_profile"
    ]].copy()
    images["super_parent_name"] = images["manufacturer_name"]
    images["supercategory"] = "aircraft"

    annotations = images[["image_id", "category_id", "split", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name"]].copy()
    annotations["annotation_id"] = annotations["image_id"]
    annotations = annotations.merge(cat_attr_lists, on="category_id", how="left")
    annotations["attribute_ids"] = annotations["attribute_ids"].fillna("[]")
    annotations = annotations[["annotation_id", "image_id", "category_id", "attribute_ids", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name", "split"]]

    categories_out = families[["category_id", "category_name", "super_parent_name", "supercategory", "raw_class_name", "family_name", "manufacturer_name"]].copy()

    write_csv(categories_out, out / "categories.csv")
    write_csv(attributes, out / "attributes.csv")
    write_csv(images[images["split"] == "train"], out / "images_train_instances.csv")
    write_csv(images[images["split"] == "val"], out / "images_val_instances.csv")
    write_csv(annotations[annotations["split"] == "train"], out / "annotations_train_instances.csv")
    write_csv(annotations[annotations["split"] == "val"], out / "annotations_val_instances.csv")
    write_csv(species_trait_assignments[["category_id", "category_name", "attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]], out / "species_trait_assignments.csv")
    write_csv(pd.DataFrame(doc_rows), out / "doc8643_matches.csv")
    write_csv(pd.DataFrame(faa_rows), out / "faa_matches.csv")

    summary = {
        "prepared_dir": str(prepared),
        "output_dir": str(out),
        "counts": {
            "leaf_categories": int(len(categories_out)),
            "parent_groups": int(categories_out["super_parent_name"].nunique()),
            "attributes": int(len(attributes)),
            "train_images": int((images["split"] == "train").sum()),
            "val_images": int((images["split"] == "val").sum()),
            "doc_match_found": int(sum(int(r["doc_match_found"]) for r in doc_rows)),
            "faa_match_found": int(sum(int(r["faa_match_found"]) for r in faa_rows)),
            "trait_rows": int(len(species_trait_assignments)),
        },
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
    }
    write_json(summary, out / "step01_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
