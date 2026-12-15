from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json


def _read_split_labels(path: Path, label_name: str, split_name: str) -> pd.DataFrame:
    rows = []
    if not path.exists():
        return pd.DataFrame(columns=["image_id", label_name, "original_split"])
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            image_id = parts[0].strip().zfill(7)
            value = parts[1].strip() if len(parts) > 1 else ""
            rows.append({"image_id": image_id, label_name: value, "original_split": split_name})
    return pd.DataFrame(rows)


def _read_boxes(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            image_id = parts[0].strip().zfill(7)
            x1, y1, x2, y2 = parts[1:5]
            rows.append({
                "image_id": image_id,
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
            })
    return pd.DataFrame(rows)


def _merge_fgvc_labels(data_dir: Path, fgvc_root: Path) -> pd.DataFrame:
    variants = []
    families = []
    manufacturers = []
    for split in ["train", "val", "test"]:
        variants.append(_read_split_labels(data_dir / f"images_variant_{split}.txt", "variant_name", split))
        families.append(_read_split_labels(data_dir / f"images_family_{split}.txt", "family_name", split))
        manufacturers.append(_read_split_labels(data_dir / f"images_manufacturer_{split}.txt", "manufacturer_name", split))

    var_df = pd.concat(variants, ignore_index=True)
    fam_df = pd.concat(families, ignore_index=True)
    man_df = pd.concat(manufacturers, ignore_index=True)
    boxes = _read_boxes(data_dir / "images_box.txt")

    fgvc = var_df.merge(fam_df[["image_id", "family_name"]], on="image_id", how="left")
    fgvc = fgvc.merge(man_df[["image_id", "manufacturer_name"]], on="image_id", how="left")
    fgvc = fgvc.merge(boxes, on="image_id", how="left")
    fgvc["file_name"] = fgvc["image_id"] + ".jpg"
    fgvc["image_rel_path"] = fgvc["file_name"]
    fgvc["image_path_full"] = fgvc["file_name"].apply(lambda x: str((fgvc_root / "data" / "images" / x).resolve()))
    return fgvc


def _safe_norm_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).map(normalize_text)


def _read_csv_loose(p):
    last_err = None
    for enc in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
        try:
            return pd.read_csv(
                p,
                dtype=str,
                engine="python",
                on_bad_lines="skip",
                encoding=enc,
            )
        except Exception as e:
            last_err = e
    raise last_err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fgvc-root", required=True)
    parser.add_argument("--faa-csv", required=True)
    parser.add_argument("--doc8643-types-csv", required=True)
    parser.add_argument("--doc8643-manufacturers-csv", required=True)
    parser.add_argument("--opensky-aircraft-csv", default="")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    fgvc_root = Path(args.fgvc_root)
    data_dir = fgvc_root / "data"
    out = ensure_dir(args.output_dir)

    fgvc = _merge_fgvc_labels(data_dir, fgvc_root)
    fgvc["variant_name_norm"] = _safe_norm_series(fgvc["variant_name"])
    fgvc["family_name_norm"] = _safe_norm_series(fgvc["family_name"])
    fgvc["manufacturer_name_norm"] = _safe_norm_series(fgvc["manufacturer_name"])

    variant_lookup = fgvc[["variant_name"]].drop_duplicates().copy().sort_values("variant_name").reset_index(drop=True)
    variant_lookup["variant_id"] = range(1, len(variant_lookup) + 1)
    family_lookup = fgvc[["family_name"]].drop_duplicates().copy().sort_values("family_name").reset_index(drop=True)
    family_lookup["family_id"] = range(1, len(family_lookup) + 1)
    manufacturer_lookup = fgvc[["manufacturer_name"]].drop_duplicates().copy().sort_values("manufacturer_name").reset_index(drop=True)
    manufacturer_lookup["manufacturer_id"] = range(1, len(manufacturer_lookup) + 1)

    faa = _read_csv_loose(args.faa_csv)
    faa.columns = [c.strip() for c in faa.columns]
    rename_faa = {
        "ICAO_Code": "icao_code",
        "FAA_Designator": "faa_designator",
        "Manufacturer": "manufacturer_name",
        "Model_FAA": "model_faa",
        "Model_BADA": "model_bada",
        "Physical_Class_Engine": "physical_class_engine",
        "Num_Engines": "num_engines",
        "ADG": "adg",
        "Approach_Speed_knot": "approach_speed_knot",
        "Wingspan_ft_without_winglets_sharklets": "wingspan_ft",
        "Length_ft": "length_ft",
        "Tail_Height_at_OEW_ft": "tail_height_ft",
        "ICAO_WTC": "icao_wtc",
        "Class": "class_name",
        "FAA_Weight": "faa_weight",
    }
    faa = faa.rename(columns=rename_faa)
    for col in ["icao_code", "faa_designator", "manufacturer_name", "model_faa", "model_bada", "physical_class_engine", "adg", "icao_wtc", "class_name", "faa_weight"]:
        if col not in faa.columns:
            faa[col] = ""
        faa[f"{col}_norm"] = _safe_norm_series(faa[col])
    for col in ["num_engines", "approach_speed_knot", "wingspan_ft", "length_ft", "tail_height_ft"]:
        if col not in faa.columns:
            faa[col] = ""
    write_csv(faa, out / "faa_aircraft_norm.csv")

    doc = _read_csv_loose(args.doc8643_types_csv)
    doc.columns = [c.strip() for c in doc.columns]
    rename_doc = {
        "AircraftDescription": "aircraft_description",
        "Description": "description",
        "Designator": "designator",
        "EngineCount": "engine_count",
        "EngineType": "engine_type",
        "ManufacturerCode": "manufacturer_code",
        "ModelFullName": "model_full_name",
        "WTC": "wtc",
    }
    doc = doc.rename(columns=rename_doc)
    for col in ["aircraft_description", "description", "designator", "engine_count", "engine_type", "manufacturer_code", "model_full_name", "wtc"]:
        if col not in doc.columns:
            doc[col] = ""
        doc[f"{col}_norm"] = _safe_norm_series(doc[col])

    doc_manu = _read_csv_loose(args.doc8643_manufacturers_csv)
    doc_manu.columns = [c.strip() for c in doc_manu.columns]
    if "Code" in doc_manu.columns:
        doc_manu = doc_manu.rename(columns={"Code": "manufacturer_code", "Name": "manufacturer_name"})
    if "manufacturer_code" not in doc_manu.columns:
        doc_manu["manufacturer_code"] = ""
    if "manufacturer_name" not in doc_manu.columns:
        doc_manu["manufacturer_name"] = ""
    doc_manu["manufacturer_code_norm"] = _safe_norm_series(doc_manu["manufacturer_code"])
    doc_manu["manufacturer_name_norm"] = _safe_norm_series(doc_manu["manufacturer_name"])
    write_csv(doc_manu, out / "doc8643_manufacturers_norm.csv")

    if not doc.empty:
        doc = doc.merge(
            doc_manu[["manufacturer_code", "manufacturer_name", "manufacturer_name_norm"]].drop_duplicates(),
            on="manufacturer_code",
            how="left",
        )
        if "manufacturer_name_norm" not in doc.columns:
            doc["manufacturer_name_norm"] = ""
        else:
            doc["manufacturer_name_norm"] = _safe_norm_series(doc["manufacturer_name_norm"])
    write_csv(doc, out / "doc8643_types_norm.csv")

    opensky = _read_csv_loose(args.opensky_aircraft_csv)
    if not opensky.empty:
        opensky.columns = [c.strip() for c in opensky.columns]
        rename_os = {
            "manufacturerName": "manufacturer_name",
            "model": "model_name",
            "typecode": "typecode",
            "icaoAircraftClass": "icao_aircraft_class",
            "categoryDescription": "category_description",
            "operator": "operator_name",
        }
        opensky = opensky.rename(columns=rename_os)
        for col in ["manufacturer_name", "model_name", "typecode", "icao_aircraft_class", "category_description", "operator_name"]:
            if col not in opensky.columns:
                opensky[col] = ""
            opensky[f"{col}_norm"] = _safe_norm_series(opensky[col])
    write_csv(opensky, out / "opensky_aircraft_aliases.csv")

    write_csv(variant_lookup, out / "fgvc_variant_lookup.csv")
    write_csv(family_lookup, out / "fgvc_family_lookup.csv")
    write_csv(manufacturer_lookup, out / "fgvc_manufacturer_lookup.csv")
    write_csv(fgvc, out / "fgvc_image_labels.csv")

    summary = {
        "num_fgvc_images": int(len(fgvc)),
        "num_fgvc_variants": int(fgvc["variant_name"].nunique()),
        "num_fgvc_families": int(fgvc["family_name"].nunique()),
        "num_fgvc_manufacturers": int(fgvc["manufacturer_name"].nunique()),
        "num_faa_rows": int(len(faa)),
        "num_doc8643_rows": int(len(doc)),
        "num_doc8643_manufacturers": int(len(doc_manu)),
        "num_opensky_rows": int(len(opensky)),
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
    }
    write_json(summary, out / "step00_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
