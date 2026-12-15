from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_species_name, normalize_text, write_csv, write_json

FISHVISTA_SPLITS = [
    ("classification_train.csv", "train"),
    ("classification_val.csv", "val"),
    ("classification_test.csv", "test"),
]
IDENTIFICATION_FILES = [
    ("identification_train.csv", "train"),
    ("identification_val.csv", "val"),
    ("identification_test_insp.csv", "test_insp"),
    ("identification_test_lvsp.csv", "test_lvsp"),
    ("identification_test_manual_annot.csv", "test_manual"),
]
KNOWN_VISUAL_TRAITS = ["adipose_fin", "pelvic_fin", "barbel", "multiple_dorsal_fin"]


def _read_csv_loose(path):
    for enc in ["utf-8", "utf-8-sig", "latin1", "cp1252"]:
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, low_memory=False)
        except Exception:
            pass
    return pd.read_csv(path, dtype=str, low_memory=False)


def _read_tsv_loose(path, usecols=None):
    for enc in ["utf-8", "utf-8-sig", "latin1", "cp1252"]:
        try:
            return pd.read_csv(path, sep="\t", dtype=str, encoding=enc, usecols=usecols, low_memory=False)
        except Exception:
            pass
    return pd.read_csv(path, sep="\t", dtype=str, usecols=usecols, low_memory=False)


def _clean_string_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().replace({"nan": "", "None": "", "NULL": ""})


def _standardize_fishvista_df(df: pd.DataFrame, split_name: str, task_name: str) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns}).copy()
    file_col = next((c for c in ["file_name", "filename", "image", "image_name", "file"] if c in df.columns), None)
    species_col = next((c for c in ["standardized_species", "species", "scientific_name"] if c in df.columns), None)
    family_col = "family" if "family" in df.columns else None
    if file_col is None or species_col is None:
        raise ValueError(f"Unexpected Fish-Vista columns: {list(df.columns)}")
    out = pd.DataFrame()
    out["file_name"] = _clean_string_series(df[file_col])
    out["standardized_species"] = _clean_string_series(df[species_col])
    out["species_norm"] = out["standardized_species"].map(normalize_species_name)
    out["family"] = _clean_string_series(df[family_col]) if family_col else ""
    out["family_norm"] = out["family"].map(normalize_text)
    for c in ["source", "owner", "original_url", "license"]:
        out[c] = _clean_string_series(df[c]) if c in df.columns else ""
    out["original_split"] = split_name
    out["task_name"] = task_name
    for trait in KNOWN_VISUAL_TRAITS:
        out[trait] = pd.to_numeric(df[trait], errors="coerce") if trait in df.columns else pd.NA
    out = out[(out["file_name"] != "") & (out["species_norm"] != "")].copy()
    return out


def _norm_image_key(x) -> str:
    s = str(x or "").strip().strip('"').replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    return s.lstrip("./")


def _build_image_index(fishvista_root: Path):
    """Index images by basename and by Fish-Vista relative paths.

    Fish-Vista CSVs may store file names as either `foo.jpg`,
    `chunk_1/foo.jpg`, or `Images/chunk_1/foo.jpg`. The old code only
    indexed `p.name`, so rows with `Images/chunk_x/...` did not match.
    """
    images_root = fishvista_root / "Images"
    idx = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        for p in images_root.rglob(ext):
            keys = {
                p.name,
                p.name.lower(),
                _norm_image_key(p.relative_to(images_root).as_posix()),
                _norm_image_key((Path("Images") / p.relative_to(images_root)).as_posix()),
                _norm_image_key(p.relative_to(fishvista_root).as_posix()),
            }
            for k in keys:
                idx.setdefault(k, str(p))
    return idx


def _resolve_image_path(file_name, fishvista_root: Path, image_index: dict) -> str:
    key = _norm_image_key(file_name)
    if not key or key.lower() in {"nan", "none", "null"}:
        return ""
    direct_candidates = [fishvista_root / key, fishvista_root / "Images" / key]
    for cand in direct_candidates:
        if cand.exists():
            return str(cand)
    return image_index.get(key, image_index.get(key.lower(), image_index.get(Path(key).name, "")))


def _load_fishtraits_xls(xls_path: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(xls_path)
    best = None
    best_score = -1
    for sheet in xls.sheet_names:
        try:
            head = pd.read_excel(xls_path, sheet_name=sheet, nrows=5)
        except Exception:
            continue
        cols = {str(c).strip().upper(): c for c in head.columns}
        score = sum(k in cols for k in ["GENUS", "SPECIES", "FAMILY"])
        if score > best_score:
            best_score = score
            best = sheet
    if best is None:
        raise ValueError(f"Could not infer FishTraits sheet from {xls_path}")
    df = pd.read_excel(xls_path, sheet_name=best, dtype=object)
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "GENUS" not in df.columns or "SPECIES" not in df.columns:
        raise ValueError(f"FishTraits sheet {best} lacks GENUS/SPECIES")
    df["GENUS"] = df["GENUS"].astype(str).str.strip()
    df["SPECIES"] = df["SPECIES"].astype(str).str.strip()
    df["species_full"] = (df["GENUS"] + " " + df["SPECIES"]).str.strip()
    df["species_norm"] = df["species_full"].map(normalize_species_name)
    df["family_norm"] = df["FAMILY"].map(normalize_text) if "FAMILY" in df.columns else ""
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fishvista-root", required=True)
    parser.add_argument("--fishbase-root", required=True)
    parser.add_argument("--fishtraits-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    fishvista_root = Path(args.fishvista_root)
    fishbase_root = Path(args.fishbase_root)
    fishtraits_root = Path(args.fishtraits_root)
    out = ensure_dir(args.output_dir)

    image_index = _build_image_index(fishvista_root)

    cls_parts = []
    for fname, split_name in FISHVISTA_SPLITS:
        cls_parts.append(_standardize_fishvista_df(_read_csv_loose(fishvista_root / fname), split_name, "classification"))
    cls = pd.concat(cls_parts, ignore_index=True).drop_duplicates(subset=["file_name", "task_name"])

    id_parts = []
    for fname, split_name in IDENTIFICATION_FILES:
        p = fishvista_root / fname
        if p.exists():
            id_parts.append(_standardize_fishvista_df(_read_csv_loose(p), split_name, "identification"))
    ident = pd.concat(id_parts, ignore_index=True).drop_duplicates(subset=["file_name", "task_name"]) if id_parts else pd.DataFrame(columns=cls.columns)

    for df in [cls, ident]:
        df["image_path"] = df["file_name"].map(lambda x: _resolve_image_path(x, fishvista_root, image_index)).fillna("")

    occ_path = fishbase_root / "occurrence.txt"
    if not occ_path.exists():
        cand = list(fishbase_root.glob("occurrence*.txt"))
        if not cand:
            raise FileNotFoundError(f"Could not find occurrence.txt under {fishbase_root}")
        occ_path = cand[0]
    tax = _read_tsv_loose(occ_path, usecols=["scientificName", "class", "order", "family", "genus"])
    tax = tax.rename(columns={"scientificName": "scientific_name", "class": "class_name", "order": "order_name", "family": "family_name", "genus": "genus_name"})
    for c in ["scientific_name", "class_name", "order_name", "family_name", "genus_name"]:
        tax[c] = tax[c].fillna("").astype(str).str.strip()
    tax["species_norm"] = tax["scientific_name"].map(normalize_species_name)
    tax["class_norm"] = tax["class_name"].map(normalize_text)
    tax["order_norm"] = tax["order_name"].map(normalize_text)
    tax["family_norm"] = tax["family_name"].map(normalize_text)
    tax["genus_norm"] = tax["genus_name"].map(normalize_text)
    tax = tax[tax["species_norm"] != ""].sort_values(["species_norm", "genus_name", "family_name"]).drop_duplicates(subset=["species_norm"], keep="first")

    xls_candidates = list(fishtraits_root.glob("*.xls")) + list(fishtraits_root.glob("*.xlsx"))
    if not xls_candidates:
        raise FileNotFoundError(f"Could not find FishTraits xls/xlsx file under {fishtraits_root}")
    ft = _load_fishtraits_xls(xls_candidates[0])
    preferred_trait_cols = [
        "BENTHIC", "SURWCOL", "ALGPHYTO", "MACVASCU", "DETRITUS", "INVLVFSH", "FSHCRCRB", "EGGS", "BLOOD",
        "MAXTL", "MATUAGE", "LONGEVITY", "FECUNDITY", "SERIAL", "NATIVE",
        "TOLTEMP", "TOLDO", "TOLPH", "TURBIDITY", "VEGETATION", "CURRENT", "SUBSTRATE",
    ]
    actual_trait_cols = [c for c in preferred_trait_cols if c in ft.columns]
    base_cols = [c for c in ["SID", "GENUS", "SPECIES", "FAMILY", "COMMONNAME", "species_full", "species_norm", "family_norm"] if c in ft.columns]
    ft_keep = ft[base_cols + actual_trait_cols].copy()

    vista_species = set(cls["species_norm"].unique()) | set(ident["species_norm"].unique())
    summary = {
        "fishvista_images_total": int(len(set(cls["file_name"]).union(set(ident["file_name"])))),
        "fishvista_classification_rows": int(len(cls)),
        "fishvista_identification_rows": int(len(ident)),
        "fishvista_species": int(len(vista_species)),
        "fishbase_species_crosswalk_rows": int(len(tax)),
        "fishbase_exact_species_overlap": int(tax["species_norm"].isin(vista_species).sum()),
        "fishtraits_rows": int(len(ft_keep)),
        "fishtraits_exact_species_overlap": int(ft_keep["species_norm"].isin(vista_species).sum()),
        "known_visual_traits": KNOWN_VISUAL_TRAITS,
    }

    write_csv(cls, out / "fishvista_classification_all.csv")
    write_csv(ident, out / "fishvista_identification_all.csv")
    write_csv(tax[["scientific_name", "species_norm", "genus_name", "family_name", "order_name", "class_name", "genus_norm", "family_norm", "order_norm", "class_norm"]], out / "fishbase_taxonomy_crosswalk.csv")
    write_csv(ft_keep, out / "fishtraits_clean.csv")
    summary["files_written"] = sorted([p.name for p in out.glob("*.csv")])
    write_json(summary, out / "step00_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
