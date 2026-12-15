from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv


def _label_for_bin(series: pd.Series, value: float, edges: list[float]) -> str:
    if len(edges) < 4:
        return "medium"
    if value <= edges[1]:
        return "small"
    if value <= edges[2]:
        return "medium"
    return "large"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--species-col", required=True)
    parser.add_argument("--categorical-cols", default="")
    parser.add_argument("--numeric-cols", default="")
    parser.add_argument("--groundable-cols", default="")
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    species_col = args.species_col
    if species_col not in df.columns:
        raise ValueError(f"species column {species_col} not found in {args.input_csv}")

    cat_cols = [c.strip() for c in args.categorical_cols.split(",") if c.strip()]
    num_cols = [c.strip() for c in args.numeric_cols.split(",") if c.strip()]
    groundable = {normalize_text(c) for c in args.groundable_cols.split(",") if c.strip()}

    rows = []
    for rec in df.to_dict("records"):
        species = str(rec[species_col]).strip()
        if not species:
            continue
        for c in cat_cols:
            if c not in rec or pd.isna(rec[c]):
                continue
            value = str(rec[c]).strip()
            if not value:
                continue
            rows.append({
                "species_name": species,
                "attribute_group_name": c.replace("_", " "),
                "attribute_value_name": value.replace("_", " "),
                "attribute_name": f"{value.replace('_',' ')} {c.replace('_',' ')}",
                "attribute_source": Path(args.input_csv).stem,
                "is_image_groundable": int(normalize_text(c) in groundable),
            })

    for c in num_cols:
        if c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        valid = vals.dropna()
        if valid.empty:
            continue
        edges = list(np.quantile(valid, [0.0, 0.33, 0.66, 1.0]))
        for rec, value in zip(df.to_dict("records"), vals.tolist()):
            species = str(rec[species_col]).strip()
            if not species or pd.isna(value):
                continue
            label = _label_for_bin(valid, float(value), edges)
            rows.append({
                "species_name": species,
                "attribute_group_name": c.replace("_", " "),
                "attribute_value_name": label,
                "attribute_name": f"{label} {c.replace('_',' ')}",
                "attribute_source": Path(args.input_csv).stem,
                "is_image_groundable": int(normalize_text(c) in groundable),
            })

    out_df = pd.DataFrame(rows).drop_duplicates(subset=["species_name", "attribute_name"]).sort_values(["species_name", "attribute_group_name", "attribute_name"])
    write_csv(out_df, args.output_csv)
    print({"num_rows": int(len(out_df)), "output_csv": str(args.output_csv)})


if __name__ == "__main__":
    main()
