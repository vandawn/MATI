from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.io import loadmat

from common_utils import ensure_dir, write_csv, write_json


TYPE_COLS = [
    "model_id",
    "maximum_speed",
    "displacement",
    "door_number",
    "seat_number",
    "type_id",
]


def _flatten_str_array(arr) -> list[str]:
    out = []
    for x in arr.squeeze().tolist():
        if isinstance(x, bytes):
            out.append(x.decode("utf-8", errors="ignore"))
        elif isinstance(x, str):
            out.append(x)
        else:
            try:
                out.append(str(x.squeeze().item()))
            except Exception:
                out.append(str(x))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compcars-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    root = Path(args.compcars_root)
    misc = root / "misc"
    out = ensure_dir(args.output_dir)

    make_model_mat = misc / "make_model_name.mat"
    type_mat = misc / "car_type.mat"
    attr_txt = misc / "attributes.txt"
    required = [make_model_mat, type_mat, attr_txt]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing CompCars misc files: {missing}")

    mm = loadmat(make_model_mat)
    make_names = _flatten_str_array(mm["make_names"])
    model_names = _flatten_str_array(mm["model_names"])
    make_df = pd.DataFrame({"make_id": range(1, len(make_names) + 1), "make_name": make_names})
    model_df = pd.DataFrame({"model_id": range(1, len(model_names) + 1), "model_name": model_names})

    type_m = loadmat(type_mat)
    type_names = _flatten_str_array(type_m["types"])
    type_df = pd.DataFrame({"type_id": range(1, len(type_names) + 1), "type_name": type_names})

    attr_df = pd.read_csv(attr_txt, sep=r"\s+", engine="python")
    if list(attr_df.columns) != TYPE_COLS:
        attr_df.columns = TYPE_COLS[: len(attr_df.columns)]
    attr_df["type_id"] = pd.to_numeric(attr_df["type_id"], errors="coerce").astype("Int64")
    attr_df = attr_df.merge(type_df, on="type_id", how="left")

    write_csv(make_df, out / "compcars_make_lookup.csv")
    write_csv(model_df, out / "compcars_model_lookup.csv")
    write_csv(type_df, out / "compcars_car_type_lookup.csv")
    write_csv(attr_df, out / "compcars_model_attributes.csv")

    summary = {
        "num_makes": int(len(make_df)),
        "num_models": int(len(model_df)),
        "num_car_types": int(len(type_df)),
        "num_model_attribute_rows": int(len(attr_df)),
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
    }
    write_json(summary, out / "compcars_reference_tables.summary.json")
    print(summary)


if __name__ == "__main__":
    main()
