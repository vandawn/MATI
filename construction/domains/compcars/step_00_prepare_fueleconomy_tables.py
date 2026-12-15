from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json


BODY_TOKEN_DROP = {
    "sedan", "hatchback", "wagon", "estate", "coupe", "convertible", "cabriolet",
    "roadster", "sportsback", "sportback", "suv", "crossover", "mpv", "minibus",
    "pickup", "van", "awd", "fwd", "rwd", "4wd", "2wd", "4matic", "quattro",
}


def _clean_base_model(make: str, model: str, basemodel: str) -> str:
    candidates = [str(basemodel or "").strip(), str(model or "").strip()]
    make_norm = normalize_text(make)
    best = ""
    for cand in candidates:
        c = cand
        c_norm = normalize_text(c)
        if not c_norm:
            continue
        if c_norm.startswith(make_norm + " "):
            c_norm = c_norm[len(make_norm) + 1 :]
        toks = [t for t in c_norm.split() if t not in BODY_TOKEN_DROP and not t.isdigit()]
        if toks:
            best = " ".join(toks)
            break
    return best or normalize_text(model)


def _bucket_displacement(x) -> str:
    try:
        v = float(x)
    except Exception:
        return ""
    if v < 1.6:
        return "small displacement engine"
    if v < 2.5:
        return "mid displacement engine"
    if v < 4.0:
        return "large displacement engine"
    return "very large displacement engine"


def _bucket_cylinders(x) -> str:
    try:
        v = int(float(x))
    except Exception:
        return ""
    return f"{v} cylinder engine"


def _simplify_transmission(x: str) -> str:
    s = normalize_text(x)
    if not s:
        return ""
    if "manual" in s:
        return "manual transmission"
    if "continuously variable" in s or "cvt" in s:
        return "continuously variable transmission"
    if "automated manual" in s:
        return "automated manual transmission"
    if "automatic" in s:
        return "automatic transmission"
    return s + " transmission"


def _abstract_vclass(x: str) -> str:
    s = normalize_text(x)
    if not s:
        return ""
    if "two seater" in s or "special purpose" in s:
        return "specialty passenger footprint"
    if "subcompact" in s or "compact" in s:
        return "compact passenger footprint"
    if "midsize" in s:
        return "midsize passenger footprint"
    if "large car" in s or "full size" in s:
        return "large passenger footprint"
    if "sport utility" in s or "suv" in s or "small sport utility" in s or "standard sport utility" in s:
        return "utility body footprint"
    if "station wagon" in s or "wagon" in s:
        return "long roof footprint"
    if "pickup" in s or "truck" in s:
        return "truck utility footprint"
    if "van" in s or "minivan" in s:
        return "van cabin footprint"
    return s


def _normalize_drive(x: str) -> str:
    s = normalize_text(x)
    if not s:
        return ""
    if "rear wheel" in s:
        return "rear wheel drive"
    if "front wheel" in s:
        return "front wheel drive"
    if "4 wheel" in s or "all wheel" in s:
        return "all wheel drive"
    return s


def _normalize_fuel(x: str) -> str:
    s = normalize_text(x)
    if not s:
        return ""
    if "gasoline" in s or s == "regular" or s == "premium":
        return "gasoline fuel"
    if "diesel" in s:
        return "diesel fuel"
    if "electric" in s:
        return "electric propulsion"
    if "hybrid" in s:
        return "hybrid propulsion"
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicles-csv", required=True)
    parser.add_argument("--emissions-csv", default="")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    vehicles = pd.read_csv(args.vehicles_csv, low_memory=False)
    out = ensure_dir(args.output_dir)

    keep_cols = [
        "id", "make", "model", "baseModel", "year", "VClass", "cylinders", "displ",
        "drive", "trany", "fuelType", "fuelType1", "atvType", "engId", "mfrCode",
        "co2TailpipeGpm", "city08", "highway08", "comb08", "ghgScore", "fuelCost08",
    ]
    for c in keep_cols:
        if c not in vehicles.columns:
            vehicles[c] = ""
    df = vehicles[keep_cols].copy()
    df["make_name_norm"] = df["make"].astype(str).apply(normalize_text)
    df["model_name_norm"] = df["model"].astype(str).apply(normalize_text)
    df["basemodel_norm"] = df["baseModel"].astype(str).apply(normalize_text)
    df["model_core_norm"] = [
        _clean_base_model(mk, md, bm) for mk, md, bm in zip(df["make"], df["model"], df["baseModel"])
    ]
    df["transmission_family"] = df["trany"].astype(str).apply(_simplify_transmission)
    df["drive_norm"] = df["drive"].astype(str).apply(_normalize_drive)
    df["fuel_norm"] = df["fuelType1"].fillna(df["fuelType"]).astype(str).apply(_normalize_fuel)
    df["displacement_bucket"] = df["displ"].apply(_bucket_displacement)
    df["cylinder_bucket"] = df["cylinders"].apply(_bucket_cylinders)
    df["vclass_abstract"] = df["VClass"].astype(str).apply(_abstract_vclass)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    emissions_summary = pd.DataFrame()
    if args.emissions_csv and Path(args.emissions_csv).exists():
        em = pd.read_csv(args.emissions_csv, low_memory=False)
        if not em.empty:
            grp = em.groupby("id", as_index=False).agg(
                salesArea_list=("salesArea", lambda s: ";".join(sorted({str(x) for x in s.dropna()}))),
                stdText_list=("stdText", lambda s: ";".join(sorted({str(x) for x in s.dropna()}))),
                mean_emission_score=("score", "mean"),
                mean_smartway_score=("smartwayScore", "mean"),
            )
            grp["id"] = pd.to_numeric(grp["id"], errors="coerce").astype("Int64")
            emissions_summary = grp
            df = df.merge(grp, on="id", how="left")

    write_csv(df, out / "fueleconomy_vehicle_norm.csv")
    if not emissions_summary.empty:
        write_csv(emissions_summary, out / "fueleconomy_emissions_summary.csv")

    summary = {
        "num_vehicle_rows": int(len(df)),
        "num_unique_make_year": int(df[["make_name_norm", "year"]].drop_duplicates().shape[0]),
        "num_unique_make_model_year": int(df[["make_name_norm", "model_core_norm", "year"]].drop_duplicates().shape[0]),
        "has_emissions_summary": bool(not emissions_summary.empty),
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
    }
    write_json(summary, out / "fueleconomy_tables.summary.json")
    print(summary)


if __name__ == "__main__":
    main()
