from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, write_csv, write_json

STATUS_PRIORITY = {"accepted": 0, "synonym": 1, "unchecked": 2}


def _priority(x: str) -> int:
    return STATUS_PRIORITY.get(str(x).strip().lower(), 9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wfo-root", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    wfo_root = Path(args.wfo_root)
    classification = wfo_root / "classification.csv"
    if not classification.exists():
        raise FileNotFoundError(f"Missing WFO file: {classification}")

    needed = [
        "taxonID",
        "scientificName",
        "taxonRank",
        "family",
        "genus",
        "taxonomicStatus",
        "acceptedNameUsageID",
    ]

    rows = []
    bad_rows = 0
    with open(classification, "r", encoding="latin1", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quotechar='"')
        header = next(reader)
        col_idx = {name: header.index(name) for name in needed}
        max_idx = max(col_idx.values())
        for row in reader:
            if len(row) <= max_idx:
                bad_rows += 1
                continue
            rec = {k: row[v].strip() for k, v in col_idx.items()}
            if rec["taxonRank"].strip().lower() != "species":
                continue
            rec["scientific_name_norm"] = normalize_text(rec["scientificName"])
            rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No species-level rows extracted from WFO classification.csv")

    lookup = df.set_index("taxonID").to_dict("index")
    resolved_scientific = []
    resolved_family = []
    resolved_genus = []
    for rec in df.to_dict("records"):
        acc_id = str(rec.get("acceptedNameUsageID", "")).strip()
        if rec.get("taxonomicStatus", "").strip().lower() == "synonym" and acc_id and acc_id in lookup:
            acc = lookup[acc_id]
            resolved_scientific.append(acc.get("scientificName", rec["scientificName"]))
            resolved_family.append(acc.get("family", rec.get("family", "")))
            resolved_genus.append(acc.get("genus", rec.get("genus", "")))
        else:
            resolved_scientific.append(rec["scientificName"])
            resolved_family.append(rec.get("family", ""))
            resolved_genus.append(rec.get("genus", ""))
    df["resolved_scientific_name"] = resolved_scientific
    df["resolved_scientific_name_norm"] = [normalize_text(x) for x in resolved_scientific]
    df["resolved_family_name"] = resolved_family
    df["resolved_genus_name"] = resolved_genus
    df = df.rename(columns={
        "taxonID": "taxon_id",
        "scientificName": "scientific_name",
        "taxonRank": "taxon_rank",
        "family": "family_name",
        "genus": "genus_name",
        "taxonomicStatus": "taxonomic_status",
        "acceptedNameUsageID": "accepted_name_usage_id",
    })

    df["status_priority"] = df["taxonomic_status"].apply(_priority)
    df = df.sort_values(["scientific_name_norm", "status_priority", "taxon_id"]).drop_duplicates(subset=["scientific_name_norm"], keep="first")
    df = df.drop(columns=["status_priority"]).reset_index(drop=True)

    out_path = Path(args.output_csv)
    ensure_dir(out_path.parent)
    write_csv(df, out_path)
    summary = {
        "rows": int(len(df)),
        "bad_rows_skipped": int(bad_rows),
        "accepted_rows": int((df["taxonomic_status"].str.lower() == "accepted").sum()),
        "synonym_rows": int((df["taxonomic_status"].str.lower() == "synonym").sum()),
        "unchecked_rows": int((df["taxonomic_status"].str.lower() == "unchecked").sum()),
        "output_csv": str(out_path),
    }
    write_json(summary, out_path.with_suffix(".summary.json"))
    print(summary)


if __name__ == "__main__":
    main()
