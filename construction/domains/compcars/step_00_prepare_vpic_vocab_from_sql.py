from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, write_csv, write_json


TARGET_TABLES = {
    "Make": ("Id", "Name"),
    "Model": ("Id", "Name"),
    "VehicleType": ("Id", "Name"),
    "FuelType": ("Id", "Name"),
    "DriveType": ("Id", "Name"),
    "Transmission": ("Id", "Name"),
    "BodyStyle": ("Id", "Name"),
    "Manufacturer": ("Id", "Name"),
}

COPY_RE = re.compile(r'^COPY\s+vpic\."?([A-Za-z0-9_]+)"?\s*\((.*?)\)\s+FROM\s+stdin;$')


def _parse_copy(sql_path: Path, table_name: str) -> pd.DataFrame:
    rows = []
    columns = None
    active = False
    with open(sql_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if not active:
                m = COPY_RE.match(line)
                if m and m.group(1) == table_name:
                    columns = [x.strip().strip('"') for x in m.group(2).split(",")]
                    active = True
                continue
            if line == "\\.":
                break
            if columns is None:
                continue
            parts = line.split("\t")
            if len(parts) < len(columns):
                parts.extend([""] * (len(columns) - len(parts)))
            rows.append(dict(zip(columns, parts[: len(columns)])))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vpic-sql", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    sql_path = Path(args.vpic_sql)
    out = ensure_dir(args.output_dir)

    written = []
    for table, wanted in TARGET_TABLES.items():
        try:
            df = _parse_copy(sql_path, table)
        except Exception:
            df = pd.DataFrame()
        if df.empty:
            continue
        cols = [c for c in wanted if c in df.columns]
        if not cols:
            continue
        df = df[cols].copy()
        rename = {"Id": "id", "Name": "name"}
        df = df.rename(columns=rename)
        write_csv(df, out / f"vpic_{table.lower()}_lookup.csv")
        written.append(f"vpic_{table.lower()}_lookup.csv")

    summary = {
        "num_tables_written": len(written),
        "files_written": written,
        "note": "Parser expects PostgreSQL plain dump COPY sections. Empty output is allowed and does not break the main pipeline.",
    }
    write_json(summary, out / "vpic_vocab.summary.json")
    print(summary)


if __name__ == "__main__":
    main()
