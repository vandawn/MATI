#!/usr/bin/env python3
"""Collect evaluate.py summaries into one Table 2-style CSV and print a Markdown table.

Columns: rF1, nF1, EM, MiF1, Parse, rHA, nHA, rRI, nRI, rTR, nTR, in percent. The CSV has four decimals and the
printed Markdown table one decimal, both rounded half-up from the exact value. Rows keep the order given on the
command line.

    python evaluation/aggregate_results.py outputs/*/metrics.json --output outputs/leaderboard.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mati_eval import TABLE2_COLUMNS  # noqa: E402


def load(path: Path) -> dict:
    s = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(s, dict) or "percent_4dp" not in s:
        raise ValueError(f"{path}: not an evaluate.py summary")
    return s


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summaries", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, default=root / "outputs" / "leaderboard.csv")
    args = ap.parse_args()
    try:
        rows, short = [], []
        for p in args.summaries:
            s = load(p)
            rows.append({"Model": s["model"], "Records": s["records"],
                         **{c: s["percent_4dp"][c] for c in TABLE2_COLUMNS}})
            short.append(s["percent_1dp"])
        names = [r["Model"] for r in rows]
        if len(names) != len(set(names)):
            raise ValueError("model names must be unique; pass --model to evaluate.py")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["Model", "Records", *TABLE2_COLUMNS])
            w.writeheader()
            w.writerows(rows)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Aggregation failed: {exc}", file=sys.stderr)
        return 1
    print("| Model | N | " + " | ".join(TABLE2_COLUMNS) + " |")
    print("|:--|--:|" + "--:|" * len(TABLE2_COLUMNS))
    for r, one in zip(rows, short):
        print(f"| {str(r['Model']).replace('|', '/')} | {r['Records']} | "
              + " | ".join(one[c] for c in TABLE2_COLUMNS) + " |")
    print(f"\nWrote {len(rows)} row(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
