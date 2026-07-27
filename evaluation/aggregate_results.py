#!/usr/bin/env python3
"""Aggregate MATI evaluation summaries into a compact CSV leaderboard."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


METRICS = ("rF1", "nF1", "EM", "MiF1", "Parse")


def load_summary(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return summary


def model_name(path: Path, summary: dict[str, Any]) -> str:
    for key in ("model", "model_name", "model_id"):
        value = summary.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if path.parent.name and path.parent.name.lower() not in {"outputs", "results"}:
        return path.parent.name
    return path.stem


def percentage(summary: dict[str, Any], key: str, path: Path) -> float:
    percent = summary.get("percent")
    if isinstance(percent, dict):
        value = percent.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    raw_keys = {
        "rF1": "raw_f1",
        "nF1": "chance_normalized_f1",
        "EM": "set_exact_match",
        "MiF1": "micro_f1",
        "Parse": "parse_success",
    }
    value = summary.get(raw_keys[key])
    if isinstance(value, (int, float)):
        return 100.0 * float(value)
    raise ValueError(f"{path}: missing metric {key}")


def result_row(path: Path) -> dict[str, str | int | float]:
    summary = load_summary(path)
    records = summary.get("records")
    if not isinstance(records, int) or records < 0:
        raise ValueError(f"{path}: missing or invalid records count")

    row: dict[str, str | int | float] = {
        "Model": model_name(path, summary),
        "Records": records,
    }
    for key in METRICS:
        row[key] = percentage(summary, key, path)
    return row


def markdown_table(rows: list[dict[str, str | int | float]]) -> str:
    lines = [
        "| Model | Records | rF1 | nF1 | EM | MiF1 | Parse |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        escaped_name = str(row["Model"]).replace("|", "\\|")
        lines.append(
            f"| {escaped_name} | {row['Records']} | "
            f"{row['rF1']:.2f} | {row['nF1']:.2f} | "
            f"{row['EM']:.2f} | {row['MiF1']:.2f} | "
            f"{row['Parse']:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summaries",
        type=Path,
        nargs="+",
        help="JSON summaries created by evaluation/evaluate.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "outputs" / "leaderboard.csv",
        help="Destination CSV",
    )
    args = parser.parse_args()

    try:
        rows = [result_row(path.resolve()) for path in args.summaries]
        names = [str(row["Model"]) for row in rows]
        if len(names) != len(set(names)):
            raise ValueError(
                "model names must be unique; add a 'model' field to each summary"
            )
        rows.sort(
            key=lambda row: (
                float(row["nF1"]),
                float(row["rF1"]),
                float(row["EM"]),
            ),
            reverse=True,
        )

        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        fields = ["Model", "Records", *METRICS]
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Aggregation failed: {exc}", file=sys.stderr)
        return 1

    print(markdown_table(rows))
    print(f"\nWrote {len(rows)} row(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
