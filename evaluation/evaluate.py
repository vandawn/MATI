#!/usr/bin/env python3
"""Evaluate MATI combined-task predictions against the public labels."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def as_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def extract_prediction(record: dict[str, Any]) -> tuple[set[str], bool]:
    containers: list[dict[str, Any]] = [record]
    for key in ("parsed_json", "prediction"):
        nested = as_object(record.get(key))
        if nested is not None:
            containers.append(nested)

    for container in containers:
        for key in ("selected_option_labels", "pred_option_labels"):
            value = container.get(key)
            if isinstance(value, list) and all(
                isinstance(label, str) for label in value
            ):
                labels = {label.strip() for label in value if label.strip()}
                return labels, True
    return set(), False


def safe_f1(true_positive: int, predicted: int, gold: int) -> float:
    denominator = predicted + gold
    if denominator == 0:
        return 1.0
    return 2.0 * true_positive / denominator


def chance_normalized_f1(
    raw_f1: float, candidate_count: int, predicted_count: int, gold_count: int
) -> float:
    if predicted_count + gold_count == 0:
        return 1.0
    chance_f1 = (
        2.0 * predicted_count * gold_count
        / (candidate_count * (predicted_count + gold_count))
    )
    if math.isclose(chance_f1, 1.0):
        return 1.0 if math.isclose(raw_f1, 1.0) else 0.0
    return (raw_f1 - chance_f1) / (1.0 - chance_f1)


def evaluate(
    labels: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    prediction_by_id: dict[str, dict[str, Any]] = {}
    duplicate_predictions: list[str] = []

    for record in predictions:
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("every prediction record must contain sample_id")
        if sample_id in prediction_by_id:
            duplicate_predictions.append(sample_id)
        prediction_by_id[sample_id] = record

    if duplicate_predictions:
        unique_duplicates = sorted(set(duplicate_predictions))
        raise ValueError(
            "duplicate prediction sample_id values: "
            + ", ".join(unique_duplicates[:10])
        )

    label_ids = {
        label["sample_id"]
        for label in labels
        if isinstance(label.get("sample_id"), str)
    }
    unknown_prediction_ids = set(prediction_by_id) - label_ids

    macro_raw_f1 = 0.0
    macro_normalized_f1 = 0.0
    exact_matches = 0
    parse_successes = 0
    missing_predictions = 0
    total_true_positive = 0
    total_false_positive = 0
    total_false_negative = 0

    for label in labels:
        sample_id = label.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("every label record must contain sample_id")

        prediction_record = prediction_by_id.get(sample_id)
        if prediction_record is None:
            predicted: set[str] = set()
            parsed = False
            missing_predictions += 1
        else:
            predicted, parsed = extract_prediction(prediction_record)

        gold = {
            option.strip()
            for option in label.get("gold_option_labels", [])
            if isinstance(option, str) and option.strip()
        }
        candidate_count = label.get("candidate_count")
        if not isinstance(candidate_count, int) or candidate_count <= 0:
            raise ValueError(f"{sample_id}: invalid candidate_count")

        true_positive = len(predicted & gold)
        false_positive = len(predicted - gold)
        false_negative = len(gold - predicted)
        raw_f1 = safe_f1(true_positive, len(predicted), len(gold))
        normalized_f1 = chance_normalized_f1(
            raw_f1,
            candidate_count,
            len(predicted),
            len(gold),
        )

        macro_raw_f1 += raw_f1
        macro_normalized_f1 += normalized_f1
        exact_matches += int(predicted == gold)
        parse_successes += int(parsed)
        total_true_positive += true_positive
        total_false_positive += false_positive
        total_false_negative += false_negative

    total = len(labels)
    if total == 0:
        raise ValueError("labels file contains no records")

    micro_denominator = (
        2 * total_true_positive + total_false_positive + total_false_negative
    )
    micro_f1 = (
        2 * total_true_positive / micro_denominator
        if micro_denominator
        else 1.0
    )

    metrics = {
        "records": total,
        "prediction_records": len(predictions),
        "missing_predictions": missing_predictions,
        "unknown_prediction_ids": len(unknown_prediction_ids),
        "raw_f1": macro_raw_f1 / total,
        "chance_normalized_f1": macro_normalized_f1 / total,
        "set_exact_match": exact_matches / total,
        "micro_f1": micro_f1,
        "parse_success": parse_successes / total,
    }
    metrics["percent"] = {
        "rF1": 100.0 * metrics["raw_f1"],
        "nF1": 100.0 * metrics["chance_normalized_f1"],
        "EM": 100.0 * metrics["set_exact_match"],
        "MiF1": 100.0 * metrics["micro_f1"],
        "Parse": 100.0 * metrics["parse_success"],
    }
    return metrics


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        type=Path,
        default=project_root / "data" / "MATI-1K" / "labels.jsonl",
        help="MATI label JSONL",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction JSONL keyed by sample_id",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the JSON summary",
    )
    args = parser.parse_args()

    try:
        labels = read_jsonl(args.labels.resolve())
        predictions = read_jsonl(args.predictions.resolve())
        metrics = evaluate(labels, predictions)
    except (OSError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    output = json.dumps(metrics, indent=2, sort_keys=True)
    print(output)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
