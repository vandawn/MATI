#!/usr/bin/env python3
"""Validate the minimal public MATI-1K package."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


EXPECTED_RECORDS = 1_000
EXPECTED_IMAGE_REFERENCES = 2_348
EXPECTED_UNIQUE_IMAGES = 2_320
EXPECTED_DOMAINS = {
    "aircraft": 27,
    "butterfly": 39,
    "cars1000": 200,
    "compcars": 160,
    "cub": 99,
    "dog": 34,
    "fashion": 26,
    "fish": 48,
    "leafsnap": 94,
    "nabirds": 151,
    "plantnet300k": 122,
}

PRIVATE_PATTERNS = {
    "POSIX absolute user or project path": re.compile(
        r"(?:^|[\s\"'=])/(?:home|Users|mnt|scratch|private|var|opt|srv|data)/",
        re.IGNORECASE,
    ),
    "Windows absolute path": re.compile(r"[A-Za-z]:[\\/]"),
    "email address": re.compile(
        r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE
    ),
    "credential-like text": re.compile(
        r"(?:api[_-]?key|access[_-]?token|client[_-]?secret|password"
        r"|hf_[A-Za-z0-9]{12,})",
        re.IGNORECASE,
    ),
}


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


def iter_strings(value: Any, location: str) -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield location, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from iter_strings(item, f"{location}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from iter_strings(item, f"{location}.{key}")


def validate(data_dir: Path) -> tuple[list[str], dict[str, Any]]:
    input_path = data_dir / "model_inputs.jsonl"
    label_path = data_dir / "labels.jsonl"
    errors: list[str] = []

    for path in (input_path, label_path):
        if not path.is_file():
            errors.append(f"missing required file: {path}")
    if errors:
        return errors, {}

    inputs = read_jsonl(input_path)
    labels = read_jsonl(label_path)
    input_ids: set[str] = set()
    label_by_id: dict[str, dict[str, Any]] = {}
    domain_counts: Counter[str] = Counter()
    image_paths: list[str] = []

    if len(inputs) != EXPECTED_RECORDS:
        errors.append(f"expected {EXPECTED_RECORDS} inputs, found {len(inputs)}")
    if len(labels) != EXPECTED_RECORDS:
        errors.append(f"expected {EXPECTED_RECORDS} labels, found {len(labels)}")

    for index, label in enumerate(labels, start=1):
        sample_id = label.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            errors.append(f"labels:{index}: missing sample_id")
            continue
        if sample_id in label_by_id:
            errors.append(f"labels:{index}: duplicate sample_id {sample_id!r}")
        label_by_id[sample_id] = label

    for index, record in enumerate(inputs, start=1):
        sample_id = record.get("sample_id")
        location = f"model_inputs:{index}"
        if not isinstance(sample_id, str) or not sample_id:
            errors.append(f"{location}: missing sample_id")
            continue
        if sample_id in input_ids:
            errors.append(f"{location}: duplicate sample_id {sample_id!r}")
        input_ids.add(sample_id)

        if record.get("stage") != "combined":
            errors.append(f"{location}: expected stage='combined'")
        if record.get("schema_version") != "MATI_SCHEMA_V1":
            errors.append(f"{location}: unexpected schema_version")

        domain = record.get("source_domain")
        if isinstance(domain, str):
            domain_counts[domain] += 1
        else:
            errors.append(f"{location}: missing source_domain")

        label = label_by_id.get(sample_id)
        if label is None:
            errors.append(f"{location}: no matching label record")
        else:
            candidates = record.get("candidate_hypotheses", [])
            candidate_labels = {
                candidate.get("option_label")
                for candidate in candidates
                if isinstance(candidate, dict)
            }
            for gold_label in label.get("gold_option_labels", []):
                if gold_label not in candidate_labels:
                    errors.append(
                        f"{location}: gold label {gold_label!r} is absent "
                        "from candidate_hypotheses"
                    )
            if label.get("candidate_count") != len(candidates):
                errors.append(f"{location}: candidate_count mismatch")

        cases = [
            *record.get("support_cases", []),
            *record.get("query_cases", []),
        ]
        for case_index, case in enumerate(cases):
            image_path = (
                case.get("image", {}).get("image_path")
                if isinstance(case, dict)
                else None
            )
            if not isinstance(image_path, str):
                errors.append(f"{location}: case {case_index} has no image_path")
                continue
            image_paths.append(image_path)
            normalized = Path(image_path)
            if (
                normalized.is_absolute()
                or ".." in normalized.parts
                or "\\" in image_path
                or not image_path.startswith("image/")
            ):
                errors.append(
                    f"{location}: unsafe or non-relative image path {image_path!r}"
                )

        for string_location, value in iter_strings(record, location):
            for description, pattern in PRIVATE_PATTERNS.items():
                if pattern.search(value):
                    errors.append(
                        f"{string_location}: detected {description}: "
                        f"{value[:160]!r}"
                    )
        if label is not None:
            for string_location, value in iter_strings(label, f"labels:{index}"):
                for description, pattern in PRIVATE_PATTERNS.items():
                    if pattern.search(value):
                        errors.append(
                            f"{string_location}: detected {description}: "
                            f"{value[:160]!r}"
                        )

    orphan_labels = set(label_by_id) - input_ids
    if orphan_labels:
        errors.append(f"found {len(orphan_labels)} labels without model inputs")
    if dict(domain_counts) != EXPECTED_DOMAINS:
        errors.append(
            f"domain distribution mismatch: {dict(sorted(domain_counts.items()))}"
        )
    if len(image_paths) != EXPECTED_IMAGE_REFERENCES:
        errors.append(
            f"expected {EXPECTED_IMAGE_REFERENCES} image references, "
            f"found {len(image_paths)}"
        )
    unique_image_count = len(set(image_paths))
    if unique_image_count != EXPECTED_UNIQUE_IMAGES:
        errors.append(
            f"expected {EXPECTED_UNIQUE_IMAGES} unique image paths, "
            f"found {unique_image_count}"
        )

    summary = {
        "model_input_records": len(inputs),
        "label_records": len(labels),
        "matched_sample_ids": len(input_ids & set(label_by_id)),
        "image_references": len(image_paths),
        "unique_image_paths": unique_image_count,
        "domain_counts": dict(sorted(domain_counts.items())),
    }
    return errors, summary


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "MATI-1K",
        help="Directory containing model_inputs.jsonl and labels.jsonl",
    )
    args = parser.parse_args()

    try:
        errors, summary = validate(args.data_dir.resolve())
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1

    if errors:
        print(f"Validation failed with {len(errors)} error(s):", file=sys.stderr)
        for error in errors[:50]:
            print(f"- {error}", file=sys.stderr)
        if len(errors) > 50:
            print(f"- ... and {len(errors) - 50} more", file=sys.stderr)
        return 1

    print("MATI-1K validation passed.")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
