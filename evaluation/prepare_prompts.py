#!/usr/bin/env python3
"""Export privacy-safe MATI inference requests from the public model inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Iterator


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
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
            yield line_number, record


def safe_relative_path(value: Any, sample_id: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{sample_id}: missing image_path")

    normalized = value.strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        path.is_absolute()
        or ".." in path.parts
        or ":" in normalized
        or "://" in normalized
    ):
        raise ValueError(f"{sample_id}: unsafe image_path: {value!r}")
    return path.as_posix()


def image_entries(record: dict[str, Any]) -> list[dict[str, Any]]:
    sample_id = str(record.get("sample_id") or "<missing-sample-id>")
    entries: list[dict[str, Any]] = []

    for role, field in (("support", "support_cases"), ("query", "query_cases")):
        cases = record.get(field, [])
        if not isinstance(cases, list):
            raise ValueError(f"{sample_id}: {field} must be a list")
        for case in cases:
            if not isinstance(case, dict):
                raise ValueError(f"{sample_id}: malformed case in {field}")
            image = case.get("image")
            if not isinstance(image, dict) or not image.get("image_path"):
                continue
            entries.append(
                {
                    "role": role,
                    "case_index": case.get("case_index"),
                    "entity_name": case.get("entity_name"),
                    "image_path": safe_relative_path(
                        image.get("image_path"), sample_id
                    ),
                    "bbox": image.get("bbox"),
                }
            )
    return entries


def resolve_image(
    relative_path: str,
    image_root: Path,
    sample_id: str,
) -> Path:
    parts = PurePosixPath(relative_path).parts
    if parts and parts[0].lower() == "image":
        parts = parts[1:]
    candidate = image_root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(image_root)
    except ValueError as exc:
        raise ValueError(
            f"{sample_id}: image escapes the configured image root"
        ) from exc
    return candidate


def export_requests(
    input_path: Path,
    output_path: Path,
    image_root: Path | None,
    limit: int | None,
) -> tuple[int, int]:
    if input_path == output_path:
        raise ValueError("input and output paths must be different")

    checked_root = image_root.resolve() if image_root is not None else None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record_count = 0
    image_count = 0

    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for line_number, record in read_jsonl(input_path):
            if limit is not None and record_count >= limit:
                break

            sample_id = record.get("sample_id")
            prompt = record.get("prompt")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(
                    f"{input_path}:{line_number}: missing sample_id"
                )
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{sample_id}: missing model-ready prompt")

            images = image_entries(record)
            if checked_root is not None:
                missing = [
                    entry["image_path"]
                    for entry in images
                    if not resolve_image(
                        entry["image_path"], checked_root, sample_id
                    ).is_file()
                ]
                if missing:
                    preview = ", ".join(missing[:3])
                    raise ValueError(
                        f"{sample_id}: missing local image(s): {preview}"
                    )

            request = {
                "sample_id": sample_id,
                "prompt": prompt,
                "images": images,
                "prediction_schema": record.get("prediction_schema"),
            }
            output.write(json.dumps(request, ensure_ascii=False) + "\n")
            record_count += 1
            image_count += len(images)

    return record_count, image_count


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "MATI-1K" / "model_inputs.jsonl",
        help="Public MATI model-input JSONL",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "outputs" / "mati1k_requests.jsonl",
        help="Destination JSONL for model requests",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        help=(
            "Optional local root corresponding to the records' image/ prefix; "
            "when supplied, every referenced image must exist"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optionally export only the first N records",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")

    try:
        records, images = export_requests(
            input_path=args.input.resolve(),
            output_path=args.output.resolve(),
            image_root=args.image_root,
            limit=args.limit,
        )
    except (OSError, ValueError) as exc:
        print(f"Prompt export failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Exported {records} request(s) with {images} image reference(s) "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
