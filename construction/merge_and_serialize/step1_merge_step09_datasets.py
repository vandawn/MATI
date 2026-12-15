#!/usr/bin/env python3
"""Merge step09 task JSONL files from multiple processed domain datasets.

Scans a processed root like:
    $MATI_ROOT/data/processed/*/step09_tasks/

For every dataset directory that contains step09_tasks, this script finds the
non-text-only files for the following four targets and concatenates them into
one unified dataset per target:
    - combined
    - stage_a
    - stage_b
    - stage_c

Supported input naming variants include (among others):
    combined_hypothesis_tasks.jsonl
    stage_a_hypothesis_tasks.jsonl
    stage_a_samples.jsonl
    stage_b_hypothesis_tasks.jsonl
    stage_b_samples.jsonl
    stage_c_hypothesis_tasks.jsonl
    stage_c_samples.jsonl

The merged outputs are written to:
    $MATI_ROOT/data/final_dataset/
by default.

Each merged record preserves the original payload and adds merge metadata fields
prefixed with "_merge_" so the source dataset remains traceable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
import os
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable

TARGETS: Tuple[str, ...] = ("combined", "stage_a", "stage_b", "stage_c")

KNOWN_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "combined": (
        "combined_hypothesis_tasks.jsonl",
    ),
    "stage_a": (
        "stage_a_hypothesis_tasks.jsonl",
        "stage_a_samples.jsonl",
    ),
    "stage_b": (
        "stage_b_hypothesis_tasks.jsonl",
        "stage_b_samples.jsonl",
    ),
    "stage_c": (
        "stage_c_hypothesis_tasks.jsonl",
        "stage_c_samples.jsonl",
    ),
}

OUTPUT_FILENAMES: Dict[str, str] = {
    "combined": "combined_hypothesis_tasks.jsonl",
    "stage_a": "stage_a_hypothesis_tasks.jsonl",
    "stage_b": "stage_b_hypothesis_tasks.jsonl",
    "stage_c": "stage_c_hypothesis_tasks.jsonl",
}


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


@dataclass(frozen=True)
class DatasetStageFile:
    dataset_dirname: str
    dataset_dir: Path
    step09_dir: Path
    stage: str
    file_path: Path

    @property
    def domain_name(self) -> str:
        name = self.dataset_dirname
        marker = "_processed"
        return name.split(marker, 1)[0] if marker in name else name


@dataclass
class MergeStats:
    datasets_scanned: int = 0
    datasets_with_step09: int = 0
    datasets_included: int = 0
    total_records_written: int = 0


class MergeError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge reusable step09 task JSONL files across processed datasets."
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path(f"{MATI_ROOT}/data/processed"),
        help="Root folder containing per-domain processed datasets.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(f"{MATI_ROOT}/data/final_dataset"),
        help="Folder where merged outputs and summaries will be written.",
    )
    parser.add_argument(
        "--step09-subdir",
        default="step09_tasks",
        help="Name of the step09 task subdirectory inside each processed dataset.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if any dataset has ambiguous or missing required files.",
    )
    parser.add_argument(
        "--skip-missing-stage",
        action="store_true",
        help=(
            "Allow datasets that are missing one or more target stage files. "
            "Without this flag, missing files cause a warning and the dataset is skipped."
        ),
    )
    parser.add_argument(
        "--no-add-merge-metadata",
        action="store_true",
        help="Do not append _merge_* metadata fields to each record.",
    )
    parser.add_argument(
        "--pretty-summary",
        action="store_true",
        help="Print a slightly more verbose completion summary.",
    )
    return parser.parse_args()


def is_candidate_jsonl(path: Path) -> bool:
    if path.suffix.lower() != ".jsonl":
        return False
    name = path.name.lower()
    if "text_only" in name:
        return False
    return True


def fallback_glob_patterns(stage: str) -> Tuple[str, ...]:
    # Keeps the scanner reusable if future datasets use slightly different names,
    # as long as the semantic stage prefix remains stable.
    return (
        f"{stage}*.jsonl",
        f"*{stage}*.jsonl",
    )


def find_stage_file(step09_dir: Path, stage: str) -> Tuple[Optional[Path], List[str]]:
    warnings: List[str] = []

    for exact_name in KNOWN_CANDIDATES[stage]:
        candidate = step09_dir / exact_name
        if candidate.is_file() and is_candidate_jsonl(candidate):
            return candidate, warnings

    fallback_matches: List[Path] = []
    seen: set[Path] = set()
    for pattern in fallback_glob_patterns(stage):
        for path in sorted(step09_dir.glob(pattern)):
            if not path.is_file() or not is_candidate_jsonl(path):
                continue
            if path.name == OUTPUT_FILENAMES.get(stage, ""):
                # already covered by exact search above, but harmless to skip
                pass
            if path.name.startswith("combined") and stage != "combined":
                continue
            if stage == "combined" and not path.name.startswith("combined"):
                continue
            if path not in seen:
                seen.add(path)
                fallback_matches.append(path)

    if len(fallback_matches) == 1:
        warnings.append(
            f"Used fallback filename match for {stage}: {fallback_matches[0].name}"
        )
        return fallback_matches[0], warnings

    if len(fallback_matches) > 1:
        warnings.append(
            f"Ambiguous matches for {stage} in {step09_dir}: "
            + ", ".join(path.name for path in fallback_matches)
        )
        return None, warnings

    warnings.append(f"Missing file for {stage} in {step09_dir}")
    return None, warnings


def discover_dataset_stage_files(
    processed_root: Path,
    step09_subdir: str,
    strict: bool,
    skip_missing_stage: bool,
) -> Tuple[Dict[str, List[DatasetStageFile]], List[dict], MergeStats]:
    if not processed_root.exists():
        raise MergeError(f"Processed root does not exist: {processed_root}")
    if not processed_root.is_dir():
        raise MergeError(f"Processed root is not a directory: {processed_root}")

    stage_files: Dict[str, List[DatasetStageFile]] = {stage: [] for stage in TARGETS}
    manifest_rows: List[dict] = []
    stats = MergeStats()

    dataset_dirs = sorted(
        path for path in processed_root.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    stats.datasets_scanned = len(dataset_dirs)

    for dataset_dir in dataset_dirs:
        step09_dir = dataset_dir / step09_subdir
        if not step09_dir.is_dir():
            continue

        stats.datasets_with_step09 += 1
        dataset_stage_selection: Dict[str, Optional[Path]] = {}
        dataset_messages: List[str] = []
        missing_or_ambiguous = False

        for stage in TARGETS:
            file_path, warnings = find_stage_file(step09_dir, stage)
            dataset_messages.extend(warnings)
            dataset_stage_selection[stage] = file_path
            if file_path is None:
                missing_or_ambiguous = True

        if missing_or_ambiguous and not skip_missing_stage:
            message = (
                f"Skipping dataset {dataset_dir.name} because one or more stage files "
                f"are missing or ambiguous."
            )
            dataset_messages.append(message)
            manifest_rows.extend(
                build_manifest_rows(
                    dataset_dir=dataset_dir,
                    step09_dir=step09_dir,
                    dataset_stage_selection=dataset_stage_selection,
                    messages=dataset_messages,
                    included=False,
                )
            )
            if strict:
                raise MergeError(message + " " + " | ".join(dataset_messages))
            continue

        if missing_or_ambiguous and skip_missing_stage:
            dataset_messages.append(
                f"Including partial dataset {dataset_dir.name} because --skip-missing-stage is enabled."
            )

        included_any = False
        for stage, file_path in dataset_stage_selection.items():
            if file_path is None:
                continue
            stage_files[stage].append(
                DatasetStageFile(
                    dataset_dirname=dataset_dir.name,
                    dataset_dir=dataset_dir,
                    step09_dir=step09_dir,
                    stage=stage,
                    file_path=file_path,
                )
            )
            included_any = True

        manifest_rows.extend(
            build_manifest_rows(
                dataset_dir=dataset_dir,
                step09_dir=step09_dir,
                dataset_stage_selection=dataset_stage_selection,
                messages=dataset_messages,
                included=included_any,
            )
        )
        if included_any:
            stats.datasets_included += 1

    return stage_files, manifest_rows, stats


def build_manifest_rows(
    dataset_dir: Path,
    step09_dir: Path,
    dataset_stage_selection: Dict[str, Optional[Path]],
    messages: Sequence[str],
    included: bool,
) -> List[dict]:
    rows: List[dict] = []
    for stage in TARGETS:
        selected = dataset_stage_selection.get(stage)
        stage_messages = [m for m in messages if stage in m or "dataset" in m.lower()]
        rows.append(
            {
                "dataset_dirname": dataset_dir.name,
                "dataset_dir": str(dataset_dir),
                "step09_dir": str(step09_dir),
                "stage": stage,
                "selected_file": str(selected) if selected else "",
                "selected_filename": selected.name if selected else "",
                "included": included and bool(selected),
                "messages": " | ".join(stage_messages),
            }
        )
    return rows


def iter_jsonl(path: Path) -> Iterator[Tuple[int, dict]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MergeError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
            if not isinstance(payload, dict):
                raise MergeError(f"Expected JSON object in {path} line {line_no}, got {type(payload)}")
            yield line_no, payload


def enrich_record(record: dict, dsf: DatasetStageFile, line_no: int) -> dict:
    enriched = dict(record)
    sample_id = record.get("sample_id")
    episode_id = record.get("episode_id")
    enriched["_merge_source_dataset"] = dsf.dataset_dirname
    enriched["_merge_source_domain"] = dsf.domain_name
    enriched["_merge_source_stage"] = dsf.stage
    enriched["_merge_source_file"] = dsf.file_path.name
    enriched["_merge_source_path"] = str(dsf.file_path)
    enriched["_merge_record_index_in_source"] = line_no
    enriched["_merge_uid"] = f"{dsf.dataset_dirname}::{dsf.stage}::{line_no}"
    if sample_id is not None:
        enriched["_merge_sample_id"] = f"{dsf.dataset_dirname}::{sample_id}"
    if episode_id is not None:
        enriched["_merge_episode_id"] = f"{dsf.dataset_dirname}::{episode_id}"
    return enriched


def write_merged_stage(
    output_path: Path,
    dataset_stage_files: Sequence[DatasetStageFile],
    add_merge_metadata: bool,
) -> Tuple[int, List[dict]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records_written = 0
    per_source_rows: List[dict] = []

    with output_path.open("w", encoding="utf-8") as out_f:
        for dsf in dataset_stage_files:
            source_count = 0
            for line_no, record in iter_jsonl(dsf.file_path):
                payload = enrich_record(record, dsf, line_no) if add_merge_metadata else record
                out_f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                records_written += 1
                source_count += 1
            per_source_rows.append(
                {
                    "stage": dsf.stage,
                    "dataset_dirname": dsf.dataset_dirname,
                    "domain_name": dsf.domain_name,
                    "source_file": dsf.file_path.name,
                    "source_path": str(dsf.file_path),
                    "records_written": source_count,
                }
            )

    return records_written, per_source_rows


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> int:
    args = parse_args()
    add_merge_metadata = not args.no_add_merge_metadata

    stage_files, manifest_rows, stats = discover_dataset_stage_files(
        processed_root=args.processed_root,
        step09_subdir=args.step09_subdir,
        strict=args.strict,
        skip_missing_stage=args.skip_missing_stage,
    )

    output_root: Path = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows: List[dict] = []
    total_records = 0

    for stage in TARGETS:
        dsf_list = sorted(stage_files[stage], key=lambda x: (x.dataset_dirname, x.file_path.name))
        output_path = output_root / OUTPUT_FILENAMES[stage]
        records_written, per_source_rows = write_merged_stage(
            output_path=output_path,
            dataset_stage_files=dsf_list,
            add_merge_metadata=add_merge_metadata,
        )
        total_records += records_written
        summary_rows.extend(per_source_rows)
        eprint(f"[DONE] {stage:<8} -> {output_path} ({records_written} records from {len(dsf_list)} source files)")

    stats.total_records_written = total_records

    manifest_csv = output_root / "merge_manifest.csv"
    manifest_json = output_root / "merge_manifest.json"
    summary_csv = output_root / "merge_summary.csv"
    summary_json = output_root / "merge_summary.json"

    write_csv(
        manifest_csv,
        manifest_rows,
        fieldnames=(
            "dataset_dirname",
            "dataset_dir",
            "step09_dir",
            "stage",
            "selected_file",
            "selected_filename",
            "included",
            "messages",
        ),
    )
    write_json(
        manifest_json,
        {
            "processed_root": str(args.processed_root),
            "output_root": str(output_root),
            "step09_subdir": args.step09_subdir,
            "strict": args.strict,
            "skip_missing_stage": args.skip_missing_stage,
            "add_merge_metadata": add_merge_metadata,
            "stats": stats.__dict__,
            "datasets": manifest_rows,
        },
    )
    write_csv(
        summary_csv,
        summary_rows,
        fieldnames=(
            "stage",
            "dataset_dirname",
            "domain_name",
            "source_file",
            "source_path",
            "records_written",
        ),
    )

    records_by_stage = {
        stage: sum(int(row["records_written"]) for row in summary_rows if row["stage"] == stage)
        for stage in TARGETS
    }
    write_json(
        summary_json,
        {
            "processed_root": str(args.processed_root),
            "output_root": str(output_root),
            "records_by_stage": records_by_stage,
            "stats": stats.__dict__,
            "summary_rows": summary_rows,
        },
    )

    if args.pretty_summary:
        print("\nMerge completed successfully.")
        print(f"Processed root: {args.processed_root}")
        print(f"Output root   : {output_root}")
        print(f"Datasets seen : {stats.datasets_scanned}")
        print(f"With step09   : {stats.datasets_with_step09}")
        print(f"Included      : {stats.datasets_included}")
        for stage in TARGETS:
            print(f"  - {stage}: {records_by_stage[stage]} records")
        print(f"Total records : {stats.total_records_written}")
        print(f"Manifest CSV  : {manifest_csv}")
        print(f"Summary CSV   : {summary_csv}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MergeError as exc:
        eprint(f"[ERROR] {exc}")
        raise SystemExit(1)
