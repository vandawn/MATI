#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the MATI image folder and rewrite JSONL image_path fields.

What this script does:
1. Reads these four files from $MATI_ROOT/data/final_dataset:
   - combined_hypothesis_tasks.jsonl
   - stage_a_hypothesis_tasks.jsonl
   - stage_b_hypothesis_tasks.jsonl
   - stage_c_hypothesis_tasks.jsonl
2. Recursively finds every field named "image_path" in each JSON record.
3. Deduplicates images globally by normalized original absolute path.
4. Copies each unique image into:
   $MATI_ROOT/data/MATI/image
5. Renames copied images using a unified source-preserving format, e.g.:
   plantnet300k_000001_a88c66780144232910b3a2d646e179dd5ebb7056.jpg
6. Writes rewritten JSONL files into:
   $MATI_ROOT/data/MATI
   where image_path becomes a relative path such as:
   image/plantnet300k_000001_a88c66780144232910b3a2d646e179dd5ebb7056.jpg
7. Writes:
   - mati_image_mapping.csv
   - mati_build_summary.json

Run from anywhere, for example:
    cd $MATI_ROOT/data/code/merge_and_analysis
    python build_mati_dataset.py

Recommended first check:
    python build_mati_dataset.py --dry-run

If you want the script to stop immediately when an image is missing:
    python build_mati_dataset.py --strict-missing
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable


DEFAULT_INPUT_DIR = Path(f"{MATI_ROOT}/data/final_dataset")
DEFAULT_OUTPUT_DIR = Path(f"{MATI_ROOT}/data/MATI")

DEFAULT_TASK_FILES = [
    "combined_hypothesis_tasks.jsonl",
    "stage_a_hypothesis_tasks.jsonl",
    "stage_b_hypothesis_tasks.jsonl",
    "stage_c_hypothesis_tasks.jsonl",
]

RAW_ROOT_TO_DOMAIN = {
    "plantnet_300k_v2": "plantnet300k",
    "leafsnap-dataset": "leafsnap",
    "cub2002011": "cub",
    "nabirds": "nabirds",
    "CompCars": "compcars",
    "Car-1000": "cars1000",
    "fgvc-aircraft-2013b": "aircraft",
    "fashionpedia": "fashion",
    "Butterfly200": "butterfly",
    "dog": "dog",
    "fish-vista": "fish",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy all unique MATI images into one folder and rewrite JSONL image_path fields."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing the four source JSONL files. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output MATI directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--task-files",
        nargs="+",
        default=DEFAULT_TASK_FILES,
        help="JSONL file names to process.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only scan and report statistics. Do not copy images or write rewritten JSONL files.",
    )
    parser.add_argument(
        "--strict-missing",
        action="store_true",
        help="Raise an error if any original image_path does not exist.",
    )
    parser.add_argument(
        "--overwrite-images",
        action="store_true",
        help="Overwrite copied image files if they already exist.",
    )
    parser.add_argument(
        "--indent-summary",
        action="store_true",
        help="Pretty-print mati_build_summary.json.",
    )
    return parser.parse_args()


def normalize_path(path_str: str) -> str:
    """Normalize an image path for deduplication without requiring that it exists."""
    return os.path.normpath(os.path.expanduser(path_str))


def sanitize_token(text: Any, default: str = "unknown") -> str:
    """Make a string safe for file names."""
    if text is None:
        text = default
    text = str(text).strip()
    if not text:
        text = default
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = text.strip("._-")
    return text or default


def infer_domain_from_path(image_path: str) -> str:
    """
    Infer source dataset/domain from the original path.
    Prefer the rawdata folder name when available.
    """
    parts = Path(image_path).parts
    if "rawdata" in parts:
        idx = parts.index("rawdata")
        if idx + 1 < len(parts):
            raw_name = parts[idx + 1]
            return RAW_ROOT_TO_DOMAIN.get(raw_name, sanitize_token(raw_name).lower())

    # Fallback: try to infer from common keywords.
    p_lower = image_path.lower()
    keyword_map = {
        "plantnet": "plantnet300k",
        "leafsnap": "leafsnap",
        "cub": "cub",
        "nabirds": "nabirds",
        "compcars": "compcars",
        "car-1000": "cars1000",
        "aircraft": "aircraft",
        "fashion": "fashion",
        "butterfly": "butterfly",
        "dog": "dog",
        "fish": "fish",
    }
    for key, domain in keyword_map.items():
        if key in p_lower:
            return domain

    return "unknown"


def iter_image_paths(obj: Any) -> Iterable[str]:
    """Recursively yield values of every key named image_path."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "image_path" and isinstance(value, str) and value.strip():
                yield value
            else:
                yield from iter_image_paths(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_image_paths(item)


def replace_image_paths(obj: Any, path_map: Dict[str, Dict[str, str]], missing_references: Counter) -> Any:
    """
    Recursively replace every image_path value using path_map.
    If an image path was not mapped, keep the original value and record it.
    """
    if isinstance(obj, dict):
        new_obj = {}
        for key, value in obj.items():
            if key == "image_path" and isinstance(value, str) and value.strip():
                norm = normalize_path(value)
                if norm in path_map:
                    new_obj[key] = path_map[norm]["relative_path"]
                else:
                    missing_references[norm] += 1
                    new_obj[key] = value
            else:
                new_obj[key] = replace_image_paths(value, path_map, missing_references)
        return new_obj

    if isinstance(obj, list):
        return [replace_image_paths(item, path_map, missing_references) for item in obj]

    return obj


def read_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    """Yield line number and parsed JSON object from JSONL."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {e}") from e


def collect_images(input_paths: List[Path]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    First pass over all JSONL files.
    Returns:
      image_info: original normalized path -> metadata
      scan_stats: summary statistics
    """
    image_info: Dict[str, Dict[str, Any]] = {}
    image_ref_counts = Counter()
    image_domain_votes: Dict[str, Counter] = defaultdict(Counter)

    record_counts_by_file = Counter()
    image_ref_counts_by_file = Counter()
    records_by_domain = Counter()

    for input_path in input_paths:
        for _, record in read_jsonl(input_path):
            record_counts_by_file[input_path.name] += 1

            record_domain = (
                record.get("_merge_source_domain")
                or record.get("source_domain")
                or record.get("domain")
            )
            if record_domain:
                records_by_domain[str(record_domain)] += 1

            for raw_image_path in iter_image_paths(record):
                norm_path = normalize_path(raw_image_path)
                image_ref_counts[norm_path] += 1
                image_ref_counts_by_file[input_path.name] += 1

                domain = record_domain or infer_domain_from_path(norm_path)
                image_domain_votes[norm_path][sanitize_token(domain).lower()] += 1

                if norm_path not in image_info:
                    image_info[norm_path] = {
                        "original_path": norm_path,
                        "first_seen_file": input_path.name,
                    }

    for norm_path, info in image_info.items():
        voted_domain = image_domain_votes[norm_path].most_common(1)
        if voted_domain:
            domain = voted_domain[0][0]
        else:
            domain = infer_domain_from_path(norm_path)
        info["domain"] = sanitize_token(domain).lower()
        info["reference_count"] = image_ref_counts[norm_path]
        info["exists"] = Path(norm_path).is_file()

    scan_stats = {
        "record_counts_by_file": dict(record_counts_by_file),
        "records_by_domain": dict(records_by_domain),
        "total_image_references": int(sum(image_ref_counts.values())),
        "unique_image_paths": int(len(image_info)),
        "image_reference_counts_by_file": dict(image_ref_counts_by_file),
        "unique_images_by_domain": dict(Counter(info["domain"] for info in image_info.values())),
        "missing_unique_images": int(sum(1 for info in image_info.values() if not info["exists"])),
    }
    return image_info, scan_stats


def build_new_names(image_info: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """
    Assign deterministic new relative paths.

    Format:
      image/{domain}_{domain_index:06d}_{original_stem}{ext}

    Example:
      image/plantnet300k_000001_a88c66780144232910b3a2d646e179dd5ebb7056.jpg
    """
    used_names = set()
    counters = Counter()
    path_map: Dict[str, Dict[str, str]] = {}

    # Sort by domain then original path for deterministic results.
    sorted_items = sorted(
        image_info.items(),
        key=lambda kv: (kv[1].get("domain", "unknown"), kv[0]),
    )

    for norm_path, info in sorted_items:
        domain = sanitize_token(info.get("domain", "unknown")).lower()
        counters[domain] += 1

        original = Path(norm_path)
        ext = original.suffix.lower() or ".jpg"
        stem = sanitize_token(original.stem, default="image")
        # Avoid extremely long filenames.
        stem = stem[:80]

        base_name = f"{domain}_{counters[domain]:06d}_{stem}{ext}"
        if base_name in used_names:
            # This should be rare because the domain index is unique, but keep a safe fallback.
            suffix = 2
            while True:
                candidate = f"{domain}_{counters[domain]:06d}_{stem}_{suffix}{ext}"
                if candidate not in used_names:
                    base_name = candidate
                    break
                suffix += 1

        used_names.add(base_name)
        relative_path = f"image/{base_name}"
        path_map[norm_path] = {
            "original_path": norm_path,
            "relative_path": relative_path,
            "new_filename": base_name,
            "domain": domain,
        }

    return path_map


def copy_images(
    image_info: Dict[str, Dict[str, Any]],
    path_map: Dict[str, Dict[str, str]],
    output_dir: Path,
    overwrite: bool = False,
) -> Dict[str, Any]:
    image_dir = output_dir / "image"
    image_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped_existing = 0
    missing = 0
    failed = 0

    total = len(path_map)
    for idx, (norm_path, mapped) in enumerate(path_map.items(), start=1):
        src = Path(norm_path)
        dst = output_dir / mapped["relative_path"]

        if not src.is_file():
            missing += 1
            continue

        try:
            if dst.exists() and not overwrite:
                if dst.stat().st_size == src.stat().st_size:
                    skipped_existing += 1
                else:
                    raise RuntimeError(
                        f"Destination exists but size differs: {dst} "
                        f"(use --overwrite-images if you want to replace it)"
                    )
            else:
                shutil.copy2(src, dst)
                copied += 1
        except Exception as e:
            failed += 1
            print(f"[WARN] Failed to copy: {src} -> {dst}. Error: {e}", file=sys.stderr)

        if idx % 500 == 0 or idx == total:
            print(f"[copy] {idx}/{total} images processed")

    return {
        "copied_images": copied,
        "skipped_existing_images": skipped_existing,
        "missing_images_during_copy": missing,
        "failed_copies": failed,
    }


def rewrite_jsonl_files(
    input_paths: List[Path],
    output_dir: Path,
    path_map: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    rewritten_counts = Counter()
    missing_references = Counter()

    for input_path in input_paths:
        output_path = output_dir / input_path.name

        with output_path.open("w", encoding="utf-8") as out_f:
            for _, record in read_jsonl(input_path):
                new_record = replace_image_paths(record, path_map, missing_references)
                out_f.write(json.dumps(new_record, ensure_ascii=False) + "\n")
                rewritten_counts[input_path.name] += 1

        print(f"[jsonl] wrote {output_path}")

    return {
        "rewritten_records_by_file": dict(rewritten_counts),
        "unmapped_image_references_after_rewrite": int(sum(missing_references.values())),
        "unmapped_unique_image_references_after_rewrite": int(len(missing_references)),
        "unmapped_examples": list(missing_references.keys())[:20],
    }


def write_mapping_csv(
    output_dir: Path,
    image_info: Dict[str, Dict[str, Any]],
    path_map: Dict[str, Dict[str, str]],
) -> Path:
    mapping_path = output_dir / "mati_image_mapping.csv"
    with mapping_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "domain",
                "original_path",
                "relative_path",
                "new_filename",
                "reference_count",
                "exists",
                "first_seen_file",
            ],
        )
        writer.writeheader()

        for norm_path, mapped in sorted(path_map.items(), key=lambda kv: kv[1]["relative_path"]):
            info = image_info[norm_path]
            writer.writerow(
                {
                    "domain": mapped["domain"],
                    "original_path": norm_path,
                    "relative_path": mapped["relative_path"],
                    "new_filename": mapped["new_filename"],
                    "reference_count": info.get("reference_count", 0),
                    "exists": info.get("exists", False),
                    "first_seen_file": info.get("first_seen_file", ""),
                }
            )

    return mapping_path


def main() -> None:
    args = parse_args()

    input_paths = [args.input_dir / file_name for file_name in args.task_files]

    missing_inputs = [str(p) for p in input_paths if not p.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "These input JSONL files were not found:\n"
            + "\n".join(missing_inputs)
        )

    print("Input JSONL files:")
    for p in input_paths:
        print(f"  - {p}")

    print(f"Output directory: {args.output_dir}")
    print("Scanning image_path fields recursively...")
    image_info, scan_stats = collect_images(input_paths)
    path_map = build_new_names(image_info)

    print("\nScan summary:")
    print(json.dumps(scan_stats, indent=2, ensure_ascii=False))

    missing_images = [p for p, info in image_info.items() if not info["exists"]]
    if missing_images:
        print("\n[WARN] Some original images do not exist. First examples:")
        for p in missing_images[:20]:
            print(f"  - {p}")

        if args.strict_missing:
            raise FileNotFoundError(
                f"{len(missing_images)} unique original images are missing. "
                "Fix paths first or run without --strict-missing to keep going."
            )

    if args.dry_run:
        print("\nDry run finished. No files were copied or rewritten.")
        print("Example new mappings:")
        for norm_path, mapped in list(sorted(path_map.items(), key=lambda kv: kv[1]["relative_path"]))[:10]:
            print(f"  {norm_path} -> {mapped['relative_path']}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "image").mkdir(parents=True, exist_ok=True)

    copy_stats = copy_images(
        image_info=image_info,
        path_map=path_map,
        output_dir=args.output_dir,
        overwrite=args.overwrite_images,
    )

    rewrite_stats = rewrite_jsonl_files(
        input_paths=input_paths,
        output_dir=args.output_dir,
        path_map=path_map,
    )

    mapping_csv = write_mapping_csv(args.output_dir, image_info, path_map)

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "task_files": args.task_files,
        "scan_stats": scan_stats,
        "copy_stats": copy_stats,
        "rewrite_stats": rewrite_stats,
        "mapping_csv": str(mapping_csv),
        "image_dir": str(args.output_dir / "image"),
    }

    summary_path = args.output_dir / "mati_build_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        if args.indent_summary:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        else:
            json.dump(summary, f, ensure_ascii=False)
        f.write("\n")

    print("\nDone.")
    print(f"Rewritten JSONL files are in: {args.output_dir}")
    print(f"Copied images are in: {args.output_dir / 'image'}")
    print(f"Image mapping CSV: {mapping_csv}")
    print(f"Build summary: {summary_path}")


if __name__ == "__main__":
    main()
