#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean and normalize MATI JSONL files.

This script fixes the remaining schema/data-quality issues in:
  - combined_hypothesis_tasks.jsonl
  - stage_a_hypothesis_tasks.jsonl
  - stage_b_hypothesis_tasks.jsonl
  - stage_c_hypothesis_tasks.jsonl

Main fixes:
  1. Convert NaN / Infinity values to JSON-safe null.
  2. Convert invalid bbox such as [NaN, NaN, NaN, NaN] to null.
  3. Normalize observation_structured to:
       {
         "support_cases": [...],
         "query_cases": [...]
       }
  4. Regenerate unique sample_id / episode_id / _merge_sample_id / _merge_episode_id.
  5. Preserve original IDs in original_ids.
  6. If an image filename contains an old ID token and the ID is changed, rename the
     image file and update image_path consistently. In normal MATI files this usually
     does not happen, because filenames are like aircraft_000001_0038671.jpg.

Recommended use:
  python fix_mati_dataset_schema.py --dry-run
  python fix_mati_dataset_schema.py --apply
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable


DEFAULT_MATI_DIR = Path(f"{MATI_ROOT}/data/MATI")
DEFAULT_IMAGE_DIR = DEFAULT_MATI_DIR / "image"
DEFAULT_FILES = [
    "combined_hypothesis_tasks.jsonl",
    "stage_a_hypothesis_tasks.jsonl",
    "stage_b_hypothesis_tasks.jsonl",
    "stage_c_hypothesis_tasks.jsonl",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def slugify_for_id(x: Any, default: str = "unknown") -> str:
    """Make a stable, readable ID prefix. Keep ':' because existing IDs use '::'."""
    if x is None:
        return default
    s = str(x).strip()
    if not s:
        return default
    # Keep ID separators readable, but remove unsafe whitespace/control chars.
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_.:\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or default


def slugify_for_filename(x: Any, default: str = "unknown") -> str:
    """Make a string safe for filenames."""
    if x is None:
        return default
    s = str(x).strip()
    if not s:
        return default
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_.\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("._-")
    return s or default


def short_hash(x: Any, n: int = 10) -> str:
    s = "" if x is None else str(x)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def is_non_finite_number(x: Any) -> bool:
    return isinstance(x, float) and (math.isnan(x) or math.isinf(x))


def is_missing_scalar(x: Any) -> bool:
    if x is None:
        return True
    if is_non_finite_number(x):
        return True
    if isinstance(x, str) and x.strip().lower() in {"", "nan", "none", "null"}:
        return True
    return False


def clean_json_value(x: Any) -> Any:
    """
    Recursively convert non-finite numeric values to None so json.dumps(..., allow_nan=False)
    will produce strict JSON.
    """
    if is_non_finite_number(x):
        return None
    if isinstance(x, list):
        return [clean_json_value(v) for v in x]
    if isinstance(x, dict):
        return {k: clean_json_value(v) for k, v in x.items()}
    return x


def bbox_is_invalid(bbox: Any) -> bool:
    """
    Treat bbox as invalid when it is null, NaN-like, empty, or contains any missing/non-finite item.
    For bbox, partial NaN means the whole bbox is unreliable.
    """
    if is_missing_scalar(bbox):
        return True
    if not isinstance(bbox, list):
        return False
    if len(bbox) == 0:
        return True
    return any(is_missing_scalar(v) for v in bbox)


def normalize_bbox_value(bbox: Any) -> Any:
    if bbox_is_invalid(bbox):
        return None
    if isinstance(bbox, list):
        out = []
        for v in bbox:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(float(v))
            else:
                out.append(v)
        return out
    return bbox


def normalize_all_bbox_fields(x: Any) -> Any:
    """
    Recursively convert any field named 'bbox' if invalid to None.
    """
    if isinstance(x, list):
        return [normalize_all_bbox_fields(v) for v in x]
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k == "bbox":
                out[k] = normalize_bbox_value(v)
            else:
                out[k] = normalize_all_bbox_fields(v)
        return out
    return x


def image_key(case: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    A loose matching key for support/query image cases.
    """
    return (
        str(case.get("entity_name", "") or ""),
        str(case.get("item_id", "") or ""),
        str(case.get("image_path", "") or ""),
    )


def case_matches_image_input(case: Dict[str, Any], img: Dict[str, Any]) -> bool:
    """
    Match a structured observation case to a top-level image input.
    """
    for key in ("entity_name", "item_id", "image_path"):
        cv = case.get(key)
        iv = img.get(key)
        if cv is not None and iv is not None and str(cv) == str(iv):
            return True
    # Fall back to gold leaf/parent if those are the only shared fields.
    if case.get("gold_leaf") is not None and img.get("gold_leaf") is not None:
        if str(case.get("gold_leaf")) == str(img.get("gold_leaf")):
            if case.get("entity_name") is None or img.get("entity_name") is None:
                return True
            return str(case.get("entity_name")) == str(img.get("entity_name"))
    return False


def merge_image_fields_into_case(case: Dict[str, Any], img: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep text fields from observation_structured, but synchronize image-related fields
    with the corresponding top-level support/query image input.
    """
    out = dict(case)
    for key in (
        "entity_name",
        "item_id",
        "image_path",
        "bbox",
        "image_revealed_attributes",
        "gold_leaf",
        "gold_parent",
    ):
        if key in img and img.get(key) is not None:
            out[key] = img.get(key)
    return out


def build_case_from_image_input(img: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fallback case when observation_structured is missing or empty.
    """
    keys = (
        "entity_name",
        "item_id",
        "image_path",
        "bbox",
        "image_revealed_attributes",
        "gold_leaf",
        "gold_parent",
    )
    return {k: copy.deepcopy(img.get(k)) for k in keys if k in img}


def split_observation_list(
    obs_list: List[Any],
    support_imgs: List[Dict[str, Any]],
    query_imgs: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Convert a list-style observation_structured into support/query cases.

    Matching priority:
      1. Match each case against top-level support/query image inputs.
      2. If still unassigned and lengths match, split by order:
           first len(support_imgs) -> support, next len(query_imgs) -> query.
      3. Remaining cases go to support_cases by default, because this is less likely
         to break query evaluation than dropping information.
    """
    cases = [c if isinstance(c, dict) else {"value": c} for c in obs_list]
    support_cases: List[Dict[str, Any]] = []
    query_cases: List[Dict[str, Any]] = []
    unassigned: List[Tuple[int, Dict[str, Any]]] = []

    for i, case in enumerate(cases):
        matched_support = None
        matched_query = None

        for img in support_imgs:
            if case_matches_image_input(case, img):
                matched_support = img
                break

        for img in query_imgs:
            if case_matches_image_input(case, img):
                matched_query = img
                break

        if matched_support is not None and matched_query is None:
            support_cases.append(merge_image_fields_into_case(case, matched_support))
        elif matched_query is not None and matched_support is None:
            query_cases.append(merge_image_fields_into_case(case, matched_query))
        elif matched_support is not None and matched_query is not None:
            # Extremely rare ambiguity; prefer order-based fallback.
            unassigned.append((i, case))
        else:
            unassigned.append((i, case))

    # Order-based fallback for unassigned cases.
    if unassigned:
        total_expected = len(support_imgs) + len(query_imgs)
        if len(cases) == total_expected:
            for i, case in unassigned:
                if i < len(support_imgs):
                    img = support_imgs[i] if i < len(support_imgs) else {}
                    support_cases.append(merge_image_fields_into_case(case, img))
                else:
                    j = i - len(support_imgs)
                    img = query_imgs[j] if j < len(query_imgs) else {}
                    query_cases.append(merge_image_fields_into_case(case, img))
        else:
            # Keep data rather than losing it.
            for _i, case in unassigned:
                support_cases.append(case)

    # If the list did not contain some cases, add fallback cases from top-level image inputs.
    def already_has_img(cases_: List[Dict[str, Any]], img_: Dict[str, Any]) -> bool:
        return any(case_matches_image_input(c, img_) for c in cases_)

    for img in support_imgs:
        if not already_has_img(support_cases, img):
            support_cases.append(build_case_from_image_input(img))

    for img in query_imgs:
        if not already_has_img(query_cases, img):
            query_cases.append(build_case_from_image_input(img))

    return {"support_cases": support_cases, "query_cases": query_cases}


def normalize_observation_structured(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize record['observation_structured'] to dict with support_cases/query_cases.
    """
    support_imgs = record.get("support_image_inputs") or []
    query_imgs = record.get("query_image_inputs") or []
    support_imgs = [x for x in support_imgs if isinstance(x, dict)]
    query_imgs = [x for x in query_imgs if isinstance(x, dict)]

    obs = record.get("observation_structured")

    if isinstance(obs, dict):
        support_cases = obs.get("support_cases", [])
        query_cases = obs.get("query_cases", [])

        if not isinstance(support_cases, list):
            support_cases = [support_cases]
        if not isinstance(query_cases, list):
            query_cases = [query_cases]

        support_cases = [c if isinstance(c, dict) else {"value": c} for c in support_cases]
        query_cases = [c if isinstance(c, dict) else {"value": c} for c in query_cases]

        # Synchronize image fields when matching image inputs exist.
        new_support = []
        for c in support_cases:
            match = next((img for img in support_imgs if case_matches_image_input(c, img)), None)
            new_support.append(merge_image_fields_into_case(c, match) if match else c)

        new_query = []
        for c in query_cases:
            match = next((img for img in query_imgs if case_matches_image_input(c, img)), None)
            new_query.append(merge_image_fields_into_case(c, match) if match else c)

        # Add fallback missing cases.
        for img in support_imgs:
            if not any(case_matches_image_input(c, img) for c in new_support):
                new_support.append(build_case_from_image_input(img))

        for img in query_imgs:
            if not any(case_matches_image_input(c, img) for c in new_query):
                new_query.append(build_case_from_image_input(img))

        new_obs = dict(obs)
        new_obs["support_cases"] = new_support
        new_obs["query_cases"] = new_query
        return new_obs

    if isinstance(obs, list):
        return split_observation_list(obs, support_imgs, query_imgs)

    # Missing or unsupported observation_structured.
    return {
        "support_cases": [build_case_from_image_input(x) for x in support_imgs],
        "query_cases": [build_case_from_image_input(x) for x in query_imgs],
    }


def get_dataset_prefix(record: Dict[str, Any], file_stem: str) -> str:
    """
    Build a prefix that distinguishes source datasets such as leafsnap vs plantnet300k.
    """
    source_dataset = record.get("_merge_source_dataset")
    source_domain = record.get("_merge_source_domain")
    if source_dataset:
        return slugify_for_id(source_dataset)
    if source_domain:
        return slugify_for_id(source_domain)
    return slugify_for_id(file_stem)


def make_base_new_ids(record: Dict[str, Any], file_stem: str, line_no: int) -> Dict[str, str]:
    prefix = get_dataset_prefix(record, file_stem)
    old_sample = record.get("sample_id") or record.get("_merge_sample_id") or f"{file_stem}::record::{line_no}"
    old_episode = record.get("episode_id") or record.get("_merge_episode_id") or old_sample

    # Do not include file stage in episode prefix, so stage_a/stage_b/stage_c can still
    # preserve cross-stage episode identity when the old episode_id is shared.
    base_sample = f"{prefix}::{slugify_for_id(old_sample)}"
    base_episode = f"{prefix}::{slugify_for_id(old_episode)}"

    return {
        "sample_id": base_sample,
        "episode_id": base_episode,
        "_merge_sample_id": base_sample,
        "_merge_episode_id": base_episode,
    }


def compute_unique_ids(records: List[Dict[str, Any]], file_stem: str) -> List[Dict[str, str]]:
    """
    Compute unique IDs for a file. If a base ID is duplicated, append a stable hash.
    """
    base_ids = [
        make_base_new_ids(rec, file_stem=file_stem, line_no=i + 1)
        for i, rec in enumerate(records)
    ]

    counters = {
        key: Counter(d[key] for d in base_ids)
        for key in ("sample_id", "episode_id", "_merge_sample_id", "_merge_episode_id")
    }

    out: List[Dict[str, str]] = []
    for i, (rec, ids) in enumerate(zip(records, base_ids), start=1):
        uid_seed = (
            rec.get("_merge_uid")
            or rec.get("sample_id")
            or rec.get("episode_id")
            or f"{file_stem}::{i}"
        )
        h = short_hash(uid_seed)

        new_ids = {}
        for key, value in ids.items():
            if counters[key][value] > 1:
                new_ids[key] = f"{value}::uid::{h}"
            else:
                new_ids[key] = value

        # Make _merge_uid itself unique if missing or duplicated in the final validation.
        old_uid = rec.get("_merge_uid")
        if old_uid:
            new_ids["_merge_uid"] = str(old_uid)
        else:
            new_ids["_merge_uid"] = f"{file_stem}::record::{i:06d}::{h}"
        out.append(new_ids)

    # Second pass: if _merge_uid duplicates exist, fix them.
    uid_counter = Counter(d["_merge_uid"] for d in out)
    for i, (rec, ids) in enumerate(zip(records, out), start=1):
        if uid_counter[ids["_merge_uid"]] > 1:
            ids["_merge_uid"] = f"{ids['_merge_uid']}::record::{i:06d}::{short_hash(file_stem + str(i))}"
    return out


def maybe_rename_image_path_for_id_change(
    path_value: Any,
    old_new_id_map: Dict[str, str],
    image_dir: Path,
    apply: bool,
    stats: Counter,
    rename_log: List[Tuple[str, str]],
) -> Any:
    """
    If the filename embeds an old ID token, rename the image file and update image_path.

    This is intentionally conservative:
      - It only acts on image-looking paths.
      - It only changes the basename, not the directory.
      - It checks both raw ID strings and filename-safe versions.
      - If the destination exists, it only updates the path if safe; otherwise logs conflict.

    In current MATI, filenames like aircraft_000001_0038671.jpg normally do not contain
    sample_id/episode_id, so this usually makes no changes.
    """
    if not isinstance(path_value, str) or not path_value.strip():
        return path_value

    p = Path(path_value)
    if p.suffix.lower() not in IMAGE_EXTS:
        return path_value

    old_name = p.name
    new_name = old_name

    for old, new in old_new_id_map.items():
        if not old or not new or old == new:
            continue

        # Raw replacement, in case the filename literally contains the old ID.
        if old in new_name:
            new_name = new_name.replace(old, new)

        # Filename-safe replacement, more likely if IDs were used in filenames.
        old_safe = slugify_for_filename(old)
        new_safe = slugify_for_filename(new)
        if old_safe and old_safe in new_name:
            new_name = new_name.replace(old_safe, new_safe)

    if new_name == old_name:
        return path_value

    old_path = p
    new_path = p.with_name(new_name)

    # If the JSON path points to MATI/image with absolute path, use it directly.
    # If it is relative, resolve relative to image_dir.
    if not old_path.is_absolute():
        old_path = image_dir / old_path.name
        new_path = image_dir / new_path.name

    stats["image_paths_rewritten_due_to_id_change"] += 1

    if apply:
        if old_path.exists():
            if new_path.exists():
                stats["image_rename_conflicts_destination_exists"] += 1
            else:
                old_path.rename(new_path)
                rename_log.append((str(old_path), str(new_path)))
                stats["image_files_renamed_due_to_id_change"] += 1
        else:
            # Path may already be updated or the file may be absent; update JSON path conservatively.
            stats["image_rename_source_missing"] += 1

    # Preserve original absolute/relative style.
    return str(new_path if p.is_absolute() else Path(new_name))


def rewrite_image_paths_in_obj(
    x: Any,
    old_new_id_map: Dict[str, str],
    image_dir: Path,
    apply: bool,
    stats: Counter,
    rename_log: List[Tuple[str, str]],
) -> Any:
    if isinstance(x, list):
        return [
            rewrite_image_paths_in_obj(v, old_new_id_map, image_dir, apply, stats, rename_log)
            for v in x
        ]
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k == "image_path":
                out[k] = maybe_rename_image_path_for_id_change(
                    v, old_new_id_map, image_dir, apply, stats, rename_log
                )
            else:
                out[k] = rewrite_image_paths_in_obj(v, old_new_id_map, image_dir, apply, stats, rename_log)
        return out
    return x


def collect_image_paths(x: Any) -> List[str]:
    paths: List[str] = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "image_path" and isinstance(v, str):
                paths.append(v)
            else:
                paths.extend(collect_image_paths(v))
    elif isinstance(x, list):
        for v in x:
            paths.extend(collect_image_paths(v))
    return paths


def path_exists_or_relative_to_image_dir(path_value: str, image_dir: Path) -> bool:
    p = Path(path_value)
    if p.exists():
        return True
    if not p.is_absolute() and (image_dir / p.name).exists():
        return True
    return False


def clean_record(
    record: Dict[str, Any],
    new_ids: Dict[str, str],
    image_dir: Path,
    apply: bool,
    stats: Counter,
    rename_log: List[Tuple[str, str]],
) -> Dict[str, Any]:
    old_ids = {
        "sample_id": record.get("sample_id"),
        "episode_id": record.get("episode_id"),
        "_merge_sample_id": record.get("_merge_sample_id"),
        "_merge_episode_id": record.get("_merge_episode_id"),
        "_merge_uid": record.get("_merge_uid"),
    }

    out = copy.deepcopy(record)

    # Preserve original IDs once.
    original_ids = out.get("original_ids")
    if not isinstance(original_ids, dict):
        original_ids = {}
    for k, v in old_ids.items():
        if v is not None and k not in original_ids:
            original_ids[k] = v
    out["original_ids"] = original_ids

    # Apply new IDs.
    for k, v in new_ids.items():
        out[k] = v

    # If image names depended on old IDs, keep them in sync.
    old_new_id_map = {
        str(old): str(new_ids.get(k))
        for k, old in old_ids.items()
        if old is not None and new_ids.get(k) is not None and str(old) != str(new_ids.get(k))
    }
    out = rewrite_image_paths_in_obj(
        out,
        old_new_id_map=old_new_id_map,
        image_dir=image_dir,
        apply=apply,
        stats=stats,
        rename_log=rename_log,
    )

    # Normalize observation structure after possible image path update.
    out["observation_structured"] = normalize_observation_structured(out)

    # Convert bbox NaN to null and all non-finite values to null.
    out = normalize_all_bbox_fields(out)
    out = clean_json_value(out)

    return out


def read_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], Counter]:
    stats = Counter()
    records: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                stats["empty_lines"] += 1
                continue
            try:
                rec = json.loads(line)
            except Exception as e:
                raise RuntimeError(f"Failed to parse {path} line {line_no}: {e}") from e
            if not isinstance(rec, dict):
                raise RuntimeError(f"{path} line {line_no} is not a JSON object.")
            records.append(rec)

    stats["records"] = len(records)
    return records, stats


def validate_records(records: List[Dict[str, Any]], image_dir: Path, check_images: bool) -> Counter:
    stats = Counter()
    ids = defaultdict(list)

    for i, rec in enumerate(records, start=1):
        for key in ("sample_id", "episode_id", "_merge_sample_id", "_merge_episode_id", "_merge_uid"):
            ids[key].append(rec.get(key))

        obs = rec.get("observation_structured")
        if isinstance(obs, dict) and isinstance(obs.get("support_cases"), list) and isinstance(obs.get("query_cases"), list):
            stats["observation_structured_dict_ok"] += 1
        else:
            stats["observation_structured_not_canonical"] += 1

        # Check image paths.
        image_paths = collect_image_paths(rec)
        stats["image_path_entries_total_including_nested"] += len(image_paths)

        for p in image_paths:
            if is_missing_scalar(p):
                stats["missing_image_path"] += 1
            elif check_images and not path_exists_or_relative_to_image_dir(p, image_dir):
                stats["image_path_not_found"] += 1

        # Try strict JSON serialization; this catches NaN/Infinity.
        try:
            json.dumps(rec, ensure_ascii=False, allow_nan=False)
        except ValueError:
            stats["records_with_non_strict_json_values"] += 1

        # Check bbox.
        def scan_bbox(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "bbox":
                        stats["bbox_fields"] += 1
                        if v is None:
                            stats["bbox_null"] += 1
                        elif bbox_is_invalid(v):
                            stats["bbox_invalid_after_cleaning"] += 1
                    else:
                        scan_bbox(v)
            elif isinstance(x, list):
                for v in x:
                    scan_bbox(v)

        scan_bbox(rec)

    for key, values in ids.items():
        c = Counter(values)
        stats[f"{key}_duplicates"] = sum(v - 1 for v in c.values() if v > 1)
        stats[f"{key}_unique"] = len(c)

    return stats


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            f.write("\n")
    tmp.replace(path)


def process_file(
    path: Path,
    image_dir: Path,
    backup_dir: Path,
    apply: bool,
    check_images: bool,
) -> Dict[str, Any]:
    if not path.exists():
        return {
            "file": str(path),
            "status": "missing",
        }

    records, read_stats = read_jsonl(path)
    file_stem = path.stem

    new_ids = compute_unique_ids(records, file_stem=file_stem)

    stats = Counter(read_stats)
    rename_log: List[Tuple[str, str]] = []

    cleaned_records = []
    for rec, ids in zip(records, new_ids):
        cleaned_records.append(
            clean_record(
                rec,
                new_ids=ids,
                image_dir=image_dir,
                apply=apply,
                stats=stats,
                rename_log=rename_log,
            )
        )

    before_validation = validate_records(records, image_dir=image_dir, check_images=False)
    after_validation = validate_records(cleaned_records, image_dir=image_dir, check_images=check_images)

    if apply:
        backup_path = backup_dir / path.name
        shutil.copy2(path, backup_path)
        write_jsonl(path, cleaned_records)

    return {
        "file": str(path),
        "status": "updated" if apply else "dry_run_only",
        "records": len(records),
        "before": dict(before_validation),
        "after": dict(after_validation),
        "fix_stats": dict(stats),
        "renamed_images": rename_log[:20],
        "renamed_images_total": len(rename_log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix MATI JSONL schema and ID issues.")
    parser.add_argument("--mati-dir", type=Path, default=DEFAULT_MATI_DIR)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument(
        "--files",
        nargs="*",
        default=DEFAULT_FILES,
        help="JSONL filenames under --mati-dir, or absolute paths.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually modify files. Without --apply, this is a dry run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicit dry-run flag. This is the default unless --apply is given.",
    )
    parser.add_argument(
        "--check-images",
        action="store_true",
        help="Check whether image_path files exist. This can be slower but is useful after cleaning.",
    )
    args = parser.parse_args()

    apply = bool(args.apply)
    mati_dir = args.mati_dir
    image_dir = args.image_dir

    paths: List[Path] = []
    for f in args.files:
        p = Path(f)
        if not p.is_absolute():
            p = mati_dir / p
        paths.append(p)

    timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = mati_dir / f"backup_before_schema_fix_{timestamp}"

    if apply:
        backup_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for path in paths:
        result = process_file(
            path=path,
            image_dir=image_dir,
            backup_dir=backup_dir,
            apply=apply,
            check_images=args.check_images,
        )
        all_results.append(result)

    print("\n=== MATI schema fix summary ===")
    print(f"Mode: {'APPLY' if apply else 'DRY RUN'}")
    print(f"MATI dir: {mati_dir}")
    print(f"Image dir: {image_dir}")
    if apply:
        print(f"Backup dir: {backup_dir}")

    for result in all_results:
        print("\n---")
        print(f"File: {result['file']}")
        print(f"Status: {result['status']}")
        if result["status"] == "missing":
            continue

        print(f"Records: {result['records']}")
        before = result["before"]
        after = result["after"]
        fix_stats = result["fix_stats"]

        print("Before:")
        print(f"  sample_id duplicates: {before.get('sample_id_duplicates', 0)}")
        print(f"  episode_id duplicates: {before.get('episode_id_duplicates', 0)}")
        print(f"  _merge_sample_id duplicates: {before.get('_merge_sample_id_duplicates', 0)}")
        print(f"  _merge_episode_id duplicates: {before.get('_merge_episode_id_duplicates', 0)}")
        print(f"  _merge_uid duplicates: {before.get('_merge_uid_duplicates', 0)}")
        print(f"  non-canonical observation_structured: {before.get('observation_structured_not_canonical', 0)}")
        print(f"  records with non-strict JSON values: {before.get('records_with_non_strict_json_values', 0)}")
        print(f"  invalid bbox after scan: {before.get('bbox_invalid_after_cleaning', 0)}")

        print("After:")
        print(f"  sample_id duplicates: {after.get('sample_id_duplicates', 0)}")
        print(f"  episode_id duplicates: {after.get('episode_id_duplicates', 0)}")
        print(f"  _merge_sample_id duplicates: {after.get('_merge_sample_id_duplicates', 0)}")
        print(f"  _merge_episode_id duplicates: {after.get('_merge_episode_id_duplicates', 0)}")
        print(f"  _merge_uid duplicates: {after.get('_merge_uid_duplicates', 0)}")
        print(f"  non-canonical observation_structured: {after.get('observation_structured_not_canonical', 0)}")
        print(f"  records with non-strict JSON values: {after.get('records_with_non_strict_json_values', 0)}")
        print(f"  bbox null: {after.get('bbox_null', 0)}")
        print(f"  invalid bbox after cleaning: {after.get('bbox_invalid_after_cleaning', 0)}")
        print(f"  missing image_path: {after.get('missing_image_path', 0)}")
        if args.check_images:
            print(f"  image_path not found: {after.get('image_path_not_found', 0)}")

        print("Image rename sync:")
        print(f"  image paths rewritten due to ID changes: {fix_stats.get('image_paths_rewritten_due_to_id_change', 0)}")
        print(f"  image files renamed due to ID changes: {fix_stats.get('image_files_renamed_due_to_id_change', 0)}")
        print(f"  image rename conflicts: {fix_stats.get('image_rename_conflicts_destination_exists', 0)}")
        print(f"  image rename source missing: {fix_stats.get('image_rename_source_missing', 0)}")

    print("\nDone.")
    if not apply:
        print("This was a dry run. Re-run with --apply to modify the files.")


if __name__ == "__main__":
    main()
