#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 1: Normalize MATI JSONL schema.

This script normalizes old/new schema differences in:
  - combined_hypothesis_tasks.jsonl
  - stage_a_hypothesis_tasks.jsonl
  - stage_b_hypothesis_tasks.jsonl
  - stage_c_hypothesis_tasks.jsonl

Main normalization:
  1. observation_structured support/query cases:
     - text_facts / visible_text_facts_named / visible_text_facts
       -> visible_text_facts
     - image_revealed_attributes / hidden_visual_clue_attributes
       -> hidden_visual_clue_attributes
     - fill target_leaf_hypothesis if missing
  2. world_model_structured:
     - root_supercategory_name -> root_category_name
     - local_group_name filled by parent_category_name if missing
     - leaf fields normalized
  3. image inputs:
     - add canonical keys
     - optionally create model-safe image input fields without label leakage

Default behavior:
  - writes normalized files to output directory
  - does NOT overwrite original files

Use --in-place only after checking the output.
"""

import argparse
import copy
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable


TARGET_FILES = [
    "combined_hypothesis_tasks.jsonl",
    "stage_a_hypothesis_tasks.jsonl",
    "stage_b_hypothesis_tasks.jsonl",
    "stage_c_hypothesis_tasks.jsonl",
]


DEPRECATED_CASE_KEYS = {
    "text_facts",
    "visible_text_facts_named",
    "image_revealed_attributes",
}

LABEL_ORACLE_IMAGE_KEYS = {
    "gold_leaf",
    "gold_parent",
    "target_leaf_hypothesis",
    "image_revealed_attributes",
    "hidden_visual_clue_attributes",
}


def as_list(x: Any) -> List[Any]:
    """Convert value to list safely."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def dedup_preserve_order(items: List[Any]) -> List[Any]:
    """Remove duplicates while preserving order."""
    seen = set()
    out = []
    for item in items:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True) if isinstance(item, (dict, list)) else str(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def normalize_bbox(bbox: Any) -> Any:
    """
    Keep bbox as None or a 4-number list.
    Some datasets use [-1, -1, -1, -1], which is preserved because it may mean unavailable.
    """
    if bbox is None:
        return None
    if isinstance(bbox, list) and len(bbox) == 4:
        return bbox
    return bbox


def find_target_leaf_hypothesis(
    entity_name: Optional[str],
    gold_leaf: Optional[str],
    candidate_hypotheses: List[str],
    gold_hypotheses: List[str],
) -> Optional[str]:
    """
    Find the exact entity-level gold hypothesis from gold/candidate hypotheses.
    If not found, create a simple default string.
    """
    if not entity_name or not gold_leaf:
        return None

    candidates = list(gold_hypotheses or []) + list(candidate_hypotheses or [])
    entity_lower = entity_name.lower()
    leaf_lower = gold_leaf.lower()

    for h in candidates:
        if not isinstance(h, str):
            continue
        h_lower = h.lower()
        if entity_lower in h_lower and leaf_lower in h_lower:
            return h

    return f"{entity_name} is {gold_leaf}."


def normalize_case(
    case: Dict[str, Any],
    role: str,
    index: int,
    record: Dict[str, Any],
    drop_deprecated: bool = False,
) -> Dict[str, Any]:
    """
    Normalize one support/query case.
    Canonical fields:
      - case_role
      - case_index
      - entity_name
      - item_id
      - image_path
      - bbox
      - visible_text_facts
      - hidden_visual_clue_attributes
      - gold_leaf
      - gold_parent
      - target_leaf_hypothesis
      - model_family
      - viewpoint_name
    """
    out = copy.deepcopy(case)

    entity_name = out.get("entity_name")
    gold_leaf = out.get("gold_leaf")
    gold_parent = out.get("gold_parent")

    # Canonical visible text facts.
    # Priority:
    #   1. visible_text_facts_named: new schema with entity name
    #   2. text_facts: old schema, already entity-specific
    #   3. visible_text_facts: generic version, e.g., "This item ..."
    visible_text_facts = []
    if out.get("visible_text_facts_named"):
        visible_text_facts = as_list(out.get("visible_text_facts_named"))
    elif out.get("text_facts"):
        visible_text_facts = as_list(out.get("text_facts"))
    elif out.get("visible_text_facts"):
        visible_text_facts = as_list(out.get("visible_text_facts"))

    # Keep the original generic text if present and different.
    if out.get("visible_text_facts") and out.get("visible_text_facts_named"):
        out["visible_text_facts_original"] = as_list(out.get("visible_text_facts"))

    out["visible_text_facts"] = dedup_preserve_order(visible_text_facts)

    # Canonical hidden visual clue attributes.
    hidden_visual_attrs = []
    if out.get("hidden_visual_clue_attributes") is not None:
        hidden_visual_attrs = as_list(out.get("hidden_visual_clue_attributes"))
    elif out.get("image_revealed_attributes") is not None:
        hidden_visual_attrs = as_list(out.get("image_revealed_attributes"))

    out["hidden_visual_clue_attributes"] = dedup_preserve_order(hidden_visual_attrs)

    # Canonical target hypothesis.
    if not out.get("target_leaf_hypothesis"):
        out["target_leaf_hypothesis"] = find_target_leaf_hypothesis(
            entity_name=entity_name,
            gold_leaf=gold_leaf,
            candidate_hypotheses=record.get("candidate_hypotheses", []),
            gold_hypotheses=record.get("gold_hypotheses", []),
        )

    # Canonical metadata.
    out["case_role"] = role
    out["case_index"] = index
    out["entity_name"] = entity_name
    out["item_id"] = out.get("item_id")
    out["image_path"] = out.get("image_path")
    out["bbox"] = normalize_bbox(out.get("bbox"))
    out["gold_leaf"] = gold_leaf
    out["gold_parent"] = gold_parent
    out["model_family"] = out.get("model_family", gold_leaf)
    out["viewpoint_name"] = out.get("viewpoint_name", "")

    # Deprecated aliases can be removed only if explicitly requested.
    if drop_deprecated:
        for k in DEPRECATED_CASE_KEYS:
            out.pop(k, None)

    return out


def normalize_world_model(world_model: Any) -> Any:
    """
    Normalize world_model_structured.
    Keep original information but add canonical aliases.
    """
    if not isinstance(world_model, dict):
        return world_model

    wm = copy.deepcopy(world_model)

    # Canonical root name.
    if "root_category_name" not in wm:
        wm["root_category_name"] = wm.get("root_supercategory_name")

    # Keep old name for backward compatibility.
    if "root_supercategory_name" not in wm:
        wm["root_supercategory_name"] = wm.get("root_category_name")

    # Canonical local group.
    if not wm.get("local_group_name"):
        wm["local_group_name"] = wm.get("parent_category_name")

    if "anchor_visual_clue" not in wm:
        wm["anchor_visual_clue"] = None

    if "shared_property_hypotheses" not in wm or wm["shared_property_hypotheses"] is None:
        wm["shared_property_hypotheses"] = []

    # Normalize leaves.
    leaves = []
    for leaf in as_list(wm.get("leaves")):
        if not isinstance(leaf, dict):
            leaves.append(leaf)
            continue

        leaf_out = copy.deepcopy(leaf)

        leaf_name = leaf_out.get("leaf_name")
        leaf_out["leaf_name"] = leaf_name
        leaf_out["model_family"] = leaf_out.get("model_family", leaf_name)
        leaf_out["type_name"] = leaf_out.get("type_name", leaf_out.get("car_type_name", ""))

        leaves.append(leaf_out)

    wm["leaves"] = leaves
    return wm


def normalize_image_input(img: Dict[str, Any], case_lookup: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normalize image input fields.

    Important:
    This function keeps existing fields for traceability.
    Model-safe image fields are created separately by build_model_safe_image_input().
    """
    out = copy.deepcopy(img)

    entity_name = out.get("entity_name")
    item_id = out.get("item_id")
    key = (str(entity_name), str(item_id))
    related_case = case_lookup.get(key, {})

    out["entity_name"] = entity_name
    out["item_id"] = item_id
    out["image_path"] = out.get("image_path")
    out["bbox"] = normalize_bbox(out.get("bbox"))

    # Fill canonical hidden visual clue if this image input used old naming.
    if "hidden_visual_clue_attributes" not in out:
        if out.get("image_revealed_attributes") is not None:
            out["hidden_visual_clue_attributes"] = as_list(out.get("image_revealed_attributes"))
        elif related_case.get("hidden_visual_clue_attributes") is not None:
            out["hidden_visual_clue_attributes"] = as_list(related_case.get("hidden_visual_clue_attributes"))

    # Fill labels if present in related case.
    if "gold_leaf" not in out and related_case.get("gold_leaf") is not None:
        out["gold_leaf"] = related_case.get("gold_leaf")
    if "gold_parent" not in out and related_case.get("gold_parent") is not None:
        out["gold_parent"] = related_case.get("gold_parent")

    return out


def build_model_safe_image_input(img: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create label-free image input to avoid accidental leakage.
    This is useful for prompt builders / dataloaders.
    """
    return {
        "entity_name": img.get("entity_name"),
        "item_id": img.get("item_id"),
        "image_path": img.get("image_path"),
        "bbox": normalize_bbox(img.get("bbox")),
    }
    
    
def normalize_candidates_and_gold_indices(rec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deduplicate candidate_hypotheses while preserving order,
    then recompute gold_indices based on gold_hypotheses.

    This fixes warnings such as:
      duplicate_candidate_hypotheses
    """
    candidates = rec.get("candidate_hypotheses") or []
    golds = rec.get("gold_hypotheses") or []

    # Deduplicate candidates while preserving order.
    deduped_candidates = []
    seen = set()

    for hyp in candidates:
        if hyp not in seen:
            seen.add(hyp)
            deduped_candidates.append(hyp)

    rec["candidate_hypotheses"] = deduped_candidates

    # Recompute gold_indices.
    new_gold_indices = []
    missing_golds = []

    for gold in golds:
        if gold in deduped_candidates:
            new_gold_indices.append(deduped_candidates.index(gold))
        else:
            missing_golds.append(gold)

    rec["gold_indices"] = new_gold_indices

    # Keep debug information if something unexpected happens.
    if missing_golds:
        rec["_schema_normalization_warnings"] = rec.get("_schema_normalization_warnings", [])
        rec["_schema_normalization_warnings"].append({
            "type": "gold_hypotheses_missing_from_candidates_after_dedup",
            "missing_golds": missing_golds,
        })

    return rec


def normalize_record(record: Dict[str, Any], drop_deprecated: bool = False) -> Dict[str, Any]:
    rec = copy.deepcopy(record)

    rec["schema_version"] = "MATI_SCHEMA_V1"

    # Normalize world model.
    rec["world_model_structured"] = normalize_world_model(rec.get("world_model_structured"))
    
    # Normalize world model.
    rec = normalize_candidates_and_gold_indices(rec)

    # Normalize observation cases.
    obs = copy.deepcopy(rec.get("observation_structured") or {})
    support_cases = obs.get("support_cases") or []
    query_cases = obs.get("query_cases") or []

    norm_support_cases = [
        normalize_case(c, role="support", index=i, record=rec, drop_deprecated=drop_deprecated)
        for i, c in enumerate(support_cases)
    ]
    norm_query_cases = [
        normalize_case(c, role="query", index=i, record=rec, drop_deprecated=drop_deprecated)
        for i, c in enumerate(query_cases)
    ]

    rec["observation_structured"] = {
        "support_cases": norm_support_cases,
        "query_cases": norm_query_cases,
    }

    # Build lookup for image input normalization.
    case_lookup = {}
    for c in norm_support_cases + norm_query_cases:
        key = (str(c.get("entity_name")), str(c.get("item_id")))
        case_lookup[key] = c

    # Normalize image inputs.
    support_imgs = rec.get("support_image_inputs") or []
    query_imgs = rec.get("query_image_inputs") or []

    rec["support_image_inputs"] = [
        normalize_image_input(img, case_lookup) for img in support_imgs
    ]
    rec["query_image_inputs"] = [
        normalize_image_input(img, case_lookup) for img in query_imgs
    ]

    # Add explicitly model-safe image inputs.
    rec["model_safe_support_image_inputs"] = [
        build_model_safe_image_input(img) for img in rec["support_image_inputs"]
    ]
    rec["model_safe_query_image_inputs"] = [
        build_model_safe_image_input(img) for img in rec["query_image_inputs"]
    ]

    # Normalize top-level requires_image.
    rec["requires_image"] = bool(rec.get("requires_image", True))

    return rec


def validate_record(rec: Dict[str, Any]) -> List[str]:
    """
    Return warning strings for one normalized record.
    """
    warnings = []

    candidates = rec.get("candidate_hypotheses") or []
    golds = rec.get("gold_hypotheses") or []
    gold_indices = rec.get("gold_indices") or []

    # Check gold hypotheses are in candidates.
    for g in golds:
        if g not in candidates:
            warnings.append(f"gold_not_in_candidates: {g}")

    # Check gold indices.
    for idx in gold_indices:
        if not isinstance(idx, int):
            warnings.append(f"gold_index_not_int: {idx}")
            continue
        if idx < 0 or idx >= len(candidates):
            warnings.append(f"gold_index_out_of_range: {idx}")
            continue
        if candidates[idx] not in golds:
            warnings.append(f"gold_index_points_to_non_gold: idx={idx}, hyp={candidates[idx]}")

    # Check duplicate candidates.
    if len(candidates) != len(set(candidates)):
        warnings.append("duplicate_candidate_hypotheses")

    # Check canonical case fields.
    obs = rec.get("observation_structured") or {}
    for role in ["support_cases", "query_cases"]:
        for i, c in enumerate(obs.get(role) or []):
            for required_key in [
                "entity_name",
                "item_id",
                "image_path",
                "visible_text_facts",
                "hidden_visual_clue_attributes",
                "gold_leaf",
                "gold_parent",
                "target_leaf_hypothesis",
            ]:
                if required_key not in c:
                    warnings.append(f"missing_case_key:{role}[{i}].{required_key}")

    return warnings


def collect_record_stats(rec: Dict[str, Any], stats: Dict[str, Any]) -> None:
    domain = rec.get("_merge_source_domain", "UNKNOWN")
    stats["domains"][domain] += 1

    obs = rec.get("observation_structured") or {}
    for role in ["support_cases", "query_cases"]:
        for c in obs.get(role) or []:
            stats["case_count"] += 1
            stats["case_keys"].update(c.keys())
            if not c.get("visible_text_facts"):
                stats["missing_visible_text_facts"] += 1
            if not c.get("hidden_visual_clue_attributes"):
                stats["empty_hidden_visual_clue_attributes"] += 1
            if not c.get("target_leaf_hypothesis"):
                stats["missing_target_leaf_hypothesis"] += 1

    for role in ["support_image_inputs", "query_image_inputs"]:
        for img in rec.get(role) or []:
            stats["image_input_count"] += 1
            leaked_keys = sorted(set(img.keys()) & LABEL_ORACLE_IMAGE_KEYS)
            if leaked_keys:
                stats["image_inputs_with_label_oracle_keys"] += 1
                stats["label_oracle_image_keys"].update(leaked_keys)


def process_file(
    input_path: Path,
    output_path: Path,
    drop_deprecated: bool = False,
) -> Dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "record_count": 0,
        "domains": Counter(),
        "case_count": 0,
        "case_keys": Counter(),
        "image_input_count": 0,
        "image_inputs_with_label_oracle_keys": 0,
        "label_oracle_image_keys": Counter(),
        "missing_visible_text_facts": 0,
        "empty_hidden_visual_clue_attributes": 0,
        "missing_target_leaf_hypothesis": 0,
        "validation_warning_count": 0,
        "validation_warning_examples": [],
    }

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            rec = json.loads(line)
            norm_rec = normalize_record(rec, drop_deprecated=drop_deprecated)

            warnings = validate_record(norm_rec)
            if warnings:
                stats["validation_warning_count"] += len(warnings)
                if len(stats["validation_warning_examples"]) < 20:
                    stats["validation_warning_examples"].append({
                        "line_no": line_no,
                        "sample_id": norm_rec.get("sample_id"),
                        "episode_id": norm_rec.get("episode_id"),
                        "warnings": warnings[:5],
                    })

            collect_record_stats(norm_rec, stats)

            fout.write(json.dumps(norm_rec, ensure_ascii=False) + "\n")
            stats["record_count"] += 1

    # Convert counters to normal dicts.
    stats["domains"] = dict(stats["domains"])
    stats["case_keys"] = dict(stats["case_keys"])
    stats["label_oracle_image_keys"] = dict(stats["label_oracle_image_keys"])

    return stats


def atomic_replace_with_backup(src: Path, new_file: Path) -> Path:
    """
    Replace src with new_file and keep src.bak.
    """
    backup = src.with_suffix(src.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(src, backup)
    else:
        # Avoid overwriting previous backup.
        i = 1
        while True:
            backup_i = src.with_suffix(src.suffix + f".bak{i}")
            if not backup_i.exists():
                backup = backup_i
                shutil.copy2(src, backup)
                break
            i += 1

    tmp_replace = src.with_suffix(src.suffix + ".tmp_normalized")
    shutil.copy2(new_file, tmp_replace)
    os.replace(tmp_replace, src)
    return backup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mati-dir",
        type=str,
        default=f"{MATI_ROOT}/data/MATI",
        help="Directory containing MATI JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Default: <mati-dir>/schema_v1",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite original files after creating .bak backup.",
    )
    parser.add_argument(
        "--drop-deprecated",
        action="store_true",
        help="Drop deprecated case keys such as text_facts and image_revealed_attributes.",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="normalization_report.json",
        help="Report file name.",
    )
    args = parser.parse_args()

    mati_dir = Path(args.mati_dir)
    output_dir = Path(args.output_dir) if args.output_dir else mati_dir / "schema_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_stats = {
        "schema_version": "MATI_SCHEMA_V1",
        "mati_dir": str(mati_dir),
        "output_dir": str(output_dir),
        "in_place": args.in_place,
        "drop_deprecated": args.drop_deprecated,
        "files": {},
        "missing_files": [],
        "backups": {},
    }

    for fname in TARGET_FILES:
        input_path = mati_dir / fname
        output_path = output_dir / fname

        if not input_path.exists():
            print(f"[WARN] Missing file: {input_path}")
            all_stats["missing_files"].append(str(input_path))
            continue

        print(f"[INFO] Normalizing: {input_path}")
        stats = process_file(
            input_path=input_path,
            output_path=output_path,
            drop_deprecated=args.drop_deprecated,
        )
        all_stats["files"][fname] = stats

        print(f"[INFO] Wrote: {output_path}")
        print(f"[INFO] Records: {stats['record_count']}")
        print(f"[INFO] Validation warnings: {stats['validation_warning_count']}")

        if args.in_place:
            backup = atomic_replace_with_backup(input_path, output_path)
            all_stats["backups"][fname] = str(backup)
            print(f"[INFO] In-place replaced original. Backup: {backup}")

    report_path = output_dir / args.report_name
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Report written to: {report_path}")
    print("[DONE] Schema normalization finished.")


if __name__ == "__main__":
    main()