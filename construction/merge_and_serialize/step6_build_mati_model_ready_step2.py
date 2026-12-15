#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2: Build model-ready MATI files.

This script separates each normalized MATI record into:

1. model_input:
   What the model is allowed to see.
   It removes gold labels, target hypotheses, hidden visual clues, and oracle fields.

2. labels:
   The correct answer.
   It contains gold_hypotheses, gold_indices, and gold option labels.

3. supervised:
   Input + label in one record.
   Useful for training, evaluation, and debugging.

Recommended input:
  $MATI_ROOT/data/MATI/schema_v1
or:
  $MATI_ROOT/data/MATI/schema_v1_dedup

Output:
  $MATI_ROOT/data/MATI/model_ready
"""

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import os
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable


TARGET_FILES = [
    "combined_hypothesis_tasks.jsonl",
    "stage_a_hypothesis_tasks.jsonl",
    "stage_b_hypothesis_tasks.jsonl",
    "stage_c_hypothesis_tasks.jsonl",
]


LEAKAGE_KEYS_EXACT = {
    # Direct labels / answers
    "gold_hypotheses",
    "gold_indices",
    "gold_leaf",
    "gold_parent",
    "target_leaf_hypothesis",
    "target_hypothesis",
    "answer",
    "answers",
    "label",
    "labels",

    # Visual oracle / hidden clues
    "image_revealed_attributes",
    "hidden_visual_clue_attributes",
    "hidden_attributes",
    "hidden_visual_attributes",

    # Induction gold rules
    "shared_property_hypotheses",

    # Internal debug fields
    "_schema_normalization_warnings",
}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            yield line_no, json.loads(line)


def write_jsonl_record(f, obj: Dict[str, Any]) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def index_to_option_label(index: int) -> str:
    """
    0 -> A
    1 -> B
    ...
    25 -> Z
    26 -> AA
    27 -> AB
    """
    label = ""
    index += 1
    while index > 0:
        index, rem = divmod(index - 1, 26)
        label = chr(ord("A") + rem) + label
    return label


def sanitize_obj(obj: Any) -> Any:
    """
    Recursively remove fields that should not be visible to the model.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in LEAKAGE_KEYS_EXACT:
                continue
            out[k] = sanitize_obj(v)
        return out

    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]

    return obj


def deduplicate_candidates_and_recompute_gold(
    candidates: List[str],
    gold_hypotheses: List[str],
) -> Tuple[List[str], List[int], Dict[str, Any]]:
    """
    Deduplicate candidate_hypotheses while preserving order,
    then recompute gold_indices from gold_hypotheses.

    Returns:
      deduped_candidates
      recomputed_gold_indices
      info
    """
    seen = set()
    deduped = []
    removed = 0

    for hyp in candidates:
        if hyp not in seen:
            seen.add(hyp)
            deduped.append(hyp)
        else:
            removed += 1

    gold_indices = []
    missing_golds = []

    for gold in gold_hypotheses:
        if gold in deduped:
            gold_indices.append(deduped.index(gold))
        else:
            missing_golds.append(gold)

    info = {
        "original_candidate_count": len(candidates),
        "deduped_candidate_count": len(deduped),
        "duplicates_removed": removed,
        "missing_gold_count": len(missing_golds),
        "missing_golds": missing_golds,
    }

    return deduped, gold_indices, info


def optionize_candidates(candidates: List[str]) -> List[Dict[str, Any]]:
    return [
        {
            "index": i,
            "option_label": index_to_option_label(i),
            "hypothesis": hyp,
        }
        for i, hyp in enumerate(candidates)
    ]


def build_safe_image_from_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """
    Image information visible to the model.
    No gold label, no hidden visual clue.
    """
    return {
        "entity_name": case.get("entity_name"),
        "item_id": case.get("item_id"),
        "image_path": case.get("image_path"),
        "bbox": case.get("bbox"),
    }


def build_model_visible_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """
    Case information visible to the model.
    """
    return {
        "case_role": case.get("case_role"),
        "case_index": case.get("case_index"),
        "entity_name": case.get("entity_name"),
        "item_id": case.get("item_id"),
        "visible_text_facts": case.get("visible_text_facts", []),
        "image": build_safe_image_from_case(case),
    }


def get_stage_instruction(stage: str) -> str:
    stage = stage or ""

    if stage == "stage_a":
        return (
            "You are given one or more multimodal cases and a list of candidate hypotheses. "
            "Use the visible text facts and the corresponding image evidence to select the correct "
            "abductive hypothesis or hypotheses. Return only valid JSON."
        )

    if stage == "stage_b":
        return (
            "You are given support cases and a list of candidate hypotheses. "
            "Infer the shared rule or shared property hypotheses supported by the cases. "
            "Return only valid JSON."
        )

    if stage == "stage_c":
        return (
            "You are given support/query cases and a list of candidate hypotheses. "
            "Apply the induced rule to the query case and select the correct transferred hypothesis "
            "or hypotheses. Return only valid JSON."
        )

    if stage == "combined":
        return (
            "You are given a local world model, support cases, query cases, images, and candidate hypotheses. "
            "First perform abductive reasoning for the support cases, then infer shared rules, and finally "
            "transfer the induced rule to the query case. Select all correct candidate hypotheses. "
            "Return only valid JSON."
        )

    return (
        "You are given a multimodal reasoning task and candidate hypotheses. "
        "Select all correct candidate hypotheses. Return only valid JSON."
    )


def build_prompt(input_record: Dict[str, Any]) -> str:
    """
    Build a plain-text prompt for LLM/VLM experiments.
    The structured fields remain available separately; this prompt is only a convenience.
    """
    lines = []

    lines.append("Task:")
    lines.append(input_record["task_instruction"])
    lines.append("")

    lines.append("Required output format:")
    lines.append(json.dumps(input_record["prediction_schema"], ensure_ascii=False))
    lines.append("")

    lines.append("Metadata:")
    lines.append(f"- sample_id: {input_record.get('sample_id')}")
    lines.append(f"- stage: {input_record.get('stage')}")
    lines.append(f"- source_domain: {input_record.get('source_domain')}")
    lines.append("")

    wm = input_record.get("world_model_structured", {})
    lines.append("World model:")
    lines.append(json.dumps(wm, ensure_ascii=False, indent=2))
    lines.append("")

    support_cases = input_record.get("support_cases", [])
    lines.append("Support cases:")
    for case in support_cases:
        lines.append(f"- case_index: {case.get('case_index')}")
        lines.append(f"  entity_name: {case.get('entity_name')}")
        lines.append(f"  image_path: {case.get('image', {}).get('image_path')}")
        lines.append(f"  bbox: {case.get('image', {}).get('bbox')}")
        lines.append("  visible_text_facts:")
        for fact in case.get("visible_text_facts", []):
            lines.append(f"    - {fact}")
    lines.append("")

    query_cases = input_record.get("query_cases", [])
    lines.append("Query cases:")
    for case in query_cases:
        lines.append(f"- case_index: {case.get('case_index')}")
        lines.append(f"  entity_name: {case.get('entity_name')}")
        lines.append(f"  image_path: {case.get('image', {}).get('image_path')}")
        lines.append(f"  bbox: {case.get('image', {}).get('bbox')}")
        lines.append("  visible_text_facts:")
        for fact in case.get("visible_text_facts", []):
            lines.append(f"    - {fact}")
    lines.append("")

    lines.append("Candidate hypotheses:")
    for cand in input_record.get("candidate_hypotheses", []):
        lines.append(
            f"{cand['option_label']}. {cand['hypothesis']}"
        )
    lines.append("")

    lines.append(
        "Return JSON only, for example: "
        '{"selected_option_labels": ["A"], "selected_indices": [0], "selected_hypotheses": ["..."]}'
    )

    return "\n".join(lines)


def build_model_input_record(
    rec: Dict[str, Any],
    deduped_candidates: List[str],
    include_prompt: bool = True,
    include_raw_world_model_text: bool = False,
) -> Dict[str, Any]:
    obs = rec.get("observation_structured") or {}
    support_cases = obs.get("support_cases") or []
    query_cases = obs.get("query_cases") or []

    safe_world_model = sanitize_obj(rec.get("world_model_structured") or {})

    input_record = {
        "sample_id": rec.get("sample_id"),
        "episode_id": rec.get("episode_id"),
        "schema_version": rec.get("schema_version", "MATI_SCHEMA_V1"),
        "stage": rec.get("stage"),
        "source_domain": rec.get("_merge_source_domain"),
        "source_dataset": rec.get("_merge_source_dataset"),
        "requires_image": bool(rec.get("requires_image", True)),

        "task_instruction": get_stage_instruction(rec.get("stage")),

        # Safe structured world model.
        # shared_property_hypotheses and other answer-like fields are removed.
        "world_model_structured": safe_world_model,

        # Safe case inputs.
        # Only visible text and safe image pointers are included.
        "support_cases": [
            build_model_visible_case(c) for c in support_cases
        ],
        "query_cases": [
            build_model_visible_case(c) for c in query_cases
        ],

        # Candidate hypotheses are visible to the model.
        "candidate_hypotheses": optionize_candidates(deduped_candidates),

        # Expected prediction format.
        "prediction_schema": {
            "selected_option_labels": ["A"],
            "selected_indices": [0],
            "selected_hypotheses": ["candidate hypothesis text"],
        },
    }

    # Raw world_model_text may contain answer-like information in some generated datasets.
    # Therefore it is disabled by default.
    if include_raw_world_model_text:
        input_record["world_model_text"] = rec.get("world_model_text")

    if include_prompt:
        input_record["prompt"] = build_prompt(input_record)

    return input_record


def build_label_record(
    rec: Dict[str, Any],
    gold_indices: List[int],
    deduped_candidates: List[str],
    candidate_info: Dict[str, Any],
) -> Dict[str, Any]:
    gold_hypotheses = rec.get("gold_hypotheses") or []
    gold_option_labels = [
        index_to_option_label(i) for i in gold_indices
    ]

    answer_json = {
        "selected_option_labels": gold_option_labels,
        "selected_indices": gold_indices,
        "selected_hypotheses": gold_hypotheses,
    }

    return {
        "sample_id": rec.get("sample_id"),
        "episode_id": rec.get("episode_id"),
        "schema_version": rec.get("schema_version", "MATI_SCHEMA_V1"),
        "stage": rec.get("stage"),
        "source_domain": rec.get("_merge_source_domain"),
        "source_dataset": rec.get("_merge_source_dataset"),

        "gold_option_labels": gold_option_labels,
        "gold_indices": gold_indices,
        "gold_hypotheses": gold_hypotheses,
        "num_gold": len(gold_hypotheses),

        "answer_json": answer_json,

        "candidate_normalization": candidate_info,
        "candidate_count": len(deduped_candidates),
    }


def validate_no_obvious_leakage(input_record: Dict[str, Any]) -> List[str]:
    """
    Defensive leakage check over model_input record.
    Candidate hypotheses are allowed.
    """
    warnings = []

    serialized = json.dumps(input_record, ensure_ascii=False)

    banned_markers = [
        "gold_hypotheses",
        "gold_indices",
        "gold_leaf",
        "gold_parent",
        "target_leaf_hypothesis",
        "image_revealed_attributes",
        "hidden_visual_clue_attributes",
        "shared_property_hypotheses",
    ]

    for marker in banned_markers:
        if marker in serialized:
            warnings.append(f"possible_leakage_marker_found:{marker}")

    return warnings


def process_file(
    input_path: Path,
    output_dir: Path,
    include_prompt: bool = True,
    include_raw_world_model_text: bool = False,
) -> Dict[str, Any]:
    stem = input_path.stem

    input_out_path = output_dir / f"{stem}.model_input.jsonl"
    label_out_path = output_dir / f"{stem}.labels.jsonl"
    supervised_out_path = output_dir / f"{stem}.supervised.jsonl"

    stats = {
        "input_path": str(input_path),
        "model_input_path": str(input_out_path),
        "labels_path": str(label_out_path),
        "supervised_path": str(supervised_out_path),
        "record_count": 0,
        "domains": Counter(),
        "stages": Counter(),
        "candidate_duplicate_records": 0,
        "candidate_duplicates_removed": 0,
        "records_with_missing_golds_after_dedup": 0,
        "leakage_warning_count": 0,
        "leakage_warning_examples": [],
    }

    with input_out_path.open("w", encoding="utf-8") as f_input, \
         label_out_path.open("w", encoding="utf-8") as f_label, \
         supervised_out_path.open("w", encoding="utf-8") as f_supervised:

        for line_no, rec in read_jsonl(input_path):
            candidates = rec.get("candidate_hypotheses") or []
            gold_hypotheses = rec.get("gold_hypotheses") or []

            deduped_candidates, gold_indices, candidate_info = (
                deduplicate_candidates_and_recompute_gold(
                    candidates=candidates,
                    gold_hypotheses=gold_hypotheses,
                )
            )

            if candidate_info["duplicates_removed"] > 0:
                stats["candidate_duplicate_records"] += 1
                stats["candidate_duplicates_removed"] += candidate_info["duplicates_removed"]

            if candidate_info["missing_gold_count"] > 0:
                stats["records_with_missing_golds_after_dedup"] += 1

            model_input = build_model_input_record(
                rec=rec,
                deduped_candidates=deduped_candidates,
                include_prompt=include_prompt,
                include_raw_world_model_text=include_raw_world_model_text,
            )

            label_record = build_label_record(
                rec=rec,
                gold_indices=gold_indices,
                deduped_candidates=deduped_candidates,
                candidate_info=candidate_info,
            )

            leakage_warnings = validate_no_obvious_leakage(model_input)
            if leakage_warnings:
                stats["leakage_warning_count"] += len(leakage_warnings)
                if len(stats["leakage_warning_examples"]) < 20:
                    stats["leakage_warning_examples"].append({
                        "line_no": line_no,
                        "sample_id": rec.get("sample_id"),
                        "warnings": leakage_warnings,
                    })

            supervised_record = {
                "sample_id": rec.get("sample_id"),
                "episode_id": rec.get("episode_id"),
                "stage": rec.get("stage"),
                "source_domain": rec.get("_merge_source_domain"),
                "source_dataset": rec.get("_merge_source_dataset"),
                "input": model_input,
                "label": label_record,
            }

            write_jsonl_record(f_input, model_input)
            write_jsonl_record(f_label, label_record)
            write_jsonl_record(f_supervised, supervised_record)

            stats["record_count"] += 1
            stats["domains"][rec.get("_merge_source_domain", "UNKNOWN")] += 1
            stats["stages"][rec.get("stage", "UNKNOWN")] += 1

    stats["domains"] = dict(stats["domains"])
    stats["stages"] = dict(stats["stages"])

    return stats


def choose_default_input_dir(mati_dir: Path) -> Path:
    """
    Prefer schema_v1_dedup if it exists, otherwise schema_v1.
    """
    dedup_dir = mati_dir / "schema_v1_dedup"
    schema_v1_dir = mati_dir / "schema_v1"

    if dedup_dir.exists():
        return dedup_dir
    return schema_v1_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mati-dir",
        type=str,
        default=f"{MATI_ROOT}/data/MATI",
        help="Base MATI directory.",
    )

    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help=(
            "Directory containing normalized JSONL files. "
            "Default: <mati-dir>/schema_v1_dedup if exists, otherwise <mati-dir>/schema_v1"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Default: <mati-dir>/model_ready",
    )

    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Do not include plain-text prompt field in model_input records.",
    )

    parser.add_argument(
        "--include-raw-world-model-text",
        action="store_true",
        help=(
            "Include raw world_model_text in model input. "
            "Disabled by default because raw text may contain answer-like information."
        ),
    )

    parser.add_argument(
        "--report-name",
        type=str,
        default="model_ready_report.json",
    )

    args = parser.parse_args()

    mati_dir = Path(args.mati_dir)
    input_dir = Path(args.input_dir) if args.input_dir else choose_default_input_dir(mati_dir)
    output_dir = Path(args.output_dir) if args.output_dir else mati_dir / "model_ready"

    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "step": "MATI_MODEL_READY_STEP2",
        "mati_dir": str(mati_dir),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "include_prompt": not args.no_prompt,
        "include_raw_world_model_text": args.include_raw_world_model_text,
        "files": {},
        "missing_files": [],
    }

    print(f"[INFO] MATI dir: {mati_dir}")
    print(f"[INFO] Input dir: {input_dir}")
    print(f"[INFO] Output dir: {output_dir}")

    for fname in TARGET_FILES:
        input_path = input_dir / fname

        if not input_path.exists():
            print(f"[WARN] Missing file: {input_path}")
            report["missing_files"].append(str(input_path))
            continue

        print(f"\n[INFO] Processing: {input_path}")

        stats = process_file(
            input_path=input_path,
            output_dir=output_dir,
            include_prompt=not args.no_prompt,
            include_raw_world_model_text=args.include_raw_world_model_text,
        )

        report["files"][fname] = stats

        print(f"[INFO] Records: {stats['record_count']}")
        print(f"[INFO] Candidate duplicate records: {stats['candidate_duplicate_records']}")
        print(f"[INFO] Candidate duplicates removed: {stats['candidate_duplicates_removed']}")
        print(f"[INFO] Leakage warnings: {stats['leakage_warning_count']}")

    report_path = output_dir / args.report_name
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Report written to: {report_path}")
    print("[DONE] Model-ready dataset construction finished.")


if __name__ == "__main__":
    main()