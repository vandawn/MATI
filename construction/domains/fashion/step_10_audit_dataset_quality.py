from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from common_utils import iter_jsonl, normalize_text, write_csv, write_json


def text_contains_any(text: str, phrases) -> bool:
    t = normalize_text(text)
    for p in phrases:
        if normalize_text(str(p)) in t:
            return True
    return False


def _valid_image_path(x: Any) -> bool:
    s = str(x).strip()
    return bool(s) and s.lower() not in {"nan", "none", "null"}


def _obs_struct_nonempty(obs: Any) -> bool:
    if isinstance(obs, dict):
        return bool(obs.get("support_cases") or obs.get("query_cases"))
    if isinstance(obs, list):
        return bool(obs)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hypothesis-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    inp = Path(args.hypothesis_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    combined = list(iter_jsonl(inp / "combined_hypothesis_tasks.jsonl"))
    rows = []
    for rec in combined:
        obs = rec["observation_text"]
        support_leafs = [x.get("gold_leaf") for x in rec.get("support_image_inputs", []) if x.get("gold_leaf")]
        query_leafs = [x.get("gold_leaf") for x in rec.get("query_image_inputs", []) if x.get("gold_leaf")]
        leaked_leaf_in_text = text_contains_any(obs, support_leafs + query_leafs)

        image_inputs = rec.get("support_image_inputs", []) + rec.get("query_image_inputs", [])
        image_revealed = []
        for x in image_inputs:
            image_revealed.extend(x.get("image_revealed_attributes", []))
        image_reveals_leaf_tokens = any(text_contains_any(" ".join(image_revealed), [leaf]) for leaf in support_leafs + query_leafs)

        missing_image_inputs = 0
        if rec.get("requires_image", False):
            missing_image_inputs = int(not any(_valid_image_path(x.get("image_path")) for x in image_inputs))

        rows.append({
            "sample_id": rec["sample_id"],
            "episode_id": rec["episode_id"],
            "num_candidates": len(rec["candidate_hypotheses"]),
            "num_gold": len(rec["gold_hypotheses"]),
            "leaked_leaf_in_text": int(leaked_leaf_in_text),
            "image_revealed_mentions_leaf": int(image_reveals_leaf_tokens),
            "requires_image": int(rec.get("requires_image", False)),
            "missing_image_inputs": missing_image_inputs,
            "empty_observation_structured": int(not _obs_struct_nonempty(rec.get("observation_structured"))),
        })

    df = pd.DataFrame(rows)
    write_csv(df, out / "quality_audit.csv")
    summary = {
        "num_samples": int(len(df)),
        "num_text_leaks": int(df["leaked_leaf_in_text"].sum()) if not df.empty else 0,
        "num_image_attr_name_leaks": int(df["image_revealed_mentions_leaf"].sum()) if not df.empty else 0,
        "num_requires_image_missing_inputs": int(df["missing_image_inputs"].sum()) if not df.empty else 0,
        "num_empty_observation_structured": int(df["empty_observation_structured"].sum()) if not df.empty else 0,
    }
    write_json(summary, out / "step10_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
