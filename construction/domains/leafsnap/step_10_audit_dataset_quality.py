from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import iter_jsonl, normalize_text, write_csv, write_json


def text_contains_any(text: str, phrases) -> bool:
    t = normalize_text(text)
    for p in phrases:
        if normalize_text(p) in t:
            return True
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
        obs = rec.get("observation_text", "")
        support_leafs = [x.get("gold_leaf") for x in rec.get("support_image_inputs", []) if x.get("gold_leaf")]
        query_leafs = [x.get("gold_leaf") for x in rec.get("query_image_inputs", []) if x.get("gold_leaf")]
        leaked_leaf_in_text = text_contains_any(obs, support_leafs + query_leafs)
        image_revealed = []
        support_inputs = rec.get("support_image_inputs", []) or []
        query_inputs = rec.get("query_image_inputs", []) or []
        for x in support_inputs + query_inputs:
            image_revealed.extend(x.get("image_revealed_attributes", []))
        image_reveals_leaf_tokens = any(text_contains_any(" ".join(image_revealed), [leaf]) for leaf in support_leafs + query_leafs)
        requires_image = bool(rec.get("requires_image", False))
        has_real_inputs = any((x.get("image_path") for x in support_inputs + query_inputs))
        bad_gold_alignment = not all(0 <= int(i) < len(rec.get("candidate_hypotheses", [])) for i in rec.get("gold_indices", []))
        rows.append({
            "sample_id": rec.get("sample_id"),
            "episode_id": rec.get("episode_id"),
            "num_candidates": len(rec.get("candidate_hypotheses", [])),
            "num_gold": len(rec.get("gold_hypotheses", [])),
            "leaked_leaf_in_text": int(leaked_leaf_in_text),
            "image_revealed_mentions_leaf": int(image_reveals_leaf_tokens),
            "requires_image": int(requires_image),
            "requires_image_missing_inputs": int(requires_image and not has_real_inputs),
            "bad_gold_alignment": int(bad_gold_alignment),
        })

    df = pd.DataFrame(rows)
    write_csv(df, out / "quality_audit.csv")
    summary = {
        "num_samples": int(len(df)),
        "num_text_leaks": int(df["leaked_leaf_in_text"].sum()) if not df.empty else 0,
        "num_image_attr_name_leaks": int(df["image_revealed_mentions_leaf"].sum()) if not df.empty else 0,
        "num_requires_image_missing_inputs": int(df["requires_image_missing_inputs"].sum()) if not df.empty else 0,
        "num_bad_gold_alignment": int(df["bad_gold_alignment"].sum()) if not df.empty else 0,
    }
    write_json(summary, out / "step10_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
