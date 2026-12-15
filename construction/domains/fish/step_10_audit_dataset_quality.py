from __future__ import annotations

import argparse
from pathlib import Path

from common_utils import ensure_dir, iter_jsonl, normalize_text, write_json


def _valid_image_path(x) -> bool:
    s = str(x or "").strip()
    return bool(s) and s.lower() not in {"nan", "none", "null"}


"""
Leak-debug version.

Adds exported sample-id lists so you can inspect remaining issues directly.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hypothesis-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    inp = Path(args.hypothesis_dir)
    out = ensure_dir(args.output_dir)

    rows = list(iter_jsonl(inp / "combined_hypothesis_tasks.jsonl"))
    num_text_leaks = 0
    num_image_attr_name_leaks = 0
    num_requires_image_missing_inputs = 0
    num_bad_gold_alignment = 0

    text_leak_sample_ids = []
    image_attr_leak_sample_ids = []
    missing_image_sample_ids = []
    bad_gold_alignment_sample_ids = []

    for rec in rows:
        sample_id = rec.get("sample_id", "")
        obs = normalize_text(rec.get("observation_text", ""))
        if rec.get("requires_image"):
            image_inputs = rec.get("support_image_inputs", []) + rec.get("query_image_inputs", [])
            if (not rec.get("support_image_inputs") or not rec.get("query_image_inputs") or
                    any(not _valid_image_path(x.get("image_path")) for x in image_inputs)):
                num_requires_image_missing_inputs += 1
                missing_image_sample_ids.append(sample_id)

        found_text_leak = False
        for hyp in rec.get("gold_hypotheses", []):
            if " is " in hyp:
                leaf = hyp.split(" is ", 1)[1].rstrip(".")
                if normalize_text(leaf) in obs:
                    num_text_leaks += 1
                    text_leak_sample_ids.append(sample_id)
                    found_text_leak = True
                    break

        hidden = []
        for c in rec.get("observation_structured", {}).get("support_cases", []) + rec.get("observation_structured", {}).get("query_cases", []):
            hidden.extend(c.get("hidden_visual_clue_attributes", []))
        if not found_text_leak:
            pass
        for attr in hidden:
            if normalize_text(attr) and normalize_text(attr) in obs:
                num_image_attr_name_leaks += 1
                image_attr_leak_sample_ids.append(sample_id)
                break

        cands = rec.get("candidate_hypotheses", [])
        gold = rec.get("gold_hypotheses", [])
        idxs = rec.get("gold_indices", [])
        try:
            ok = all(cands[i] == g for i, g in zip(idxs, gold))
        except Exception:
            ok = False
        if not ok:
            num_bad_gold_alignment += 1
            bad_gold_alignment_sample_ids.append(sample_id)

    summary = {
        "num_samples": len(rows),
        "num_text_leaks": num_text_leaks,
        "num_image_attr_name_leaks": num_image_attr_name_leaks,
        "num_requires_image_missing_inputs": num_requires_image_missing_inputs,
        "num_bad_gold_alignment": num_bad_gold_alignment,
    }
    write_json(summary, out / "step10_summary.json")
    write_json(text_leak_sample_ids, out / "text_leak_sample_ids.json")
    write_json(image_attr_leak_sample_ids, out / "image_attr_leak_sample_ids.json")
    write_json(missing_image_sample_ids, out / "missing_image_sample_ids.json")
    write_json(bad_gold_alignment_sample_ids, out / "bad_gold_alignment_sample_ids.json")
    print(summary)


if __name__ == "__main__":
    main()
