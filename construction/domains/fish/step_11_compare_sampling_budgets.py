from __future__ import annotations

import argparse
from pathlib import Path

from common_utils import iter_jsonl, write_json


def _collect(root: Path):
    rows = list(iter_jsonl(root / "step09_tasks" / "combined_hypothesis_tasks.jsonl"))
    leaf_sets, item_sets, leaves, items = set(), set(), set(), set()
    for rec in rows:
        cases = rec.get("observation_structured", {}).get("support_cases", []) + rec.get("observation_structured", {}).get("query_cases", [])
        gold_leaves = tuple(sorted(x.get("gold_leaf", "") for x in cases))
        gold_items = tuple(sorted(x.get("item_id", "") for x in cases))
        leaf_sets.add(gold_leaves)
        item_sets.add(gold_items)
        leaves.update(gold_leaves)
        items.update(gold_items)
    return {"num_samples": len(rows), "unique_leaf_sets": len(leaf_sets), "unique_item_sets": len(item_sets), "leaf_coverage": len(leaves), "item_coverage": len(items)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a-root", required=True)
    parser.add_argument("--run-b-root", required=True)
    parser.add_argument("--label-a", default="run_a")
    parser.add_argument("--label-b", default="run_b")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json({args.label_a: _collect(Path(args.run_a_root)), args.label_b: _collect(Path(args.run_b_root))}, out / "compare_summary.json")
    print({"num_budgets": 2, "labels": [args.label_a, args.label_b]})


if __name__ == "__main__":
    main()
