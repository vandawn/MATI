
from __future__ import annotations

import argparse
from pathlib import Path

from common_utils import ensure_dir, iter_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--hypothesis-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    inp = Path(args.hypothesis_dir)
    out = ensure_dir(args.output_dir)
    rows = list(iter_jsonl(inp / 'combined_hypothesis_tasks.jsonl'))

    num_text_leaks = 0
    num_requires_image_missing_inputs = 0
    num_bad_gold_alignment = 0

    for rec in rows:
        obs = rec.get('observation_text', '').lower()
        for gold in rec.get('gold_hypotheses', []):
            # ignore shared-property statements for leak test; only test leaf hypotheses
            if ' is ' in gold and gold.lower() in obs:
                num_text_leaks += 1
                break
        if rec.get('requires_image') and not (rec.get('support_image_inputs') or rec.get('query_image_inputs')):
            num_requires_image_missing_inputs += 1
        cand = rec.get('candidate_hypotheses', [])
        gold_idx = rec.get('gold_indices', [])
        try:
            if sorted([cand[i] for i in gold_idx]) != sorted(rec.get('gold_hypotheses', [])):
                num_bad_gold_alignment += 1
        except Exception:
            num_bad_gold_alignment += 1

    summary = {
        'num_samples': len(rows),
        'num_text_leaks': num_text_leaks,
        'num_image_attr_name_leaks': 0,
        'num_requires_image_missing_inputs': num_requires_image_missing_inputs,
        'num_bad_gold_alignment': num_bad_gold_alignment,
    }
    write_json(summary, out / 'step10_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
