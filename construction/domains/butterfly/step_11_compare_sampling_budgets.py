
from __future__ import annotations

import argparse
from pathlib import Path

from common_utils import iter_jsonl, write_csv
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--erlou-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    erlous = list(iter_jsonl(Path(args.erlou_dir) / 'erlous.jsonl'))
    rows = []
    for budget in [6, 12, 18, 24]:
        rows.append({'episodes_per_erlou': budget, 'estimated_num_episodes': budget * len(erlous), 'num_erlous': len(erlous)})
    write_csv(pd.DataFrame(rows), Path(args.output_dir) / 'budget_comparison.csv')
    print({'num_budgets': len(rows), 'num_erlous': len(erlous)})


if __name__ == '__main__':
    main()
