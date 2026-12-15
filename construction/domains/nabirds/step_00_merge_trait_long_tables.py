from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import normalize_text, write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-csvs', nargs='+', required=True)
    parser.add_argument('--output-csv', required=True)
    args = parser.parse_args()

    dfs = [pd.read_csv(p) for p in args.input_csvs]
    df = pd.concat(dfs, ignore_index=True)
    for col in ['species_name', 'scientific_name', 'common_name', 'attribute_group_name', 'attribute_value_name', 'attribute_name', 'attribute_source']:
        if col not in df.columns:
            df[col] = ''
    if 'is_image_groundable' not in df.columns:
        df['is_image_groundable'] = 0
    df['attribute_group_name'] = df['attribute_group_name'].astype(str).str.strip()
    df['attribute_value_name'] = df['attribute_value_name'].astype(str).str.strip()
    df['attribute_name'] = df['attribute_name'].astype(str).str.strip()
    df['scientific_name_norm'] = df['scientific_name'].astype(str).apply(normalize_text)
    df['common_name_norm'] = df['common_name'].astype(str).apply(normalize_text)
    df = df.drop_duplicates(subset=['scientific_name_norm', 'common_name_norm', 'attribute_name', 'attribute_source'])
    write_csv(df.drop(columns=['scientific_name_norm', 'common_name_norm']), args.output_csv)
    print({'num_rows': int(len(df)), 'output_csv': str(args.output_csv)})


if __name__ == '__main__':
    main()
