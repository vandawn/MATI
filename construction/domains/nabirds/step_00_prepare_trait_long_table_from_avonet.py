
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common_utils import write_csv


NUMERIC_COLS = [
    'Beak.Length_Culmen',
    'Beak.Length_Nares',
    'Beak.Width',
    'Beak.Depth',
    'Tarsus.Length',
    'Wing.Length',
    'Kipps.Distance',
    'Secondary1',
    'Hand-Wing.Index',
    'Tail.Length',
    'Mass',
]

CATEGORICAL_COLS = [
    'Habitat',
    'Habitat.Density',
    'Migration',
    'Trophic.Level',
    'Trophic.Niche',
    'Primary.Lifestyle',
]

GROUNDABLE_NUMERIC_COLS = {
    'Beak.Length_Culmen',
    'Beak.Length_Nares',
    'Beak.Width',
    'Beak.Depth',
    'Tarsus.Length',
    'Wing.Length',
    'Kipps.Distance',
    'Secondary1',
    'Hand-Wing.Index',
    'Tail.Length',
}


def _label_for_bin(value: float, edges: list[float]) -> str:
    if value <= edges[1]:
        return 'small'
    if value <= edges[2]:
        return 'medium'
    return 'large'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-file', required=True)
    parser.add_argument('--sheet-name', default='AVONET2_eBird')
    parser.add_argument('--output-csv', required=True)
    args = parser.parse_args()

    df = pd.read_excel(Path(args.input_file), sheet_name=args.sheet_name)

    rows = []
    for rec in df.to_dict('records'):
        sci = str(rec.get('Species2', '')).strip()
        if not sci or sci.lower() == 'nan':
            continue

        for c in CATEGORICAL_COLS:
            if c not in rec or pd.isna(rec[c]):
                continue
            val = str(rec[c]).strip()
            if not val or val.lower() == 'nan':
                continue
            rows.append({
                'species_name': sci,
                'scientific_name': sci,
                'common_name': '',
                'attribute_group_name': c.replace('.', ' '),
                'attribute_value_name': val,
                'attribute_name': f"{val} {c.replace('.', ' ')}",
                'attribute_source': 'avonet2_ebird',
                'is_image_groundable': 0,
            })

    for c in NUMERIC_COLS:
        vals = pd.to_numeric(df[c], errors='coerce')
        valid = vals.dropna()
        if valid.empty:
            continue
        edges = list(np.quantile(valid, [0.0, 0.33, 0.66, 1.0]))
        for sci, v in zip(df['Species2'].astype(str), vals.tolist()):
            if sci.lower() == 'nan' or pd.isna(v):
                continue
            label = _label_for_bin(float(v), edges)
            rows.append({
                'species_name': sci,
                'scientific_name': sci,
                'common_name': '',
                'attribute_group_name': c.replace('.', ' '),
                'attribute_value_name': label,
                'attribute_name': f"{label} {c.replace('.', ' ')}",
                'attribute_source': 'avonet2_ebird',
                'is_image_groundable': int(c in GROUNDABLE_NUMERIC_COLS),
            })

    out_df = pd.DataFrame(rows)
    out_df = out_df.drop_duplicates(subset=['scientific_name', 'attribute_name', 'attribute_source'])
    write_csv(out_df.sort_values(['scientific_name', 'attribute_group_name', 'attribute_name']), args.output_csv)
    print({'num_rows': int(len(out_df)), 'species_with_traits': int(out_df['scientific_name'].nunique()), 'output_csv': str(args.output_csv)})


if __name__ == '__main__':
    main()
