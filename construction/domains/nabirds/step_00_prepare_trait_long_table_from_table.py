from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common_utils import normalize_text, write_csv


def _read_table(path: Path, sheet_name: str | None) -> pd.DataFrame:
    if path.suffix.lower() in {'.xlsx', '.xls'}:
        return pd.read_excel(path, sheet_name=sheet_name or 0)
    return pd.read_csv(path)


def _find_col(df: pd.DataFrame, candidates: list[str], required: bool = False) -> str | None:
    norm_map = {normalize_text(c): c for c in df.columns}
    for cand in candidates:
        if normalize_text(cand) in norm_map:
            return norm_map[normalize_text(cand)]
    if required:
        raise ValueError(f'Could not find any of columns {candidates} in input columns {list(df.columns)}')
    return None


def _label_for_bin(value: float, edges: list[float]) -> str:
    if len(edges) < 4:
        return 'medium'
    if value <= edges[1]:
        return 'small'
    if value <= edges[2]:
        return 'medium'
    return 'large'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-file', required=True)
    parser.add_argument('--sheet-name', default='')
    parser.add_argument('--species-col', default='')
    parser.add_argument('--scientific-col', default='')
    parser.add_argument('--common-col', default='')
    parser.add_argument('--categorical-cols', default='')
    parser.add_argument('--numeric-cols', default='')
    parser.add_argument('--groundable-cols', default='')
    parser.add_argument('--source-name', default='')
    parser.add_argument('--output-csv', required=True)
    args = parser.parse_args()

    path = Path(args.input_file)
    df = _read_table(path, args.sheet_name or None)
    source_name = args.source_name or path.stem

    sci_col = args.scientific_col or _find_col(df, ['scientific_name', 'Scientific name', 'Binomial', 'species'])
    common_col = args.common_col or _find_col(df, ['common_name', 'English name', 'Common name', 'English_Name'])
    species_col = args.species_col or sci_col or common_col
    if species_col not in df.columns:
        raise ValueError(f'species column {species_col} not found')

    cat_cols = [c.strip() for c in args.categorical_cols.split(',') if c.strip()]
    num_cols = [c.strip() for c in args.numeric_cols.split(',') if c.strip()]
    groundable = {normalize_text(c) for c in args.groundable_cols.split(',') if c.strip()}

    rows = []
    for rec in df.to_dict('records'):
        species = str(rec.get(species_col, '')).strip()
        if not species or species.lower() == 'nan':
            continue
        scientific_name = str(rec.get(sci_col, '')).strip() if sci_col in df.columns else ''
        common_name = str(rec.get(common_col, '')).strip() if common_col in df.columns else ''
        for c in cat_cols:
            if c not in rec or pd.isna(rec[c]):
                continue
            value = str(rec[c]).strip()
            if not value or value.lower() == 'nan':
                continue
            rows.append({
                'species_name': species,
                'scientific_name': scientific_name,
                'common_name': common_name,
                'attribute_group_name': c.replace('_', ' '),
                'attribute_value_name': value.replace('_', ' '),
                'attribute_name': f"{value.replace('_', ' ')} {c.replace('_', ' ')}",
                'attribute_source': source_name,
                'is_image_groundable': int(normalize_text(c) in groundable),
            })

    for c in num_cols:
        if c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors='coerce')
        valid = vals.dropna()
        if valid.empty:
            continue
        edges = list(np.quantile(valid, [0.0, 0.33, 0.66, 1.0]))
        for rec, value in zip(df.to_dict('records'), vals.tolist()):
            species = str(rec.get(species_col, '')).strip()
            if not species or pd.isna(value):
                continue
            scientific_name = str(rec.get(sci_col, '')).strip() if sci_col in df.columns else ''
            common_name = str(rec.get(common_col, '')).strip() if common_col in df.columns else ''
            label = _label_for_bin(float(value), edges)
            rows.append({
                'species_name': species,
                'scientific_name': scientific_name,
                'common_name': common_name,
                'attribute_group_name': c.replace('_', ' '),
                'attribute_value_name': label,
                'attribute_name': f"{label} {c.replace('_', ' ')}",
                'attribute_source': source_name,
                'is_image_groundable': int(normalize_text(c) in groundable),
            })

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise ValueError('No rows created. Check columns.')
    out_df = out_df.drop_duplicates(subset=['scientific_name', 'common_name', 'attribute_name'])
    write_csv(out_df.sort_values(['species_name', 'attribute_group_name', 'attribute_name']), args.output_csv)
    print({'num_rows': int(len(out_df)), 'output_csv': str(args.output_csv)})


if __name__ == '__main__':
    main()
