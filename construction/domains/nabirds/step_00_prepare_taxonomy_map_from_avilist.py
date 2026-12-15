
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import normalize_text, write_csv


def _read_table(path: Path, sheet_name: str | None) -> pd.DataFrame:
    if path.suffix.lower() in {'.xlsx', '.xls'}:
        return pd.read_excel(path, sheet_name=sheet_name or 0)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-file', required=True)
    parser.add_argument('--sheet-name', default='AviList v2025 extended')
    parser.add_argument('--output-csv', required=True)
    args = parser.parse_args()

    df = _read_table(Path(args.input_file), args.sheet_name)
    df = df[df['Taxon_rank'].astype(str).str.lower() == 'species'].copy()

    rows = []
    for rec in df.to_dict('records'):
        sci = str(rec.get('Scientific_name', '')).strip()
        if not sci or sci.lower() == 'nan':
            continue
        genus = sci.split()[0]
        for col in ['English_name_AviList', 'English_name_Clements_v2024', 'English_name_BirdLife_v9']:
            common = str(rec.get(col, '')).strip()
            if not common or common.lower() == 'nan':
                continue
            rows.append({
                'common_name': common,
                'scientific_name': sci,
                'order_name': '' if pd.isna(rec.get('Order')) else str(rec.get('Order')).strip(),
                'family_name': '' if pd.isna(rec.get('Family')) else str(rec.get('Family')).strip(),
                'genus_name': genus,
                'avibase_id': '' if pd.isna(rec.get('AvibaseID')) else str(rec.get('AvibaseID')).strip(),
                'species_code_cornell_lab': '' if pd.isna(rec.get('Species_code_Cornell_Lab')) else str(rec.get('Species_code_Cornell_Lab')).strip(),
                'name_source': col,
            })

    out = pd.DataFrame(rows)
    out['common_name_norm'] = out['common_name'].apply(normalize_text)
    out['scientific_name_norm'] = out['scientific_name'].apply(normalize_text)
    out = out.drop_duplicates(subset=['common_name_norm', 'scientific_name_norm'])
    write_csv(out, args.output_csv)
    print({'num_rows': int(len(out)), 'output_csv': str(args.output_csv)})


if __name__ == '__main__':
    main()
