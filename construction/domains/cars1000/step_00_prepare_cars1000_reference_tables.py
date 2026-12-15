from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, slugify, write_csv, write_json


def _load_json(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _english_part(raw: str) -> str:
    s = str(raw or '').strip()
    if '==' in s:
        s = s.split('==', 1)[1].strip()
    return s


def _parse_make_model(english_name: str) -> tuple[str, str]:
    s = str(english_name or '').strip()
    if '_' in s:
        make, model = s.split('_', 1)
    elif ' ' in s:
        toks = s.split()
        make, model = toks[0], ' '.join(toks[1:])
    else:
        make, model = s, s
    make = re.sub(r'\s+', ' ', make).strip()
    model = re.sub(r'\s+', ' ', model).strip()

    make_norm = normalize_text(make)
    model_norm = normalize_text(model)
    if make_norm and model_norm.startswith(make_norm + ' '):
        model = model[len(make):].strip()
    return make, model


def _parse_type_info(raw: str) -> tuple[str, str]:
    s = str(raw or '').strip()
    if '==' in s:
        s = s.split('==', 1)[1].strip()
    if '####' in s:
        coarse, fine = s.split('####', 1)
        return coarse.strip(), fine.strip()
    return s, s


def _count_images_for_class(all_images_root: Path, class_id: str) -> int:
    class_dir = all_images_root / class_id
    if not class_dir.exists():
        return 0
    exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    return sum(1 for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--class-map-json', required=True)
    parser.add_argument('--all-images-root', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    out = ensure_dir(args.output_dir)
    class_map = _load_json(Path(args.class_map_json))
    all_images_root = Path(args.all_images_root)

    rows = []
    for rec in class_map:
        cid = str(rec['id']).zfill(4)
        english_name = _english_part(rec.get('name_from_old', ''))
        make_name, model_name = _parse_make_model(english_name)
        coarse_type_name, fine_type_name = _parse_type_info(rec.get('type_info', ''))
        rows.append({
            'class_id': cid,
            'english_name_raw': english_name,
            'name_from_old': rec.get('name_from_old', ''),
            'name_from_new': rec.get('name_from_new', ''),
            'make_name': make_name,
            'model_name': model_name,
            'category_name': f'{make_name} {model_name}'.strip(),
            'coarse_type_name': coarse_type_name,
            'fine_type_name': fine_type_name,
            'make_name_norm': normalize_text(make_name),
            'model_name_norm': normalize_text(model_name),
            'category_name_norm': normalize_text(f'{make_name} {model_name}'),
            'coarse_type_name_norm': normalize_text(coarse_type_name),
            'fine_type_name_norm': normalize_text(fine_type_name),
            'make_slug': slugify(make_name),
            'model_slug': slugify(model_name),
            'category_slug': slugify(f'{make_name} {model_name}'),
            'num_images_original_total': _count_images_for_class(all_images_root, cid),
        })
    df = pd.DataFrame(rows)

    makes = sorted(df['make_name'].dropna().astype(str).unique().tolist())
    make_lookup = pd.DataFrame({'make_name': makes})
    make_lookup['make_id'] = range(1, len(make_lookup) + 1)
    df = df.merge(make_lookup, on='make_name', how='left')

    coarse_types = sorted(df['coarse_type_name'].dropna().astype(str).unique().tolist())
    coarse_lookup = pd.DataFrame({'coarse_type_name': coarse_types})
    coarse_lookup['coarse_type_id'] = range(1, len(coarse_lookup) + 1)
    df = df.merge(coarse_lookup, on='coarse_type_name', how='left')

    fine_types = sorted(df['fine_type_name'].dropna().astype(str).unique().tolist())
    fine_lookup = pd.DataFrame({'fine_type_name': fine_types})
    fine_lookup['fine_type_id'] = range(1, len(fine_lookup) + 1)
    df = df.merge(fine_lookup, on='fine_type_name', how='left')

    write_csv(df.sort_values('class_id'), out / 'cars1000_class_lookup.csv')
    write_csv(make_lookup.sort_values('make_id'), out / 'cars1000_make_lookup.csv')
    write_csv(coarse_lookup.sort_values('coarse_type_id'), out / 'cars1000_coarse_type_lookup.csv')
    write_csv(fine_lookup.sort_values('fine_type_id'), out / 'cars1000_fine_type_lookup.csv')

    summary = {
        'num_classes': int(len(df)),
        'num_makes': int(df['make_name'].nunique()),
        'num_coarse_types': int(df['coarse_type_name'].nunique()),
        'num_fine_types': int(df['fine_type_name'].nunique()),
        'num_images_original_total': int(df['num_images_original_total'].fillna(0).sum()),
        'num_classes_with_images': int((df['num_images_original_total'] > 0).sum()),
        'files_written': sorted([p.name for p in out.glob('*.csv')]),
    }
    write_json(summary, out / 'step00_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
