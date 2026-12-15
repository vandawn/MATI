
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, normalize_text, safe_read_text, stable_hash, write_csv, write_json


def _read_id_name_file(path: Path, kind: str) -> pd.DataFrame:
    text = safe_read_text(path)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) < 2:
            continue
        idx = int(parts[0])
        raw_name = parts[1].strip()
        if kind == 'species' and '.' in raw_name:
            folder = raw_name
            sci = raw_name.split('.', 1)[1].replace('_', ' ').strip()
        else:
            folder = raw_name
            sci = raw_name.strip()
        rows.append({f'{kind}_id': idx, f'{kind}_raw_name': raw_name, f'{kind}_folder_name': folder, f'{kind}_name': sci})
    return pd.DataFrame(rows)


def _parse_release(path: Path, split_name: str) -> list[dict]:
    rows = []
    text = safe_read_text(path)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rel_path, sid, gid, sfid, fid = line.split()
        file_name = Path(rel_path).name
        rows.append({
            'rel_image_path': rel_path,
            'file_name': file_name,
            'species_id': int(sid),
            'genus_id': int(gid),
            'subfamily_id': int(sfid),
            'family_id': int(fid),
            'original_split': split_name,
        })
    return rows


def _bucket_wing_size(vals: list[float]) -> str:
    if not vals:
        return ''
    x = sum(vals) / len(vals)
    if x < 4.5:
        return 'small wing size'
    if x < 7.0:
        return 'medium wing size'
    if x < 10.0:
        return 'large wing size'
    return 'very large wing size'


def _normalize_voltinism(v: str) -> str:
    s = normalize_text(v).upper()
    if s == 'B':
        return 'bivoltine'
    if s == 'M':
        return 'multivoltine'
    if s == 'U':
        return 'univoltine'
    return ''


def _normalize_diapause(v: str) -> str:
    s = str(v).strip().upper()
    if not s or s == 'NA':
        return ''
    mapping = {
        'E': 'egg diapause',
        'L': 'larval diapause',
        'P': 'pupal diapause',
        'A': 'adult diapause',
        'LA': 'larval or adult diapause',
        'LE': 'larval or egg diapause',
        'PE': 'pupal or egg diapause',
        'PL': 'pupal or larval diapause',
        'PLA': 'pupal larval or adult diapause',
        'PLL': 'pupal or late larval diapause',
        'PPL': 'multiple immature diapause stages',
        'LLEE': 'multiple immature diapause stages',
        'PLEAA': 'multiple diapause stages',
    }
    return mapping.get(s, f'{s.lower()} diapause')


def _clean_hosts_family(v: str) -> str:
    s = str(v).strip()
    if not s:
        return ''
    s = s.split('(')[0].strip()
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--butterfly200-root', required=True)
    parser.add_argument('--leptraits-root', required=True)
    parser.add_argument('--hosts-root', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    b_root = Path(args.butterfly200_root)
    l_root = Path(args.leptraits_root)
    h_root = Path(args.hosts_root)
    out = ensure_dir(args.output_dir)

    species = _read_id_name_file(b_root / 'species.txt', 'species')
    genus = _read_id_name_file(b_root / 'genus.txt', 'genus')
    subfamily = _read_id_name_file(b_root / 'subfamily.txt', 'subfamily')
    family = _read_id_name_file(b_root / 'family.txt', 'family')

    release_rows = []
    release_rows.extend(_parse_release(b_root / 'Butterfly200_train_release.txt', 'train'))
    release_rows.extend(_parse_release(b_root / 'Butterfly200_val_release.txt', 'val'))
    release_rows.extend(_parse_release(b_root / 'Butterfly200_test_release.txt', 'test'))
    img = pd.DataFrame(release_rows)
    img = img.merge(species[['species_id', 'species_name', 'species_folder_name']], on='species_id', how='left')
    img = img.merge(genus[['genus_id', 'genus_name']], on='genus_id', how='left')
    img = img.merge(subfamily[['subfamily_id', 'subfamily_name']], on='subfamily_id', how='left')
    img = img.merge(family[['family_id', 'family_name']], on='family_id', how='left')
    img['image_id'] = img['rel_image_path'].apply(lambda x: stable_hash(f'butterfly200::{x}', 16))
    img['image_path_full'] = img['rel_image_path'].apply(lambda x: str((b_root / 'images_small' / x).resolve()))
    img['species_name_norm'] = img['species_name'].apply(normalize_text)
    img['genus_name_norm'] = img['genus_name'].apply(normalize_text)
    img['subfamily_name_norm'] = img['subfamily_name'].apply(normalize_text)
    img['family_name_norm'] = img['family_name'].apply(normalize_text)

    # LepTraits exact species traits
    lep_consensus = l_root / 'consensus' / 'consensus.csv'
    lep_df = pd.read_csv(lep_consensus, dtype=str)
    lep_df['species_name'] = lep_df['Species'].astype(str).str.strip()
    lep_df['species_name_norm'] = lep_df['species_name'].apply(normalize_text)
    wing_vals = []
    for _, r in lep_df.iterrows():
        vals = []
        for c in ['WS_L', 'WS_U']:
            v = str(r.get(c, '')).strip()
            if v and v != 'NA':
                try:
                    vals.append(float(v))
                except Exception:
                    pass
        wing_vals.append(vals)
    lep_df['wing_size_bucket'] = [_bucket_wing_size(v) for v in wing_vals]
    lep_df['voltinism_norm'] = lep_df['Voltinism'].apply(_normalize_voltinism)
    lep_df['diapause_stage_norm'] = lep_df['DiapauseStage'].apply(_normalize_diapause)
    for c in ['CanopyAffinity', 'EdgeAffinity', 'MoistureAffinity', 'PrimaryHostplantFamily']:
        lep_df[c + '_norm'] = lep_df[c].astype(str).replace('NA', '').str.strip()
    lep_keep = lep_df[[
        'species_name', 'species_name_norm', 'Family', 'Genus', 'wing_size_bucket', 'voltinism_norm',
        'diapause_stage_norm', 'CanopyAffinity_norm', 'EdgeAffinity_norm', 'MoistureAffinity_norm',
        'PrimaryHostplantFamily_norm'
    ]].copy()
    lep_keep = lep_keep[lep_keep['species_name_norm'].isin(set(img['species_name_norm']))].drop_duplicates('species_name_norm')

    # HOSTS summary by insect species
    hosts_file = h_root / 'resource.csv'
    hosts_df = pd.read_csv(hosts_file, dtype=str)
    hosts_df['species_name'] = (hosts_df['Insect Genus'].fillna('').str.strip() + ' ' + hosts_df['Insect Species'].fillna('').str.strip()).str.strip()
    hosts_df['species_name_norm'] = hosts_df['species_name'].apply(normalize_text)
    hosts_df['hostplant_family_clean'] = hosts_df['Hostplant Family'].fillna('').apply(_clean_hosts_family)
    hosts_df['hostplant_genus_clean'] = hosts_df['Hostplant Genus'].fillna('').astype(str).str.strip()
    hosts_df['location_clean'] = hosts_df['Location'].fillna('').astype(str).str.strip()
    hosts_df = hosts_df[(hosts_df['species_name_norm'] != '') & (hosts_df['hostplant_family_clean'] != '')]

    hosts_rows = []
    for sp_norm, sub in hosts_df.groupby('species_name_norm'):
        fam_counts = Counter([x for x in sub['hostplant_family_clean'].tolist() if x])
        gen_counts = Counter([x for x in sub['hostplant_genus_clean'].tolist() if x])
        total = sum(fam_counts.values())
        fam_ranked = []
        for fam, cnt in fam_counts.most_common():
            share = cnt / total if total else 0.0
            if cnt >= 2 or share >= 0.20 or len(fam_ranked) == 0:
                fam_ranked.append({'name': fam, 'count': cnt, 'share': round(share, 4)})
            if len(fam_ranked) >= 2:
                break
        gen_ranked = []
        total_g = sum(gen_counts.values())
        for gen_name, cnt in gen_counts.most_common():
            share = cnt / total_g if total_g else 0.0
            if cnt >= 2 or share >= 0.20 or len(gen_ranked) == 0:
                gen_ranked.append({'name': gen_name, 'count': cnt, 'share': round(share, 4)})
            if len(gen_ranked) >= 2:
                break
        hosts_rows.append({
            'species_name_norm': sp_norm,
            'num_host_records': int(total),
            'top_hostplant_families_json': json.dumps(fam_ranked, ensure_ascii=False),
            'top_hostplant_genera_json': json.dumps(gen_ranked, ensure_ascii=False),
            'sample_locations_json': json.dumps(sorted({x for x in sub['location_clean'].tolist() if x})[:10], ensure_ascii=False),
        })
    hosts_summary = pd.DataFrame(hosts_rows)
    hosts_summary = hosts_summary[hosts_summary['species_name_norm'].isin(set(img['species_name_norm']))].copy()

    # basic overlap stats
    butterfly_species = set(img['species_name_norm'].unique())
    lep_species = set(lep_keep['species_name_norm'].unique())
    hosts_species = set(hosts_summary['species_name_norm'].unique())
    overlap = {
        'butterfly200_species': int(len(butterfly_species)),
        'leptraits_exact_species_overlap': int(len(butterfly_species & lep_species)),
        'hosts_exact_species_overlap': int(len(butterfly_species & hosts_species)),
        'images_total': int(len(img)),
    }

    write_csv(species[['species_id', 'species_name', 'species_folder_name']], out / 'butterfly_species_lookup.csv')
    write_csv(genus[['genus_id', 'genus_name']], out / 'butterfly_genus_lookup.csv')
    write_csv(subfamily[['subfamily_id', 'subfamily_name']], out / 'butterfly_subfamily_lookup.csv')
    write_csv(family[['family_id', 'family_name']], out / 'butterfly_family_lookup.csv')
    write_csv(img, out / 'butterfly200_image_labels.csv')
    write_csv(lep_keep, out / 'leptraits_exact_species_traits.csv')
    write_csv(hosts_summary, out / 'hosts_species_summary.csv')
    write_json(overlap, out / 'step00_summary.json')
    print({**overlap, 'files_written': sorted([p.name for p in out.glob('*.csv')])})


if __name__ == '__main__':
    main()
