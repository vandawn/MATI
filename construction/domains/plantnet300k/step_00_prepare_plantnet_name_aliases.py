
from __future__ import annotations

import argparse
import difflib
from pathlib import Path

import pandas as pd

from common_utils import normalize_text, write_csv, write_json

DEFAULT_ALIASES = {
    # add any manual botanical cleanups here if needed
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plantnet-root", required=True)
    parser.add_argument("--wfo-taxonomy-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--auto-sim-threshold", type=float, default=0.96)
    args = parser.parse_args()

    species_meta = pd.read_csv(Path(args.plantnet_root) / "species_metadata.csv", dtype=str)
    wfo = pd.read_csv(args.wfo_taxonomy_csv, dtype=str)

    species_names = sorted(set(species_meta["species"].dropna().astype(str)))
    full_names = set(species_meta.get("full_species", pd.Series(dtype=str)).dropna().astype(str))
    wfo_names = sorted(set(wfo["scientific_name"].dropna().astype(str)) | set(wfo["resolved_scientific_name"].dropna().astype(str)))
    wfo_names_norm = {normalize_text(x): x for x in wfo_names}
    full_name_map = {}
    for _, rec in species_meta.fillna("").iterrows():
        sp = str(rec.get("species", "")).strip()
        fs = str(rec.get("full_species", "")).strip()
        if sp and fs:
            full_name_map[sp] = fs

    rows = []
    for sp in species_names:
        sp_norm = normalize_text(sp)
        if sp_norm in wfo_names_norm:
            continue
        fs = full_name_map.get(sp, "")
        if normalize_text(fs) in wfo_names_norm:
            rows.append({
                "plantnet_species": sp,
                "resolved_species": wfo_names_norm[normalize_text(fs)],
                "match_type": "full_species_exact",
                "similarity": 1.0,
            })
            continue
        if sp in DEFAULT_ALIASES:
            rows.append({
                "plantnet_species": sp,
                "resolved_species": DEFAULT_ALIASES[sp],
                "match_type": "manual_default",
                "similarity": 1.0,
            })
            continue
        genus = sp.split()[0] if sp.split() else ""
        candidates = [x for x in wfo_names if x.startswith(genus + " ")] if genus else wfo_names
        best = None
        best_score = 0.0
        for cand in candidates:
            score = difflib.SequenceMatcher(a=normalize_text(sp), b=normalize_text(cand)).ratio()
            if score > best_score:
                best = cand
                best_score = score
        rows.append({
            "plantnet_species": sp,
            "resolved_species": best if best and best_score >= args.auto_sim_threshold else "",
            "match_type": "auto_close_match" if best and best_score >= args.auto_sim_threshold else "unresolved",
            "similarity": round(best_score, 6),
        })

    df = pd.DataFrame(rows, columns=["plantnet_species", "resolved_species", "match_type", "similarity"])
    write_csv(df, args.output_csv)
    summary = {
        "num_rows": int(len(df)),
        "num_manual_defaults": int((df["match_type"] == "manual_default").sum()) if not df.empty else 0,
        "num_auto_matches": int((df["match_type"] == "auto_close_match").sum()) if not df.empty else 0,
        "num_full_species_exact": int((df["match_type"] == "full_species_exact").sum()) if not df.empty else 0,
        "num_unresolved": int((df["match_type"] == "unresolved").sum()) if not df.empty else 0,
        "output_csv": str(args.output_csv),
    }
    write_json(summary, str(args.output_csv) + ".summary.json")
    print(summary)


if __name__ == "__main__":
    main()
