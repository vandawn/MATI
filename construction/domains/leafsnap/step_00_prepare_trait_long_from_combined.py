from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from common_utils import normalize_text, write_csv, write_json

USECOLS = [
    "AccSpeciesName",
    "TraitName",
    "DataName",
    "OriglName",
    "OrigValueStr",
    "OrigUnitStr",
]


def _clean_value(x: str) -> str:
    s = str(x).strip()
    s = s.strip('"\'')
    s = re.sub(r"\s+", " ", s)
    return s


def _canon_group(trait_name: str, data_name: str) -> tuple[str, int] | None:
    t = normalize_text(trait_name)
    d = normalize_text(data_name)
    joined = f"{t} {d}".strip()
    if "leaf margin type" in joined:
        return ("leaf margin", 1)
    if "leaf shape" in joined:
        return ("leaf shape", 1)
    if "leaf compoundness" in joined:
        return ("leaf compoundness", 1)
    if "leaflet number per leaf" in joined or "number of leaflets per leaf" in joined:
        return ("leaflet number", 1)
    if "leaf texture" in joined or "leaf physical strength" in joined:
        return ("leaf texture", 1)
    if "leaf distribution along the shoot axis" in joined or "arrangement" in joined:
        return ("leaf arrangement", 1)
    if t == "leaf type" or d == "leaf type":
        return ("leaf type", 1)
    if t == "plant growth form" or d.startswith("plant growth form"):
        return ("plant growth form", 0)
    if t == "plant woodiness" or d == "woodiness":
        return ("plant woodiness", 0)
    if t == "leaf phenology type" or d == "leaf phenology type":
        return ("leaf phenology type", 0)
    return None


def _map_exact(value: str, mapping: dict[str, str]) -> str | None:
    v = normalize_text(value)
    return mapping.get(v)


def _normalize_trait_value(group: str, value: str) -> str | None:
    raw = _clean_value(value)
    if not raw or raw.lower() in {"nan", "na", "none", "null", "?"}:
        return None
    v = normalize_text(raw)

    if group == "plant growth form":
        mapping = {
            "t": "tree",
            "tree": "tree",
            "arbor": "tree",
            "s": "shrub",
            "shrub": "shrub",
            "shrub tree": "shrub",
        }
        m = _map_exact(v, mapping)
        if m:
            return m
        if "tree" in v:
            return "tree"
        if "shrub" in v:
            return "shrub"
        return None

    if group == "plant woodiness":
        mapping = {
            "w": "woody",
            "woody": "woody",
            "n": "non woody",
            "non woody": "non woody",
            "non woody plant": "non woody",
            "nonwoody": "non woody",
            "herbaceous": "non woody",
        }
        return _map_exact(v, mapping)

    if group == "leaf phenology type":
        mapping = {
            "e": "evergreen",
            "evergreen": "evergreen",
            "d": "deciduous",
            "deciduous": "deciduous",
        }
        return _map_exact(v, mapping)

    if group == "leaf type":
        mapping = {
            "n": "needle leaf",
            "needle": "needle leaf",
            "needles": "needle leaf",
            "needle leaf": "needle leaf",
            "b": "broadleaf",
            "broad leaf": "broadleaf",
            "broadleaf": "broadleaf",
            "broad leaved": "broadleaf",
            "broad leaved leaf": "broadleaf",
            "scale": "scale leaf",
            "scale like": "scale leaf",
        }
        m = _map_exact(v, mapping)
        if m:
            return m
        return raw.lower() if len(raw) > 1 else None

    if group == "leaf compoundness":
        if "simple" in v:
            return "simple leaf"
        if "compound" in v:
            return "compound leaf"
        return raw.lower() if len(raw) > 1 else None

    if group == "leaf arrangement":
        for tok, label in [
            ("alternate", "alternate leaf arrangement"),
            ("opposite", "opposite leaf arrangement"),
            ("whorled", "whorled leaf arrangement"),
            ("spiral", "spiral leaf arrangement"),
            ("rosette", "rosette leaf arrangement"),
            ("basal", "basal leaf arrangement"),
        ]:
            if tok in v:
                return label
        return raw.lower() if len(raw) > 1 else None

    if group == "leaf margin":
        for tok in ["entire", "serrate", "serrated", "toothed", "lobed", "crenate", "dentate", "undulate", "spinose"]:
            if tok in v:
                return f"{tok} leaf margin"
        return raw.lower() if len(raw) > 1 else None

    if group == "leaf shape":
        for tok in ["ovate", "obovate", "elliptic", "lanceolate", "oblong", "linear", "cordate", "orbicular", "round", "triangular", "deltoid", "spatulate", "acicular", "needle"]:
            if tok in v:
                return f"{tok} leaf shape"
        return raw.lower() if len(raw) > 2 else None

    if group == "leaf texture":
        for tok in ["leathery", "glabrous", "hairy", "pubescent", "smooth", "rough", "waxy", "glossy", "tough"]:
            if tok in v:
                return f"{tok} leaf texture"
        return raw.lower() if len(raw) > 2 else None

    if group == "leaflet number":
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", raw)]
        if nums:
            val = sum(nums) / len(nums)
            if val <= 1.5:
                return "one leaflet"
            if val <= 3.5:
                return "few leaflets"
            if val <= 9.5:
                return "several leaflets"
            return "many leaflets"
        return None

    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--leafsnap-root", required=True)
    parser.add_argument("--combined-trait-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--name-alias-csv", default="")
    parser.add_argument("--chunksize", type=int, default=500000)
    parser.add_argument("--min-dominance", type=float, default=0.35)
    args = parser.parse_args()

    leaf = pd.read_csv(Path(args.leafsnap_root) / "leafsnap-dataset-images.txt", sep="\t", dtype=str)
    leaf_species = sorted(set(leaf["species"].dropna().astype(str)))
    alias_map = {}
    if args.name_alias_csv and Path(args.name_alias_csv).exists():
        alias_df = pd.read_csv(args.name_alias_csv, dtype=str)
        if not alias_df.empty and {"leafsnap_species", "resolved_species"}.issubset(alias_df.columns):
            alias_map = {str(a): str(b) for a, b in alias_df[["leafsnap_species", "resolved_species"]].fillna("").itertuples(index=False, name=None) if str(b).strip()}

    target_species = set(leaf_species)
    target_species.update(alias_map.values())
    target_norm = {normalize_text(x): x for x in target_species}

    counts: dict[tuple[str, str, str, int], int] = Counter()
    totals: dict[tuple[str, str], int] = Counter()

    combined_path = Path(args.combined_trait_csv)
    for chunk in pd.read_csv(combined_path, usecols=USECOLS, chunksize=args.chunksize, low_memory=False):
        chunk = chunk[chunk["AccSpeciesName"].notna()].copy()
        chunk["species_norm"] = chunk["AccSpeciesName"].astype(str).apply(normalize_text)
        chunk = chunk[chunk["species_norm"].isin(target_norm.keys())]
        if chunk.empty:
            continue
        for rec in chunk.to_dict("records"):
            grp = _canon_group(str(rec.get("TraitName", "")), str(rec.get("DataName", "")))
            if grp is None:
                continue
            group_name, is_groundable = grp
            norm_val = _normalize_trait_value(group_name, str(rec.get("OrigValueStr", "")))
            if norm_val is None:
                continue
            sp_norm = rec["species_norm"]
            species_name = target_norm.get(sp_norm, str(rec.get("AccSpeciesName", "")).strip())
            counts[(species_name, group_name, norm_val, is_groundable)] += 1
            totals[(species_name, group_name)] += 1

    rows = []
    grouped: dict[tuple[str, str], list[tuple[str, int, int]]] = defaultdict(list)
    for (species_name, group_name, val, is_groundable), ct in counts.items():
        grouped[(species_name, group_name)].append((val, ct, is_groundable))

    def attr_name(group_name: str, value: str) -> str:
        if group_name == "plant growth form":
            return f"{value} growth form"
        if group_name == "plant woodiness":
            return value
        if group_name == "leaf phenology type":
            return f"{value} leaf phenology"
        if group_name == "leaf type":
            return value
        if group_name == "leaf compoundness":
            return value
        if group_name == "leaf arrangement":
            return value
        if group_name == "leaf margin":
            return value
        if group_name == "leaf shape":
            return value
        if group_name == "leaf texture":
            return value
        if group_name == "leaflet number":
            return value
        return f"{value} {group_name}"

    for (species_name, group_name), vals in grouped.items():
        vals = sorted(vals, key=lambda x: (-x[1], x[0]))
        top_val, top_count, is_groundable = vals[0]
        total = totals[(species_name, group_name)]
        dominance = top_count / max(total, 1)
        if dominance < args.min_dominance and total >= 3:
            continue
        rows.append({
            "species_name": species_name,
            "scientific_name": species_name,
            "common_name": "",
            "attribute_group_name": group_name,
            "attribute_value_name": top_val,
            "attribute_name": attr_name(group_name, top_val),
            "attribute_source": "plant_trait_combined_data",
            "is_image_groundable": int(is_groundable),
            "support_count": int(top_count),
            "total_count": int(total),
            "dominance": float(round(dominance, 6)),
        })

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise ValueError("No usable trait rows remained after filtering and normalization.")
    out_df["scientific_name_norm"] = out_df["scientific_name"].astype(str).apply(normalize_text)
    out_df["species_name_norm"] = out_df["species_name"].astype(str).apply(normalize_text)
    out_df = out_df.sort_values(["species_name", "is_image_groundable", "attribute_group_name", "attribute_name"], ascending=[True, False, True, True]).reset_index(drop=True)
    write_csv(out_df, args.output_csv)
    summary = {
        "num_rows": int(len(out_df)),
        "species_with_traits": int(out_df["species_name"].nunique()),
        "image_groundable_rows": int((out_df["is_image_groundable"] == 1).sum()),
        "output_csv": str(args.output_csv),
    }
    write_json(summary, str(args.output_csv) + ".summary.json")
    print(summary)


if __name__ == "__main__":
    main()
