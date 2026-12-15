from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import pandas as pd


# ----------------------------
# Generic file I/O
# ----------------------------

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def iter_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


# ----------------------------
# Text normalization / ids
# ----------------------------

def normalize_text(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(text: str) -> str:
    return normalize_text(text).replace(" ", "_")


def stable_hash(text: str, length: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def lexical_tokens(text: str) -> List[str]:
    return [t for t in normalize_text(text).split() if t and t not in {"and", "or", "the", "a", "an"}]


def contains_leakage(attr_name: str, leaf_name: str, parent_name: str = "") -> bool:
    attr_norm = normalize_text(attr_name)
    tokens = set(lexical_tokens(leaf_name)).union(set(lexical_tokens(parent_name)))
    for token in tokens:
        if len(token) >= 3 and token in attr_norm:
            return True
    return False


# ----------------------------
# Randomness / names
# ----------------------------

def sample_without_replacement(items: Sequence[Any], k: int, rng: random.Random) -> List[Any]:
    if k <= 0:
        return []
    if len(items) < k:
        raise ValueError(f"Cannot sample {k} items from only {len(items)} candidates")
    return rng.sample(list(items), k)


def make_rng(seed: int | str) -> random.Random:
    if isinstance(seed, str):
        seed = int(stable_hash(seed), 16) % (2**31 - 1)
    return random.Random(seed)


def build_name_pool() -> List[str]:
    syll1 = [
        "Ba", "Be", "Bi", "Bo", "Bu", "Ca", "Ce", "Ci", "Co", "Cu",
        "Da", "De", "Di", "Do", "Du", "Fa", "Fe", "Fi", "Fo", "Fu",
        "Ga", "Ge", "Gi", "Go", "Gu", "Ha", "He", "Hi", "Ho", "Hu",
        "Ka", "Ke", "Ki", "Ko", "Ku", "La", "Le", "Li", "Lo", "Lu",
        "Ma", "Me", "Mi", "Mo", "Mu", "Na", "Ne", "Ni", "No", "Nu",
        "Pa", "Pe", "Pi", "Po", "Pu", "Ra", "Re", "Ri", "Ro", "Ru",
        "Sa", "Se", "Si", "So", "Su", "Ta", "Te", "Ti", "To", "Tu",
        "Va", "Ve", "Vi", "Vo", "Vu", "Xa", "Xe", "Xi", "Zo", "Zu",
    ]
    syll2 = [
        "ba", "be", "bi", "bo", "bu", "ca", "ce", "ci", "co", "cu",
        "da", "de", "di", "do", "du", "fa", "fe", "fi", "fo", "fu",
        "ga", "ge", "gi", "go", "gu", "ha", "he", "hi", "ho", "hu",
        "ka", "ke", "ki", "ko", "ku", "la", "le", "li", "lo", "lu",
        "ma", "me", "mi", "mo", "mu", "na", "ne", "ni", "no", "nu",
        "pa", "pe", "pi", "po", "pu", "ra", "re", "ri", "ro", "ru",
        "sa", "se", "si", "so", "su", "ta", "te", "ti", "to", "tu",
        "va", "ve", "vi", "vo", "vu", "xa", "xe", "xi", "zo", "zu",
    ]
    endings = ["", "n", "r", "s", "l", "m"]
    names = []
    for a in syll1:
        for b in syll2:
            for e in endings:
                nm = f"{a}{b}{e}"
                if 4 <= len(nm) <= 8:
                    names.append(nm)
                if len(names) >= 1400:
                    break
            if len(names) >= 1400:
                break
        if len(names) >= 1400:
            break
    out = []
    seen = set()
    banned = {"bird", "wing", "bill", "tail", "crown", "sparrow", "gull", "jay", "crow", "coat", "jacket", "shirt"}
    for nm in names:
        low = normalize_text(nm)
        if low in seen or low in banned:
            continue
        seen.add(low)
        out.append(nm)
        if len(out) >= 1200:
            break
    return out


# ----------------------------
# Statistics helpers
# ----------------------------

def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    phat = successes / total
    denom = 1 + z * z / total
    center = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return max(0.0, (center - margin) / denom)


def parse_int_list(raw: Any) -> List[int]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, list):
        return [int(x) for x in raw]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            return [int(x) for x in json.loads(s)]
        except Exception:
            pass
    parts = re.split(r"[;,| ]+", s)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        out.append(int(float(p)))
    return out


def expand_attribute_lists(df: pd.DataFrame, attr_col: str = "attribute_ids") -> pd.DataFrame:
    rows = []
    for rec in df.to_dict("records"):
        attr_ids = parse_int_list(rec.get(attr_col))
        if not attr_ids:
            continue
        for aid in attr_ids:
            row = dict(rec)
            row["attribute_id"] = int(aid)
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------
# CUB-specific parsing / text
# ----------------------------

def read_whitespace_pairs(path: str | Path, text_col: str = "text") -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first, rest = line.split(" ", 1)
            rows.append({"id": int(first), text_col: rest.strip()})
    return pd.DataFrame(rows)


def clean_cub_class_name(raw: str) -> str:
    raw = str(raw).strip()
    raw = re.sub(r"^\d+\.", "", raw)
    raw = raw.replace("_", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def infer_parent_group_from_leaf_name(leaf_name: str) -> str:
    tokens = clean_cub_class_name(leaf_name).split()
    if not tokens:
        return "bird"
    if len(tokens) == 1:
        return tokens[0]
    return tokens[-1]


def parse_cub_attribute_name(raw_name: str) -> Tuple[str, str, str]:
    raw_name = str(raw_name).strip()
    if "::" in raw_name:
        group_raw, value_raw = raw_name.split("::", 1)
    else:
        group_raw, value_raw = "attribute", raw_name
    group_raw = group_raw.strip()
    value_raw = value_raw.strip()

    group = group_raw
    group = re.sub(r"^(has|is)_", "", group)
    group = group.replace("_", " ").strip()
    value = value_raw.replace("_", " ").replace("(", "").replace(")", "").replace("  ", " ").strip()
    value = value.replace(" - ", "-")

    phrase = f"{value} {group}".strip()
    phrase = re.sub(r"\s+", " ", phrase)
    return group, value, phrase


def resolve_cub_image_path(cub_root: str | Path, file_name: str) -> Optional[str]:
    root = Path(cub_root)
    candidates = [
        root / file_name,
        root / "images" / file_name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


# ----------------------------
# Text template helpers
# ----------------------------

def make_root_rule(parent_name: str, root_supercategory_name: str) -> str:
    return f"All {parent_name} are {root_supercategory_name}."


def make_leaf_rule(leaf_name: str, parent_name: str) -> str:
    return f"Each {leaf_name} is a {parent_name}."


def make_leaf_clue_rule(leaf_name: str, clue_name: str) -> str:
    return f"Each {leaf_name} has {clue_name}."


def make_parent_fact(subject: str, parent_name: str) -> str:
    return f"{subject} is a {parent_name}."


def make_shared_fact(subject: str, shared_name: str) -> str:
    return f"{subject} has {shared_name}."


def make_shared_hypothesis(parent_name: str, shared_name: str) -> str:
    return f"All {parent_name} have {shared_name}."


def make_target_leaf_hypothesis(entity_name: str, leaf_name: str) -> str:
    return f"{entity_name} is a {leaf_name}."


def add_common_seed_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=20260403)
