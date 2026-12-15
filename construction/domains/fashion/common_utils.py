from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import pandas as pd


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


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(text: str) -> str:
    return normalize_text(text).replace(" ", "_")


def stable_hash(text: str, length: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def parse_attr_id_list(raw: Any) -> List[int]:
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
        attr_ids = parse_attr_id_list(rec.get(attr_col))
        if not attr_ids:
            continue
        for aid in attr_ids:
            row = dict(rec)
            row["attribute_id"] = int(aid)
            rows.append(row)
    return pd.DataFrame(rows)


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    phat = successes / total
    denom = 1 + z * z / total
    center = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return max(0.0, (center - margin) / denom)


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
    # 1,200 short, mostly neutral names. Deterministic synthetic generation avoids accidental semantic links.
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
    # Deduplicate and keep first 1200.
    out = []
    seen = set()
    banned = {
        "jacket", "shirt", "pants", "skirt", "dress", "shoe", "blazer", "biker", "bomber", "trucker",
        "collar", "lapel", "sleeve", "hoodie", "pocket", "waist", "cuff", "hem", "neckline", "zipper",
    }
    for nm in names:
        low = normalize_text(nm)
        if low in seen or low in banned:
            continue
        seen.add(low)
        out.append(nm)
        if len(out) >= 1200:
            break
    return out


def resolve_image_path(images_root: str | Path, file_name: str) -> Optional[str]:
    root = Path(images_root)
    candidates = [
        root / file_name,
        root / "train2020" / file_name,
        root / "train2020" / "train" / file_name,
        root / "val_test2020" / file_name,
        root / "val_test2020" / "val" / file_name,
        root / "val_test2020" / "test" / file_name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def parse_parent_hint(attr_name: str) -> Optional[str]:
    # e.g. "biker (jacket)" -> "jacket"
    m = re.search(r"\(([^()]+)\)", attr_name)
    if m:
        return normalize_text(m.group(1))
    return None


def lexical_tokens(text: str) -> List[str]:
    return [t for t in normalize_text(text).split() if t and t not in {"and", "or", "the", "a", "an"}]


def contains_leakage(attr_name: str, leaf_name: str, parent_name: str) -> bool:
    attr_norm = normalize_text(attr_name)
    leaf_tokens = set(lexical_tokens(leaf_name))
    parent_tokens = set(lexical_tokens(parent_name))
    for token in leaf_tokens.union(parent_tokens):
        if len(token) >= 3 and token in attr_norm:
            return True
    return False


def json_arg_list(value: str) -> List[str]:
    if value.strip().startswith("["):
        return list(json.loads(value))
    return [x.strip() for x in value.split(",") if x.strip()]


def add_common_seed_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=20260403)
