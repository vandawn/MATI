from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd


def ensure_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_sanitize(obj):
    """Recursively replace pandas/float NaN values before JSON writing.

    Python's json.dumps allows NaN by default, but that produces non-standard
    JSON. This helper ensures JSONL files contain null instead of bare NaN.
    """
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def write_json(obj, path):
    Path(path).write_text(json.dumps(_json_sanitize(obj), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(_json_sanitize(row), ensure_ascii=False, allow_nan=False) + "\n")


def iter_jsonl(path):
    path = Path(path)
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_csv(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def stable_hash(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def sample_without_replacement(items, k, rng):
    items = list(items)
    if k >= len(items):
        out = items[:]
        rng.shuffle(out)
        return out
    return rng.sample(items, k)


def make_rng(seed: int):
    return random.Random(seed)


def add_common_seed_arg(parser: argparse.ArgumentParser):
    parser.add_argument("--seed", type=int, default=20260417)


def _strip_authorship(species: str) -> str:
    s = str(species or "").strip()
    s = re.sub(r"\s+\([^)]*\)$", "", s)
    s = re.sub(r"\s+[A-Z][A-Za-z.\-& ]+\d{4}$", "", s)
    return s.strip()


def normalize_text(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip().lower()
    if s in {"", "nan", "none", "null", "n/a", "\\n", "\\N"}:
        return ""
    s = _strip_authorship(s)
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_species_name(x) -> str:
    s = normalize_text(x)
    toks = s.split()
    if len(toks) >= 2:
        return f"{toks[0]} {toks[1]}"
    return s


def first_nonempty(*vals):
    for v in vals:
        if normalize_text(v):
            return v
    return ""


def safe_json_loads(x, default=None):
    if default is None:
        default = []
    if isinstance(x, (list, dict)):
        return x
    if x is None:
        return default
    try:
        if pd.isna(x):
            return default
    except Exception:
        pass
    s = str(x).strip()
    if not s:
        return default
    try:
        return json.loads(s)
    except Exception:
        return default
