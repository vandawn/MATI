from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj: Any, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def iter_jsonl(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def stable_hash(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def make_rng(seed: int) -> random.Random:
    return random.Random(seed)


def sample_without_replacement(items, k: int, rng: random.Random):
    items = list(items)
    if k >= len(items):
        out = items[:]
        rng.shuffle(out)
        return out
    return rng.sample(items, k)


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
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_breed_name(x) -> str:
    s = normalize_text(x)
    alias_map = {
        "german short haired pointer": "german shorthaired pointer",
        "wire haired fox terrier": "wire fox terrier",
        "chesapeake bay retriever": "chesapeake bay retriever",
        "english cocker spaniel": "english cocker spaniel",
        "scottish terrier": "scottish terrier",
        "wheaten terrier": "soft coated wheaten terrier",
        "shih tzu": "shih tzu",
        "staffordshire bullterrier": "staffordshire bull terrier",
        "staffordshire bull terrier": "staffordshire bull terrier",
        "miniature pinscher": "miniature pinscher",
        "great pyrenees": "great pyrenees",
        "saint bernard": "saint bernard",
        "maltese dog": "maltese",
        "mexican hairless": "xoloitzcuintli",
    }
    return alias_map.get(s, s)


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
