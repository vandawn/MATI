
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def normalize_text(x) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip().replace("_", " ")
    s = " ".join(s.split())
    return s.lower()


def stable_hash(x: str, n: int = 12) -> str:
    return hashlib.md5(str(x).encode("utf-8")).hexdigest()[:n]


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def iter_jsonl(path: str | Path) -> Iterable[dict]:
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def add_common_seed_arg(parser) -> None:
    parser.add_argument('--seed', type=int, default=20260416)


def make_rng(seed: int) -> random.Random:
    return random.Random(seed)


def sample_without_replacement(items: list, k: int, rng: random.Random):
    if k <= 0:
        return []
    if len(items) <= k:
        out = list(items)
        rng.shuffle(out)
        return out
    return rng.sample(items, k)


def safe_read_text(path: str | Path, encodings=None) -> str:
    if encodings is None:
        encodings = ['utf-8', 'utf-8-sig', 'latin1', 'cp1252', 'gbk']
    b = Path(path).read_bytes()
    last = None
    for enc in encodings:
        try:
            return b.decode(enc)
        except Exception as e:
            last = e
    raise last


def make_root_rule(parent_name: str, root_name: str) -> str:
    return f"All {parent_name} are {root_name}."


def make_leaf_rule(leaf_name: str, parent_name: str) -> str:
    return f"{leaf_name} belongs to {parent_name}."


def make_clue_rule(leaf_name: str, clue_name: str) -> str:
    return f"{leaf_name} is associated with {clue_name}."


def make_parent_fact(subject: str, parent_name: str) -> str:
    return f"{subject} belongs to {parent_name}."


def make_shared_fact(subject: str, attr_name: str) -> str:
    return f"{subject} has {attr_name}."


def make_shared_hypothesis(parent_name: str, attr_name: str) -> str:
    return f"Members of {parent_name} tend to have {attr_name}."
