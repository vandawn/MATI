from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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


def read_whitespace_pairs(path: str | Path, text_col: str = "text", id_col: str = "id", id_type: str = "int") -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first, rest = line.split(" ", 1)
            if id_type == "int":
                first = int(first)
            rows.append({id_col: first, text_col: rest.strip()})
    return pd.DataFrame(rows)


def read_numeric_table(path: str | Path, cols: List[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=cols, engine="python")


def clean_nabirds_class_name(raw: str) -> str:
    raw = str(raw).strip()
    raw = re.sub(r"^0+", "", raw)
    raw = raw.replace("_", " ")
    raw = re.sub(r"\(ID:\s*\d+\)", "", raw, flags=re.I)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


_DEMOGRAPHIC_SUFFIXES = [
    "Adult", "Immature", "Juvenile", "Female", "Male", "Female/juvenile",
    "Female/Immature Male", "Female/immature male", "Nonbreeding/juvenile",
    "Breeding Male", "Immature Male", "Immature female", "Dark morph", "Light morph",
    "White morph", "Dark", "Light", "Breeding", "Nonbreeding", "Eclipse male",
    "Subadult", "Summer male", "Winter male", "Female, immature", "Adult male",
    "White-striped", "Red-shafted", "Yellow-shafted", "Oregon", "Pink-sided",
    "Slate-colored", "White-winged", "Red", "Sooty", "Thick-billed/Slate-colored"
]


def strip_visual_variant_suffix(name: str) -> str:
    name = clean_nabirds_class_name(name)
    known = {normalize_text(x) for x in _DEMOGRAPHIC_SUFFIXES}
    while True:
        m = re.search(r"\(([^()]*)\)\s*$", name)
        if not m:
            break
        inner = m.group(1).strip()
        inner_norm = normalize_text(inner)
        remove = (
            inner_norm in known
            or any(tok in inner_norm for tok in [
                "adult", "immature", "juvenile", "female", "male", "breeding",
                "nonbreeding", "eclipse", "subadult", "summer", "winter", "morph"
            ])
            or "," in inner
            or "/" in inner
        )
        if not remove:
            break
        name = name[:m.start()].strip()
    name = re.sub(r"\s+", " ", name).strip()
    return name


def choose_hierarchy_orientation(pairs: List[Tuple[int, int]], labeled_ids: Sequence[int]) -> str:
    labeled = set(int(x) for x in labeled_ids)
    if not pairs:
        return "child_parent"
    def score(child_parent: bool) -> float:
        children = defaultdict(set)
        parent_of = {}
        for a, b in pairs:
            child, parent = (a, b) if child_parent else (b, a)
            children[parent].add(child)
            parent_of[child] = parent
        leaf_like = sum(1 for x in labeled if len(children.get(x, set())) == 0)
        has_parent = sum(1 for x in labeled if x in parent_of)
        return leaf_like + 0.25 * has_parent
    return "child_parent" if score(True) >= score(False) else "parent_child"


def build_hierarchy_maps(pairs: List[Tuple[int, int]], orientation: str) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    parent_of: Dict[int, int] = {}
    children_of: Dict[int, List[int]] = defaultdict(list)
    child_parent = orientation == "child_parent"
    for a, b in pairs:
        child, parent = (a, b) if child_parent else (b, a)
        parent_of[int(child)] = int(parent)
        children_of[int(parent)].append(int(child))
    return parent_of, dict(children_of)


def ancestor_chain(node_id: int, parent_of: Dict[int, int]) -> List[int]:
    chain = [int(node_id)]
    seen = {int(node_id)}
    cur = int(node_id)
    while cur in parent_of and parent_of[cur] not in seen:
        cur = int(parent_of[cur])
        chain.append(cur)
        seen.add(cur)
    return chain


def lowest_common_ancestor(node_ids: Sequence[int], parent_of: Dict[int, int]) -> Optional[int]:
    node_ids = [int(x) for x in node_ids if x is not None]
    if not node_ids:
        return None
    chains = [ancestor_chain(x, parent_of) for x in node_ids]
    common = set(chains[0])
    for ch in chains[1:]:
        common &= set(ch)
    if not common:
        return None
    for x in chains[0]:
        if x in common:
            return int(x)
    return None


def compute_descendant_species_sets(children_of: Dict[int, List[int]], image_class_to_species: Dict[int, str]) -> Dict[int, set]:
    memo: Dict[int, set] = {}
    def dfs(node: int) -> set:
        if node in memo:
            return memo[node]
        species = set()
        if node in image_class_to_species:
            species.add(image_class_to_species[node])
        for ch in children_of.get(node, []):
            species |= dfs(ch)
        memo[node] = species
        return species
    all_nodes = set(children_of.keys())
    for v in children_of.values():
        all_nodes.update(v)
    all_nodes.update(image_class_to_species.keys())
    for n in all_nodes:
        dfs(int(n))
    return memo


def choose_parent_from_hierarchy(species_node_id: int, species_name: str, parent_of: Dict[int, int], descendant_species: Dict[int, set], class_name_map: Dict[int, str], min_desc: int = 2, max_desc: int = 25) -> str:
    best_name = None
    for anc in ancestor_chain(species_node_id, parent_of)[1:]:
        anc_name = clean_nabirds_class_name(class_name_map.get(anc, ""))
        if not anc_name or normalize_text(anc_name) == normalize_text(species_name):
            continue
        desc_n = len(descendant_species.get(anc, set()))
        if desc_n >= min_desc and desc_n <= max_desc:
            return anc_name
        if desc_n >= min_desc and best_name is None:
            best_name = anc_name
    if best_name:
        return best_name
    tokens = clean_nabirds_class_name(species_name).split()
    return tokens[-1] if tokens else "bird"


def resolve_nabirds_image_path(nabirds_root: str | Path, file_name: str) -> Optional[str]:
    root = Path(nabirds_root)
    candidates = [root / file_name, root / "images" / file_name]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def make_root_rule(parent_name: str, root_supercategory_name: str) -> str:
    return f"All {parent_name} are {root_supercategory_name}."


def make_leaf_rule(leaf_name: str, parent_name: str) -> str:
    return f"Each {leaf_name} is a {parent_name}."


def make_clue_rule(leaf_name: str, clue_name: str) -> str:
    return f"Each {leaf_name} has {clue_name}."


def make_parent_fact(entity_name: str, parent_name: str) -> str:
    return f"{entity_name} is a {parent_name}."


def make_shared_fact(entity_name: str, shared_property_name: str) -> str:
    return f"{entity_name} is {shared_property_name}."


def make_shared_hypothesis(parent_name: str, shared_property_name: str) -> str:
    return f"All {parent_name} are {shared_property_name}."


def make_target_leaf_hypothesis(entity_name: str, leaf_name: str) -> str:
    return f"{entity_name} is a {leaf_name}."


def add_common_seed_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=20260403)
