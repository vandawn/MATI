#!/usr/bin/env python3
"""Validate the MATI v1.0 release (MATI-Full and MATI-1K, all views).

Checks
  1. files and record counts of every view (combined, ha, ri, tr, supervised);
  2. sample_id alignment: model_inputs vs labels vs supervised, uniqueness, MATI-1K records identical to MATI-Full;
  3. stage views: every combined episode has its HA records (one per support case), one RI and one TR record per query;
  4. labels fields: gold consistency, candidate_stage (paper rule and stage views), difficulty / difficulty_score
     (recomputed from C, g, L, prompt_words with the paper formula), erlou_id;
  5. prompt fields: in every view and in supervised/ the prompt equals evaluation/mati_eval.build_prompt(record)
     (combined: the paper prompt); supervised `input` equals the model_inputs record; no prompt field in any
     release file contains an image_path, an image file name or file stem, an image file extension or "image/";
  6. image paths: relative image/<file>.jpg; all listed in data/image_manifest.jsonl when that file is present;
  7. predictions/: ids, counts and fields; splits/: disjoint lists of MATI-Full episode ids;
  8. privacy scan of every text file: absolute paths, e-mail addresses, keys and tokens, and any extra string given
     with --forbid (for example a user name).

    python scripts/validate_mati.py                 # from the repository root
    python scripts/validate_mati.py --forbid alice --json report.json

MATI-Full is distributed as a GitHub Release asset. If data/MATI-Full/ does not exist, MATI-1K is validated on its
own and the checks that need MATI-Full are listed as skipped (a note is printed; the exit status depends only on the
checks that ran). Use --require-full to treat a missing MATI-Full as an error. A data/MATI-Full/ folder that exists
but is incomplete is always an error.

Standard library only. Exit status 0 when every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from mati_eval import build_prompt, candidate_stages, erlou_id  # noqa: E402

DATASETS = ("MATI-Full", "MATI-1K")
VIEWS = ("combined", "ha", "ri", "tr")
EXPECTED_RECORDS = {
    "MATI-Full": {"combined": 8824, "ha": 10942, "ri": 8824, "tr": 8824},
    "MATI-1K": {"combined": 1000, "ha": 1227, "ri": 1000, "tr": 1000},
}
EXPECTED_SUPPORT_CASES = {"MATI-Full": 11632, "MATI-1K": 1348}
EXPECTED_IMAGES = {"MATI-Full": (20456, 18767), "MATI-1K": (2348, 2320)}  # references, unique
EXPECTED_DIFFICULTY = {"MATI-Full": {"easy": 2944, "medium": 2966, "hard": 2914},
                       "MATI-1K": {"easy": 327, "medium": 356, "hard": 317}}
EXPECTED_1K_DOMAINS = {"aircraft": 27, "butterfly": 39, "cars1000": 200, "compcars": 160, "cub": 99, "dog": 34,
                       "fashion": 26, "fish": 48, "leafsnap": 94, "nabirds": 151, "plantnet300k": 122}
EXPECTED_SPLITS = {"train.txt": 6164, "val.txt": 918, "test.txt": 1742}
STAGE_NAME = {"support_abduction": "HA", "rule_induction": "RI", "query_transfer": "TR"}
VIEW_STAGE = {"ha": "HA", "ri": "RI", "tr": "TR"}
NEW_LABEL_FIELDS = ("candidate_stage", "difficulty", "difficulty_score", "num_leaves", "prompt_words", "erlou_id")
PREDICTION_FIELDS = {"sample_id", "raw_response", "selected_option_labels"}

PRIVACY = {
    "absolute POSIX path": re.compile(r"(?<![\w.}])/(?:home|data|Users|root|mnt|scratch|tmp|var|opt|nfs|gpfs)/[\w.\-]+"),  # a path after "}" (${VAR}/data/...) is not absolute
    "absolute Windows path": re.compile(r"\b[A-Za-z]:\\\\?(?:Users|Documents|home)\b", re.I),
    "e-mail address": re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.\-]*[A-Za-z]{2,}\b"),
    "OpenAI-style key": re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "AWS key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "bearer token": re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}"),
    "credential assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|access[_-]?token|auth[_-]?token|password)\b\s*[:=]\s*\S{8,}"),
}
EXAMPLE_DOMAIN = re.compile(r"@(?:[\w\-]+\.)*example\.(?:com|org|net)$", re.I)
IMAGE_NAME_RX = re.compile(r"\.(?:jpe?g|png|bmp|gif|tiff?|webp)\b|\bimage/", re.I)
TOKEN_RX = re.compile(r"[\w\-.]+")
SHORT_NUMBER = re.compile(r"\d{1,5}")  # official stems such as Butterfly-200 "20.jpg": too common to search as tokens
TEXT_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv", ".txt", ".md", ".py", ".yaml", ".yml", ".cff", ".toml", ".cfg"}


class Report:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.info: Dict[str, Any] = {}

    def check(self, ok: bool, message: str) -> bool:
        if not ok:
            self.errors.append(message)
        return ok


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{n}: {exc}") from exc
    return out


def strip_uid(eid: str) -> str:
    return eid.split("::uid::", 1)[0]


# ------------------------------------------------------------------------------------------------ stage-view linking
def view_keys(view: str, r: Dict[str, Any]) -> List[tuple]:
    """Content keys of a stage record. The ::uid:: hashes of the fish/notropis records differ between files, so
    records are linked by base episode id + entity names (+ item id for HA)."""
    base = strip_uid(r["episode_id"])
    sup = frozenset(c["entity_name"] for c in r["support_cases"])
    if view == "ha":
        return [(base, c["entity_name"], c["item_id"]) for c in r["support_cases"]]
    if view == "ri":
        return [(base, sup)]
    return [(base, sup, r["query_cases"][0]["entity_name"])]


def episode_links(r: Dict[str, Any], index: Dict[str, Dict[tuple, List[int]]]) -> Dict[str, List[Any]]:
    base = strip_uid(r["episode_id"])
    sup = [c["entity_name"] for c in r["support_cases"]]
    qry = [c["entity_name"] for c in r["query_cases"]]
    fs = frozenset(sup)
    ri = index["ri"].get((base, frozenset(sup + qry))) or index["ri"].get((base, fs)) or [None]
    return {"ha": [index["ha"].get((base, c["entity_name"], c["item_id"]), [None])[0] for c in r["support_cases"]],
            "ri": [ri[0]],
            "tr": [index["tr"].get((base, fs, e), [None])[0] for e in qry]}


# ------------------------------------------------------------------------------------------------ difficulty
def zscores(values: List[float]) -> List[float]:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))
    return [0.0 if std <= 1e-12 else (x - mean) / std for x in values]


def quantile(sorted_values: List[float], q: float) -> float:
    pos = (len(sorted_values) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return sorted_values[lo] if lo == hi else sorted_values[lo] * (1 - (pos - lo)) + sorted_values[hi] * (pos - lo)


def recompute_difficulty(labels: List[Dict[str, Any]]) -> Tuple[Dict[str, Tuple[float, str]], float, float]:
    """Paper formula on MATI-Full: d = z(log(C/g)) + 0.5 z(log(L+1)) + 0.5 z(log(prompt_words+1)); tertiles."""
    r = [math.log(max(l["candidate_count"], 1) / max(l["num_gold"], 1)) for l in labels]
    lv = [math.log(max(l["num_leaves"], 0) + 1.0) for l in labels]
    pw = [math.log(max(l["prompt_words"], 0) + 1.0) for l in labels]
    zr, zl, zp = zscores(r), zscores(lv), zscores(pw)
    scores = [a + 0.5 * b + 0.5 * c for a, b, c in zip(zr, zl, zp)]
    s = sorted(scores)
    q1, q2 = quantile(s, 1 / 3), quantile(s, 2 / 3)
    out = {}
    for l, x in zip(labels, scores):
        out[l["sample_id"]] = (x, "easy" if x <= q1 else ("medium" if x <= q2 else "hard"))
    return out, q1, q2


# ------------------------------------------------------------------------------------------------ dataset checks
def check_dataset(rep: Report, data: Path, name: str, full_difficulty=None) -> Dict[str, Any]:
    root = data / name
    loaded: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    info: Dict[str, Any] = {}
    n_errors = len(rep.errors)
    for view in VIEWS:
        loaded[view] = {}
        for kind in ("model_inputs", "labels"):
            path = root / view / f"{kind}.jsonl"
            if rep.check(path.is_file(), f"{name}: missing {view}/{kind}.jsonl"):
                loaded[view][kind] = read_jsonl(path)
        sup_path = root / "supervised" / f"{view}.jsonl"
        if rep.check(sup_path.is_file(), f"{name}: missing supervised/{view}.jsonl"):
            loaded[view]["supervised"] = read_jsonl(sup_path)
    if len(rep.errors) > n_errors:
        return info
    # 1-2 counts and alignment
    for view in VIEWS:
        mi, lb, sv = loaded[view]["model_inputs"], loaded[view]["labels"], loaded[view]["supervised"]
        exp = EXPECTED_RECORDS[name][view]
        info[f"{view}_records"] = len(mi)
        rep.check(len(mi) == exp, f"{name}/{view}: {len(mi)} model_inputs, expected {exp}")
        ids = [r.get("sample_id") for r in mi]
        rep.check(len(set(ids)) == len(ids), f"{name}/{view}: duplicate sample_id")
        rep.check([l.get("sample_id") for l in lb] == ids, f"{name}/{view}: labels not aligned with model_inputs")
        rep.check([s.get("sample_id") for s in sv] == ids, f"{name}/{view}: supervised not aligned with model_inputs")
        if view == "combined":
            rep.check(all(r.get("stage") == "combined" for r in mi), f"{name}/combined: stage != combined")
    comb, labs = loaded["combined"]["model_inputs"], loaded["combined"]["labels"]
    # 3 stage views
    index = {v: defaultdict(list) for v in ("ha", "ri", "tr")}
    for v in index:
        for i, r in enumerate(loaded[v]["model_inputs"]):
            for k in view_keys(v, r):
                index[v][k].append(i)
    used = {v: Counter() for v in index}
    missing = 0
    for r in comb:
        links = episode_links(r, index)
        missing += any(i is None for v in links for i in links[v])
        for v in links:
            for i in set(links[v]) - {None}:
                used[v][i] += 1
    rep.check(missing == 0, f"{name}: {missing} combined episodes without complete stage records")
    for v in index:
        rep.check(len(used[v]) == len(loaded[v]["model_inputs"]),
                  f"{name}/{v}: {len(loaded[v]['model_inputs']) - len(used[v])} stage records not linked to any episode")
    ha_cases = sum(len(loaded["ha"]["model_inputs"][i]["support_cases"]) for i in used["ha"])
    sup_cases = sum(len(r["support_cases"]) for r in comb)
    info["support_cases"] = sup_cases
    info["ha_support_cases_covered"] = ha_cases
    rep.check(sup_cases == ha_cases == EXPECTED_SUPPORT_CASES[name],
              f"{name}: HA covers {ha_cases} of {sup_cases} support cases (expected {EXPECTED_SUPPORT_CASES[name]})")
    # 4 labels fields
    stage_counts = Counter()
    bad = Counter()
    for r, l in zip(comb, labs):
        sid = r["sample_id"]
        cands = r.get("candidate_hypotheses", [])
        text = {int(c["index"]): c["hypothesis"] for c in cands}
        lab_of = {int(c["index"]): c["option_label"] for c in cands}
        gi = [int(i) for i in l.get("gold_indices", [])]
        bad["gold"] += not (all(i in text for i in gi) and [lab_of.get(i) for i in gi] == l.get("gold_option_labels")
                            and [text.get(i) for i in gi] == l.get("gold_hypotheses")
                            and l.get("num_gold") == len(gi) and l.get("candidate_count") == len(cands))
        for f in NEW_LABEL_FIELDS:
            bad[f"missing_{f}"] += f not in l
        cs = l.get("candidate_stage") or []
        rule = candidate_stages(r)
        bad["candidate_stage_len"] += len(cs) != len(cands)
        bad["candidate_stage_value"] += any(x not in ("HA", "RI", "TR") for x in cs)
        bad["candidate_stage_vs_rule"] += cs != [STAGE_NAME.get(rule[int(c["index"])]) for c in cands]
        links = episode_links(r, index)
        view_of: Dict[str, set] = defaultdict(set)
        for v in links:
            for i in links[v]:
                if i is not None:
                    for c in loaded[v]["model_inputs"][i]["candidate_hypotheses"]:
                        view_of[c["hypothesis"]].add(VIEW_STAGE[v])
        bad["candidate_stage_vs_views"] += cs != [next(iter(view_of[c["hypothesis"]])) if len(view_of[c["hypothesis"]]) == 1
                                                  else None for c in cands]
        stage_counts.update(cs)
        wm = r.get("world_model_structured") or {}
        bad["num_leaves"] += l.get("num_leaves") != len(wm.get("leaves") or [])
        bad["prompt_words"] += not (isinstance(l.get("prompt_words"), int) and l["prompt_words"] > 0)
        bad["erlou_id"] += l.get("erlou_id") != erlou_id(r["episode_id"]) or not l.get("erlou_id")
        bad["difficulty_value"] += l.get("difficulty") not in ("easy", "medium", "hard")
        # 5 prompt (combined: the paper prompt; image names in prompts of every file: check_prompts)
        bad["prompt_not_paper_prompt"] += r.get("prompt", "") != build_prompt(r)
        # 6 image paths
        for c in r.get("support_cases", []) + r.get("query_cases", []):
            p = (c.get("image") or {}).get("image_path")
            bad["image_path"] += not (isinstance(p, str) and re.fullmatch(r"image/[^/\\]+\.jpg", p) is not None)
    for k, v in bad.items():
        rep.check(v == 0, f"{name}: {v} records fail check '{k}'")
    info["candidate_stage_counts"] = dict(stage_counts)
    info["erlou_ids"] = len({l["erlou_id"] for l in labs if "erlou_id" in l})
    info["domains"] = dict(Counter(r["source_domain"] for r in comb))
    if name == "MATI-1K":
        rep.check(info["domains"] == EXPECTED_1K_DOMAINS, f"MATI-1K: domain counts {info['domains']}")
    refs = [(c.get("image") or {}).get("image_path") for r in comb for c in r["support_cases"] + r["query_cases"]]
    info["image_references"], info["unique_images"] = len(refs), len(set(refs))
    rep.check((len(refs), len(set(refs))) == EXPECTED_IMAGES[name], f"{name}: image references {len(refs)}/{len(set(refs))}")
    diff = Counter(l.get("difficulty") for l in labs)
    info["difficulty"] = dict(diff)
    rep.check(dict(diff) == EXPECTED_DIFFICULTY[name], f"{name}: difficulty counts {dict(diff)}")
    if full_difficulty is not None:
        n_bad = sum(abs(full_difficulty[l["sample_id"]][0] - l["difficulty_score"]) > 1e-9
                    or full_difficulty[l["sample_id"]][1] != l["difficulty"] for l in labs)
        rep.check(n_bad == 0, f"{name}: {n_bad} records whose difficulty differs from the recomputed value")
    info["_records"] = {"combined": comb, "labels": labs, "views": loaded}
    return info


def image_names(rec: Dict[str, Any]) -> set:
    out = set()
    for c in rec.get("support_cases", []) + rec.get("query_cases", []):
        p = (c.get("image") or {}).get("image_path")
        if isinstance(p, str) and p:
            b = p.replace("\\", "/").rsplit("/", 1)[-1]
            out |= {p, b, b.rsplit(".", 1)[0]}
    return out


def check_prompts(rep: Report, data: Path, infos: Dict[str, Any]) -> None:
    """No prompt field of any released record may contain an image path, file name or file stem (of any image of the
    release or of the manifest; purely numeric stems of up to 5 digits are skipped in the token search, as they collide
    with ordinary numbers), an image extension or "image/"; every prompt equals build_prompt(record)."""
    names: set = set()
    for info in infos.values():
        for r in info["_records"]["combined"]:
            names |= image_names(r)
    manifest = data / "image_manifest.jsonl"
    if manifest.is_file():
        for row in read_jsonl(manifest):
            for key in ("image_path", "source_path"):
                v = row.get(key)
                if isinstance(v, str) and v:
                    b = v.replace("\\", "/").rsplit("/", 1)[-1]
                    names |= {v, b, b.rsplit(".", 1)[0]}
    skipped = {x for x in names if SHORT_NUMBER.fullmatch(x)}
    names -= skipped
    stats = {}
    for name, info in infos.items():
        for view, kinds in info["_records"]["views"].items():
            for kind, rows in kinds.items():
                if kind == "labels":
                    continue
                n = own = ext = tok = not_built = no_prompt = sup_diff = 0
                for i, row in enumerate(rows):
                    rec = row.get("input") if kind == "supervised" else row
                    if not isinstance(rec, dict) or not isinstance(rec.get("prompt"), str):
                        no_prompt += 1
                        continue
                    p = rec["prompt"]
                    n += 1
                    own += any(x in p for x in image_names(rec))
                    ext += bool(IMAGE_NAME_RX.search(p))
                    tok += any(t in names or t.rstrip(".") in names for t in TOKEN_RX.findall(p))
                    not_built += p != build_prompt(rec)
                    if kind == "supervised":
                        sup_diff += rec != kinds["model_inputs"][i]
                where = f"{name}/{'supervised/' + view if kind == 'supervised' else view + '/' + kind}"
                rep.check(no_prompt == 0, f"{where}: {no_prompt} records without a prompt field")
                rep.check(own == 0, f"{where}: {own} prompts contain the record's own image path / file name")
                rep.check(ext == 0, f"{where}: {ext} prompts contain an image file extension or 'image/'")
                rep.check(tok == 0, f"{where}: {tok} prompts contain an image file name or stem of the release")
                rep.check(not_built == 0, f"{where}: {not_built} prompts differ from build_prompt(record)")
                rep.check(sup_diff == 0, f"{where}: {sup_diff} supervised inputs differ from the model_inputs record")
                stats[where] = n
    rep.info["prompts_checked"] = {"short_numeric_stems_skipped": len(skipped), "files": len(stats), "prompts": sum(stats.values()), "image_names_known": len(names)}


def check_1k_subset(rep: Report, full: Dict[str, Any], k1: Dict[str, Any]) -> None:
    f, k = full["_records"], k1["_records"]
    fmi = {json.dumps(r, sort_keys=True) for r in f["combined"]}
    fl = {r["sample_id"]: r for r in f["labels"]}
    rep.check(all(json.dumps(r, sort_keys=True) in fmi for r in k["combined"]),
              "MATI-1K: combined model_inputs not identical to the MATI-Full records")
    rep.check(all(fl.get(l["sample_id"]) == l for l in k["labels"]),
              "MATI-1K: combined labels not identical to the MATI-Full records")
    for v in ("ha", "ri", "tr"):
        for kind in ("model_inputs", "labels", "supervised"):
            fset = {json.dumps(r, sort_keys=True) for r in f["views"][v][kind]}
            rep.check(all(json.dumps(r, sort_keys=True) in fset for r in k["views"][v][kind]),
                      f"MATI-1K/{v}/{kind}: records not identical to MATI-Full records")


def check_manifest(rep: Report, data: Path, infos: Dict[str, Any]) -> None:
    path = data / "image_manifest.jsonl"
    if not path.is_file():
        rep.info["image_manifest"] = "not present (skipped)"
        return
    rows = read_jsonl(path)
    paths = [r.get("image_path") for r in rows]
    rep.check(len(paths) == len(set(paths)), "image_manifest: duplicate image_path")
    need = {(c.get("image") or {}).get("image_path") for info in infos.values()
            for r in info["_records"]["combined"] for c in r["support_cases"] + r["query_cases"]}
    rep.check(need <= set(paths), f"image_manifest: {len(need - set(paths))} referenced images missing")
    req = {"image_path", "source_dataset", "source_split", "source_path", "sha256", "bbox", "bbox_format"}
    rep.check(all(req <= set(r) for r in rows), "image_manifest: rows without required fields")
    rep.check(all(re.fullmatch(r"[0-9a-f]{64}", str(r.get("sha256"))) for r in rows), "image_manifest: bad sha256")
    rep.info["image_manifest"] = {"rows": len(rows), "datasets": dict(Counter(r.get("source_dataset") for r in rows))}


def check_predictions(rep: Report, root: Path, infos: Dict[str, Any]) -> None:
    pdir = root / "predictions"
    if not pdir.is_dir():
        rep.info["predictions"] = "not present (skipped)"
        return
    out = {}
    for name in DATASETS:
        if name not in infos:
            out[f"{name}/*"] = f"skipped ({name} not present)"
            continue
        ids = [r["sample_id"] for r in infos[name]["_records"]["combined"]]
        labels_of = {r["sample_id"]: {c["option_label"] for c in r["candidate_hypotheses"]}
                     for r in infos[name]["_records"]["combined"]}
        for f in sorted((pdir / name).glob("*.jsonl")):
            rows = read_jsonl(f)
            pid = [r.get("sample_id") for r in rows]
            rep.check(sorted(pid) == sorted(ids), f"predictions/{name}/{f.name}: sample_ids differ from {name}")
            rep.check(all(set(r) == PREDICTION_FIELDS for r in rows), f"predictions/{name}/{f.name}: unexpected fields")
            rep.check(all(set(r.get("selected_option_labels") or []) <= labels_of.get(r.get("sample_id"), set())
                          for r in rows), f"predictions/{name}/{f.name}: labels outside the candidate list")
            out[f"{name}/{f.name}"] = len(rows)
    rep.info["predictions"] = out


def check_splits(rep: Report, root: Path, infos: Dict[str, Any]) -> None:
    sdir = root / "splits" / "posttraining"
    if not sdir.is_dir():
        rep.info["splits"] = "not present (skipped)"
        return
    full_eids = {r["episode_id"] for r in infos["MATI-Full"]["_records"]["combined"]}
    seen: List[str] = []
    counts = {}
    for f, n in EXPECTED_SPLITS.items():
        ids = [x for x in (sdir / f).read_text(encoding="utf-8").splitlines() if x]
        counts[f] = len(ids)
        rep.check(len(ids) == n, f"splits/{f}: {len(ids)} ids, expected {n}")
        rep.check(set(ids) <= full_eids, f"splits/{f}: ids not in MATI-Full")
        seen += ids
    rep.check(len(seen) == len(set(seen)) and set(seen) == full_eids, "splits: not a partition of MATI-Full")
    rep.info["splits"] = counts


def privacy_scan(rep: Report, root: Path, forbid: Iterable[str]) -> None:
    extra = [re.compile(re.escape(s), re.I) for s in forbid if s]
    hits: Dict[str, int] = Counter()
    first: List[str] = []
    files = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES or ".git" in path.parts:
            continue
        files += 1
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                for label, rx in list(PRIVACY.items()) + [(f"forbidden string #{i + 1}", r) for i, r in enumerate(extra)]:
                    m = rx.search(line)
                    if m and label == "e-mail address" and EXAMPLE_DOMAIN.search(m.group(0)):
                        m = None  # reserved example domains (RFC 2606), used in test fixtures
                    if m:
                        if path.name == Path(__file__).name and label in PRIVACY:
                            continue  # the patterns themselves
                        hits[label] += 1
                        if len(first) < 10:
                            first.append(f"{path.relative_to(root)}:{n}: {label}")
    rep.info["privacy"] = {"files_scanned": files, "hits": dict(hits), "first_hits": first}
    rep.check(not hits, f"privacy scan: {dict(hits)} (first: {first[:3]})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="release root (contains data/)")
    ap.add_argument("--forbid", action="append", default=[], help="extra string that must not appear (repeatable)")
    ap.add_argument("--json", type=Path, help="write the report here")
    ap.add_argument("--require-full", action="store_true",
                    help="treat a missing data/MATI-Full/ as an error (default: validate MATI-1K only)")
    args = ap.parse_args()
    rep = Report()
    data = args.root / "data"
    full_present = (data / "MATI-Full").is_dir()
    notice = None
    try:
        infos: Dict[str, Any] = {}
        fd = None
        if full_present or args.require_full:
            full = check_dataset(rep, data, "MATI-Full")
            infos["MATI-Full"] = full
            if full.get("_records"):
                fd, q1, q2 = recompute_difficulty(full["_records"]["labels"])
                bad = sum(abs(fd[l["sample_id"]][0] - l["difficulty_score"]) > 1e-9 or fd[l["sample_id"]][1] != l["difficulty"]
                          for l in full["_records"]["labels"])
                rep.check(bad == 0, f"MATI-Full: {bad} records whose difficulty differs from the recomputed value")
                full["difficulty_thresholds"] = [q1, q2]
        else:
            notice = ("NOTE: data/MATI-Full/ not found. MATI-Full is distributed as the GitHub Release asset "
                      "MATI-Full-v1.0.tar.gz; unpack it in the repository root (it creates data/MATI-Full/) to validate it. "
                      "Validating MATI-1K only.")
            rep.info["MATI-Full"] = "not present (skipped)"
            rep.info["skipped_without_MATI-Full"] = [
                "MATI-Full files, counts, stage views and labels",
                "MATI-1K records identical to the MATI-Full records",
                "difficulty_score / difficulty recomputed (the z-scores and tertiles are taken over MATI-Full)",
                "predictions/MATI-Full",
                "splits/posttraining (lists of MATI-Full episode ids)",
            ]
        k1 = check_dataset(rep, data, "MATI-1K", fd)
        infos["MATI-1K"] = k1
        loaded = {n: i for n, i in infos.items() if i.get("_records")}
        if len(loaded) == len(infos):
            if "MATI-Full" in loaded:
                check_1k_subset(rep, loaded["MATI-Full"], k1)
            check_prompts(rep, data, loaded)
            check_manifest(rep, data, loaded)
            check_predictions(rep, args.root, loaded)
            if "MATI-Full" in loaded:
                check_splits(rep, args.root, loaded)
        privacy_scan(rep, args.root, args.forbid)
    except (OSError, ValueError, KeyError) as exc:
        rep.errors.append(f"validation aborted: {exc!r}")
        infos = {}
    for name, info in infos.items():
        rep.info[name] = {k: v for k, v in info.items() if not k.startswith("_")}
    result = {"ok": not rep.errors, "errors": rep.errors, "summary": rep.info}
    if notice:
        result["notice"] = notice
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if notice:
        print(notice, file=sys.stderr)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if not rep.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
