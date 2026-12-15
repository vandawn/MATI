#!/usr/bin/env python3
"""Validate the human-audit annotation files in audit/ (paper App. A.3: 2 annotators x 200 MATI-Full episodes).

Four checks
  1. ids     : every annotated id is a MATI-Full episode (episode_id or sample_id of data/MATI-Full/combined);
  2. count   : exactly 200 distinct episodes, each annotated by both annotators;
  3. raters  : exactly 2 distinct annotators;
  4. anonymity: annotator ids look like anonymous codes (e.g. A1, A2, annotator_1, rater-2) and no field holds a
                name/e-mail column, an e-mail address, an absolute path or a string given with --forbid.

Accepted input: .jsonl, .json (list of objects) or .csv/.tsv files, one row per (episode, annotator). The id
column is `episode_id` or `sample_id`; the annotator column is `annotator`, `annotator_id`, `rater` or `rater_id`
(override with --id-field / --annotator-field). A wide file with one column per annotator is not accepted: convert
it to long form first.

    python scripts/validate_audit.py audit/*.jsonl
    python scripts/validate_audit.py audit/annotations.csv --forbid "Alice Example"

Standard library only. Exit status 0 when all four checks pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_EPISODES = 200
EXPECTED_ANNOTATORS = 2
ID_FIELDS = ("episode_id", "sample_id")
ANNOTATOR_FIELDS = ("annotator", "annotator_id", "rater", "rater_id")
ANON_ID = re.compile(r"(?i)^(?:a|r|ann|annotator|rater|coder|expert|judge)[ _\-]?\d{1,2}$|^[A-Z]$|^\d{1,2}$")
IDENTIFYING_COLUMNS = re.compile(r"(?i)^(?:name|full_?name|first_?name|last_?name|surname|e-?mail|email_address|"
                                 r"upi|username|user_?name|login|phone|student_?id|staff_?id)$")
EMAIL = re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.\-]*[A-Za-z]{2,}\b")
ABS_PATH = re.compile(r"(?<![\w.])/(?:home|data|Users|root|mnt|scratch)/[\w.\-]+|\b[A-Za-z]:\\")


def read_rows(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            obj = obj.get("annotations", obj.get("rows"))
        if not isinstance(obj, list):
            raise ValueError(f"{path}: expected a list of objects")
        return obj
    if suffix in (".csv", ".tsv"):
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh, delimiter="\t" if suffix == ".tsv" else ","))
    raise ValueError(f"{path}: unsupported file type")


def strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def pick(row: Dict[str, Any], forced: str | None, names: Iterable[str]) -> str | None:
    if forced:
        return forced if forced in row else None
    return next((n for n in names if n in row and row[n] not in (None, "")), None)


def validate(files: List[Path], data_dir: Path, id_field: str | None = None, annotator_field: str | None = None,
             forbid: Iterable[str] = ()) -> Dict[str, Any]:
    comb = data_dir / "MATI-Full" / "combined" / "model_inputs.jsonl"
    episode_of: Dict[str, str] = {}
    with comb.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            episode_of[r["episode_id"]] = r["episode_id"]
            episode_of[r["sample_id"]] = r["episode_id"]
    rows = []
    for f in files:
        for i, r in enumerate(read_rows(f), 1):
            if not isinstance(r, dict):
                raise ValueError(f"{f}:{i}: expected an object")
            rows.append((f"{f.name}:{i}", r))
    errors: Dict[str, List[str]] = defaultdict(list)
    by_episode: Dict[str, set] = defaultdict(set)
    annotators: set = set()
    extra = [s for s in forbid if s]
    for where, r in rows:
        idf = pick(r, id_field, ID_FIELDS)
        anf = pick(r, annotator_field, ANNOTATOR_FIELDS)
        if idf is None:
            errors["ids"].append(f"{where}: no id field ({'/'.join(ID_FIELDS)})")
            continue
        if anf is None:
            errors["raters"].append(f"{where}: no annotator field ({'/'.join(ANNOTATOR_FIELDS)})")
            continue
        eid = episode_of.get(str(r[idf]).strip())
        if eid is None:
            errors["ids"].append(f"{where}: {r[idf]!r} is not a MATI-Full episode_id or sample_id")
            continue
        ann = str(r[anf]).strip()
        annotators.add(ann)
        by_episode[eid].add(ann)
        for col in r:
            if IDENTIFYING_COLUMNS.match(str(col)):
                errors["anonymity"].append(f"{where}: identifying column {col!r}")
        for s in strings(r):
            if EMAIL.search(s):
                errors["anonymity"].append(f"{where}: e-mail address in a field")
            if ABS_PATH.search(s):
                errors["anonymity"].append(f"{where}: absolute path in a field")
            for x in extra:
                if x.lower() in s.lower():
                    errors["anonymity"].append(f"{where}: forbidden string in a field")
    for a in sorted(annotators):
        if not ANON_ID.match(a):
            errors["anonymity"].append(f"annotator id {a!r} does not look like an anonymous code (e.g. A1, A2)")
    if len(by_episode) != EXPECTED_EPISODES:
        errors["count"].append(f"{len(by_episode)} distinct episodes, expected {EXPECTED_EPISODES}")
    incomplete = [e for e, a in by_episode.items() if a != annotators]
    if incomplete:
        errors["count"].append(f"{len(incomplete)} episodes not annotated by every annotator")
    if len(annotators) != EXPECTED_ANNOTATORS:
        errors["raters"].append(f"{len(annotators)} distinct annotators, expected {EXPECTED_ANNOTATORS}")
    checks = {k: not errors.get(k) for k in ("ids", "count", "raters", "anonymity")}
    return {"ok": all(checks.values()), "checks": checks, "rows": len(rows), "episodes": len(by_episode),
            "annotators": sorted(annotators) if checks["anonymity"] else len(annotators),
            "errors": {k: v[:20] + ([f"... {len(v) - 20} more"] if len(v) > 20 else []) for k, v in errors.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--id-field")
    ap.add_argument("--annotator-field")
    ap.add_argument("--forbid", action="append", default=[], help="string that must not appear (repeatable)")
    args = ap.parse_args()
    try:
        res = validate(args.files, args.data_dir, args.id_field, args.annotator_field, args.forbid)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Audit validation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
