#!/usr/bin/env python3
"""Rebuild the MATI image folder from the official source datasets.

MATI does not redistribute images. Every image the records use is listed in data/image_manifest.jsonl with its
source dataset, its path inside the official package (`source_path`) and the SHA-256 of the original file. This
script finds each file under the folders you give for the source datasets, checks its SHA-256 and places it at the
path the records expect (`image_path` = image/<file>.jpg, written as <out>/<file>.jpg). Files are never modified:
an image is only accepted when its bytes are identical to the original used by the paper.

    python scripts/rebuild_images.py --list-sources
    python scripts/rebuild_images.py --source cub=/datasets/CUB_200_2011 --source nabirds=/datasets/nabirds ...
    python scripts/rebuild_images.py --sources-file roots.json --subset MATI-1K
    python evaluation/prepare_prompts.py --image-root image        # the default --out of this script

--source KEY=DIR (repeatable; KEY is a short name from --list-sources or the exact `source_dataset`) names the folder
in which the dataset's `source_path` values exist. A dataset shipped as several archives may be given several
folders; they are searched in order. --sources-file takes the same as JSON: {"KEY": "DIR"} or {"KEY": ["DIR", ...]}.

Exit status: 0 when every selected image is in place and verified, 1 when any is missing or differs, 2 on a usage
error. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]

ALIASES = OrderedDict([
    ("aircraft", "FGVC-Aircraft (fgvc-aircraft-2013b)"),
    ("butterfly200", "Butterfly-200"),
    ("car1000", "Car-1000"),
    ("compcars", "CompCars (web-nature data)"),
    ("cub", "CUB-200-2011"),
    ("oxford_pet", "Oxford-IIIT Pet"),
    ("stanford_dogs", "Stanford Dogs"),
    ("fashionpedia", "Fashionpedia"),
    ("fishvista", "Fish-Vista"),
    ("leafsnap", "Leafsnap"),
    ("nabirds", "NABirds"),
    ("plantnet300k", "Pl@ntNet-300K"),
])
SUBSETS = {"all": None, "MATI-Full": "MATI-Full", "MATI-1K": "MATI-1K"}
SHA_RX = re.compile(r"[0-9a-f]{64}")
STATUS_OK = ("placed", "present", "verified")


class UsageError(Exception):
    pass


# ------------------------------------------------------------------------------------------------ manifest
def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise UsageError(f"{path}:{n}: {exc}") from exc
    return rows


def safe_relative(value: object, what: str) -> PurePosixPath:
    """A relative POSIX path without '..', drive letters, schemes or backslashes."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise UsageError(f"unsafe {what}: {value!r}")
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or "." in p.parts:
        raise UsageError(f"unsafe {what}: {value!r}")
    return p


def out_name(image_path: str) -> str:
    p = safe_relative(image_path, "image_path")
    if len(p.parts) != 2 or p.parts[0] != "image":
        raise UsageError(f"image_path is not image/<file>: {image_path!r}")
    return p.parts[1]


def load_manifest(path: Path) -> List[dict]:
    rows = read_jsonl(path)
    seen = set()
    for r in rows:
        for k in ("image_path", "source_dataset", "source_path", "sha256"):
            if k not in r:
                raise UsageError(f"{path}: row without {k}: {r.get('image_path')!r}")
        name = out_name(r["image_path"])
        safe_relative(r["source_path"], "source_path")
        if not SHA_RX.fullmatch(str(r["sha256"])):
            raise UsageError(f"{path}: bad sha256 for {r['image_path']}")
        if name in seen:
            raise UsageError(f"{path}: duplicate image_path {r['image_path']}")
        seen.add(name)
    return rows


def subset_paths(dataset: str, root: Path) -> set:
    path = root / "data" / dataset / "combined" / "model_inputs.jsonl"
    if not path.is_file():
        raise UsageError(f"--subset {dataset}: {path} not found")
    out = set()
    for r in read_jsonl(path):
        for c in r.get("support_cases", []) + r.get("query_cases", []):
            p = (c.get("image") or {}).get("image_path")
            if p:
                out.add(p)
    return out


# ------------------------------------------------------------------------------------------------ sources
def resolve_key(key: str, names: Iterable[str]) -> str:
    names = list(names)
    k = key.strip()
    if k.lower() in ALIASES:
        return ALIASES[k.lower()]
    for n in names:
        if n.lower() == k.lower():
            return n
    raise UsageError(f"unknown source {key!r}; use one of: {', '.join(ALIASES)} (see --list-sources)")


def parse_sources(pairs: List[str], sources_file: Optional[Path], names: Iterable[str]) -> Dict[str, List[Path]]:
    roots: Dict[str, List[Path]] = {}
    items: List[Tuple[str, str]] = []
    if sources_file is not None:
        try:
            data = json.loads(sources_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UsageError(f"--sources-file: {exc}") from exc
        if not isinstance(data, dict):
            raise UsageError("--sources-file must hold a JSON object")
        for k, v in data.items():
            folders = [v] if isinstance(v, str) else v
            if not isinstance(folders, list) or not all(isinstance(d, str) and d for d in folders):
                raise UsageError(f"--sources-file: value for {k!r} must be a folder or a list of folders")
            items += [(k, d) for d in folders]
    for pair in pairs:
        if "=" not in pair:
            raise UsageError(f"--source expects KEY=DIR, got {pair!r}")
        k, d = pair.split("=", 1)
        items.append((k, d))
    for k, d in items:
        name = resolve_key(k, names)
        folder = Path(d).expanduser()
        if not folder.is_dir():
            raise UsageError(f"source folder for {name!r} is not a directory: {d}")
        roots.setdefault(name, []).append(folder)
    return roots


def find_source(rel: PurePosixPath, folders: List[Path]) -> Optional[Path]:
    """First folder in which the (safe, relative) source_path exists. Symbolic links are followed, so datasets
    stored elsewhere and linked in work; every file is accepted only after its SHA-256 matches."""
    for folder in folders:
        cand = folder.joinpath(*rel.parts)
        if cand.is_file():
            return cand
    return None


# ------------------------------------------------------------------------------------------------ files
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_verified(src: Path, dst: Path, want: str) -> bool:
    """Copy src to dst through a temporary file, hashing the bytes written; keep it only if the hash matches."""
    fd, tmp = tempfile.mkstemp(prefix=".rebuild-", dir=dst.parent)
    h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out, src.open("rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
                out.write(b)
        if h.hexdigest() != want:
            return False
        os.replace(tmp, dst)
        tmp = ""
        return True
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def process(row: dict, folders: Optional[List[Path]], out: Path, mode: str, overwrite: bool) -> Tuple[str, str]:
    name = out_name(row["image_path"])
    want = row["sha256"]
    dst = out / name
    if mode != "check" and (dst.exists() or dst.is_symlink()):
        if dst.is_file() and sha256_of(dst) == want:
            return "present", ""
        if not overwrite:
            return "conflict", "a different file is already at the output path (use --overwrite to replace it)"
    if not folders:
        return "no_source_folder", f"no folder given for {row['source_dataset']!r}"
    src = find_source(safe_relative(row["source_path"], "source_path"), folders)
    if src is None:
        return "missing", f"{row['source_path']} not found under the folder(s) given for {row['source_dataset']!r}"
    if mode == "copy":  # os.replace swaps the verified copy in atomically
        return ("placed", "") if copy_verified(src, dst, want) else ("sha256_mismatch", row["source_path"])
    if sha256_of(src) != want:
        return "sha256_mismatch", row["source_path"]
    if mode == "check":
        return "verified", ""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "hardlink":
        os.link(src, dst)
    else:
        os.symlink(src.resolve(), dst)
    return "placed", ""


# ------------------------------------------------------------------------------------------------ main
def list_sources(rows: List[dict]) -> str:
    by: Dict[str, List[dict]] = OrderedDict()
    for r in rows:
        by.setdefault(r["source_dataset"], []).append(r)
    inv = {v: k for k, v in ALIASES.items()}
    lines = ["KEY            IMAGES  SOURCE DATASET                        source_path starts with (example)"]
    for name, rs in by.items():
        tops = Counter("/".join(PurePosixPath(r["source_path"]).parts[:1]) + "/" for r in rs)
        lines.append(f"{inv.get(name, '-'):<14} {len(rs):>6}  {name:<37} {', '.join(sorted(tops))} "
                     f"(e.g. {rs[0]['source_path']})")
    lines.append("Give each KEY the folder in which these paths exist: --source KEY=DIR")
    return "\n".join(lines)


def run(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "image_manifest.jsonl")
    ap.add_argument("--source", action="append", default=[], metavar="KEY=DIR",
                    help="folder of a source dataset (repeatable; see --list-sources)")
    ap.add_argument("--sources-file", type=Path, help='JSON object {"KEY": "DIR" or ["DIR", ...]}')
    ap.add_argument("--out", type=Path, default=ROOT / "image",
                    help="output folder; it takes the place of the records' image/ prefix (default: <repo>/image)")
    ap.add_argument("--subset", choices=sorted(SUBSETS), default="all",
                    help="only the images used by this dataset (default: all images of the manifest)")
    ap.add_argument("--only", action="append", default=[], metavar="KEY", help="only this source dataset (repeatable)")
    ap.add_argument("--mode", choices=("copy", "hardlink", "symlink"), default="copy")
    ap.add_argument("--check-only", action="store_true", help="verify the source files; write nothing")
    ap.add_argument("--overwrite", action="store_true", help="replace output files whose content differs")
    ap.add_argument("--jobs", type=int, default=4, help="parallel workers (default 4)")
    ap.add_argument("--report", type=Path, help="write a JSON report here")
    ap.add_argument("--list-sources", action="store_true", help="list the source datasets and stop")
    args = ap.parse_args(argv)
    try:
        if args.jobs < 1:
            raise UsageError("--jobs must be at least 1")
        rows = load_manifest(args.manifest)
        names = list(OrderedDict.fromkeys(r["source_dataset"] for r in rows))
        if args.list_sources:
            print(list_sources(rows))
            return 0
        if SUBSETS[args.subset]:
            keep = subset_paths(SUBSETS[args.subset], args.manifest.resolve().parents[1])
            missing_rows = keep - {r["image_path"] for r in rows}
            if missing_rows:
                raise UsageError(f"{len(missing_rows)} images of {args.subset} are not in the manifest")
            rows = [r for r in rows if r["image_path"] in keep]
        if args.only:
            only = {resolve_key(k, names) for k in args.only}
            rows = [r for r in rows if r["source_dataset"] in only]
        roots = parse_sources(args.source, args.sources_file, names)
        if not roots:
            raise UsageError("no source folders given (--source KEY=DIR or --sources-file); see --list-sources")
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    mode = "check" if args.check_only else args.mode
    if mode != "check":
        args.out.mkdir(parents=True, exist_ok=True)

    def work(r: dict) -> Tuple[str, str]:
        try:
            return process(r, roots.get(r["source_dataset"]), args.out, mode, args.overwrite)
        except OSError as exc:
            return "error", f"{type(exc).__name__}: {exc.strerror or exc}"

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(work, rows))
    per: Dict[str, Counter] = OrderedDict()
    problems = []
    for r, (status, detail) in zip(rows, results):
        per.setdefault(r["source_dataset"], Counter())[status] += 1
        if status not in STATUS_OK:
            problems.append({"image_path": r["image_path"], "source_dataset": r["source_dataset"],
                             "status": status, "detail": detail})
    total = Counter()
    for c in per.values():
        total.update(c)
    ok = not problems
    report = {"ok": ok, "mode": mode, "subset": args.subset, "selected_images": len(rows), "totals": dict(total),
              "by_source_dataset": {k: dict(v) for k, v in per.items()}, "problems": problems}
    for name, c in per.items():
        print(f"{name:<37} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print(f"{'total':<37} " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))
    for p in problems[:20]:
        print(f"  {p['status']}: {p['image_path']} ({p['detail']})", file=sys.stderr)
    if len(problems) > 20:
        print(f"  ... {len(problems) - 20} more problems (see --report)", file=sys.stderr)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("OK: all selected images are in place and verified." if ok and mode != "check" else
          "OK: all selected source files verified." if ok else f"FAILED: {len(problems)} images not in place.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run())
