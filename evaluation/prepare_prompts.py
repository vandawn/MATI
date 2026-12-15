#!/usr/bin/env python3
"""Export MATI inference requests with the exact zero-shot prompt used in the paper.

Each output line contains:
  sample_id      the episode id;
  prompt         the paper prompt (built from the structured fields; image file names are NOT in the text);
  images         ordered image references: role, case_index, entity_name, image_path (relative, for loading
                 only), bbox. Image i in the prompt is images[i-1];
  image_markers  the text the paper's API runner placed right before each image in the multimodal message.

Do not send the records' `prompt` field or `image_path` values to a model: some image file names contain the
class label (see data/README.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mati_eval import build_prompt, image_entries, image_marker, read_jsonl  # noqa: E402


def safe_relative_path(value: Any, sample_id: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{sample_id}: missing image_path")
    normalized = value.strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts or ":" in normalized or "://" in normalized:
        raise ValueError(f"{sample_id}: unsafe image_path: {value!r}")
    return path.as_posix()


def resolve_image(relative_path: str, image_root: Path, sample_id: str) -> Path:
    parts = PurePosixPath(relative_path).parts
    if parts and parts[0].lower() == "image":
        parts = parts[1:]
    candidate = image_root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(image_root)
    except ValueError as exc:
        raise ValueError(f"{sample_id}: image escapes the configured image root") from exc
    return candidate


def export_requests(input_path: Path, output_path: Path, image_root: Path | None, limit: int | None):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")
    root = image_root.resolve() if image_root is not None else None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rec = n_img = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for record in read_jsonl(input_path):
            if limit is not None and n_rec >= limit:
                break
            sid = record.get("sample_id")
            if not isinstance(sid, str) or not sid:
                raise ValueError(f"{input_path}: record without sample_id")
            entries = image_entries(record)
            for e in entries:
                e["image_path"] = safe_relative_path(e["image_path"], sid)
            if root is not None:
                missing = [e["image_path"] for e in entries if not resolve_image(e["image_path"], root, sid).is_file()]
                if missing:
                    raise ValueError(f"{sid}: missing local image(s): {', '.join(missing[:3])}")
            out.write(json.dumps({
                "sample_id": sid,
                "prompt": build_prompt(record),
                "images": entries,
                "image_markers": [image_marker(i, e) for i, e in enumerate(entries, start=1)],
            }, ensure_ascii=False) + "\n")
            n_rec += 1
            n_img += len(entries)
    return n_rec, n_img


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=root / "data" / "MATI-1K" / "combined" / "model_inputs.jsonl")
    ap.add_argument("--output", type=Path, default=root / "outputs" / "mati1k_requests.jsonl")
    ap.add_argument("--image-root", type=Path, help="local folder matching the records' image/ prefix; "
                                                    "when given, every referenced image must exist")
    ap.add_argument("--limit", type=int, help="export only the first N records")
    args = ap.parse_args()
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be greater than zero")
    try:
        n_rec, n_img = export_requests(args.input, args.output, args.image_root, args.limit)
    except (OSError, ValueError) as exc:
        print(f"Prompt export failed: {exc}", file=sys.stderr)
        return 1
    print(f"Exported {n_rec} request(s) with {n_img} image reference(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
