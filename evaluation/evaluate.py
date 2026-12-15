#!/usr/bin/env python3
"""Score MATI predictions with the paper's metrics (Table 2 columns).

Episode level : rF1, nF1 (Eq. 9), set exact match (EM), micro-F1 (MiF1), parse rate.
Stage level   : rF1 and nF1 for HA (support abduction), RI (rule induction), TR (query transfer). A stage unit is
                the episode restricted to the candidates of that stage (paper Sec. 5.3), with C = number of those
                candidates.

Optional breakdowns: --by domain and/or --by difficulty add the same metrics per source domain or per difficulty
bin (easy/medium/hard, read from the `difficulty` field of labels.jsonl) to the summary; --breakdown-csv also writes
them as a table.

Example (MATI-1K, from the repository root):
    python evaluation/evaluate.py --predictions outputs/my-model/predictions.jsonl \
        --output outputs/my-model/metrics.json --per-episode outputs/my-model/per_episode.jsonl \
        --by domain --by difficulty
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mati_eval import (COMPONENTS, SHORT, TABLE2_COLUMNS, aggregate, erlou_id, load_dataset,  # noqa: E402
                       prediction_indices, pct, read_jsonl, score_episode)


def _unit_json(u: Dict[str, Any]) -> Dict[str, Any]:
    return {"C": u["C"], "g": u["g"], "K": u["K"], "TP": u["TP"], "f1": float(u["f1"]),
            "f1_rand": None if u["f1_rand"] is None else float(u["f1_rand"]), "nf1": float(u["nf1"]), "em": u["em"]}


BREAKDOWNS = ("domain", "difficulty")
DIFFICULTY_ORDER = ("easy", "medium", "hard")


def group_of(by: str, record: Dict[str, Any], label: Dict[str, Any]) -> str:
    if by == "domain":
        value = record.get("source_domain")
    elif by == "difficulty":
        value = label.get("difficulty")
    else:
        raise ValueError(f"unknown breakdown: {by}")
    if not isinstance(value, str) or not value:
        field = "source_domain in model_inputs" if by == "domain" else "difficulty in labels"
        raise ValueError(f"{record.get('sample_id')}: missing {field} (needed by --by {by})")
    return value


def _metrics_block(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    agg = aggregate(rows)
    return {"records": len(rows), "metrics": {k: float(v) for k, v in agg.items()},
            "percent_4dp": {k: pct(v, 4) for k, v in agg.items()},
            "percent_1dp": {k: pct(v, 1) for k, v in agg.items()}}


def evaluate(inputs: Path, labels: Path, predictions: Path, model: str | None = None,
             per_episode: Path | None = None, by: Sequence[str] = ()) -> Dict[str, Any]:
    by = list(dict.fromkeys(by))
    for b in by:
        if b not in BREAKDOWNS:
            raise ValueError(f"unknown breakdown: {b} (choose from {', '.join(BREAKDOWNS)})")
    pairs = load_dataset(inputs, labels)
    preds: Dict[str, Dict[str, Any]] = {}
    for p in read_jsonl(predictions):
        sid = p.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError("every prediction record needs a sample_id")
        if sid in preds:
            raise ValueError(f"duplicate prediction for {sid}")
        preds[sid] = p
    known = {r["sample_id"] for r, _ in pairs}
    unknown = sorted(set(preds) - known)
    rows: List[Dict[str, Any]] = []
    groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {b: {} for b in by}
    sources: Dict[str, int] = {}
    r1 = {"episode": 0, **{s: 0 for s in COMPONENTS}}
    unknown_stage = 0
    out_handle = per_episode.open("w", encoding="utf-8") if per_episode else None
    try:
        for record, label in pairs:
            sid = record["sample_id"]
            sel = prediction_indices(preds.get(sid), record)
            sources[sel["source"]] = sources.get(sel["source"], 0) + 1
            sc = score_episode(record, label, sel["selected_indices"])
            sc["parsed"] = sel["parsed"]
            rows.append(sc)
            for b in by:
                groups[b].setdefault(group_of(b, record, label), []).append(sc)
            r1["episode"] += sc["episode"]["f1_rand_is_1"]
            for s in COMPONENTS:
                r1[s] += sc["stage"][s]["f1_rand_is_1"]
            unknown_stage += sc["unknown_stage_candidates"]
            if out_handle:
                out_handle.write(json.dumps({
                    "sample_id": sid, "episode_id": record.get("episode_id"),
                    "erlou_id": erlou_id(record.get("episode_id", "")), "source_domain": record.get("source_domain"),
                    "selected_indices": sel["selected_indices"], "parsed": sel["parsed"], "source": sel["source"],
                    "episode": _unit_json(sc["episode"]),
                    **{SHORT[s]: _unit_json(sc["stage"][s]) for s in COMPONENTS}}, ensure_ascii=False) + "\n")
    finally:
        if out_handle:
            out_handle.close()
    agg = aggregate(rows)
    breakdowns = {}
    for b in by:
        keys = list(groups[b])
        if b == "difficulty":
            keys.sort(key=lambda k: (DIFFICULTY_ORDER.index(k) if k in DIFFICULTY_ORDER else len(DIFFICULTY_ORDER), k))
        breakdowns[f"by_{b}"] = {k: _metrics_block(groups[b][k]) for k in keys}
    return {
        "model": model or predictions.parent.name,
        "records": len(rows),
        "prediction_records": len(preds),
        "missing_predictions": sources.get("missing", 0),
        "unknown_prediction_ids": len(unknown),
        "prediction_sources": sources,
        "metrics": {k: float(v) for k, v in agg.items()},
        "percent": {k: float(v) * 100 for k, v in agg.items()},
        "percent_4dp": {k: pct(v, 4) for k, v in agg.items()},
        "percent_1dp": {k: pct(v, 1) for k, v in agg.items()},
        "units_with_f1_rand_1": {("episode" if k == "episode" else SHORT[k]): v for k, v in r1.items()},
        "unknown_stage_candidates": unknown_stage,
        **breakdowns,
        "columns": list(TABLE2_COLUMNS),
        "notes": "nF1 follows Eq. 9 (F1_rand = 1 -> 0). Percent values are exact means; percent_4dp and "
                 "percent_1dp are rounded half-up from the exact value.",
    }


def write_breakdown_csv(path: Path, summary: Dict[str, Any]) -> None:
    """One row per (breakdown, group); metric columns in percent, four decimals."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "breakdown", "group", "records", *TABLE2_COLUMNS])
        for b in BREAKDOWNS:
            for group, block in summary.get(f"by_{b}", {}).items():
                w.writerow([summary["model"], b, group, block["records"],
                            *(block["percent_4dp"][c] for c in TABLE2_COLUMNS)])


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=root / "data" / "MATI-1K" / "combined" / "model_inputs.jsonl")
    ap.add_argument("--labels", type=Path, default=root / "data" / "MATI-1K" / "combined" / "labels.jsonl")
    ap.add_argument("--predictions", type=Path, required=True, help="JSONL keyed by sample_id")
    ap.add_argument("--model", help="name written into the summary (default: predictions folder name)")
    ap.add_argument("--output", type=Path, help="write the JSON summary here")
    ap.add_argument("--per-episode", type=Path, help="write per-episode scores here (needed by bootstrap_ci.py "
                                                     "and rule_selection.py)")
    ap.add_argument("--by", action="append", choices=BREAKDOWNS, default=[],
                    help="add per-domain or per-difficulty results (repeatable)")
    ap.add_argument("--breakdown-csv", type=Path, help="write the --by results as CSV (one row per group)")
    args = ap.parse_args()
    if args.breakdown_csv and not args.by:
        ap.error("--breakdown-csv needs --by")
    try:
        for p in (args.output, args.per_episode, args.breakdown_csv):
            if p:
                p.parent.mkdir(parents=True, exist_ok=True)
        summary = evaluate(args.inputs, args.labels, args.predictions, args.model, args.per_episode, args.by)
        if args.breakdown_csv:
            write_breakdown_csv(args.breakdown_csv, summary)
    except (OSError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
