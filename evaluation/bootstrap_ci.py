#!/usr/bin/env python3
"""95% bootstrap confidence intervals for the Table 2 metrics (requires NumPy).

Method of the paper: ERLOU clusters are resampled with replacement within each source domain (domain-stratified
cluster bootstrap), B = 10,000 draws, seed 42, equal-tailed percentile interval. The same resampling plan is used
for every model, so differences between models are paired.

Input: per-episode files written by evaluate.py --per-episode, one per model, all for the same dataset file.
The episode order of the first file defines the resampling plan; it is the order of the model-input file, which is
what the paper used. Reordering the dataset changes the draws (not the method).

    python evaluation/bootstrap_ci.py --per-episode outputs/a/per_episode.jsonl outputs/b/per_episode.jsonl \
        --names "Model A" "Model B" --output outputs/table2_ci.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np

METRICS = ("rF1", "nF1", "EM", "MiF1", "Parse", "rHA", "nHA", "rRI", "nRI", "rTR", "nTR")
LINEAR = ("rF1", "nF1", "EM", "Parse", "rHA", "nHA", "rRI", "nRI", "rTR", "nTR")  # MiF1 is a ratio of sums
CHUNK = 128  # part of the resampling plan: changing it changes the random stream


def load_per_episode(path: Path) -> Tuple[List[str], List[str], List[str], np.ndarray, np.ndarray]:
    ids, strata, clusters, lin, cnt = [], [], [], [], []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            ids.append(r["sample_id"])
            strata.append(r["source_domain"])
            clusters.append(r["erlou_id"])
            e = r["episode"]
            lin.append([e["f1"], e["nf1"], e["em"], float(r["parsed"]),
                        r["HA"]["f1"], r["HA"]["nf1"], r["RI"]["f1"], r["RI"]["nf1"], r["TR"]["f1"], r["TR"]["nf1"]])
            cnt.append([e["TP"], e["K"] - e["TP"], e["g"] - e["TP"]])
    return ids, strata, clusters, np.asarray(lin, dtype=float), np.asarray(cnt, dtype=float)


def resample_weights(rng: np.random.Generator, strata: Sequence[Any], clusters: Sequence[Any], n: int) -> np.ndarray:
    """Integer episode weights for n draws: clusters drawn with replacement within each stratum
    (strata and clusters in order of first appearance)."""
    strata_a = np.asarray(strata, dtype=object)
    clusters_a = np.asarray(clusters, dtype=object)
    weights = np.zeros((n, len(strata_a)), dtype=np.int32)
    for stratum in dict.fromkeys(strata_a.tolist()):
        positions = np.flatnonzero(strata_a == stratum)
        values = list(dict.fromkeys(clusters_a[positions].tolist()))
        members = {c: positions[clusters_a[positions] == c] for c in values}
        draws = rng.integers(0, len(values), size=(n, len(values)))
        for row in range(n):
            mult = np.bincount(draws[row], minlength=len(values))
            for ci in np.flatnonzero(mult):
                weights[row, members[values[ci]]] += int(mult[ci])
    return weights


def iter_weights(seed: int, strata, clusters, n_bootstrap: int) -> Iterator[Tuple[int, np.ndarray]]:
    rng = np.random.default_rng(seed)
    offset = 0
    while offset < n_bootstrap:
        count = min(CHUNK, n_bootstrap - offset)
        yield offset, resample_weights(rng, strata, clusters, count)
        offset += count


def micro_f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(np.asarray(den, dtype=float)), where=np.asarray(den) != 0)


def bootstrap(models: List[Tuple[np.ndarray, np.ndarray]], strata, clusters, n_bootstrap: int, seed: int) -> np.ndarray:
    draws = np.full((len(models), len(METRICS), n_bootstrap), np.nan)
    for offset, w_int in iter_weights(seed, strata, clusters, n_bootstrap):
        w = w_int.astype(float)
        end = offset + len(w)
        for m, (lin, cnt) in enumerate(models):
            means = (w @ lin) / w.sum(axis=1, keepdims=True)
            tp, fp, fn = (w @ cnt).T
            draws[m, :, offset:end] = np.insert(means, 3, micro_f1(tp, fp, fn), axis=1).T
    return draws


def point(lin: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    tp, fp, fn = cnt.sum(axis=0)
    return np.insert(lin.mean(axis=0), 3, float(micro_f1(tp, fp, fn)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-episode", type=Path, nargs="+", required=True)
    ap.add_argument("--names", nargs="+", help="model names, same order as --per-episode")
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--confidence-level", type=float, default=0.95)
    ap.add_argument("--output", type=Path, required=True, help="CSV, one row per model and metric")
    args = ap.parse_args()
    names = args.names or [p.parent.name for p in args.per_episode]
    if len(names) != len(args.per_episode):
        ap.error("--names must match --per-episode")
    loaded = [load_per_episode(p) for p in args.per_episode]
    ids0, strata, clusters = loaded[0][0], loaded[0][1], loaded[0][2]
    for (ids, *_), p in zip(loaded, args.per_episode):
        if ids != ids0:
            print(f"{p}: episodes differ from {args.per_episode[0]} (all files must cover the same dataset in the "
                  f"same order)", file=sys.stderr)
            return 1
    models = [(lin, cnt) for _, _, _, lin, cnt in loaded]
    draws = bootstrap(models, strata, clusters, args.n_bootstrap, args.seed)
    alpha = (1 - args.confidence_level) / 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "metric", "point", "ci_low", "ci_high", "formatted", "n_episodes", "n_clusters",
                    "n_bootstrap", "seed", "confidence_level"])
        n_cl = len(set(zip(strata, clusters)))
        for name, (lin, cnt), d in zip(names, models, draws):
            pt = point(lin, cnt)
            for k, metric in enumerate(METRICS):
                lo, hi = np.nanquantile(d[k], [alpha, 1 - alpha])
                w.writerow([name, metric, repr(float(pt[k])), repr(float(lo)), repr(float(hi)),
                            f"{100 * pt[k]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]", len(ids0), n_cl,
                            args.n_bootstrap, args.seed, args.confidence_level])
    print(f"Wrote {len(names) * len(METRICS)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
