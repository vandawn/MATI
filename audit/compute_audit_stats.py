#!/usr/bin/env python3
"""Recompute the human-audit numbers of App. A.3 from audit/mati_audit_annotations.csv.

Each of the 491 audited cases (200 MATI-1K episodes) has two yes/no/unsure judgments per annotator:
  uniquely_identifiable  the leaf can be uniquely identified from the case's evidence within the local schema;
  features_visible       the case's attributes are visible in the image.

Numbers (definitions in audit/README.md):
  1. agreement and Cohen's kappa over all 982 case-level judgments (491 cases x 2 questions), labels yes/no/unsure;
  2. uniquely solvable episodes: an episode is flagged if either annotator marks uniquely_identifiable of any of its
     cases as no or unsure; share of unflagged episodes;
  3. cases whose attributes are visible: features_visible = yes from both annotators (other variants also shown);
  4. Spearman rho between the nF1 of the 13 MATI-1K models on all 1,000 episodes and on the episodes left after
     removing the flagged ones.

Run from the repository root (standard library only):
    python audit/compute_audit_stats.py
    python audit/compute_audit_stats.py --json audit_stats.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from mati_eval import aggregate, load_dataset, pct, prediction_indices, read_jsonl, score_episode, spearman  # noqa: E402

QUESTIONS = ("uniquely_identifiable", "features_visible")
LABELS = ("yes", "no", "unsure")


def cohen_kappa(pairs: Sequence[Tuple[str, str]]) -> Dict[str, object]:
    n = len(pairs)
    agree = sum(a == b for a, b in pairs)
    p_o = Fraction(agree, n)
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    p_e = Fraction(sum(ca[k] * cb[k] for k in set(ca) | set(cb)), n * n)
    kappa = (p_o - p_e) / (1 - p_e)
    return {"n": n, "agree": agree, "agreement_pct": pct(p_o, 1), "kappa": round(float(kappa), 4),
            "expected_agreement": round(float(p_e), 4),
            "confusion_A1_by_A2": {f"{a}|{b}": c for (a, b), c in sorted(Counter(pairs).items())}}


def share(num: int, den: int) -> Dict[str, object]:
    return {"num": num, "den": den, "pct": pct(Fraction(num, den), 1)}


def load_audit(path: Path) -> Dict[Tuple[str, str], Dict[str, Dict[str, str]]]:
    """(episode_id, case) -> annotator -> row."""
    cases: Dict[Tuple[str, str], Dict[str, Dict[str, str]]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            for q in QUESTIONS:
                if r[q] not in LABELS:
                    raise ValueError(f"{r['episode_id']} {r['case']} {r['annotator']}: {q} = {r[q]!r}")
            key = (r["episode_id"], r["case"])
            if r["annotator"] in cases[key]:
                raise ValueError(f"duplicate row for {key} {r['annotator']}")
            cases[key][r["annotator"]] = r
    annotators = sorted({a for v in cases.values() for a in v})
    if len(annotators) != 2 or any(len(v) != 2 for v in cases.values()):
        raise ValueError("every case needs exactly one row from each of the two annotators")
    return cases


def nf1_by_model(exclude: set) -> List[Dict[str, object]]:
    pairs = load_dataset(ROOT / "data/MATI-1K/combined/model_inputs.jsonl", ROOT / "data/MATI-1K/combined/labels.jsonl")
    with (ROOT / "predictions/runs.csv").open(encoding="utf-8", newline="") as fh:
        runs = [r for r in csv.DictReader(fh) if r["dataset"] == "MATI-1K"]
    rows = []
    for run in runs:
        preds = {p["sample_id"]: p for p in read_jsonl(ROOT / "predictions" / run["file"])}
        scored = []
        for rec, lab in pairs:
            sel = prediction_indices(preds.get(rec["sample_id"]), rec)
            sc = score_episode(rec, lab, sel["selected_indices"])
            sc["parsed"] = sel["parsed"]
            scored.append((rec["episode_id"], sc))
        kept = [s for e, s in scored if e not in exclude]
        rows.append({"model": run["model"], "nF1_all": float(aggregate([s for _, s in scored])["nF1"]) * 100,
                     "nF1_unflagged": float(aggregate(kept)["nF1"]) * 100, "episodes_unflagged": len(kept)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", type=Path, default=ROOT / "audit/mati_audit_annotations.csv")
    ap.add_argument("--json", type=Path, help="also write all numbers to this JSON file")
    ap.add_argument("--skip-ranking", action="store_true", help="skip the nF1 ranking check (needs predictions/)")
    args = ap.parse_args()

    cases = load_audit(args.audit)
    a1, a2 = sorted({a for v in cases.values() for a in v})
    episodes = sorted({e for e, _ in cases})
    out: Dict[str, object] = {"cases": len(cases), "episodes": len(episodes), "annotators": [a1, a2]}

    # 1. agreement and kappa: all case-level judgments, both questions pooled
    pooled = [(v[a1][q], v[a2][q]) for v in cases.values() for q in QUESTIONS]
    out["agreement_pooled"] = cohen_kappa(pooled)
    out["agreement_by_question"] = {q: cohen_kappa([(v[a1][q], v[a2][q]) for v in cases.values()]) for q in QUESTIONS}

    # 2. uniquely solvable episodes (conservative flag)
    flagged = {e for (e, _), v in cases.items() if any(v[a]["uniquely_identifiable"] != "yes" for a in (a1, a2))}
    out["uniquely_solvable"] = share(len(episodes) - len(flagged), len(episodes))
    out["flagged_episodes"] = len(flagged)
    dom = {e: v[a1]["source_domain"] for (e, _), v in cases.items()}
    out["flagged_by_domain"] = dict(Counter(dom[e] for e in flagged).most_common())
    fv_flag = {e for (e, _), v in cases.items() if any(v[a]["features_visible"] != "yes" for a in (a1, a2))}
    out["flagged_if_features_visible_also_counted"] = len(flagged | fv_flag)
    for a in (a1, a2):
        own = {e for (e, _), v in cases.items() if v[a]["uniquely_identifiable"] != "yes"}
        out[f"uniquely_solvable_{a}_alone"] = share(len(episodes) - len(own), len(episodes))

    # 3. cases whose attributes are visible
    fv = [(v[a1]["features_visible"], v[a2]["features_visible"]) for v in cases.values()]
    n = len(fv)
    out["visible_cases_both_annotators"] = share(sum(x == y == "yes" for x, y in fv), n)
    out["visible_cases_either_annotator"] = share(sum("yes" in (x, y) for x, y in fv), n)
    out[f"visible_cases_{a1}"] = share(sum(x == "yes" for x, _ in fv), n)
    out[f"visible_cases_{a2}"] = share(sum(y == "yes" for _, y in fv), n)
    out["visible_judgments_pooled"] = share(sum((x == "yes") + (y == "yes") for x, y in fv), 2 * n)

    # 4. ranking of the 13 MATI-1K models with and without the flagged episodes
    if not args.skip_ranking:
        rows = nf1_by_model(flagged)
        rho = spearman([r["nF1_all"] for r in rows], [r["nF1_unflagged"] for r in rows])
        order = lambda k: [r["model"] for r in sorted(rows, key=lambda r: -r[k])]  # noqa: E731
        out["ranking"] = {"models": len(rows), "spearman_rho": round(rho, 4),
                          "same_order": order("nF1_all") == order("nF1_unflagged"),
                          "per_model": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                                        for r in rows]}

    if args.json:
        args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ag = out["agreement_pooled"]
    us = out["uniquely_solvable"]
    vb = out["visible_cases_both_annotators"]
    print(f"Agreement (982 pooled judgments): {ag['agree']}/{ag['n']} = {ag['agreement_pct']}%, "
          f"Cohen's kappa = {ag['kappa']:.2f}")
    print(f"Uniquely solvable episodes: {us['num']}/{us['den']} = {us['pct']}% ({out['flagged_episodes']} flagged)")
    print(f"Cases with visible attributes (both annotators): {vb['num']}/{vb['den']} = {vb['pct']}%")
    if "ranking" in out:
        rk = out["ranking"]
        print(f"Ranking of {rk['models']} MATI-1K models without flagged episodes: Spearman rho = "
              f"{rk['spearman_rho']:.2f}, same order: {rk['same_order']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
