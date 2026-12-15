#!/usr/bin/env python3
"""Rule-selection analysis of paper Sec. 6.2 / App. C.2 (MATI-1K).

Definitions
  rule candidate         an RI candidate of the form "All/Every/Each G are/have/has/is P." or
                         "Members of G tend to have P."; P is its property phrase.
  stated rule            a gold rule whose property P appears in a support case's visible text facts
                         ("<entity> is P." / "<entity> has P."; membership facts are ignored).
  visible-trait rule     a gold rule whose property is not stated in the support text.
  selection rate         selected rules of a type / all rules of that type, pooled over episodes, per model;
                         the paper reports the mean over models and the min-max range.
  all gold rules         selected gold rules / all gold rules, pooled, per model.
  one of two             among episodes with exactly two gold rules, the share where the model selected exactly one
                         RI candidate.
  Spearman rho           across models: visible-trait selection rate vs HA nF1, and HA nF1 vs TR nF1
                         (average ranks for ties).

    python evaluation/rule_selection.py --per-episode outputs/*/per_episode.jsonl --output outputs/rule_selection.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mati_eval import candidate_stages, load_dataset, read_jsonl, spearman  # noqa: E402

_RULE_ALL = re.compile(r"^(?:all|every|each)\s+(.+?)\s+(?:are|have|has|is)\s+(.+?)\s*\.?\s*$", re.I)
_RULE_MEM = re.compile(r"^members of\s+(.+?)\s+tend to have\s+(.+?)\s*\.?\s*$", re.I)


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().rstrip(".")).strip().lower()


def rule_property(h: str):
    h = str(h or "").strip()
    m = _RULE_MEM.match(h) or _RULE_ALL.match(h)
    return norm(m.group(2)) if m else None


def fact_property(fact: str, entity: str):
    f = str(fact or "").strip()
    for verb in (" is ", " has ", " have "):
        pre = entity + verb
        if f.startswith(pre):
            rest = f[len(pre):]
            if verb == " is " and (rest.lower().startswith(("a ", "an ")) or "same local world" in rest):
                return None
            return norm(rest)
    return None


def episode_rules(record, label):
    """{candidate index: {'gold': bool, 'stated': bool}} for the RI candidates of one episode."""
    stated = set()
    for case in record.get("support_cases", []) or []:
        e = str(case.get("entity_name", "")).strip()
        for f in case.get("visible_text_facts", []) or []:
            p = fact_property(f, e)
            if p:
                stated.add(p)
    gold = {int(i) for i in label.get("gold_indices", [])}
    text = {int(c["index"]): c["hypothesis"] for c in record.get("candidate_hypotheses", [])}
    out = {}
    for idx, stage in candidate_stages(record).items():
        if stage == "rule_induction":
            p = rule_property(text[idx])
            out[idx] = {"gold": idx in gold, "stated": p is not None and p in stated}
    return out


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=root / "data" / "MATI-1K" / "combined" / "model_inputs.jsonl")
    ap.add_argument("--labels", type=Path, default=root / "data" / "MATI-1K" / "combined" / "labels.jsonl")
    ap.add_argument("--per-episode", type=Path, nargs="+", required=True)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    names = args.names or [p.parent.name for p in args.per_episode]
    pairs = load_dataset(args.inputs, args.labels)
    rules = {r["sample_id"]: episode_rules(r, l) for r, l in pairs}
    stages = {r["sample_id"]: candidate_stages(r) for r, _ in pairs}
    rows = []
    for name, path in zip(names, args.per_episode):
        c = dict(st=0, st_sel=0, vis=0, vis_sel=0, gold=0, gold_sel=0, two=0, two_k1=0)
        ha = tr = n = 0.0
        for ep in read_jsonl(path):
            sid = ep["sample_id"]
            ri_pred = {i for i in ep["selected_indices"] if stages[sid].get(i) == "rule_induction"}
            gr = [i for i, x in rules[sid].items() if x["gold"]]
            for i in gr:
                kind = "st" if rules[sid][i]["stated"] else "vis"
                c[kind] += 1
                c[kind + "_sel"] += i in ri_pred
                c["gold"] += 1
                c["gold_sel"] += i in ri_pred
            if len(gr) == 2:
                c["two"] += 1
                c["two_k1"] += len(ri_pred) == 1
            ha += ep["HA"]["nf1"]
            tr += ep["TR"]["nf1"]
            n += 1
        if n != len(pairs):
            print(f"{path}: {int(n)} episodes, dataset has {len(pairs)}", file=sys.stderr)
            return 1
        rows.append({"model": name, "stated_rules": c["st"], "visible_trait_rules": c["vis"],
                     "stated_selection": c["st_sel"] / c["st"] if c["st"] else float("nan"),
                     "visible_trait_selection": c["vis_sel"] / c["vis"] if c["vis"] else float("nan"),
                     "all_gold_rules_selected": c["gold_sel"] / c["gold"],
                     "two_gold_pools": c["two"],
                     "two_gold_pools_one_selected": c["two_k1"] / c["two"] if c["two"] else float("nan"),
                     "HA_nF1": ha / n, "TR_nF1": tr / n})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    summary = {
        "models": len(rows),
        "stated_selection_mean_min_max": [mean("stated_selection"), min(r["stated_selection"] for r in rows),
                                          max(r["stated_selection"] for r in rows)],
        "visible_trait_selection_mean_min_max": [mean("visible_trait_selection"),
                                                 min(r["visible_trait_selection"] for r in rows),
                                                 max(r["visible_trait_selection"] for r in rows)],
        "all_gold_rules_selected_mean": mean("all_gold_rules_selected"),
        "two_gold_pools_one_selected_mean": mean("two_gold_pools_one_selected"),
        "spearman_visible_trait_vs_HA_nF1": spearman([r["visible_trait_selection"] for r in rows],
                                                     [r["HA_nF1"] for r in rows]),
        "spearman_HA_vs_TR_nF1": spearman([r["HA_nF1"] for r in rows], [r["TR_nF1"] for r in rows]),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
