#!/usr/bin/env python3
"""Shared MATI evaluation logic (standard library only).

Everything in this module reproduces the code that produced the paper's numbers:

* ``build_prompt``      : the zero-shot prompt used for every model in Table 2 (open-source runner and the API runner
                           with ``prompt_profile=local``). Images are referred to as "Image i"; image file names are
                           never written into the prompt.
* ``parse_prediction``  : the output parser of the paper runners (JSON extraction, label / index / hypothesis-text
                           matching, union of the flat list and the three component lists, raw-text label fallback).
* ``candidate_stage``   : the rule that assigns every candidate to HA / RI / TR (paper Sec. 5.3).
* ``score_episode``     : set F1, chance F1 (Eq. 8) and chance-normalized F1 (Eq. 9) for the episode and the three
                           stage units.

nF1 convention (Eq. 9): nF1 = (F1 - F1_rand) / (1 - F1_rand) when F1_rand < 1, and nF1 = 0 when F1_rand = 1
(only possible when K = g = C, i.e. every candidate of the unit is gold and all were selected).
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

COMPONENTS = ("support_abduction", "rule_induction", "query_transfer")
SHORT = {"support_abduction": "HA", "rule_induction": "RI", "query_transfer": "TR"}

# Fields the paper runner removed before building a prompt (defensive; none of them is in the public inputs).
LEAKAGE_KEYS = {
    "gold_hypotheses", "gold_indices", "gold_leaf", "gold_parent", "target_leaf_hypothesis",
    "image_revealed_attributes", "hidden_visual_clue_attributes", "shared_property_hypotheses",
}


# ---------------------------------------------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield record


def load_dataset(inputs_path: Path, labels_path: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(model_input, label) pairs in model-input order. Raises on duplicates or unmatched ids."""
    labels: Dict[str, Dict[str, Any]] = {}
    for label in read_jsonl(labels_path):
        sid = str(label.get("sample_id", ""))
        if not sid or sid in labels:
            raise ValueError(f"{labels_path}: missing or duplicate sample_id {sid!r}")
        labels[sid] = label
    pairs, seen = [], set()
    for record in read_jsonl(inputs_path):
        sid = str(record.get("sample_id", ""))
        if not sid or sid in seen:
            raise ValueError(f"{inputs_path}: missing or duplicate sample_id {sid!r}")
        if sid not in labels:
            raise ValueError(f"{sid}: no label record")
        seen.add(sid)
        pairs.append((record, labels[sid]))
    extra = set(labels) - seen
    if extra:
        raise ValueError(f"{len(extra)} label records have no model input, e.g. {sorted(extra)[:3]}")
    return pairs


# ---------------------------------------------------------------------------------------------------------------
# Prompt (verbatim logic of the paper runners)
# ---------------------------------------------------------------------------------------------------------------
def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items() if k not in LEAKAGE_KEYS}
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    return obj


def normalize_text(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x).strip()).lower()


def image_entries(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Support images first, then query images, in case order. image_path is for loading only."""
    entries: List[Dict[str, Any]] = []
    for role, field in (("support", "support_cases"), ("query", "query_cases")):
        for case in record.get(field, []):
            img = case.get("image", {}) or {}
            if img.get("image_path"):
                entries.append({"role": role, "case_index": case.get("case_index"),
                                "entity_name": case.get("entity_name"), "image_path": img.get("image_path"),
                                "bbox": img.get("bbox")})
    return entries


def format_world_model(world_model: Dict[str, Any]) -> str:
    wm = sanitize_obj(world_model or {})
    visible = {
        "root_category_name": wm.get("root_category_name") or wm.get("root_supercategory_name"),
        "parent_category_name": wm.get("parent_category_name"),
        "local_group_name": wm.get("local_group_name"),
        "anchor_visual_clue": wm.get("anchor_visual_clue"),
        "leaves": wm.get("leaves", []),
    }
    return json.dumps(visible, ensure_ascii=False, indent=2)


def build_prompt(record: Dict[str, Any]) -> str:
    """The zero-shot prompt of paper Table 2 (identical for open-source and API models)."""
    record = sanitize_obj(record)
    entries = image_entries(record)
    image_ref_by_entity = {str(e.get("entity_name")): f"Image {i}" for i, e in enumerate(entries, start=1)}

    lines: List[str] = [
        "You are solving a multimodal abductive-then-inductive reasoning task.",
        "",
        "You will receive a local world model, support cases, query cases, images, and candidate hypotheses.",
        "Select ALL correct candidate hypotheses and group them into three components:",
        "- support_abduction: hidden hypotheses for support cases.",
        "- rule_induction: shared rule or shared property hypotheses.",
        "- query_transfer: hidden hypotheses for query cases.",
        "",
        "Rules:",
        "- Select only from the provided candidate hypotheses.",
        "- Do not create new hypotheses.",
        "- For each support or query entity, select at most one leaf/class hypothesis.",
        "- For rule_induction, select shared-rule or shared-property hypotheses that best characterize the local "
        "group and are consistent with the episode.",
        "- Do not select contradictory hypotheses for the same entity.",
        "- Return JSON only.",
        "- Do not include explanations.",
        "",
        "Required JSON format:",
        json.dumps({"support_abduction": ["A", "D"], "rule_induction": ["B"], "query_transfer": ["C"],
                    "selected_option_labels": ["A", "B", "C", "D"]}, ensure_ascii=False),
        "",
        "Local world model:",
        format_world_model(record.get("world_model_structured", {})),
        "",
        "Images:",
    ]
    for i, e in enumerate(entries, start=1):
        lines.append(f"- Image {i}: role={e.get('role')}, case_index={e.get('case_index')}, "
                     f"entity={e.get('entity_name')}, bbox={e.get('bbox')}")
    lines.append("")
    for title, field in (("Support cases:", "support_cases"), ("Query cases:", "query_cases")):
        lines.append(title)
        for case in record.get(field, []):
            entity = str(case.get("entity_name"))
            lines.append(f"- Entity: {entity}")
            lines.append(f"  Image: {image_ref_by_entity.get(entity, 'N/A')}")
            lines.append("  Visible text facts:")
            for fact in case.get("visible_text_facts", []):
                lines.append(f"    - {fact}")
        lines.append("")
    lines.append("Candidate hypotheses:")
    for cand in record.get("candidate_hypotheses", []):
        lines.append(f"{cand.get('option_label')}. {cand.get('hypothesis')}")
    lines.append("")
    lines.append("Return JSON only.")
    return "\n".join(lines)


def image_marker(i: int, entry: Dict[str, Any]) -> str:
    """Text the API runner placed immediately before image i in the multimodal message."""
    return (f"[Image {i}] role={entry.get('role')}, case_index={entry.get('case_index')}, "
            f"entity={entry.get('entity_name')}, bbox={entry.get('bbox')}")


# ---------------------------------------------------------------------------------------------------------------
# Output parsing (verbatim logic of the paper runners)
# ---------------------------------------------------------------------------------------------------------------
def candidate_maps(record: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, int]]:
    label_to_idx: Dict[str, int] = {}
    idx_to_hyp: Dict[int, str] = {}
    hyp_to_idx: Dict[str, int] = {}
    for cand in record.get("candidate_hypotheses", []):
        idx = int(cand["index"])
        label_to_idx[str(cand["option_label"]).strip().upper()] = idx
        idx_to_hyp[idx] = str(cand["hypothesis"]).strip()
        hyp_to_idx[normalize_text(cand["hypothesis"])] = idx
    return label_to_idx, idx_to_hyp, hyp_to_idx


def extract_json_from_text(text: Optional[str]) -> Optional[Any]:
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    s = re.sub(r"^```(?:json)?", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"```$", "", s).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = s.find(open_c), s.rfind(close_c)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(s[start:end + 1])
            except Exception:
                pass
    return None


def _add_item(item: Any, selected: Set[int], label_to_idx: Dict[str, int], hyp_to_idx: Dict[str, int]) -> None:
    if item is None:
        return
    if isinstance(item, int):  # bool is an int subclass; the paper runner behaved the same way
        selected.add(item)
        return
    if isinstance(item, dict):
        for key in ("option_label", "label", "selected_option_label", "index", "selected_index",
                    "hypothesis", "selected_hypothesis"):
            if key in item:
                _add_item(item[key], selected, label_to_idx, hyp_to_idx)
        return
    s = str(item).strip()
    if re.fullmatch(r"\d+", s):
        selected.add(int(s))
        return
    label = s.upper().strip(".,;:()[]{} ")
    if label in label_to_idx:
        selected.add(label_to_idx[label])
        return
    key = normalize_text(s)
    if key in hyp_to_idx:
        selected.add(hyp_to_idx[key])


_FLAT_KEYS = ("selected_option_labels", "selected_labels", "option_labels", "labels", "answers",
              "selected_indices", "indices", "selected_hypotheses", "hypotheses")
_COMPONENT_KEYS = ("support_abduction", "support", "support_hypotheses", "rule_induction", "induction",
                   "shared_rules", "shared_rule_hypotheses", "query_transfer", "query", "query_hypotheses")


def _collect(parsed: Any, selected: Set[int], label_to_idx, hyp_to_idx) -> None:
    def add(value):
        for x in (value if isinstance(value, list) else [value]):
            _add_item(x, selected, label_to_idx, hyp_to_idx)
    if isinstance(parsed, dict):
        for key in _FLAT_KEYS + _COMPONENT_KEYS:
            if key in parsed:
                add(parsed[key])
    elif isinstance(parsed, list):
        add(parsed)


def parse_prediction(raw_text: Optional[str], record: Dict[str, Any]) -> Dict[str, Any]:
    """Raw model output -> selected candidate indices. Returns {'selected_indices', 'parsed'}."""
    label_to_idx, idx_to_hyp, hyp_to_idx = candidate_maps(record)
    selected: Set[int] = set()
    parsed = extract_json_from_text(raw_text)
    _collect(parsed, selected, label_to_idx, hyp_to_idx)
    if not selected:  # fallback: valid option labels anywhere in the raw text
        for lab in re.findall(r"\b[A-Z]{1,3}\b", raw_text or ""):
            if lab in label_to_idx:
                selected.add(label_to_idx[lab])
    return {"selected_indices": sorted(i for i in selected if i in idx_to_hyp), "parsed": parsed is not None}


def parse_structured(obj: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    """An already-parsed answer object (same keys as the required JSON format) -> selected candidate indices."""
    label_to_idx, idx_to_hyp, hyp_to_idx = candidate_maps(record)
    selected: Set[int] = set()
    _collect(obj, selected, label_to_idx, hyp_to_idx)
    return {"selected_indices": sorted(i for i in selected if i in idx_to_hyp), "parsed": True}


RAW_KEYS = ("raw_response", "response", "output", "raw_text", "text")
STRUCTURED_KEYS = ("prediction", "parsed_json")


def prediction_indices(pred: Optional[Dict[str, Any]], record: Dict[str, Any]) -> Dict[str, Any]:
    """Accepted prediction records (first match wins):
    1. a raw model output string under raw_response / response / output / raw_text / text  -> paper parser;
    2. an answer object under prediction / parsed_json, or answer keys at the top level
       (selected_option_labels, selected_indices, support_abduction, ...)                   -> same matching rules;
    3. pred_indices (the field stored in the released paper predictions)                     -> used as is.
    A missing record counts as an empty selection with parse failure."""
    if pred is None:
        return {"selected_indices": [], "parsed": False, "source": "missing"}
    for key in RAW_KEYS:
        if isinstance(pred.get(key), str):
            out = parse_prediction(pred[key], record)
            out["source"] = key
            return out
    for key in STRUCTURED_KEYS:
        value = pred.get(key)
        if isinstance(value, str):
            value = extract_json_from_text(value)
        if isinstance(value, (dict, list)):
            out = parse_structured(value if isinstance(value, dict) else {"selected_option_labels": value}, record)
            out["source"] = key
            return out
    if any(k in pred for k in _FLAT_KEYS + _COMPONENT_KEYS):
        out = parse_structured({k: pred[k] for k in _FLAT_KEYS + _COMPONENT_KEYS if k in pred}, record)
        out["source"] = "top_level"
        return out
    if isinstance(pred.get("pred_indices"), list):
        _, idx_to_hyp, _ = candidate_maps(record)
        return {"selected_indices": sorted({int(i) for i in pred["pred_indices"] if int(i) in idx_to_hyp}),
                "parsed": True, "source": "pred_indices"}
    return {"selected_indices": [], "parsed": False, "source": "unrecognized"}


# ---------------------------------------------------------------------------------------------------------------
# Stages and scoring
# ---------------------------------------------------------------------------------------------------------------
def infer_candidate_stage(hypothesis: str, support_entities: Sequence[str], query_entities: Sequence[str]) -> str:
    """Paper rule: quantified rules ("All/Every/Each ...", "Members of ...") are RI; hypotheses about a support
    entity are HA; hypotheses about a query entity are TR."""
    text = str(hypothesis or "").strip()
    if not text:
        return "unknown"
    if text.lower().startswith(("all ", "every ", "each ", "members of ")):
        return "rule_induction"
    for entity in support_entities:
        if text == entity or text.startswith(entity + " "):
            return "support_abduction"
    for entity in query_entities:
        if text == entity or text.startswith(entity + " "):
            return "query_transfer"
    return "unknown"


def candidate_stages(record: Dict[str, Any]) -> Dict[int, str]:
    sup = {str(c.get("entity_name", "")).strip() for c in record.get("support_cases", []) or []} - {""}
    qry = {str(c.get("entity_name", "")).strip() for c in record.get("query_cases", []) or []} - {""}
    out = {}
    for pos, cand in enumerate(record.get("candidate_hypotheses", []) or []):
        out[int(cand.get("index", pos))] = infer_candidate_stage(cand.get("hypothesis", ""), sup, qry)
    return out


def set_f1(K: int, g: int, TP: int) -> Fraction:
    """F1 of the paper runner: 2TP/(K+g); 0 when K = 0 and g > 0; 1 when K = g = 0 (never occurs in MATI)."""
    if K + g == 0:
        return Fraction(1)
    return Fraction(2 * TP, K + g)


def chance_f1(C: int, g: int, K: int) -> Optional[Fraction]:
    """Eq. 8: expected F1 of K uniform picks from C candidates with g gold. None if undefined (C = 0 or K + g = 0)."""
    if C <= 0 or K + g == 0:
        return None
    return Fraction(2 * K * g, C * (K + g))


def normalized_f1(f1: Fraction, rand: Optional[Fraction]) -> Fraction:
    """Eq. 9 with F1_rand = 1 -> 0. An undefined F1_rand (never occurs in MATI) also scores 0."""
    if rand is None or rand == 1:
        return Fraction(0)
    return (f1 - rand) / (1 - rand)


def score_unit(C: int, pred: Set[int], gold: Set[int]) -> Dict[str, Any]:
    K, g, TP = len(pred), len(gold), len(pred & gold)
    f1 = set_f1(K, g, TP)
    rand = chance_f1(C, g, K)
    return {"C": C, "g": g, "K": K, "TP": TP, "f1": f1, "f1_rand": rand, "nf1": normalized_f1(f1, rand),
            "em": int(pred == gold), "f1_rand_is_1": rand == 1}


def erlou_id(episode_id: str) -> str:
    """Episode id without its ::epi::<n> suffix (and the ::uid::<hash> suffix of the legacy fish ids)."""
    return re.sub(r"::epi::\d+(::uid::[^:]+)?$", "", str(episode_id))


def score_episode(record: Dict[str, Any], label: Dict[str, Any], selected: Sequence[int]) -> Dict[str, Any]:
    stages = candidate_stages(record)
    C = len(record.get("candidate_hypotheses", []) or [])
    pred = {int(i) for i in selected}
    gold = {int(i) for i in label.get("gold_indices", [])}
    out = {"episode": score_unit(C, pred, gold), "stage": {}}
    for s in COMPONENTS:
        idx = {i for i, v in stages.items() if v == s}
        out["stage"][s] = score_unit(len(idx), pred & idx, gold & idx)
    out["unknown_stage_candidates"] = sum(1 for v in stages.values() if v not in COMPONENTS)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------------------------------
TABLE2_COLUMNS = ("rF1", "nF1", "EM", "MiF1", "Parse", "rHA", "nHA", "rRI", "nRI", "rTR", "nTR")


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Fraction]:
    """Exact (Fraction) Table 2 metrics from per-episode rows (each row = score_episode output + 'parsed')."""
    n = len(rows)
    if n == 0:
        raise ValueError("no episodes to aggregate")
    mean = lambda vals: sum(vals, Fraction(0)) / n  # noqa: E731
    ep = [r["episode"] for r in rows]
    tp = sum(u["TP"] for u in ep)
    fp = sum(u["K"] - u["TP"] for u in ep)
    fn = sum(u["g"] - u["TP"] for u in ep)
    out = {"rF1": mean([u["f1"] for u in ep]), "nF1": mean([u["nf1"] for u in ep]),
           "EM": mean([Fraction(u["em"]) for u in ep]),
           "MiF1": Fraction(2 * tp, 2 * tp + fp + fn) if (2 * tp + fp + fn) else Fraction(0),
           "Parse": mean([Fraction(int(r["parsed"])) for r in rows])}
    for s in COMPONENTS:
        us = [r["stage"][s] for r in rows]
        out["r" + SHORT[s]] = mean([u["f1"] for u in us])
        out["n" + SHORT[s]] = mean([u["nf1"] for u in us])
    return out


def pct(value: Fraction, places: int) -> str:
    """Percent string rounded half-up from the exact value."""
    from decimal import ROUND_HALF_UP, Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 50
        d = Decimal(value.numerator) * 100 / Decimal(value.denominator)
        return str(d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rho with average ranks for ties."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    rx, ry = ranks(list(x)), ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")
