#!/usr/bin/env python3
"""
Build two fixed 1K subsets from the MATI model-ready files:

1. MATI-1K-representative
   - Domain-aware representative subset.
   - Gives each domain a minimum quota, then allocates the remaining samples
     roughly proportional to the original domain distribution.
   - Within each domain, preserves the original difficulty-bin distribution.

2. MATI-1K-balanced
   - Diagnostic subset.
   - Makes domain counts as balanced as possible, subject to available samples.
   - Within each domain, samples difficulty bins as evenly as possible.

Default paths follow the original project layout (under $MATI_ROOT):
  input:  $MATI_ROOT/data/MATI/model_ready
  output: $MATI_ROOT/data/MATI/model_ready/MATI-1K-*

The script is dependency-free and uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable


COMBINED_PREFIX = "combined_hypothesis_tasks"
STAGE_PREFIXES = [
    "combined_hypothesis_tasks",
    "stage_a_hypothesis_tasks",
    "stage_b_hypothesis_tasks",
    "stage_c_hypothesis_tasks",
]
FILE_SUFFIXES = ["model_input", "labels", "supervised"]
DIFFICULTY_BINS = ["easy", "medium", "hard"]


# -----------------------------
# JSONL helpers
# -----------------------------

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {e}") from e
    return records


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


# -----------------------------
# Difficulty features
# -----------------------------

def safe_num(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except (ValueError, TypeError):
        return default


def get_num_leaves(model_input: Dict[str, Any]) -> int:
    wm = model_input.get("world_model_structured") or {}
    leaves = wm.get("leaves") or []
    if isinstance(leaves, list):
        return len(leaves)
    return 0


def approximate_prompt_words(model_input: Dict[str, Any]) -> int:
    prompt = model_input.get("prompt") or ""
    return len(str(prompt).split())


def z_values(values: List[float]) -> List[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / max(len(values), 1)
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0 for _ in values]
    return [(x - mean) / std for x in values]


def quantile(sorted_values: List[float], q: float) -> float:
    """Linear interpolation quantile for sorted values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return sorted_values[low]
    frac = pos - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def assign_difficulty_bins(rows: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Assign difficulty_score and difficulty_bin in-place.

    The score is intentionally simple and transparent:
      z(log(candidate_count / num_gold))
    + 0.5 * z(log(num_leaves + 1))
    + 0.5 * z(log(prompt_words + 1))
    """
    ratio_logs: List[float] = []
    leaves_logs: List[float] = []
    prompt_logs: List[float] = []

    for r in rows:
        candidate_count = max(safe_num(r.get("candidate_count"), 0.0), 1.0)
        num_gold = max(safe_num(r.get("num_gold"), 1.0), 1.0)
        ratio_logs.append(math.log(candidate_count / num_gold))
        leaves_logs.append(math.log(max(safe_num(r.get("num_leaves"), 0.0), 0.0) + 1.0))
        prompt_logs.append(math.log(max(safe_num(r.get("prompt_words"), 0.0), 0.0) + 1.0))

    z_ratio = z_values(ratio_logs)
    z_leaves = z_values(leaves_logs)
    z_prompt = z_values(prompt_logs)

    scores: List[float] = []
    for i, r in enumerate(rows):
        score = z_ratio[i] + 0.5 * z_leaves[i] + 0.5 * z_prompt[i]
        r["difficulty_score"] = score
        scores.append(score)

    sorted_scores = sorted(scores)
    q1 = quantile(sorted_scores, 1 / 3)
    q2 = quantile(sorted_scores, 2 / 3)

    for r in rows:
        s = r["difficulty_score"]
        if s <= q1:
            r["difficulty_bin"] = "easy"
        elif s <= q2:
            r["difficulty_bin"] = "medium"
        else:
            r["difficulty_bin"] = "hard"

    return q1, q2


def build_combined_rows(model_ready_dir: Path) -> List[Dict[str, Any]]:
    inputs = read_jsonl(model_ready_dir / f"{COMBINED_PREFIX}.model_input.jsonl")
    labels = read_jsonl(model_ready_dir / f"{COMBINED_PREFIX}.labels.jsonl")

    input_by_id = {r["sample_id"]: r for r in inputs}
    label_by_id = {r["sample_id"]: r for r in labels}

    missing_labels = sorted(set(input_by_id) - set(label_by_id))
    missing_inputs = sorted(set(label_by_id) - set(input_by_id))
    if missing_labels or missing_inputs:
        raise ValueError(
            f"Input/label sample_id mismatch: "
            f"missing labels={len(missing_labels)}, missing inputs={len(missing_inputs)}"
        )

    rows: List[Dict[str, Any]] = []
    for order, inp in enumerate(inputs):
        sid = inp["sample_id"]
        lab = label_by_id[sid]
        candidate_count = int(lab.get("candidate_count", len(inp.get("candidate_hypotheses") or [])))
        num_gold = int(lab.get("num_gold", len(lab.get("gold_indices") or [])))
        row = {
            "sample_id": sid,
            "episode_id": inp.get("episode_id"),
            "source_domain": inp.get("source_domain"),
            "source_dataset": inp.get("source_dataset"),
            "stage": inp.get("stage", "combined"),
            "candidate_count": candidate_count,
            "num_gold": num_gold,
            "candidate_gold_ratio": candidate_count / max(num_gold, 1),
            "num_leaves": get_num_leaves(inp),
            "prompt_words": approximate_prompt_words(inp),
            "requires_image": bool(inp.get("requires_image")),
            "original_order": order,
        }
        rows.append(row)

    assign_difficulty_bins(rows)
    return rows




class Dinic:
    """Small integer max-flow implementation used for balanced domain/difficulty allocation."""

    def __init__(self, n: int):
        self.n = n
        self.graph: List[List[int]] = [[] for _ in range(n)]
        self.to: List[int] = []
        self.rev: List[int] = []
        self.cap: List[int] = []

    def add_edge(self, u: int, v: int, c: int) -> int:
        fwd = len(self.to)
        self.to.append(v)
        self.rev.append(len(self.graph[v]))
        self.cap.append(c)
        self.graph[u].append(fwd)
        rev = len(self.to)
        self.to.append(u)
        self.rev.append(len(self.graph[u]) - 1)
        self.cap.append(0)
        self.graph[v].append(rev)
        return fwd

    def max_flow(self, s: int, t: int) -> int:
        flow = 0
        from collections import deque

        while True:
            level = [-1] * self.n
            q = deque([s])
            level[s] = 0
            while q:
                u = q.popleft()
                for ei in self.graph[u]:
                    if self.cap[ei] > 0 and level[self.to[ei]] < 0:
                        level[self.to[ei]] = level[u] + 1
                        q.append(self.to[ei])
            if level[t] < 0:
                return flow

            it = [0] * self.n

            def dfs(u: int, f: int) -> int:
                if u == t:
                    return f
                while it[u] < len(self.graph[u]):
                    ei = self.graph[u][it[u]]
                    v = self.to[ei]
                    if self.cap[ei] > 0 and level[u] + 1 == level[v]:
                        ret = dfs(v, min(f, self.cap[ei]))
                        if ret > 0:
                            self.cap[ei] -= ret
                            rev_ei = self.graph[v][self.rev[ei]]
                            self.cap[rev_ei] += ret
                            return ret
                    it[u] += 1
                return 0

            while True:
                pushed = dfs(s, 10**18)
                if pushed == 0:
                    break
                flow += pushed


# -----------------------------
# Allocation and sampling
# -----------------------------

def allocate_proportional_with_caps(
    counts: Dict[str, int],
    total: int,
    minimum: int = 0,
    weights: Dict[str, float] | None = None,
) -> Dict[str, int]:
    """Allocate total quota proportionally with optional minimum and caps."""
    if total <= 0:
        return {k: 0 for k in counts}
    if total > sum(counts.values()):
        raise ValueError(f"Requested total={total}, but only {sum(counts.values())} samples exist.")

    quotas = {k: min(minimum, v) for k, v in counts.items()}
    current = sum(quotas.values())
    if current > total:
        # If minimum alone exceeds total, fall back to capped equal allocation.
        return allocate_balanced_with_caps(counts, total)

    remaining = total - current
    weights = weights or {k: float(v) for k, v in counts.items()}

    while remaining > 0:
        eligible = [k for k, v in counts.items() if quotas[k] < v]
        if not eligible:
            break
        weight_sum = sum(max(weights.get(k, 0.0), 0.0) for k in eligible)
        if weight_sum <= 0:
            weight_sum = float(len(eligible))
            local_weights = {k: 1.0 for k in eligible}
        else:
            local_weights = {k: max(weights.get(k, 0.0), 0.0) for k in eligible}

        ideal = {k: remaining * local_weights[k] / weight_sum for k in eligible}
        floors = {k: int(math.floor(ideal[k])) for k in eligible}

        added = 0
        for k in eligible:
            add = min(floors[k], counts[k] - quotas[k])
            quotas[k] += add
            added += add

        remaining -= added
        if remaining <= 0:
            break

        # Largest remainder, with deterministic tie-breaking by larger available count then name.
        ranked = sorted(
            eligible,
            key=lambda k: (ideal[k] - floors[k], counts[k] - quotas[k], k),
            reverse=True,
        )
        progressed = False
        for k in ranked:
            if remaining <= 0:
                break
            if quotas[k] < counts[k]:
                quotas[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    return quotas


def allocate_balanced_with_caps(counts: Dict[str, int], total: int) -> Dict[str, int]:
    """Allocate total quota as evenly as possible across keys, respecting caps."""
    if total <= 0:
        return {k: 0 for k in counts}
    if total > sum(counts.values()):
        raise ValueError(f"Requested total={total}, but only {sum(counts.values())} samples exist.")

    quotas = {k: 0 for k in counts}
    remaining_keys = set(counts)
    remaining_total = total

    # First, saturate small-cap groups whose cap is below the current equal share.
    while remaining_keys:
        share = remaining_total / len(remaining_keys)
        saturated = [k for k in remaining_keys if counts[k] <= math.floor(share)]
        if not saturated:
            break
        for k in saturated:
            quotas[k] = counts[k]
            remaining_total -= quotas[k]
            remaining_keys.remove(k)

    if remaining_keys and remaining_total > 0:
        base = remaining_total // len(remaining_keys)
        extra = remaining_total % len(remaining_keys)
        for k in remaining_keys:
            quotas[k] = int(base)
        # Give extras to domains with larger original counts; deterministic tie-break by name.
        ranked = sorted(remaining_keys, key=lambda k: (counts[k], k), reverse=True)
        for k in ranked[:extra]:
            quotas[k] += 1

    return quotas


def allocate_bins(
    bin_counts: Dict[str, int],
    total: int,
    mode: str,
) -> Dict[str, int]:
    bin_counts = {b: int(bin_counts.get(b, 0)) for b in DIFFICULTY_BINS}
    if mode == "proportional":
        return allocate_proportional_with_caps(bin_counts, total, minimum=0)
    if mode == "balanced":
        return allocate_balanced_with_caps(bin_counts, total)
    raise ValueError(f"Unknown bin allocation mode: {mode}")




def allocate_domain_bin_via_flow(
    rows: List[Dict[str, Any]],
    domain_quotas: Dict[str, int],
    difficulty_quotas: Dict[str, int],
) -> Dict[str, Dict[str, int]]:
    """Allocate exact domain x difficulty cell quotas.

    This enforces both row sums (domain quotas) and column sums (global difficulty quotas),
    subject to available samples in each domain/difficulty cell.
    """
    domains = sorted(domain_quotas)
    bins = list(DIFFICULTY_BINS)
    cap_by_cell: Dict[str, Dict[str, int]] = {d: {b: 0 for b in bins} for d in domains}
    for r in rows:
        d = r["source_domain"]
        b = r["difficulty_bin"]
        if d in cap_by_cell and b in cap_by_cell[d]:
            cap_by_cell[d][b] += 1

    if sum(domain_quotas.values()) != sum(difficulty_quotas.values()):
        raise ValueError("Domain quotas and difficulty quotas must have the same total.")

    n_domains = len(domains)
    n_bins = len(bins)
    source = 0
    domain_offset = 1
    bin_offset = 1 + n_domains
    sink = 1 + n_domains + n_bins
    flow = Dinic(sink + 1)

    # Keep edge ids for extracting domain->bin flows.
    edge_ids: Dict[Tuple[str, str], int] = {}

    for i, d in enumerate(domains):
        flow.add_edge(source, domain_offset + i, int(domain_quotas[d]))

    for i, d in enumerate(domains):
        for j, b in enumerate(bins):
            edge_ids[(d, b)] = flow.add_edge(domain_offset + i, bin_offset + j, int(cap_by_cell[d][b]))

    for j, b in enumerate(bins):
        flow.add_edge(bin_offset + j, sink, int(difficulty_quotas[b]))

    achieved = flow.max_flow(source, sink)
    target = sum(domain_quotas.values())
    if achieved != target:
        raise RuntimeError(
            f"Could not satisfy balanced domain+difficulty quotas. "
            f"achieved={achieved}, target={target}, difficulty_quotas={difficulty_quotas}"
        )

    cell_quotas: Dict[str, Dict[str, int]] = {d: {b: 0 for b in bins} for d in domains}
    for (d, b), ei in edge_ids.items():
        # Reverse edge capacity equals the final flow sent on this edge.
        v = flow.to[ei]
        rev_ei = flow.graph[v][flow.rev[ei]]
        cell_quotas[d][b] = flow.cap[rev_ei]

    return cell_quotas


def sample_from_cell_quotas(
    rows: List[Dict[str, Any]],
    cell_quotas: Dict[str, Dict[str, int]],
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_cell: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[(r["source_domain"], r["difficulty_bin"])].append(r)

    selected: List[Dict[str, Any]] = []
    for domain in sorted(cell_quotas):
        for b in DIFFICULTY_BINS:
            k = cell_quotas[domain].get(b, 0)
            candidates = list(by_cell.get((domain, b), []))
            candidates.sort(key=lambda x: x["sample_id"])
            if k > len(candidates):
                raise RuntimeError(f"Cell quota exceeds capacity: {domain}/{b}, quota={k}, cap={len(candidates)}")
            if k > 0:
                selected.extend(rng.sample(candidates, k))

    selected.sort(key=lambda r: r["original_order"])
    expected = sum(sum(v.values()) for v in cell_quotas.values())
    if len(selected) != expected:
        raise RuntimeError(f"Sampling produced {len(selected)} rows, expected {expected}.")
    return selected


def stratified_sample(
    rows: List[Dict[str, Any]],
    domain_quotas: Dict[str, int],
    bin_mode: str,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows_by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        rows_by_domain[r["source_domain"]].append(r)

    selected: List[Dict[str, Any]] = []

    for domain in sorted(domain_quotas):
        quota = domain_quotas[domain]
        domain_rows = rows_by_domain[domain]
        by_bin: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in domain_rows:
            by_bin[r["difficulty_bin"]].append(r)

        bin_counts = {b: len(by_bin[b]) for b in DIFFICULTY_BINS}
        bin_quotas = allocate_bins(bin_counts, quota, bin_mode)

        domain_selected: List[Dict[str, Any]] = []
        selected_ids = set()
        for b in DIFFICULTY_BINS:
            candidates = list(by_bin[b])
            candidates.sort(key=lambda x: x["sample_id"])
            k = min(bin_quotas.get(b, 0), len(candidates))
            picked = rng.sample(candidates, k) if k > 0 else []
            domain_selected.extend(picked)
            selected_ids.update(r["sample_id"] for r in picked)

        # Fallback: fill any shortfall from remaining domain rows.
        shortfall = quota - len(domain_selected)
        if shortfall > 0:
            remaining = [r for r in domain_rows if r["sample_id"] not in selected_ids]
            remaining.sort(key=lambda x: x["sample_id"])
            fill = rng.sample(remaining, shortfall)
            domain_selected.extend(fill)

        selected.extend(domain_selected)

    selected.sort(key=lambda r: r["original_order"])
    if len(selected) != sum(domain_quotas.values()):
        raise RuntimeError(
            f"Sampling produced {len(selected)} rows, expected {sum(domain_quotas.values())}."
        )
    return selected


# -----------------------------
# Filtering output files
# -----------------------------

def normalize_stage_episode_id(record: Dict[str, Any]) -> str | None:
    """Return the combined-level episode id for combined/stage records.

    Stage A records in this dataset have episode IDs like:
      <base_episode_id>::uid::<hash>
    while combined/stage B/stage C use the base episode id directly.
    """
    eid = record.get("episode_id")
    if not eid:
        return None
    eid = str(eid)
    if "::uid::" in eid:
        return eid.split("::uid::", 1)[0]
    return eid


def filter_stage_file(records: List[Dict[str, Any]], selected_sample_ids: set[str], selected_episode_ids: set[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in records:
        sid = rec.get("sample_id")
        base_eid = normalize_stage_episode_id(rec)
        # Combined files are filtered exactly by selected sample ids.
        # Stage A/B/C files are filtered by selected combined episode ids.
        if sid in selected_sample_ids or base_eid in selected_episode_ids:
            out.append(rec)
    return out


def copy_and_filter_model_ready_files(
    model_ready_dir: Path,
    output_dir: Path,
    selected_sample_ids: set[str],
    selected_episode_ids: set[str],
) -> Dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    for prefix in STAGE_PREFIXES:
        for suffix in FILE_SUFFIXES:
            src = model_ready_dir / f"{prefix}.{suffix}.jsonl"
            if not src.exists():
                continue
            records = read_jsonl(src)
            filtered = filter_stage_file(records, selected_sample_ids, selected_episode_ids)
            dst = output_dir / src.name
            write_jsonl(dst, filtered)
            counts[src.name] = len(filtered)

    # Keep a copy of the original report for traceability if it exists.
    report_src = model_ready_dir / "model_ready_report.json"
    if report_src.exists():
        shutil.copy2(report_src, output_dir / "model_ready_report.full_dataset_copy.json")

    return counts


# -----------------------------
# Reporting
# -----------------------------

def counter_to_sorted_dict(counter: Counter) -> Dict[str, int]:
    return {k: counter[k] for k in sorted(counter)}


def nested_counter(rows: List[Dict[str, Any]], outer: str, inner: str) -> Dict[str, Dict[str, int]]:
    d: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        d[str(r.get(outer))][str(r.get(inner))] += 1
    return {k: counter_to_sorted_dict(v) for k, v in sorted(d.items())}


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n": len(rows),
        "domain_counts": counter_to_sorted_dict(Counter(r["source_domain"] for r in rows)),
        "difficulty_counts": counter_to_sorted_dict(Counter(r["difficulty_bin"] for r in rows)),
        "domain_by_difficulty": nested_counter(rows, "source_domain", "difficulty_bin"),
        "source_dataset_counts": counter_to_sorted_dict(Counter(r["source_dataset"] for r in rows)),
        "avg_candidate_count": round(mean([safe_num(r.get("candidate_count")) for r in rows]), 4),
        "avg_num_gold": round(mean([safe_num(r.get("num_gold")) for r in rows]), 4),
        "avg_candidate_gold_ratio": round(mean([safe_num(r.get("candidate_gold_ratio")) for r in rows]), 4),
        "avg_num_leaves": round(mean([safe_num(r.get("num_leaves")) for r in rows]), 4),
        "avg_prompt_words": round(mean([safe_num(r.get("prompt_words")) for r in rows]), 4),
        "avg_difficulty_score": round(mean([safe_num(r.get("difficulty_score")) for r in rows]), 4),
    }


def write_metadata_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "sample_id",
        "episode_id",
        "source_domain",
        "source_dataset",
        "candidate_count",
        "num_gold",
        "candidate_gold_ratio",
        "num_leaves",
        "prompt_words",
        "difficulty_score",
        "difficulty_bin",
        "requires_image",
        "original_order",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})


def write_id_list(path: Path, values: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v in values:
            f.write(str(v) + "\n")


# -----------------------------
# Main build logic
# -----------------------------

def build_one_subset(
    subset_name: str,
    strategy: str,
    rows: List[Dict[str, Any]],
    model_ready_dir: Path,
    output_root: Path,
    total_size: int,
    min_domain_quota: int,
    seed: int,
) -> Dict[str, Any]:
    domain_counts = Counter(r["source_domain"] for r in rows)
    domain_counts_dict = dict(domain_counts)

    cell_quotas = None
    difficulty_quotas = None

    if strategy == "representative":
        domain_quotas = allocate_proportional_with_caps(
            domain_counts_dict,
            total_size,
            minimum=min_domain_quota,
            weights={k: float(v) for k, v in domain_counts_dict.items()},
        )
        bin_mode = "proportional"
        strategy_description = (
            f"Minimum domain quota = {min_domain_quota}; remaining samples are allocated "
            "approximately proportional to the full domain distribution; difficulty bins are "
            "sampled proportionally within each domain."
        )
        selected_rows = stratified_sample(rows, domain_quotas, bin_mode=bin_mode, seed=seed)
    elif strategy == "balanced":
        domain_quotas = allocate_balanced_with_caps(domain_counts_dict, total_size)
        full_bin_counts = Counter(r["difficulty_bin"] for r in rows)
        difficulty_quotas = allocate_balanced_with_caps(dict(full_bin_counts), total_size)
        cell_quotas = allocate_domain_bin_via_flow(rows, domain_quotas, difficulty_quotas)
        bin_mode = "global-balanced"
        strategy_description = (
            "Domain counts are made as even as possible subject to available samples; "
            "global easy/medium/hard difficulty counts are also made as even as possible. "
            "A feasible domain x difficulty allocation is solved with max-flow under the "
            "available sample capacities."
        )
        selected_rows = sample_from_cell_quotas(rows, cell_quotas, seed=seed)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    selected_sample_ids = {r["sample_id"] for r in selected_rows}
    selected_episode_ids = {str(r["episode_id"]) for r in selected_rows}

    output_dir = output_root / subset_name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_counts = copy_and_filter_model_ready_files(
        model_ready_dir=model_ready_dir,
        output_dir=output_dir,
        selected_sample_ids=selected_sample_ids,
        selected_episode_ids=selected_episode_ids,
    )

    write_metadata_csv(output_dir / "subset_metadata.csv", selected_rows)
    write_id_list(output_dir / "selected_sample_ids.txt", [r["sample_id"] for r in selected_rows])
    write_id_list(output_dir / "selected_episode_ids.txt", [r["episode_id"] for r in selected_rows])

    report = {
        "subset_name": subset_name,
        "strategy": strategy,
        "strategy_description": strategy_description,
        "seed": seed,
        "total_size": total_size,
        "input_model_ready_dir": str(model_ready_dir),
        "output_dir": str(output_dir),
        "domain_quotas": {k: domain_quotas[k] for k in sorted(domain_quotas)},
        "difficulty_quotas": ({k: difficulty_quotas[k] for k in sorted(difficulty_quotas)} if difficulty_quotas else None),
        "domain_difficulty_cell_quotas": cell_quotas,
        "bin_mode": bin_mode,
        "full_dataset_summary": summarize_rows(rows),
        "subset_summary": summarize_rows(selected_rows),
        "written_file_counts": file_counts,
    }
    write_json(output_dir / "subset_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MATI-1K representative and balanced subsets.")
    parser.add_argument(
        "--model-ready-dir",
        type=Path,
        default=Path(f"{MATI_ROOT}/data/MATI/model_ready"),
        help="Directory containing the MATI model-ready JSONL files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory where subset folders will be created. Defaults to --model-ready-dir.",
    )
    parser.add_argument("--total-size", type=int, default=1000, help="Number of combined samples per subset.")
    parser.add_argument(
        "--min-domain-quota",
        type=int,
        default=20,
        help="Minimum per-domain quota for MATI-1K-representative.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    parser.add_argument(
        "--representative-name",
        type=str,
        default="MATI-1K-representative",
        help="Output folder name for the representative subset.",
    )
    parser.add_argument(
        "--balanced-name",
        type=str,
        default="MATI-1K-balanced",
        help="Output folder name for the balanced subset.",
    )
    parser.add_argument(
        "--only",
        choices=["both", "representative", "balanced"],
        default="both",
        help="Which subset(s) to build.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_ready_dir: Path = args.model_ready_dir.expanduser().resolve()
    output_root: Path = (args.output_root or args.model_ready_dir).expanduser().resolve()

    if not model_ready_dir.exists():
        raise FileNotFoundError(f"model_ready_dir does not exist: {model_ready_dir}")

    rows = build_combined_rows(model_ready_dir)
    if args.total_size > len(rows):
        raise ValueError(f"Requested total_size={args.total_size}, but only {len(rows)} combined records exist.")

    build_reports = []
    if args.only in {"both", "representative"}:
        build_reports.append(
            build_one_subset(
                subset_name=args.representative_name,
                strategy="representative",
                rows=rows,
                model_ready_dir=model_ready_dir,
                output_root=output_root,
                total_size=args.total_size,
                min_domain_quota=args.min_domain_quota,
                seed=args.seed,
            )
        )

    if args.only in {"both", "balanced"}:
        build_reports.append(
            build_one_subset(
                subset_name=args.balanced_name,
                strategy="balanced",
                rows=rows,
                model_ready_dir=model_ready_dir,
                output_root=output_root,
                total_size=args.total_size,
                min_domain_quota=args.min_domain_quota,
                seed=args.seed + 1009,
            )
        )

    summary = {
        "model_ready_dir": str(model_ready_dir),
        "output_root": str(output_root),
        "total_size": args.total_size,
        "min_domain_quota": args.min_domain_quota,
        "seed": args.seed,
        "built_subsets": [r["subset_name"] for r in build_reports],
        "reports": build_reports,
    }
    write_json(output_root / "mati_1k_build_summary.json", summary)

    print("\nBuilt MATI subsets successfully.")
    for report in build_reports:
        print(f"\n[{report['subset_name']}]")
        print(f"  output_dir: {report['output_dir']}")
        print(f"  combined samples: {report['written_file_counts'].get('combined_hypothesis_tasks.model_input.jsonl')}")
        print(f"  domain quotas: {report['domain_quotas']}")
        print(f"  difficulty counts: {report['subset_summary']['difficulty_counts']}")
    print(f"\nBuild summary: {output_root / 'mati_1k_build_summary.json'}")


if __name__ == "__main__":
    main()
