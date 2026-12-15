#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze merged combined_hypothesis_tasks.jsonl and export dataset statistics,
CSV summaries, and matplotlib figures.

Default paths are aligned with the user's project layout:
- code dir:   $MATI_ROOT/data/code/merge_and_analysis
- output dir: $MATI_ROOT/data/final_dataset_analysis

Typical usage:
    python analyze_combined_dataset.py
or:
    python analyze_combined_dataset.py \
        --input $MATI_ROOT/data/final_dataset/combined_hypothesis_tasks.jsonl \
        --output_dir $MATI_ROOT/data/final_dataset_analysis
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, Iterable, List, Tuple
MATI_ROOT = os.environ.get("MATI_ROOT", ".")  # project root; set the MATI_ROOT environment variable

try:
    import pandas as pd
except ImportError as e:
    raise SystemExit("This script requires pandas. Please install it first.") from e

try:
    import matplotlib.pyplot as plt
except ImportError as e:
    raise SystemExit("This script requires matplotlib. Please install it first.") from e


DEFAULT_INPUT_CANDIDATES = [
    f"{MATI_ROOT}/data/final_dataset/combined_hypothesis_tasks.jsonl",
    f"{MATI_ROOT}/data/final_dataset/combined.jsonl",
]
DEFAULT_OUTPUT_DIR = f"{MATI_ROOT}/data/final_dataset_analysis"


def find_default_input() -> str:
    for path in DEFAULT_INPUT_CANDIDATES:
        if os.path.exists(path):
            return path
    return DEFAULT_INPUT_CANDIDATES[0]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {line_no}, got {type(obj).__name__}")
            records.append(obj)
    return records


def split_sentences(text: Any) -> List[str]:
    if not text:
        return []
    s = str(text).strip()
    if not s:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", s)
    return [p.strip() for p in parts if p and p.strip()]


def count_observation_cases(obs_struct: Any) -> int:
    if isinstance(obs_struct, list):
        return len(obs_struct)
    if isinstance(obs_struct, dict):
        return len(obs_struct.get("support_cases", []) or []) + len(obs_struct.get("query_cases", []) or [])
    return 0


def _count_case_atoms(case: Any) -> int:
    total = 0
    if isinstance(case, dict):
        for key in [
            "text_facts",
            "visible_text_facts",
            "image_revealed_attributes",
            "hidden_visual_clue_attributes",
            "visual_clues",
            "observations",
        ]:
            value = case.get(key)
            if isinstance(value, list):
                total += len(value)
        for key in ["text_fact", "visible_text_fact", "image_revealed_attribute", "observation"]:
            value = case.get(key)
            if isinstance(value, str) and value.strip():
                total += 1
    elif isinstance(case, str):
        if case.strip():
            total += 1
    return total


def count_observation_atoms(obs_struct: Any) -> int:
    total = 0
    if isinstance(obs_struct, list):
        for item in obs_struct:
            total += _count_case_atoms(item)
    elif isinstance(obs_struct, dict):
        for item in (obs_struct.get("support_cases", []) or []):
            total += _count_case_atoms(item)
        for item in (obs_struct.get("query_cases", []) or []):
            total += _count_case_atoms(item)
    return total


def count_world_model_atoms(world_model_text: Any) -> int:
    return len(split_sentences(world_model_text))


def count_shared_properties(world_model_structured: Any) -> int:
    if not isinstance(world_model_structured, dict):
        return 0
    for key in ["shared_property_hypotheses", "shared_properties", "shared_property_rules"]:
        value = world_model_structured.get(key)
        if isinstance(value, list):
            return len(value)
    return 0


def count_leaves(world_model_structured: Any) -> int:
    if not isinstance(world_model_structured, dict):
        return 0
    leaves = world_model_structured.get("leaves")
    if isinstance(leaves, list):
        return len(leaves)
    return 0


def structured_depth(world_model_structured: Any) -> int:
    if not isinstance(world_model_structured, dict):
        return 0

    leaves = world_model_structured.get("leaves") or []
    leaf0 = leaves[0] if isinstance(leaves, list) and leaves else {}
    if not isinstance(leaf0, dict):
        leaf0 = {}

    ordered_candidates = [
        world_model_structured.get("root_supercategory_name"),
        world_model_structured.get("root_name"),
        leaf0.get("type_name"),
        leaf0.get("car_type_name"),
        world_model_structured.get("parent_category_name"),
        world_model_structured.get("local_group_name"),
        leaf0.get("model_family"),
        leaf0.get("genus_name"),
        leaf0.get("species_name"),
        leaf0.get("leaf_name"),
    ]

    seen = set()
    kept = []
    for value in ordered_candidates:
        if value is None:
            continue
        s = str(value).strip()
        if not s:
            continue
        if s not in seen:
            kept.append(s)
            seen.add(s)
    return len(kept)


def classify_gold_hypothesis_types(golds: Any) -> Tuple[int, int, int]:
    entity_n = 0
    rule_n = 0
    other_n = 0
    if not isinstance(golds, list):
        return entity_n, rule_n, other_n

    for g in golds:
        s = str(g)
        if s.startswith("All ") or s.startswith("Members of ") or s.startswith("If "):
            rule_n += 1
        elif " is " in s or " is a " in s or " belongs to " in s:
            entity_n += 1
        else:
            other_n += 1
    return entity_n, rule_n, other_n


def get_domain(record: Dict[str, Any]) -> str:
    for key in ["_merge_source_domain", "domain", "source_domain"]:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return "unknown"


def get_dataset_name(record: Dict[str, Any]) -> str:
    for key in ["_merge_source_dataset", "dataset", "source_dataset"]:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return "unknown"


def build_analysis_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for r in records:
        entity_n, rule_n, other_n = classify_gold_hypothesis_types(r.get("gold_hypotheses"))
        rows.append(
            {
                "domain": get_domain(r),
                "dataset": get_dataset_name(r),
                "parent_category_name": r.get("parent_category_name"),
                "requires_image": bool(r.get("requires_image")),
                "candidate_hypothesis_count": len(r.get("candidate_hypotheses") or []),
                "gold_hypothesis_count": len(r.get("gold_hypotheses") or []),
                "gold_entity_hypothesis_count": entity_n,
                "gold_rule_hypothesis_count": rule_n,
                "gold_other_hypothesis_count": other_n,
                "observation_case_count": count_observation_cases(r.get("observation_structured")),
                "observation_atom_count": count_observation_atoms(r.get("observation_structured")),
                "observation_text_sentence_count": len(split_sentences(r.get("observation_text", ""))),
                "world_model_atom_count": count_world_model_atoms(r.get("world_model_text", "")),
                "shared_property_hypothesis_count": count_shared_properties(r.get("world_model_structured")),
                "world_model_leaf_count": count_leaves(r.get("world_model_structured")),
                "structured_depth": structured_depth(r.get("world_model_structured")),
                "support_image_input_count": len(r.get("support_image_inputs") or []),
                "query_image_input_count": len(r.get("query_image_inputs") or []),
            }
        )
    return pd.DataFrame(rows)


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def save_json(data: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def safe_autopct(values: List[int]):
    total = sum(values)

    def _fmt(pct: float) -> str:
        count = int(round(pct * total / 100.0))
        if pct < 1.5:
            return ""
        return f"{pct:.1f}%\n(n={count})"

    return _fmt


def save_domain_pie(domain_counts: pd.DataFrame, out_path: str) -> None:
    import math

    fig, ax = plt.subplots(figsize=(13, 11))
    values = domain_counts["samples"].tolist()
    labels = domain_counts["domain"].tolist()

    wedges, _, autotexts = ax.pie(
        values,
        labels=None,                      # 外圈标签改为手动 annotate
        autopct=safe_autopct(values),
        startangle=90,
        pctdistance=0.62,
        wedgeprops={"edgecolor": "white", "linewidth": 1},
        textprops={"fontsize": 11},
    )

    # 调整饼图内部的百分比文字
    for t in autotexts:
        t.set_fontsize(10)

    # 计算每个扇区的中心角，并按左右两侧分开
    right_items = []
    left_items = []

    for wedge, label in zip(wedges, labels):
        ang = (wedge.theta2 + wedge.theta1) / 2.0
        ang_rad = math.radians(ang)
        x = math.cos(ang_rad)
        y = math.sin(ang_rad)

        item = {
            "label": label,
            "x": x,
            "y": y,
            "ang": ang,
        }

        if x >= 0:
            right_items.append(item)
        else:
            left_items.append(item)

    # 按 y 从上到下排序，防止文字交叉
    right_items = sorted(right_items, key=lambda d: d["y"], reverse=True)
    left_items = sorted(left_items, key=lambda d: d["y"], reverse=True)

    def assign_text_positions(items, x_text):
        n = len(items)
        if n == 0:
            return []

        # 文本在外圈的纵向排布范围
        y_top = 1.18
        y_bottom = -1.18

        if n == 1:
            target_ys = [items[0]["y"] * 1.15]
        else:
            step = (y_top - y_bottom) / (n - 1)
            target_ys = [y_top - i * step for i in range(n)]

        results = []
        for item, y_text in zip(items, target_ys):
            results.append(
                {
                    "label": item["label"],
                    "xy": (item["x"] * 1.0, item["y"] * 1.0),   # 引导线起点
                    "xytext": (x_text, y_text),                # 文字位置
                    "ha": "left" if x_text > 0 else "right",
                }
            )
        return results

    right_ann = assign_text_positions(right_items, x_text=1.28)
    left_ann = assign_text_positions(left_items, x_text=-1.28)

    for ann in right_ann + left_ann:
        ax.annotate(
            ann["label"],
            xy=ann["xy"],
            xytext=ann["xytext"],
            ha=ann["ha"],
            va="center",
            fontsize=11,
            arrowprops=dict(
                arrowstyle="-",
                color="black",
                lw=0.8,
                shrinkA=0,
                shrinkB=0,
                connectionstyle="arc3,rad=0.08",
            ),
        )

    ax.set_title("Domain Distribution in Combined Dataset", fontsize=18, pad=20)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def save_bar_from_counts(series: pd.Series, title: str, xlabel: str, ylabel: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x_labels = [str(x) for x in series.index.tolist()]
    y_vals = series.values.tolist()
    ax.bar(x_labels, y_vals)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for i, v in enumerate(y_vals):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def save_hist(values: Iterable[int], bins: int, title: str, xlabel: str, ylabel: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(list(values), bins=bins)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def save_domain_average_bar(df: pd.DataFrame, domain_col: str, value_col: str, title: str, ylabel: str, out_path: str) -> None:
    tmp = df.groupby(domain_col)[value_col].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(tmp.index.tolist(), tmp.values.tolist())
    ax.set_title(title)
    ax.set_xlabel("Domain")
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    for i, v in enumerate(tmp.values.tolist()):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def write_text_report(
    out_path: str,
    df: pd.DataFrame,
    domain_counts: pd.DataFrame,
    overall_summary: pd.DataFrame,
) -> None:
    n_5 = int((df["observation_text_sentence_count"] == 5).sum())
    n_7 = int((df["observation_text_sentence_count"] == 7).sum())

    lines = []
    lines.append("Dataset analysis summary")
    lines.append("========================")
    lines.append(f"Samples: {len(df)}")
    lines.append(f"Domains: {df['domain'].nunique()}")
    lines.append(f"Parent categories: {df['parent_category_name'].nunique()}")
    lines.append(f"Requires image rate: {df['requires_image'].mean():.3f}")
    lines.append("")
    lines.append("Top domains")
    lines.append("-----------")
    for _, row in domain_counts.head(10).iterrows():
        lines.append(f"- {row['domain']}: {int(row['samples'])} ({row['percentage']:.2f}%)")
    lines.append("")
    lines.append("Key findings")
    lines.append("------------")
    lines.append(f"- Observation sentence count: 5-sentence samples = {n_5}, 7-sentence samples = {n_7}.")
    lines.append(
        f"- World model atoms: mean = {df['world_model_atom_count'].mean():.2f}, "
        f"median = {df['world_model_atom_count'].median():.0f}, "
        f"p95 = {df['world_model_atom_count'].quantile(0.95):.0f}, "
        f"max = {df['world_model_atom_count'].max():.0f}."
    )
    lines.append(
        f"- Candidate hypotheses: mean = {df['candidate_hypothesis_count'].mean():.2f}, "
        f"median = {df['candidate_hypothesis_count'].median():.0f}, "
        f"p95 = {df['candidate_hypothesis_count'].quantile(0.95):.0f}, "
        f"max = {df['candidate_hypothesis_count'].max():.0f}."
    )
    lines.append(
        f"- Gold hypotheses total = {int(df['gold_hypothesis_count'].sum())}, "
        f"entity-like = {int(df['gold_entity_hypothesis_count'].sum())}, "
        f"rule-like = {int(df['gold_rule_hypothesis_count'].sum())}, "
        f"other = {int(df['gold_other_hypothesis_count'].sum())}."
    )
    lines.append("")
    lines.append("Overall summary table")
    lines.append("---------------------")
    for _, row in overall_summary.iterrows():
        lines.append(f"- {row['metric']}: {row['value']}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_analysis(input_path: str, output_dir: str) -> None:
    ensure_dir(output_dir)

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            f"Please pass --input explicitly, or place the merged combined dataset at one of:\n"
            + "\n".join(DEFAULT_INPUT_CANDIDATES)
        )

    records = load_jsonl(input_path)
    if not records:
        raise ValueError(f"No records found in {input_path}")

    df = build_analysis_dataframe(records)

    domain_counts = df["domain"].value_counts().rename_axis("domain").reset_index(name="samples")
    domain_counts["percentage"] = domain_counts["samples"] / len(df) * 100

    per_domain_summary = (
        df.groupby("domain")
        .agg(
            samples=("domain", "size"),
            parent_categories=("parent_category_name", "nunique"),
            avg_structured_depth=("structured_depth", "mean"),
            avg_observation_cases=("observation_case_count", "mean"),
            avg_observation_atoms=("observation_atom_count", "mean"),
            avg_observation_sentences=("observation_text_sentence_count", "mean"),
            avg_world_model_atoms=("world_model_atom_count", "mean"),
            median_world_model_atoms=("world_model_atom_count", "median"),
            p95_world_model_atoms=("world_model_atom_count", lambda x: x.quantile(0.95)),
            avg_gold_hypotheses=("gold_hypothesis_count", "mean"),
            avg_candidate_hypotheses=("candidate_hypothesis_count", "mean"),
            median_candidate_hypotheses=("candidate_hypothesis_count", "median"),
            avg_world_model_leaves=("world_model_leaf_count", "mean"),
            avg_shared_property_hypotheses=("shared_property_hypothesis_count", "mean"),
            avg_support_images=("support_image_input_count", "mean"),
            avg_query_images=("query_image_input_count", "mean"),
        )
        .reset_index()
        .sort_values("samples", ascending=False)
    )
    per_domain_summary["sample_pct"] = per_domain_summary["samples"] / len(df) * 100

    overall_summary = pd.DataFrame(
        [
            {"metric": "num_samples", "value": int(len(df))},
            {"metric": "num_domains", "value": int(df["domain"].nunique())},
            {"metric": "num_datasets", "value": int(df["dataset"].nunique())},
            {"metric": "num_parent_categories", "value": int(df["parent_category_name"].nunique())},
            {"metric": "requires_image_rate", "value": float(df["requires_image"].mean())},
            {"metric": "mean_structured_depth", "value": float(df["structured_depth"].mean())},
            {"metric": "median_structured_depth", "value": float(df["structured_depth"].median())},
            {"metric": "mean_observation_sentences", "value": float(df["observation_text_sentence_count"].mean())},
            {"metric": "median_observation_sentences", "value": float(df["observation_text_sentence_count"].median())},
            {"metric": "mean_observation_atoms", "value": float(df["observation_atom_count"].mean())},
            {"metric": "mean_world_model_atoms", "value": float(df["world_model_atom_count"].mean())},
            {"metric": "median_world_model_atoms", "value": float(df["world_model_atom_count"].median())},
            {"metric": "p95_world_model_atoms", "value": float(df["world_model_atom_count"].quantile(0.95))},
            {"metric": "max_world_model_atoms", "value": int(df["world_model_atom_count"].max())},
            {"metric": "mean_candidate_hypotheses", "value": float(df["candidate_hypothesis_count"].mean())},
            {"metric": "median_candidate_hypotheses", "value": float(df["candidate_hypothesis_count"].median())},
            {"metric": "p95_candidate_hypotheses", "value": float(df["candidate_hypothesis_count"].quantile(0.95))},
            {"metric": "max_candidate_hypotheses", "value": int(df["candidate_hypothesis_count"].max())},
            {"metric": "mean_gold_hypotheses", "value": float(df["gold_hypothesis_count"].mean())},
            {"metric": "median_gold_hypotheses", "value": float(df["gold_hypothesis_count"].median())},
            {"metric": "total_gold_entity_hypotheses", "value": int(df["gold_entity_hypothesis_count"].sum())},
            {"metric": "total_gold_rule_hypotheses", "value": int(df["gold_rule_hypothesis_count"].sum())},
            {"metric": "total_gold_other_hypotheses", "value": int(df["gold_other_hypothesis_count"].sum())},
        ]
    )

    top_parent_categories = (
        df.groupby(["domain", "parent_category_name"])
        .size()
        .reset_index(name="samples")
        .sort_values(["samples", "domain", "parent_category_name"], ascending=[False, True, True])
        .head(50)
    )

    dataset_counts = df["dataset"].value_counts().rename_axis("dataset").reset_index(name="samples")
    dataset_counts["percentage"] = dataset_counts["samples"] / len(df) * 100

    save_csv(df, os.path.join(output_dir, "sample_level_analysis.csv"))
    save_csv(domain_counts, os.path.join(output_dir, "domain_counts.csv"))
    save_csv(dataset_counts, os.path.join(output_dir, "dataset_counts.csv"))
    save_csv(per_domain_summary, os.path.join(output_dir, "per_domain_summary.csv"))
    save_csv(overall_summary, os.path.join(output_dir, "overall_summary.csv"))
    save_csv(top_parent_categories, os.path.join(output_dir, "top_parent_categories.csv"))

    save_json(domain_counts.to_dict(orient="records"), os.path.join(output_dir, "domain_counts.json"))
    save_json(dataset_counts.to_dict(orient="records"), os.path.join(output_dir, "dataset_counts.json"))
    save_json(per_domain_summary.to_dict(orient="records"), os.path.join(output_dir, "per_domain_summary.json"))
    save_json(overall_summary.to_dict(orient="records"), os.path.join(output_dir, "overall_summary.json"))

    save_domain_pie(domain_counts, os.path.join(output_dir, "domain_distribution_pie.png"))
    save_bar_from_counts(
        df["structured_depth"].value_counts().sort_index(),
        title="Approximate Structured Ontology Depth",
        xlabel="Structured depth",
        ylabel="Number of samples",
        out_path=os.path.join(output_dir, "structured_depth_distribution.png"),
    )
    save_bar_from_counts(
        df["observation_text_sentence_count"].value_counts().sort_index(),
        title="Observation Sentence Count Distribution",
        xlabel="Observation sentence count",
        ylabel="Number of samples",
        out_path=os.path.join(output_dir, "observation_sentence_distribution.png"),
    )
    save_hist(
        df["world_model_atom_count"].tolist(),
        bins=30,
        title="World Model Atom Count Distribution",
        xlabel="World model atom count",
        ylabel="Number of samples",
        out_path=os.path.join(output_dir, "world_model_atom_distribution.png"),
    )
    save_bar_from_counts(
        df["gold_hypothesis_count"].value_counts().sort_index(),
        title="Gold Hypothesis Count Distribution",
        xlabel="Gold hypothesis count",
        ylabel="Number of samples",
        out_path=os.path.join(output_dir, "gold_hypothesis_distribution.png"),
    )
    save_hist(
        df["candidate_hypothesis_count"].tolist(),
        bins=30,
        title="Candidate Hypothesis Count Distribution",
        xlabel="Candidate hypothesis count",
        ylabel="Number of samples",
        out_path=os.path.join(output_dir, "candidate_hypothesis_distribution.png"),
    )
    save_domain_average_bar(
        df,
        domain_col="domain",
        value_col="world_model_atom_count",
        title="Average World Model Atoms by Domain",
        ylabel="Average world model atoms",
        out_path=os.path.join(output_dir, "avg_world_model_atoms_by_domain.png"),
    )

    write_text_report(
        os.path.join(output_dir, "analysis_report.txt"),
        df=df,
        domain_counts=domain_counts,
        overall_summary=overall_summary,
    )

    print("[DONE] Analysis finished.")
    print(f"Input:  {input_path}")
    print(f"Output: {output_dir}")
    print(f"Samples: {len(df)}")
    print(f"Domains: {df['domain'].nunique()}")
    print("Generated files:")
    for name in sorted(os.listdir(output_dir)):
        print(f"  - {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze merged combined_hypothesis_tasks dataset.")
    parser.add_argument(
        "--input",
        type=str,
        default=find_default_input(),
        help="Path to combined_hypothesis_tasks.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for analysis outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_analysis(args.input, args.output_dir)


if __name__ == "__main__":
    main()
