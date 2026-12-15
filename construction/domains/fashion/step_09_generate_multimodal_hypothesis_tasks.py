from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from common_utils import iter_jsonl, make_rng, write_csv, write_json, write_jsonl


def make_entity_leaf_candidates(entity_names, leaves):
    out = []
    for ent in entity_names:
        for leaf in leaves:
            out.append(f"{ent} is a {leaf}.")
    return out


def _normalize_image_attr_name(x: str) -> str:
    return str(x).replace("_", " ").replace("-", "-").strip()


def _valid_image_path(x: Any) -> bool:
    s = str(x).strip()
    return bool(s) and s.lower() not in {"nan", "none", "null"}


def _case_text_facts(case: dict) -> list[str]:
    return (
        case.get("visible_text_facts_named")
        or case.get("visible_text_facts_instantiated")
        or case.get("visible_text_facts")
        or []
    )


def _extract_case_image_input(case: dict) -> dict:
    return {
        "entity_name": case.get("entity_name"),
        "item_id": case.get("item_id"),
        "image_path": case.get("image_path"),
        "bbox": case.get("bbox"),
        "image_revealed_attributes": [
            _normalize_image_attr_name(a)
            for a in case.get("hidden_visual_clue_attributes", case.get("image_revealed_attributes", []))
        ],
        "gold_leaf": case.get("gold_leaf"),
        "gold_parent": case.get("gold_parent"),
    }


def _structured_case(case: dict) -> dict:
    img = _extract_case_image_input(case)
    return {
        "entity_name": case.get("entity_name"),
        "item_id": case.get("item_id"),
        "text_facts": _case_text_facts(case),
        "image_path": case.get("image_path"),
        "bbox": case.get("bbox"),
        "image_revealed_attributes": img["image_revealed_attributes"],
        "gold_leaf": case.get("gold_leaf"),
        "gold_parent": case.get("gold_parent"),
        "target_leaf_hypothesis": f"{case.get('entity_name')} is a {case.get('gold_leaf')}.",
    }


def _canonical_observation_structured(ep: dict, support_cases: list[dict], query_cases: list[dict]) -> dict:
    """Return non-empty fish-style observation_structured.

    New step08 writes observation_structured as a dict. Older fashion runs wrote
    observations_structured as a flat list, and step09 accidentally looked for
    the singular name, producing [] in final task files. This function handles
    both schemas and falls back to rebuilding the structure from cases.
    """
    obs = ep.get("observation_structured")
    if isinstance(obs, dict) and (obs.get("support_cases") or obs.get("query_cases")):
        return {
            "support_cases": obs.get("support_cases", []),
            "query_cases": obs.get("query_cases", []),
        }

    legacy = ep.get("observations_structured")
    if isinstance(legacy, list) and legacy:
        support_entities = {x.get("entity_name") for x in support_cases}
        query_entities = {x.get("entity_name") for x in query_cases}
        support_rows, query_rows = [], []
        for row in legacy:
            ent = row.get("entity_name")
            if ent in support_entities:
                support_rows.append(row)
            elif ent in query_entities:
                query_rows.append(row)
        if support_rows or query_rows:
            return {"support_cases": support_rows, "query_cases": query_rows}

    return {
        "support_cases": [_structured_case(c) for c in support_cases],
        "query_cases": [_structured_case(c) for c in query_cases],
    }


def _observation_text(ep: dict, support_cases: list[dict], query_cases: list[dict]) -> str:
    text = ep.get("observation_text") or ep.get("observations_text_instantiated")
    if text:
        return text
    parts = []
    for case in support_cases + query_cases:
        parts.extend(_case_text_facts(case))
    return " ".join(parts)


def _world_model_text(ep: dict) -> str:
    return ep.get("world_model_text_instantiated") or ep.get("world_model_text", "")


def _flatten_obs_rows(obs: dict | list) -> list[dict]:
    if isinstance(obs, dict):
        return list(obs.get("support_cases", [])) + list(obs.get("query_cases", []))
    if isinstance(obs, list):
        return obs
    return []


def _fallback_from_observation_structured(obs_rows: list[dict], support_entities: list[str], query_entities: list[str]):
    support_out = []
    query_out = []

    for row in obs_rows or []:
        ent = row.get("entity_name")
        rec = {
            "entity_name": ent,
            "item_id": row.get("item_id"),
            "image_path": row.get("image_path"),
            "bbox": row.get("bbox"),
            "image_revealed_attributes": [
                _normalize_image_attr_name(a)
                for a in row.get("image_revealed_attributes", [])
            ],
            "gold_leaf": row.get("gold_leaf"),
            "gold_parent": row.get("gold_parent"),
        }
        if ent in support_entities:
            support_out.append(rec)
        elif ent in query_entities:
            query_out.append(rec)

    return support_out, query_out


def _has_any_real_image_inputs(image_inputs: list[dict]) -> bool:
    return any(_valid_image_path(x.get("image_path")) for x in image_inputs)


def _text_only_copy(rec: dict) -> dict:
    r = dict(rec)
    r["support_image_inputs"] = []
    r["query_image_inputs"] = []
    r["requires_image"] = False
    return r


def _write_with_aliases(rows: list[dict], canonical_path: Path, legacy_path: Path | None = None) -> None:
    write_jsonl(rows, canonical_path)
    if legacy_path is not None and legacy_path != canonical_path:
        write_jsonl(rows, legacy_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instantiated-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shuffle-hypotheses", action="store_true")
    parser.add_argument("--export-text-only-ablation", action="store_true")
    parser.add_argument("--seed", type=int, default=20260403)
    args = parser.parse_args()

    inp = Path(args.instantiated_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = make_rng(args.seed)

    rows = list(iter_jsonl(inp / "instantiated_episodes.jsonl"))

    stage_a = []
    stage_b = []
    stage_c = []
    combined = []

    for ep in rows:
        parent_name = ep["world_model_structured"]["parent_category_name"]
        leaves = [x["leaf_name"] for x in ep["world_model_structured"]["leaves"]]
        shared = ep.get("gold_stage_b", {}).get("induced_shared_properties", [])
        shared_hyps = [f"All {parent_name} are {sp}." for sp in shared]

        support_cases = ep.get("support_cases_instantiated", ep.get("support_cases", []))
        query_cases = ep.get("query_cases_instantiated", ep.get("query_cases", []))

        support_entities = [x.get("entity_name") for x in support_cases if x.get("entity_name")]
        query_entities = [x.get("entity_name") for x in query_cases if x.get("entity_name")]
        all_entities = support_entities + query_entities

        obs_text = _observation_text(ep, support_cases, query_cases)
        obs_struct = _canonical_observation_structured(ep, support_cases, query_cases)
        obs_rows = _flatten_obs_rows(obs_struct)
        wm_text = _world_model_text(ep)

        support_image_inputs = [_extract_case_image_input(c) for c in support_cases]
        query_image_inputs = [_extract_case_image_input(c) for c in query_cases]

        if (not _has_any_real_image_inputs(support_image_inputs) or not _has_any_real_image_inputs(query_image_inputs)) and obs_rows:
            fb_support, fb_query = _fallback_from_observation_structured(obs_rows, support_entities, query_entities)
            if not _has_any_real_image_inputs(support_image_inputs):
                support_image_inputs = fb_support
            if not _has_any_real_image_inputs(query_image_inputs):
                query_image_inputs = fb_query

        requires_image_combined = _has_any_real_image_inputs(support_image_inputs) or _has_any_real_image_inputs(query_image_inputs)

        # ---------- Stage A ----------
        for case in support_cases:
            entity_name = case["entity_name"]
            cands = [f"{entity_name} is a {leaf}." for leaf in leaves]
            gold = [f"{entity_name} is a {case['gold_leaf']}."]
            if args.shuffle_hypotheses:
                rng.shuffle(cands)

            img_input = _extract_case_image_input(case)
            requires_image_a = _valid_image_path(img_input.get("image_path"))
            case_struct = {"support_cases": [_structured_case(case)], "query_cases": []}

            stage_a.append({
                "sample_id": f"{ep['episode_id']}::{entity_name}::stage_a",
                "episode_id": ep["episode_id"],
                "stage": "A",
                "parent_category_name": parent_name,
                "world_model_text": wm_text,
                "world_model_structured": ep["world_model_structured"],
                "observation_text": " ".join(_case_text_facts(case)),
                "observation_structured": case_struct,
                "support_image_inputs": [img_input] if requires_image_a else [],
                "query_image_inputs": [],
                "requires_image": requires_image_a,
                "candidate_hypotheses": cands,
                "gold_hypotheses": gold,
                "gold_indices": [cands.index(gold[0])],
            })

        # ---------- Stage B ----------
        if shared_hyps:
            shared_candidates = list(dict.fromkeys(shared_hyps))
            distractors = [f"All {parent_name} are {leaf}." for leaf in leaves[: min(3, len(leaves))]]
            cands = list(dict.fromkeys(shared_candidates + distractors))
            if args.shuffle_hypotheses:
                rng.shuffle(cands)

            requires_image_b = _has_any_real_image_inputs(support_image_inputs)

            stage_b.append({
                "sample_id": f"{ep['episode_id']}::stage_b",
                "episode_id": ep["episode_id"],
                "stage": "B",
                "parent_category_name": parent_name,
                "world_model_text": wm_text,
                "world_model_structured": ep["world_model_structured"],
                "observation_text": obs_text,
                "observation_structured": obs_struct,
                "support_image_inputs": support_image_inputs,
                "query_image_inputs": [],
                "requires_image": requires_image_b,
                "candidate_hypotheses": cands,
                "gold_hypotheses": shared_hyps,
                "gold_indices": [cands.index(x) for x in shared_hyps],
            })

        # ---------- Stage C ----------
        for case in query_cases:
            entity_name = case["entity_name"]
            cands = [f"{entity_name} is a {leaf}." for leaf in leaves]
            gold = [f"{entity_name} is a {case['gold_leaf']}."]
            if args.shuffle_hypotheses:
                rng.shuffle(cands)

            q_img = _extract_case_image_input(case)
            requires_image_c = _has_any_real_image_inputs(support_image_inputs) or _valid_image_path(q_img.get("image_path"))

            stage_c.append({
                "sample_id": f"{ep['episode_id']}::{entity_name}::stage_c",
                "episode_id": ep["episode_id"],
                "stage": "C",
                "parent_category_name": parent_name,
                "world_model_text": wm_text,
                "world_model_structured": ep["world_model_structured"],
                "observation_text": obs_text,
                "observation_structured": obs_struct,
                "support_image_inputs": support_image_inputs,
                "query_image_inputs": [q_img] if _valid_image_path(q_img.get("image_path")) else [],
                "requires_image": requires_image_c,
                "candidate_hypotheses": cands,
                "gold_hypotheses": gold,
                "gold_indices": [cands.index(gold[0])],
            })

        # ---------- Combined ----------
        instance_candidates = make_entity_leaf_candidates(all_entities, leaves)
        cands = list(dict.fromkeys(instance_candidates + shared_hyps))

        gold = [f"{c['entity_name']} is a {c['gold_leaf']}." for c in support_cases]
        gold.extend(shared_hyps)
        gold.extend([f"{c['entity_name']} is a {c['gold_leaf']}." for c in query_cases])
        gold = list(dict.fromkeys(gold))

        if args.shuffle_hypotheses:
            rng.shuffle(cands)

        combined.append({
            "sample_id": f"{ep['episode_id']}::combined",
            "episode_id": ep["episode_id"],
            "stage": "combined",
            "parent_category_name": parent_name,
            "world_model_text": wm_text,
            "world_model_structured": ep["world_model_structured"],
            "observation_text": obs_text,
            "observation_structured": obs_struct,
            "support_image_inputs": support_image_inputs,
            "query_image_inputs": query_image_inputs,
            "requires_image": requires_image_combined,
            "candidate_hypotheses": cands,
            "gold_hypotheses": gold,
            "gold_indices": [cands.index(x) for x in gold],
        })

    # Canonical fish-style names.
    _write_with_aliases(stage_a, out / "stage_a_hypothesis_tasks.jsonl", out / "stage_a_samples.jsonl")
    _write_with_aliases(stage_b, out / "stage_b_hypothesis_tasks.jsonl", out / "stage_b_samples.jsonl")
    _write_with_aliases(stage_c, out / "stage_c_hypothesis_tasks.jsonl", out / "stage_c_samples.jsonl")
    write_jsonl(combined, out / "combined_hypothesis_tasks.jsonl")

    if args.export_text_only_ablation:
        _write_with_aliases([_text_only_copy(x) for x in stage_a], out / "stage_a_hypothesis_tasks_text_only.jsonl", out / "stage_a_samples_text_only.jsonl")
        _write_with_aliases([_text_only_copy(x) for x in stage_b], out / "stage_b_hypothesis_tasks_text_only.jsonl", out / "stage_b_samples_text_only.jsonl")
        _write_with_aliases([_text_only_copy(x) for x in stage_c], out / "stage_c_hypothesis_tasks_text_only.jsonl", out / "stage_c_samples_text_only.jsonl")
        write_jsonl([_text_only_copy(x) for x in combined], out / "combined_hypothesis_tasks_text_only.jsonl")

    summary_rows = [
        {"split": "stage_a", "num_samples": len(stage_a)},
        {"split": "stage_b", "num_samples": len(stage_b)},
        {"split": "stage_c", "num_samples": len(stage_c)},
        {"split": "combined", "num_samples": len(combined)},
    ]
    write_csv(pd.DataFrame(summary_rows), out / "hypothesis_task_summary.csv")

    summary = {
        "num_stage_a": len(stage_a),
        "num_stage_b": len(stage_b),
        "num_stage_c": len(stage_c),
        "num_combined": len(combined),
    }
    write_json(summary, out / "step09_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
