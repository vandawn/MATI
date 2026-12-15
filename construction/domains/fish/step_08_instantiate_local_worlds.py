from __future__ import annotations

import argparse
from pathlib import Path

from common_utils import ensure_dir, iter_jsonl, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--name-pool-file", default="")
    parser.add_argument("--background-members-per-episode", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260417)
    args = parser.parse_args()

    eps = list(iter_jsonl(Path(args.episodes_dir) / "episodes.jsonl"))
    out = ensure_dir(args.output_dir)

    counter = 1
    instantiated = []
    for ep in eps:
        ep = dict(ep)
        support, query = [], []
        obs_parts = []
        for case in ep["support_cases"]:
            ent = f"Entity{counter:04d}"
            counter += 1
            c = dict(case)
            c["entity_name"] = ent
            c["visible_text_facts_named"] = [x.replace("This item", ent) for x in c["visible_text_facts"]]
            obs_parts.extend(c["visible_text_facts_named"])
            support.append(c)
        for case in ep["query_cases"]:
            ent = f"Entity{counter:04d}"
            counter += 1
            c = dict(case)
            c["entity_name"] = ent
            c["visible_text_facts_named"] = [x.replace("This item", ent) for x in c["visible_text_facts"]]
            obs_parts.extend(c["visible_text_facts_named"])
            query.append(c)
        ep["support_cases"] = support
        ep["query_cases"] = query
        ep["observation_text"] = " ".join(obs_parts)
        ep["observation_structured"] = {"support_cases": support, "query_cases": query}
        instantiated.append(ep)

    write_jsonl(instantiated, out / "instantiated_episodes.jsonl")
    summary = {"num_instantiated_episodes": int(len(instantiated))}
    write_json(summary, out / "step08_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
