#!/usr/bin/env python3
"""Unit tests for the MATI evaluation toolkit (standard library only).

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import mati_eval as M  # noqa: E402
from evaluate import evaluate, write_breakdown_csv  # noqa: E402


def make_episode(sid: str = "toy::erlou::g::epi::0", domain: str = "toy"):
    """Two support entities (Ann, Bob), one query entity (Cid); 8 candidates.

    A Ann is leaf1.   (HA, gold)        E All G are red.          (RI, gold)
    B Ann is leaf2.   (HA)              F Members of G tend to have wings.  (RI, gold)
    C Bob is leaf1.   (HA, gold)        G Cid is leaf1.           (TR, gold)
    D Bob is leaf2.   (HA)              H Cid is leaf2.           (TR)
    """
    hyps = ["Ann is leaf1.", "Ann is leaf2.", "Bob is leaf1.", "Bob is leaf2.", "All G are red.",
            "Members of G tend to have wings.", "Cid is leaf1.", "Cid is leaf2."]
    labels = "ABCDEFGH"
    record = {
        "sample_id": sid + "::combined", "episode_id": sid, "source_domain": domain,
        "world_model_structured": {"root_category_name": "thing", "parent_category_name": "G", "local_group_name": "G",
                                   "anchor_visual_clue": None, "leaves": [{"leaf_name": "leaf1"}, {"leaf_name": "leaf2"}]},
        "support_cases": [
            {"case_index": 0, "entity_name": "Ann", "visible_text_facts": ["Ann belongs to G.", "Ann is red."],
             "image": {"image_path": "image/toy_000001_leaf1_secret.jpg", "bbox": [1.0, 2.0, 3.0, 4.0]}},
            {"case_index": 1, "entity_name": "Bob", "visible_text_facts": ["Bob belongs to G.", "Bob is red."],
             "image": {"image_path": "image/toy_000002_leaf1_secret.jpg", "bbox": None}}],
        "query_cases": [
            {"case_index": 0, "entity_name": "Cid", "visible_text_facts": ["Cid belongs to G."],
             "image": {"image_path": "image/toy_000003_leaf1_secret.jpg", "bbox": None}}],
        "candidate_hypotheses": [{"index": i, "option_label": labels[i], "hypothesis": h} for i, h in enumerate(hyps)],
    }
    label = {"sample_id": record["sample_id"], "episode_id": sid, "gold_indices": [0, 2, 4, 5, 6],
             "gold_option_labels": ["A", "C", "E", "F", "G"], "num_gold": 5, "candidate_count": 8}
    return record, label


class MetricTests(unittest.TestCase):
    def test_f1_rand_equal_one_scores_zero(self):
        # K = g = C: every candidate is gold and all are selected -> F1 = 1, F1_rand = 1, nF1 = 0 (Eq. 9)
        u = M.score_unit(3, {0, 1, 2}, {0, 1, 2})
        self.assertEqual(u["f1"], 1)
        self.assertEqual(u["f1_rand"], 1)
        self.assertEqual(u["nf1"], 0)
        self.assertTrue(u["f1_rand_is_1"])

    def test_ri_unit_all_gold_all_selected_through_episode(self):
        record, label = make_episode()
        sc = M.score_episode(record, label, [4, 5])  # both RI candidates, both gold
        ri = sc["stage"]["rule_induction"]
        self.assertEqual((ri["C"], ri["g"], ri["K"], ri["TP"]), (2, 2, 2, 2))
        self.assertEqual(ri["nf1"], 0)

    def test_empty_prediction(self):
        u = M.score_unit(8, set(), {0, 2})
        self.assertEqual((u["f1"], u["f1_rand"], u["nf1"], u["em"]), (0, 0, 0, 0))

    def test_all_correct(self):
        record, label = make_episode()
        sc = M.score_episode(record, label, [0, 2, 4, 5, 6])
        ep = sc["episode"]
        self.assertEqual(ep["f1"], 1)
        self.assertEqual(ep["em"], 1)
        self.assertEqual(ep["f1_rand"], Fraction(2 * 5 * 5, 8 * 10))
        self.assertEqual(ep["nf1"], 1)
        self.assertEqual(sc["stage"]["support_abduction"]["nf1"], 1)
        self.assertEqual(sc["stage"]["query_transfer"]["nf1"], 1)
        self.assertEqual(sc["stage"]["rule_induction"]["nf1"], 0)  # RI unit has K = g = C = 2

    def test_random_level_selection_scores_zero(self):
        # K = 1, g = 2, C = 2: F1 = 2/3 = F1_rand -> nF1 = 0
        u = M.score_unit(2, {0}, {0, 1})
        self.assertEqual(u["f1"], Fraction(2, 3))
        self.assertEqual(u["nf1"], 0)

    def test_stage_rule(self):
        record, _ = make_episode()
        self.assertEqual([M.candidate_stages(record)[i] for i in range(8)],
                         ["support_abduction"] * 4 + ["rule_induction"] * 2 + ["query_transfer"] * 2)


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.record, _ = make_episode()

    def parse(self, text):
        return M.parse_prediction(text, self.record)

    def test_grouped_json_is_union_of_lists(self):
        out = self.parse('{"support_abduction": ["A"], "rule_induction": ["E"], "query_transfer": ["G"], '
                         '"selected_option_labels": ["C"]}')
        self.assertEqual(out, {"selected_indices": [0, 2, 4, 6], "parsed": True})

    def test_code_fence_and_think_block(self):
        out = self.parse('<think>maybe B</think>\n```json\n{"selected_option_labels": ["A", "e"]}\n```')
        self.assertEqual(out, {"selected_indices": [0, 4], "parsed": True})

    def test_hypothesis_text_and_index(self):
        out = self.parse('{"selected_hypotheses": ["bob  is LEAF1."], "selected_indices": [6]}')
        self.assertEqual(out["selected_indices"], [2, 6])

    def test_labels_outside_candidate_set_are_dropped(self):
        # unknown labels and out-of-range indices are ignored, as in the paper runs
        self.assertEqual(self.parse('{"selected_option_labels": ["A", "Z", "QQ"]}')["selected_indices"], [0])
        self.assertEqual(self.parse('{"selected_indices": [1, 99]}')["selected_indices"], [1])

    def test_only_invalid_items_give_empty_selection_without_fallback(self):
        # a valid but useless JSON answer: the raw-text fallback is not used because something was selected
        # (index 99) before filtering; the result is an empty selection that still counts as parsed
        out = self.parse('{"selected_indices": [99]}')
        self.assertEqual(out, {"selected_indices": [], "parsed": True})
        out = self.parse('{"selected_option_labels": ["Z"]}')
        self.assertEqual(out, {"selected_indices": [], "parsed": True})

    def test_unparseable_output_counts_as_parse_failure(self):
        out = self.parse("I would pick A and G.")
        self.assertFalse(out["parsed"])
        self.assertEqual(out["selected_indices"], [0, 6])  # raw-text label fallback of the paper runner
        out = self.parse("no idea")
        self.assertEqual(out, {"selected_indices": [], "parsed": False})
        self.assertEqual(self.parse(""), {"selected_indices": [], "parsed": False})

    def test_structured_and_pred_indices_inputs(self):
        self.assertEqual(M.prediction_indices({"selected_option_labels": ["A", "G"]}, self.record)["selected_indices"],
                         [0, 6])
        self.assertEqual(M.prediction_indices({"prediction": {"query_transfer": ["H"]}}, self.record)["selected_indices"],
                         [7])
        self.assertEqual(M.prediction_indices({"pred_indices": [5, 42]}, self.record)["selected_indices"], [5])
        self.assertEqual(M.prediction_indices(None, self.record),
                         {"selected_indices": [], "parsed": False, "source": "missing"})


class PromptTests(unittest.TestCase):
    def test_prompt_has_no_file_names_and_keeps_image_order(self):
        record, _ = make_episode()
        prompt = M.build_prompt(record)
        self.assertNotIn(".jpg", prompt)
        self.assertNotIn("secret", prompt)
        self.assertIn("- Image 1: role=support, case_index=0, entity=Ann, bbox=[1.0, 2.0, 3.0, 4.0]", prompt)
        self.assertIn("- Image 3: role=query, case_index=0, entity=Cid, bbox=None", prompt)
        self.assertTrue(prompt.rstrip().endswith("Return JSON only."))


class EndToEndTests(unittest.TestCase):
    """evaluate.py on a three-episode toy dataset."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        eps = [make_episode(f"toy::erlou::g{i}::epi::0") for i in range(3)]
        self.inputs, self.labels = d / "inputs.jsonl", d / "labels.jsonl"
        self.inputs.write_text("".join(json.dumps(r) + "\n" for r, _ in eps), encoding="utf-8")
        self.labels.write_text("".join(json.dumps(l) + "\n" for _, l in eps), encoding="utf-8")
        self.ids = [r["sample_id"] for r, _ in eps]
        self.dir = d

    def tearDown(self):
        self.tmp.cleanup()

    def run_eval(self, preds):
        p = self.dir / "pred.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in preds), encoding="utf-8")
        return evaluate(self.inputs, self.labels, p, "toy", self.dir / "per_episode.jsonl")

    def test_missing_prediction_and_parse_failure(self):
        s = self.run_eval([
            {"sample_id": self.ids[0], "raw_response": '{"selected_option_labels": ["A","C","E","F","G"]}'},
            {"sample_id": self.ids[1], "raw_response": "cannot answer"},
            # ids[2] missing
        ])
        self.assertEqual(s["records"], 3)
        self.assertEqual(s["missing_predictions"], 1)
        self.assertAlmostEqual(s["metrics"]["Parse"], 1 / 3)
        self.assertAlmostEqual(s["metrics"]["rF1"], 1 / 3)  # 1, 0, 0
        self.assertAlmostEqual(s["metrics"]["EM"], 1 / 3)
        self.assertEqual(s["percent_4dp"]["rF1"], "33.3333")
        self.assertEqual(s["percent_1dp"]["EM"], "33.3")
        rows = [json.loads(l) for l in (self.dir / "per_episode.jsonl").read_text().splitlines()]
        self.assertEqual([r["source"] for r in rows], ["raw_response", "raw_response", "missing"])
        self.assertEqual([r["parsed"] for r in rows], [True, False, False])
        self.assertEqual(rows[0]["erlou_id"], "toy::erlou::g0")

    def test_unknown_and_duplicate_ids(self):
        s = self.run_eval([{"sample_id": "not-in-dataset", "selected_option_labels": ["A"]}])
        self.assertEqual(s["unknown_prediction_ids"], 1)
        self.assertEqual(s["missing_predictions"], 3)
        with self.assertRaises(ValueError):
            self.run_eval([{"sample_id": self.ids[0], "pred_indices": [0]},
                           {"sample_id": self.ids[0], "pred_indices": [0]}])

    def test_f1_rand_one_units_are_counted(self):
        s = self.run_eval([{"sample_id": i, "selected_option_labels": ["E", "F"]} for i in self.ids])
        self.assertEqual(s["units_with_f1_rand_1"]["RI"], 3)
        self.assertEqual(s["metrics"]["nRI"], 0.0)
        self.assertEqual(s["metrics"]["rRI"], 1.0)


class BreakdownTests(unittest.TestCase):
    """--by domain / --by difficulty."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        spec = [("toy::erlou::a::epi::0", "dom1", "hard"), ("toy::erlou::b::epi::0", "dom2", "easy"),
                ("toy::erlou::c::epi::0", "dom1", "easy"), ("toy::erlou::d::epi::0", "dom2", "medium")]
        eps = []
        for sid, dom, diff in spec:
            r, l = make_episode(sid, dom)
            l["difficulty"] = diff
            eps.append((r, l))
        self.inputs, self.labels = d / "inputs.jsonl", d / "labels.jsonl"
        self.inputs.write_text("".join(json.dumps(r) + "\n" for r, _ in eps), encoding="utf-8")
        self.labels.write_text("".join(json.dumps(l) + "\n" for _, l in eps), encoding="utf-8")
        self.ids = [r["sample_id"] for r, _ in eps]
        self.dir = d
        # episodes 0 and 1 fully correct, 2 empty, 3 unparseable
        self.preds = [{"sample_id": self.ids[0], "selected_option_labels": ["A", "C", "E", "F", "G"]},
                      {"sample_id": self.ids[1], "selected_option_labels": ["A", "C", "E", "F", "G"]},
                      {"sample_id": self.ids[2], "selected_option_labels": []},
                      {"sample_id": self.ids[3], "raw_response": "no idea"}]

    def tearDown(self):
        self.tmp.cleanup()

    def run_eval(self, by, labels=None):
        p = self.dir / "pred.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in self.preds), encoding="utf-8")
        return evaluate(self.inputs, labels or self.labels, p, "toy", None, by)

    def test_no_breakdown_by_default(self):
        s = self.run_eval([])
        self.assertNotIn("by_domain", s)
        self.assertNotIn("by_difficulty", s)

    def test_by_domain(self):
        s = self.run_eval(["domain"])
        self.assertEqual(list(s["by_domain"]), ["dom1", "dom2"])  # order of first appearance
        self.assertEqual(s["by_domain"]["dom1"]["records"], 2)
        self.assertEqual(s["by_domain"]["dom1"]["percent_4dp"]["rF1"], "50.0000")
        self.assertEqual(s["by_domain"]["dom2"]["percent_4dp"]["EM"], "50.0000")
        self.assertEqual(s["by_domain"]["dom2"]["percent_1dp"]["Parse"], "50.0")
        self.assertEqual(s["percent_4dp"]["rF1"], "50.0000")

    def test_by_difficulty_order_and_values(self):
        s = self.run_eval(["difficulty", "domain", "difficulty"])
        self.assertEqual(list(s["by_difficulty"]), ["easy", "medium", "hard"])
        self.assertEqual(s["by_difficulty"]["easy"]["records"], 2)
        self.assertEqual(s["by_difficulty"]["easy"]["percent_4dp"]["rF1"], "50.0000")
        self.assertEqual(s["by_difficulty"]["medium"]["percent_4dp"]["rF1"], "0.0000")
        self.assertEqual(s["by_difficulty"]["hard"]["percent_4dp"]["nF1"], "100.0000")
        # group sizes add up and the record-weighted mean equals the overall value
        total = sum(b["records"] * b["metrics"]["rF1"] for b in s["by_difficulty"].values())
        self.assertAlmostEqual(total / s["records"], s["metrics"]["rF1"])

    def test_missing_difficulty_field_is_an_error(self):
        bad = self.dir / "labels_nodiff.jsonl"
        rows = [json.loads(x) for x in self.labels.read_text(encoding="utf-8").splitlines()]
        del rows[2]["difficulty"]
        bad.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_eval(["difficulty"], bad)
        self.run_eval(["domain"], bad)  # domain breakdown does not need it

    def test_unknown_breakdown(self):
        with self.assertRaises(ValueError):
            self.run_eval(["model_size"])

    def test_breakdown_csv(self):
        s = self.run_eval(["domain", "difficulty"])
        out = self.dir / "breakdown.csv"
        write_breakdown_csv(out, s)
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0].split(",")[:5], ["model", "breakdown", "group", "records", "rF1"])
        self.assertEqual(len(lines), 1 + 2 + 3)
        self.assertTrue(lines[1].startswith("toy,domain,dom1,2,50.0000"))


class RoundingTests(unittest.TestCase):
    def test_half_up_from_exact_value(self):
        self.assertEqual(M.pct(Fraction(5295, 10000), 1), "53.0")   # exact 52.95
        self.assertEqual(M.pct(Fraction(5295, 10000), 4), "52.9500")
        self.assertEqual(M.pct(Fraction(1, 3), 4), "33.3333")


if __name__ == "__main__":
    unittest.main()
