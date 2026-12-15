#!/usr/bin/env python3
"""Tests for scripts/validate_audit.py on synthetic files (standard library only)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_audit import validate  # noqa: E402


class AuditValidatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        comb = d / "data" / "MATI-Full" / "combined"
        comb.mkdir(parents=True)
        self.eids = [f"toy::erlou::g{i}::epi::0" for i in range(250)]
        comb.joinpath("model_inputs.jsonl").write_text(
            "".join(json.dumps({"episode_id": e, "sample_id": e + "::combined"}) + "\n" for e in self.eids),
            encoding="utf-8")
        self.data = d / "data"
        self.dir = d

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows, name="audit.jsonl"):
        p = self.dir / name
        if name.endswith(".csv"):
            with p.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        else:
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return p

    def good_rows(self, n=200, raters=("A1", "A2")):
        return [{"episode_id": e, "annotator": a, "valid": True} for e in self.eids[:n] for a in raters]

    def test_valid_file_passes(self):
        res = validate([self.write(self.good_rows())], self.data)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["episodes"], 200)

    def test_sample_ids_and_csv_accepted(self):
        rows = [{"sample_id": e + "::combined", "rater_id": a, "label": "ok"} for e in self.eids[:200] for a in ("1", "2")]
        self.assertTrue(validate([self.write(rows, "audit.csv")], self.data)["ok"])

    def test_unknown_id(self):
        rows = self.good_rows()
        rows[0]["episode_id"] = "not::an::episode"
        res = validate([self.write(rows)], self.data)
        self.assertFalse(res["checks"]["ids"])

    def test_wrong_episode_count(self):
        res = validate([self.write(self.good_rows(n=199))], self.data)
        self.assertFalse(res["checks"]["count"])
        rows = self.good_rows()[:-1]  # last episode annotated by one rater only
        self.assertFalse(validate([self.write(rows)], self.data)["checks"]["count"])

    def test_wrong_annotator_count(self):
        res = validate([self.write(self.good_rows(raters=("A1", "A2", "A3")))], self.data)
        self.assertFalse(res["checks"]["raters"])
        self.assertTrue(res["checks"]["count"])

    def test_names_and_emails_fail_anonymity(self):
        res = validate([self.write(self.good_rows(raters=("Alice", "A2")))], self.data)
        self.assertFalse(res["checks"]["anonymity"])
        rows = self.good_rows()
        rows[3]["note"] = "contact me at someone@example.org"
        self.assertFalse(validate([self.write(rows)], self.data)["checks"]["anonymity"])
        rows = [dict(r, email="x") for r in self.good_rows()]
        self.assertFalse(validate([self.write(rows)], self.data)["checks"]["anonymity"])
        rows = self.good_rows()
        rows[5]["note"] = "reviewed by Bob Example"
        self.assertFalse(validate([self.write(rows)], self.data, forbid=["bob example"])["checks"]["anonymity"])


if __name__ == "__main__":
    unittest.main()
