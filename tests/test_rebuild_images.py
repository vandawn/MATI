"""Unit tests for scripts/rebuild_images.py (synthetic files only; standard library)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rebuild_images as R  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class RebuildImagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.repo, self.cub, self.fp_a, self.fp_b = t / "repo", t / "cub", t / "fp_train", t / "fp_val"
        self.files = {
            "image/cub_1.jpg": ("CUB-200-2011", "images/001.A/a.jpg", self.cub, b"cub-a"),
            "image/cub_2.jpg": ("CUB-200-2011", "images/002.B/b.jpg", self.cub, b"cub-b"),
            "image/fashion_1.jpg": ("Fashionpedia", "train/x.jpg", self.fp_a, b"fp-x"),
            "image/fashion_2.jpg": ("Fashionpedia", "test/y.jpg", self.fp_b, b"fp-y"),
        }
        rows = []
        for ip, (ds, sp, root, data) in self.files.items():
            (root / sp).parent.mkdir(parents=True, exist_ok=True)
            (root / sp).write_bytes(data)
            rows.append({"image_path": ip, "source_dataset": ds, "source_path": sp, "sha256": sha(data)})
        (self.repo / "data/MATI-1K/combined").mkdir(parents=True)
        self.manifest = self.repo / "data/image_manifest.jsonl"
        self.write_manifest(rows)
        rec = {"sample_id": "s1", "support_cases": [{"image": {"image_path": "image/cub_1.jpg"}}],
               "query_cases": [{"image": {"image_path": "image/fashion_2.jpg"}}]}
        (self.repo / "data/MATI-1K/combined/model_inputs.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        self.out = self.repo / "image"
        self.sources = ["--source", f"cub={self.cub}", "--source", f"fashionpedia={self.fp_a}",
                        "--source", f"Fashionpedia={self.fp_b}"]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_manifest(self, rows) -> None:
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run_script(self, *extra: str) -> tuple:
        report = Path(self.tmp.name) / "report.json"
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = R.run(["--manifest", str(self.manifest), "--out", str(self.out), "--report", str(report),
                        "--jobs", "2", *extra])
        rep = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
        if report.exists():
            report.unlink()
        return rc, rep, err.getvalue()

    def test_copy_all_and_rerun_is_idempotent(self) -> None:
        rc, rep, _ = self.run_script(*self.sources)
        self.assertEqual(rc, 0)
        self.assertEqual(rep["totals"], {"placed": 4})
        for ip, (_, _, _, data) in self.files.items():
            self.assertEqual((self.out / ip.split("/", 1)[1]).read_bytes(), data)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["cub_1.jpg", "cub_2.jpg", "fashion_1.jpg",
                                                                       "fashion_2.jpg"])  # no temporary files left
        mtime = (self.out / "cub_1.jpg").stat().st_mtime_ns
        rc, rep, _ = self.run_script(*self.sources)
        self.assertEqual((rc, rep["totals"]), (0, {"present": 4}))
        self.assertEqual((self.out / "cub_1.jpg").stat().st_mtime_ns, mtime)

    def test_several_folders_for_one_dataset_and_sources_file(self) -> None:
        cfg = Path(self.tmp.name) / "roots.json"
        cfg.write_text(json.dumps({"CUB-200-2011": str(self.cub), "fashionpedia": [str(self.fp_a), str(self.fp_b)]}),
                       encoding="utf-8")
        rc, rep, _ = self.run_script("--sources-file", str(cfg))
        self.assertEqual((rc, rep["totals"]), (0, {"placed": 4}))

    def test_sha256_mismatch_is_rejected_and_nothing_written(self) -> None:
        (self.cub / "images/002.B/b.jpg").write_bytes(b"changed")
        rc, rep, err = self.run_script(*self.sources)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["totals"], {"placed": 3, "sha256_mismatch": 1})
        self.assertFalse((self.out / "cub_2.jpg").exists())
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["cub_1.jpg", "fashion_1.jpg", "fashion_2.jpg"])
        self.assertIn("sha256_mismatch", err)

    def test_missing_file_and_missing_folder(self) -> None:
        (self.fp_b / "test/y.jpg").unlink()
        rc, rep, _ = self.run_script("--source", f"fashionpedia={self.fp_a}", "--source", f"fashionpedia={self.fp_b}")
        self.assertEqual(rc, 1)
        self.assertEqual(rep["by_source_dataset"]["CUB-200-2011"], {"no_source_folder": 2})
        self.assertEqual(rep["by_source_dataset"]["Fashionpedia"], {"placed": 1, "missing": 1})

    def test_check_only_writes_nothing(self) -> None:
        rc, rep, _ = self.run_script(*self.sources, "--check-only")
        self.assertEqual((rc, rep["totals"], rep["mode"]), (0, {"verified": 4}, "check"))
        self.assertFalse(self.out.exists())

    def test_subset_and_only(self) -> None:
        rc, rep, _ = self.run_script(*self.sources, "--subset", "MATI-1K")
        self.assertEqual((rc, rep["selected_images"]), (0, 2))
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["cub_1.jpg", "fashion_2.jpg"])
        rc, rep, _ = self.run_script("--source", f"cub={self.cub}", "--only", "cub")
        self.assertEqual((rc, rep["selected_images"], rep["totals"]), (0, 2, {"present": 1, "placed": 1}))

    def test_existing_different_file_needs_overwrite(self) -> None:
        self.out.mkdir()
        (self.out / "cub_1.jpg").write_bytes(b"other")
        rc, rep, _ = self.run_script(*self.sources)
        self.assertEqual((rc, rep["totals"]), (1, {"conflict": 1, "placed": 3}))
        self.assertEqual((self.out / "cub_1.jpg").read_bytes(), b"other")
        rc, rep, _ = self.run_script(*self.sources, "--overwrite")
        self.assertEqual((rc, rep["totals"]), (0, {"placed": 1, "present": 3}))
        self.assertEqual((self.out / "cub_1.jpg").read_bytes(), b"cub-a")

    @unittest.skipIf(os.name == "nt", "symlinks need extra rights on Windows")
    def test_symlink_and_hardlink_modes(self) -> None:
        rc, rep, _ = self.run_script(*self.sources, "--mode", "symlink")
        self.assertEqual((rc, rep["totals"]), (0, {"placed": 4}))
        self.assertTrue((self.out / "cub_1.jpg").is_symlink())
        out2 = self.out.with_name("image_hl")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = R.run(["--manifest", str(self.manifest), "--out", str(out2), "--mode", "hardlink", *self.sources])
        self.assertEqual(rc, 0)
        self.assertEqual(os.stat(out2 / "cub_1.jpg").st_ino, os.stat(self.cub / "images/001.A/a.jpg").st_ino)

    def test_symlinked_source_folder_is_followed_and_verified(self) -> None:
        if os.name == "nt":
            self.skipTest("symlinks need extra rights on Windows")
        linked = Path(self.tmp.name) / "linked_root"
        linked.mkdir()
        (linked / "images").symlink_to(self.cub / "images", target_is_directory=True)
        rc, rep, _ = self.run_script("--source", f"cub={linked}", "--only", "cub")
        self.assertEqual((rc, rep["totals"]), (0, {"placed": 2}))
        self.assertFalse((self.out / "cub_1.jpg").is_symlink())  # copy mode writes real files
        outside = Path(self.tmp.name) / "outside.jpg"
        outside.write_bytes(b"not the original")
        target = self.cub / "images/002.B/b.jpg"
        target.unlink()
        target.symlink_to(outside)
        (self.out / "cub_2.jpg").unlink()
        rc, rep, _ = self.run_script("--source", f"cub={linked}", "--only", "cub")
        self.assertEqual((rc, rep["totals"]), (1, {"present": 1, "sha256_mismatch": 1}))

    def test_usage_errors(self) -> None:
        cases = [
            ([],),  # no source folders
            (["--source", "nosuchkey=" + str(self.cub)],),
            (["--source", "cub=" + str(Path(self.tmp.name) / "missing")],),
            (["--source", "cub"],),
        ]
        for (extra,) in cases:
            rc, rep, err = self.run_script(*extra)
            self.assertEqual(rc, 2, extra)
            self.assertIsNone(rep)
            self.assertIn("error:", err)

    def test_unsafe_manifest_paths_are_refused(self) -> None:
        for bad in ({"source_path": "../x.jpg"}, {"source_path": "/abs/x.jpg"}, {"image_path": "image/../x.jpg"},
                    {"image_path": "other/x.jpg"}, {"source_path": "C:\\x.jpg"}, {"sha256": "abc"}):
            row = {**{"image_path": "image/a.jpg", "source_dataset": "CUB-200-2011", "source_path": "a.jpg",
                      "sha256": sha(b"a")}, **bad}
            self.write_manifest([row])
            rc, rep, err = self.run_script(*self.sources)
            self.assertEqual(rc, 2, bad)
            self.assertIn("error:", err)

    def test_list_sources(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = R.run(["--manifest", str(self.manifest), "--list-sources"])
        self.assertEqual(rc, 0)
        self.assertIn("cub", buf.getvalue())
        self.assertIn("images/", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
