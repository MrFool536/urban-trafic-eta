"""Acceptance reports must fail closed and distinguish skipped live checks."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import accept_demo


class AcceptanceTests(unittest.TestCase):
    def sections(self):
        return {name: {"status": "pass"} for name in accept_demo.REQUIRED_SECTIONS}

    def test_skipped_live_is_only_accepted_when_not_requested(self):
        sections = self.sections()
        sections.update({"live_planned": {"status": "skipped"}, "live_historical": {"status": "skipped"}})
        self.assertEqual(accept_demo.final_status(sections, live_requested=False), "pass")
        self.assertEqual(accept_demo.final_status(sections, live_requested=True), "fail")
        sections["live_planned"] = {"status": "pass"}
        sections["live_historical"] = {"status": "pass"}
        self.assertEqual(accept_demo.final_status(sections, live_requested=True), "pass")

    def test_missing_or_skipped_required_evidence_is_not_a_pass(self):
        for bad in ({}, {"status": "skipped"}, {"status": "fail"}):
            sections = self.sections()
            sections["ui_replay"] = bad
            with self.subTest(bad=bad):
                self.assertEqual(accept_demo.final_status(sections, live_requested=False), "fail")

    def test_exception_or_malformed_result_is_a_failed_check(self):
        def broken():
            raise RuntimeError("missing evidence")
        self.assertEqual(accept_demo.guarded(broken)["status"], "fail")
        for result in (None, {}, {"status": "unknown"}):
            with self.subTest(result=result):
                self.assertEqual(accept_demo.guarded(lambda: result)["status"], "fail")

    def test_zero_discovered_tests_does_not_count_as_success(self):
        process = SimpleNamespace(returncode=0, stdout="", stderr="Ran 0 tests in 0.00s\nOK")
        with patch.object(accept_demo.subprocess, "run", return_value=process):
            self.assertEqual(accept_demo.unit_checks()["status"], "fail")

    def test_report_cannot_overwrite_model_or_final_test_sources(self):
        for value in (
            "models/porto/deeptte/full/metadata.json",
            "results/porto/final_test/with_ablations/test_summary.json",
            "../outside.json", "results/porto/demo/report.txt",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                accept_demo.report_path(value)
        self.assertEqual(
            accept_demo.report_path(accept_demo.DEFAULT_REPORT),
            (accept_demo.ROOT / accept_demo.DEFAULT_REPORT).resolve(),
        )

    def test_cli_saves_failed_report_and_returns_nonzero(self):
        report = {
            "status": "fail", "scope": "local_artifacts_only",
            "sections": {"ui_replay": {"status": "fail", "error": "metric mismatch"}},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(accept_demo, "ROOT", root),
                patch.object(accept_demo, "run_acceptance", return_value=report),
                redirect_stdout(io.StringIO()),
            ):
                result = accept_demo.main([])
            self.assertEqual(result, 1)
            saved = json.loads((root / accept_demo.DEFAULT_REPORT).read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "fail")


if __name__ == "__main__":
    unittest.main()
