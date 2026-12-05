"""Preflight failures must be actionable and must not alter saved artifacts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler

from scripts import check_demo as doctor

FEATURES = [
    "pickup_hour_utc", "pickup_weekday_utc", "pickup_month_utc", "is_weekend_utc",
    "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
    "straight_line_km", "route_distance_km",
]
SEQUENCE_FEATURES = ["x_km", "y_km", "dx_km", "dy_km"]


class DemoEnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(doctor, "ROOT", self.root).start()
        patch.object(doctor, "_import_dependencies", return_value={
            "numpy": np, "joblib": joblib, "sklearn": sklearn,
        }).start()
        self.settings = SimpleNamespace(
            api_host="127.0.0.1", api_port=8000, ui_host="127.0.0.1", ui_port=8502,
            api_url="http://127.0.0.1:8000", api_bind_url="http://127.0.0.1:8000",
            ui_url="http://127.0.0.1:8502",
        )
        for name in doctor.SOURCE_FILES:
            source = self.root / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("# Fixture source, never executed.\n", encoding="utf-8")
        (self.root / "src/porto/train lstm.py").write_text(
            f"FEATURES = {FEATURES!r}\nSEQUENCE_FEATURES = {SEQUENCE_FEATURES!r}\nCACHE_VERSION = 1\n",
            encoding="utf-8",
        )
        (self.root / "src/api/main.py").write_text(f"FEATURES = {FEATURES!r}\n", encoding="utf-8")
        self.model_dir = self.root / "models/porto/deeptte/full"
        self.model_dir.mkdir(parents=True)
        # The preflight intentionally checks presence, not checkpoint loading.
        (self.model_dir / "model.pth").write_bytes(b"non-empty checkpoint fixture")
        self.metadata = {"features": FEATURES, "train_rows": 2, "target_transform": "log1p"}
        (self.model_dir / "metadata.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        self.scaler = StandardScaler().fit(np.arange(30, dtype=np.float64).reshape(3, 10))
        joblib.dump(self.scaler, self.model_dir / "scaler.joblib")

    def report(self, include_historical=False):
        return doctor.check_environment(self.settings, include_historical=include_historical)

    @staticmethod
    def check(report, name):
        return next(item for item in report["checks"] if item["name"] == name)

    def historical_fixture(self):
        source = self.root / "data/porto/processed/test.csv"
        source.parent.mkdir(parents=True)
        source.write_text(
            ",".join(["trip_id", *FEATURES, "trajectory_json", "duration_seconds"]) + "\n"
            + "doctor only reads the header; backend validates the full CSV\n",
            encoding="utf-8",
        )
        cache = source.parent / "lstm_cache"
        cache.mkdir()
        np.zeros((3, 4), dtype=np.float32).tofile(cache / "test_sequence.bin")
        np.zeros((1, 10), dtype=np.float32).tofile(cache / "test_features.bin")
        np.asarray([120], dtype=np.float32).tofile(cache / "test_targets.bin")
        np.save(cache / "test_offsets.npy", np.asarray([0, 3], dtype=np.int64))
        metadata = {
            "version": 1, "source_bytes": source.stat().st_size,
            "source_mtime_ns": source.stat().st_mtime_ns,
            "features": FEATURES, "sequence_features": SEQUENCE_FEATURES,
            "rows": 1, "points": 3,
        }
        (cache / "test_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return source, cache

    def test_missing_historical_is_optional_for_planned_start(self):
        report = self.report()
        self.assertEqual(report["status"], "pass")
        historical = self.check(report, "historical_metadata")
        self.assertEqual(historical["status"], "skip")
        self.assertTrue(historical["details"]["missing_files"])

    def test_missing_historical_is_failure_when_requested(self):
        report = self.report(include_historical=True)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(self.check(report, "historical_metadata")["status"], "fail")

    def test_missing_model_artifact_fails_without_initializing_model(self):
        (self.model_dir / "model.pth").unlink()
        report = self.report()
        self.assertEqual(report["status"], "fail")
        self.assertIn("model.pth", self.check(report, "model_files")["details"]["error"])

    def test_feature_order_mismatch_fails(self):
        self.metadata["features"] = list(reversed(FEATURES))
        (self.model_dir / "metadata.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        report = self.report()
        self.assertEqual(report["status"], "fail")
        self.assertEqual(self.check(report, "model_feature_schema")["status"], "fail")

    def test_saved_sklearn_version_mismatch_fails(self):
        original_getstate = StandardScaler.__getstate__

        def wrong_version(scaler):
            state = original_getstate(scaler)
            state["_sklearn_version"] = "0.0.0"
            return state

        with patch.object(StandardScaler, "__getstate__", wrong_version):
            joblib.dump(self.scaler, self.model_dir / "scaler.joblib")
        report = self.report()
        compatibility = self.check(report, "scaler_compatibility")
        self.assertEqual(report["status"], "fail")
        self.assertEqual(compatibility["status"], "fail")
        self.assertIn("0.0.0", compatibility["details"]["error"])

    def test_historical_preflight_is_read_only_and_does_not_scan_csv_rows(self):
        self.historical_fixture()
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        report = self.report(include_historical=True)
        self.assertEqual(report["status"], "pass", report)
        self.assertEqual(self.check(report, "historical_metadata")["status"], "pass")
        after = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def test_historical_source_signature_mismatch_fails(self):
        source, _ = self.historical_fixture()
        with source.open("ab") as handle:
            handle.write(b"changed\n")
        report = self.report(include_historical=True)
        self.assertEqual(report["status"], "fail")
        self.assertIn("source_bytes", self.check(report, "historical_metadata")["details"]["error"])

    def test_invalid_offsets_fail_and_release_mapping(self):
        _, cache = self.historical_fixture()
        offsets = cache / "test_offsets.npy"
        np.save(offsets, np.asarray([0, 2], dtype=np.int64))
        report = self.report(include_historical=True)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(self.check(report, "historical_metadata")["status"], "fail")
        # On Windows this also verifies the failed check closed its mmap.
        offsets.unlink()

    def test_json_report_paths_cannot_overwrite_artifacts_or_escape_results(self):
        expected = self.root / "results/porto/demo/environment_check.json"
        self.assertEqual(doctor._report_path("results/porto/demo/environment_check.json"), expected.resolve())
        for path in ("models/porto/deeptte/full/metadata.json", "../outside.json", "results/report.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                doctor._report_path(path)


if __name__ == "__main__":
    unittest.main()
