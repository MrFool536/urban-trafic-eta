"""Validation audit policy and cache tests, without real models or datasets."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import audit_inference as audit


FEATURES = [f"feature_{index}" for index in range(10)]
SEQUENCE_FEATURES = ["x_km", "y_km", "dx_km", "dy_km"]


class AuditPolicyTests(unittest.TestCase):
    def test_parser_only_allows_validation(self):
        self.assertEqual(audit.parser().parse_args([]).dataset, "val")
        self.assertEqual(audit.parser().parse_args([]).sample_size, 1024)
        self.assertEqual(audit.parser().parse_args([]).threads, 1)
        self.assertFalse(audit.parser().parse_args([]).full_validation)
        self.assertTrue(audit.parser().parse_args(["--full-validation"]).full_validation)
        self.assertIsNone(audit.parser().parse_args(["--sample-size", "all"]).sample_size)
        for arguments in (["--dataset", "test"], ["--dataset", "train"], ["--sample-size", "0"]):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                audit.parser().parse_args(arguments)

    def test_sampling_is_deterministic_stratified_and_includes_boundaries(self):
        lengths = np.tile(np.asarray([3, 5, 8, 12, 64, 128, 256]), 20)
        first = audit.select_indices(lengths, 30, seed=42)
        second = audit.select_indices(lengths, 30, seed=42)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 30)
        self.assertEqual(len(np.unique(first)), 30)
        self.assertEqual(set(lengths[first]), set(lengths))
        self.assertFalse(np.array_equal(first, audit.select_indices(lengths, 30, seed=43)))
        np.testing.assert_array_equal(audit.select_indices(lengths, None), np.arange(len(lengths)))

    def test_sampling_rejects_insufficient_boundary_capacity_and_invalid_lengths(self):
        with self.assertRaises(ValueError):
            audit.select_indices([3, 5, 256], 2)
        for lengths in ([], [2, 3], [256, 257], [3.5, 5]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                audit.select_indices(lengths)

    def test_difference_statistics_and_fixed_additive_tolerance(self):
        reference = np.asarray([100.0, 100.0, 100.0, 100.0])
        result = audit.difference_summary(reference, reference + [0, 0.005, 0.1, 2])
        self.assertEqual(result["counts_above_seconds"], {"0.001": 3, "0.01": 2, "1.0": 1})
        self.assertEqual(result["out_of_tolerance_count"], 2)
        self.assertFalse(result["within_tolerance"])
        self.assertAlmostEqual(result["max_abs_seconds"], 2)
        # This fits 0.01 + 10000*1e-6, but would fail max(0.01, 10000*1e-6).
        self.assertTrue(audit.difference_summary([10000], [10000.015])["within_tolerance"])

    def test_nonfinite_empty_and_nonpositive_predictions_cannot_pass(self):
        for reference, prediction in (([], []), ([1], [float("nan")]), ([1], [float("inf")]), ([1], [0]), ([1], [1, 2])):
            with self.subTest(reference=reference, prediction=prediction), self.assertRaises(ValueError):
                audit.difference_summary(reference, prediction)

    def test_accuracy_describes_selected_sample_only(self):
        result = audit.accuracy_metrics([100, 200], [110, 180])
        self.assertEqual(result["scope"], "selected_validation_sample_only")
        self.assertEqual(result["rows"], 2)
        self.assertAlmostEqual(result["MAE_seconds"], 15)
        self.assertAlmostEqual(result["RMSE_seconds"], np.sqrt(250))
        self.assertAlmostEqual(result["MAPE_percent"], 10)
        self.assertGreater(result["RMSLE"], 0)

    def test_full_validation_accuracy_is_explicitly_labeled(self):
        full = audit.accuracy_metrics([100, 200], [110, 180], scope="full_validation")
        self.assertEqual(full["scope"], "full_validation")
        self.assertEqual(full["rows"], 2)
        with self.assertRaises(ValueError):
            audit.accuracy_metrics([100], [100], scope="test")

    def test_missing_failed_duplicate_or_diagnostic_results_do_not_fake_acceptance(self):
        passing = [{"name": name, "status": "pass", "difference": {"within_tolerance": True}} for name in audit.CANONICAL_NAMES]
        self.assertTrue(audit.canonical_acceptance(passing))
        self.assertFalse(audit.canonical_acceptance([]))
        self.assertFalse(audit.canonical_acceptance(passing[:-1]))
        self.assertFalse(audit.canonical_acceptance([*passing, passing[0]]))
        failed = copy.deepcopy(passing)
        failed[0]["status"] = "fail"
        self.assertFalse(audit.canonical_acceptance(failed))
        failed[0]["status"] = "pass"
        failed[0]["difference"]["within_tolerance"] = False
        self.assertFalse(audit.canonical_acceptance(failed))
        self.assertFalse(audit.canonical_acceptance([{"name": "legacy_dynamic_batch512_original", "status": "diagnostic"}]))

    def test_order_is_restored_and_invalid_orders_are_rejected(self):
        np.testing.assert_array_equal(audit.restore_order([30, 10, 20], [2, 0, 1]), [10, 20, 30])
        with self.assertRaises(ValueError):
            audit.restore_order([1, 2], [0, 0])

    def test_coverage_reports_empty_and_nonempty_length_bins(self):
        bins = audit.length_coverage([3, 5, 8, 128, 256], [3, 8, 256])
        self.assertEqual(sum(item["population_rows"] for item in bins), 5)
        self.assertEqual(sum(item["sample_rows"] for item in bins), 3)
        self.assertEqual(bins[0]["population_min"], 3)
        self.assertEqual(bins[0]["population_max"], 5)
        self.assertIsNone(bins[2]["sample_min"])


class ValidationCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / "val.csv"
        self.source.write_text("Validation fixture only\n", encoding="utf-8")
        self.lengths = np.asarray([3, 5, 256, 8], dtype=np.int64)
        self.offsets = np.r_[0, np.cumsum(self.lengths)].astype(np.int64)
        points = int(self.offsets[-1])
        self.raw = (np.arange(40).reshape(4, 10) / 3.7).astype(np.float32)
        np.arange(points * 4, dtype=np.float32).reshape(points, 4).tofile(self.directory / "val_sequence.bin")
        self.raw.tofile(self.directory / "val_features.bin")
        np.asarray([60, 120, 300, 90], dtype=np.float32).tofile(self.directory / "val_targets.bin")
        np.save(self.directory / "val_offsets.npy", self.offsets)
        self.metadata = {"version": 1, "source_bytes": self.source.stat().st_size,
                         "source_mtime_ns": self.source.stat().st_mtime_ns, "features": FEATURES,
                         "sequence_features": SEQUENCE_FEATURES, "rows": 4, "points": points}
        self.metadata_file = self.directory / "val_metadata.json"
        self.metadata_file.write_text(json.dumps(self.metadata), encoding="utf-8")
        self.scaler = SimpleNamespace(mean_=np.arange(10, dtype=np.float64) / 7.3,
                                      scale_=np.arange(1, 11, dtype=np.float64) / 3.9)

    def open(self, source=None):
        return audit.ValidationCache(source or self.source, self.directory, FEATURES, SEQUENCE_FEATURES, self.scaler)

    def test_reads_sample_without_changing_files_and_uses_exact_float32_math(self):
        observed = [self.source, *self.directory.glob("val_*")]
        before = {path: path.read_bytes() for path in observed}
        cache = self.open()
        try:
            sequences, attributes, targets = cache.sample(np.asarray([0, 2]))
            self.assertEqual([len(sequence) for sequence in sequences], [3, 256])
            expected = (self.raw[[0, 2]] - self.scaler.mean_.astype(np.float32)) / self.scaler.scale_.astype(np.float32)
            np.testing.assert_array_equal(attributes, expected)
            np.testing.assert_array_equal(targets, [60, 300])
            self.assertEqual(cache.sequence.mode, "r")
            self.assertEqual(cache.features.mode, "r")
            self.assertEqual(cache.targets.mode, "r")
        finally:
            cache.close()
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_non_validation_source_is_refused_before_any_open(self):
        with self.assertRaisesRegex(ValueError, "Only val.csv"):
            self.open(self.directory / "test.csv")

    def test_signature_mismatch_is_refused_without_rebuild(self):
        self.metadata["source_bytes"] += 1
        self.metadata_file.write_text(json.dumps(self.metadata), encoding="utf-8")
        before = self.metadata_file.read_bytes()
        with self.assertRaisesRegex(ValueError, "signature"):
            self.open()
        self.assertEqual(self.metadata_file.read_bytes(), before)

    def test_offsets_invalid_bounds_and_feature_size_are_refused(self):
        np.save(self.directory / "val_offsets.npy", np.asarray([1, 4, 9, 265, 273], dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "offset bounds"):
            self.open()
        np.save(self.directory / "val_offsets.npy", self.offsets)
        (self.directory / "val_features.bin").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "features file size"):
            self.open()


if __name__ == "__main__":
    unittest.main()
