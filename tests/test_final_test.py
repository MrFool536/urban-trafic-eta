"""Final-evaluation safeguards with synthetic data only; never open Porto Test."""

import copy
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler

from scripts import evaluate_final_test as final


FEATURES = [f"feature_{index}" for index in range(10)]
SEQUENCE_FEATURES = ["x_km", "y_km", "dx_km", "dy_km"]


def scaler():
    value = StandardScaler()
    value.mean_ = np.arange(10, dtype=np.float64)
    value.scale_ = np.arange(1, 11, dtype=np.float64)
    value.var_ = value.scale_ ** 2
    value.n_samples_seen_ = np.float64(final.TRAIN_ROWS)
    value.n_features_in_ = np.int64(10)
    return value


class FinalTestSafeguards(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.root_patch = patch.object(final, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temporary.cleanup()

    def make_cache(self):
        source = self.root / "test.csv"
        cache = self.root / "cache"
        cache.mkdir()
        attributes = np.arange(20, dtype=np.float32).reshape(2, 10)
        frame = pd.DataFrame(attributes, columns=FEATURES)
        frame.insert(0, "duration_seconds", [45, 60])
        frame.insert(0, "trip_id", ["first", "second"])
        frame["trajectory_json"] = [json.dumps(np.arange(12).reshape(3, 4).tolist()),
                                     json.dumps(np.arange(12, 28).reshape(4, 4).tolist())]
        frame.to_csv(source, index=False)
        np.save(cache / "test_offsets.npy", np.array([0, 3, 7], dtype=np.int64))
        np.arange(28, dtype=np.float32).reshape(7, 4).tofile(cache / "test_sequence.bin")
        attributes.tofile(cache / "test_features.bin")
        np.array([45, 60], dtype=np.float32).tofile(cache / "test_targets.bin")
        metadata = {"version": 1, "source_bytes": source.stat().st_size,
                    "source_mtime_ns": source.stat().st_mtime_ns, "features": FEATURES,
                    "sequence_features": SEQUENCE_FEATURES, "rows": 2, "points": 7}
        (cache / "test_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return source, cache

    def open_cache(self, source, cache):
        return final.TestCache(source, cache, FEATURES, SEQUENCE_FEATURES, expected_rows=2)

    def test_read_only_cache_preserves_row_order_and_bytes(self):
        source, directory = self.make_cache()
        paths = [source, *directory.iterdir()]
        before = final.fingerprints(paths)
        cache = self.open_cache(source, directory)
        try:
            ids, attributes, targets = cache.validate_csv(FEATURES)
            self.assertEqual(ids.tolist(), ["first", "second"])
            self.assertEqual(targets.tolist(), [45, 60])
            self.assertEqual(attributes.shape, (2, 10))
            self.assertEqual([len(item) for item in cache.sequence_list()], [3, 4])
            result = cache.validate_sequences(lambda value: np.asarray(json.loads(value), dtype=np.float32), ids)
            self.assertEqual(result["rows"], 2)
            self.assertFalse(cache.features.flags.writeable)
        finally:
            cache.close()
        self.assertEqual(before, final.fingerprints(paths))

    def test_stale_source_signature_is_rejected_without_rebuild(self):
        source, directory = self.make_cache()
        source.write_text(source.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "signature"):
            self.open_cache(source, directory)

    def test_invalid_offsets_and_truncated_cache_are_rejected(self):
        source, directory = self.make_cache()
        np.save(directory / "test_offsets.npy", np.array([0, 2, 7], dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "lengths"):
            self.open_cache(source, directory)
        np.save(directory / "test_offsets.npy", np.array([0, 3, 7], dtype=np.int64))
        (directory / "test_targets.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "size"):
            self.open_cache(source, directory)

    def test_csv_cache_row_misalignment_is_rejected(self):
        source, directory = self.make_cache()
        np.arange(20, dtype=np.float32).reshape(2, 10)[::-1].tofile(directory / "test_features.bin")
        cache = self.open_cache(source, directory)
        try:
            with self.assertRaisesRegex(ValueError, "feature order"):
                cache.validate_csv(FEATURES)
        finally:
            cache.close()

    def test_finite_sequence_corruption_is_rejected(self):
        source, directory = self.make_cache()
        values = np.arange(28, dtype=np.float32).reshape(7, 4)
        values[0, 0] += 1
        values.tofile(directory / "test_sequence.bin")
        cache = self.open_cache(source, directory)
        try:
            ids, _, _ = cache.validate_csv(FEATURES)
            with self.assertRaisesRegex(ValueError, "sequence differs"):
                cache.validate_sequences(lambda value: np.asarray(json.loads(value), dtype=np.float32), ids)
        finally:
            cache.close()

    def test_frozen_model_source_change_and_missing_evidence_are_rejected(self):
        names = ("models/porto/deeptte/full/model.pth", "models/porto/deeptte/full/scaler.joblib",
                 "models/porto/deeptte/full/metadata.json", "src/porto/preprocess.py",
                 "src/porto/train lstm.py", "src/porto/train deeptte.py", "src/porto/inference.py")
        paths = [self.root / name for name in names]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"frozen source fixture")
        stored = final.fingerprints(paths)
        self.assertEqual(len(final.validate_frozen_sources(stored)), 7)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            final.validate_frozen_sources({})
        (self.root / "src/porto/train deeptte.py").write_bytes(b"changed forward same state dict")
        with self.assertRaisesRegex(ValueError, "source differs"):
            final.validate_frozen_sources(stored)

    def test_exact_scaler_state_is_required_even_for_single_ulp(self):
        reference = scaler()
        original = copy.deepcopy(reference)
        self.assertTrue(final.identical_normalization_state(original, reference)["mean_"]["exact_equal"])
        original.mean_[0] = np.nextafter(original.mean_[0], np.inf)
        with self.assertRaisesRegex(ValueError, "mean_"):
            final.identical_normalization_state(original, reference)

    def test_scaler_dtype_flags_and_names_must_match(self):
        reference = scaler()
        for mutate in (
            lambda value: setattr(value, "mean_", value.mean_.astype(np.float32)),
            lambda value: setattr(value, "with_std", False),
            lambda value: setattr(value, "feature_names_in_", np.array(FEATURES)),
        ):
            with self.subTest(mutate=mutate):
                original = copy.deepcopy(reference)
                mutate(original)
                with self.assertRaises(ValueError):
                    final.identical_normalization_state(original, reference)

    def test_known_legacy_scaler_uses_compatible_reference_and_records_warning(self):
        reference, original = scaler(), scaler()
        path = self.root / "models/porto/ablations/full/local_only/scaler.joblib"

        def load(_path):
            warnings.warn(InconsistentVersionWarning(estimator_name="StandardScaler",
                          current_sklearn_version="1.9.1", original_sklearn_version="1.9.0"))
            return original

        resolutions = []
        with patch.object(final, "sha256", return_value=final.KNOWN_LEGACY_SCALER_SHA), patch.object(final.joblib, "load", side_effect=load):
            self.assertIs(final.sequence_scaler(path, "Ablation local_only", reference, True, resolutions), reference)
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0]["warnings"][0]["saved_version"], "1.9.0")
        self.assertFalse(resolutions[0]["fit_or_resave_performed"])

    def test_unknown_version_warning_and_default_opt_out_are_fatal(self):
        warning = InconsistentVersionWarning(estimator_name="StandardScaler",
                  current_sklearn_version="1.9.1", original_sklearn_version="1.9.0")
        with patch.object(final.joblib, "load", side_effect=lambda _path: warnings.warn(warning)):
            with self.assertRaises(final.ArtifactVersionError):
                final.sequence_scaler(self.root / "scaler.joblib", "Ablation local_only", scaler(), False, [])

    def test_metric_values_and_invalid_predictions(self):
        metrics = final.evaluate([10, 20], [12, 16])
        self.assertEqual(metrics["MAE_seconds"], 3)
        self.assertAlmostEqual(metrics["RMSE_seconds"], np.sqrt(10))
        self.assertEqual(metrics["MAPE_percent"], 20)
        for predictions in ([float("nan"), 16], [-1, 16], [12]):
            with self.assertRaises(ValueError):
                final.evaluate([10, 20], predictions)

    def test_output_cannot_overwrite_evidence_or_escape_final_test(self):
        output = final.resolve_output()
        output.mkdir(parents=True)
        (output / "test_summary.json").write_text("existing evidence")
        with self.assertRaisesRegex(ValueError, "already contains"):
            final.resolve_output()
        with self.assertRaises(ValueError):
            final.resolve_output("results/porto/other")
        with self.assertRaises(ValueError):
            final.resolve_output("../outside")

    def test_freeze_failure_stops_before_test_access(self):
        summary = {}
        with patch.object(final, "validate_freeze", side_effect=ValueError("bad freeze")), \
             patch.object(final, "TestCache") as cache, patch.object(final, "preflight_models") as models:
            with self.assertRaisesRegex(ValueError, "bad freeze"):
                final.run(SimpleNamespace(allow_identical_scaler_state=False), self.root, summary)
        cache.assert_not_called()
        models.assert_not_called()

    def test_scaler_preflight_failure_stops_before_test_access(self):
        summary = {"scaler_compatibility_resolutions": []}
        with patch.object(final, "validate_freeze", return_value={"validation_audit": "audit.json", "frozen_sources": {}}), \
             patch.object(final, "artifact_paths", return_value=[]), patch.object(final, "fingerprints", return_value={}), \
             patch.object(final, "load_evaluator"), patch.object(final, "preflight_models", side_effect=final.ArtifactVersionError("version")), \
             patch.object(final, "TestCache") as cache:
            with self.assertRaises(final.ArtifactVersionError):
                final.run(SimpleNamespace(allow_identical_scaler_state=False), self.root, summary)
        cache.assert_not_called()
        self.assertNotIn("test_data_read", summary)


if __name__ == "__main__":
    unittest.main()
