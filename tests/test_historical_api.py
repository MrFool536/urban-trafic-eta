"""Historical API regressions using a tiny temporary, read-only-style Test cache."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.api import main as api


def baseline_module():
    spec = importlib.util.spec_from_file_location(
        "historical_test_baseline", api.ROOT / "src/porto/train lstm.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = baseline_module()
GEOMETRY = [[-8.61088, 41.14551], [-8.615, 41.15], [-8.62048, 41.15578]]


class RecordingModel:
    def __init__(self):
        self.inputs = []

    def __call__(self, sequence, lengths, attributes):
        self.inputs.append((sequence[0].numpy().copy(), attributes[0].numpy().copy()))
        return torch.tensor([[np.log1p(600.0)]], dtype=torch.float64), None


class TestScaler:
    n_features_in_ = 10
    mean_ = np.asarray([11.3751, 2.1234, 6.789, 0.27, -8.612345678, 41.151234567,
                        -8.621234567, 41.161234567, 2.135791113, 3.246810121], dtype=np.float64)
    scale_ = np.asarray([5.12345, 1.9876, 3.2456, 0.4567, 0.031234567, 0.021234567,
                         0.041234567, 0.032345678, 1.912345678, 2.123456789], dtype=np.float64)

    def transform(self, values):
        return (values - self.mean_) / self.scale_


def create_fixture(directory):
    source = directory / "test.csv"
    cache = directory / "lstm_cache"
    cache.mkdir()
    attributes = [17, 3, 12, 0, *GEOMETRY[0], *GEOMETRY[-1], 1.246813579, 1.654321987]
    targets = np.asarray([720, 1200], dtype=np.float32)
    raw_features = np.asarray([attributes, attributes], dtype=np.float32)
    sequence = BASELINE.make_sequence(json.dumps(GEOMETRY))
    paths = {name: cache / f"test_{name}.bin" for name in ("sequence", "features", "targets")}
    paths["offsets"] = cache / "test_offsets.npy"
    paths["metadata"] = cache / "test_metadata.json"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "trip_id", *api.FEATURES, "trajectory_json", "duration_seconds",
        ])
        writer.writeheader()
        for index, target in enumerate(targets):
            writer.writerow({
                "trip_id": f"test-trip-{index}",
                **dict(zip(api.FEATURES, attributes)),
                "trajectory_json": json.dumps(GEOMETRY),
                "duration_seconds": float(target),
            })
    np.concatenate([sequence, sequence]).astype(np.float32).tofile(paths["sequence"])
    raw_features.tofile(paths["features"])
    targets.tofile(paths["targets"])
    np.save(paths["offsets"], np.asarray([0, len(sequence), 2 * len(sequence)], dtype=np.int64))
    metadata = {
        "version": 1, "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "features": api.FEATURES, "sequence_features": BASELINE.SEQUENCE_FEATURES,
        "rows": len(targets), "points": 2 * len(sequence),
    }
    paths["metadata"].write_text(json.dumps(metadata), encoding="utf-8")
    return source, cache, paths, sequence, raw_features, targets


class HistoricalApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source, self.cache, self.paths, self.sequence, self.features, self.targets = create_fixture(Path(temporary.name))
        self.scaler = TestScaler()
        self.model = RecordingModel()
        pipeline = (SimpleNamespace(baseline=BASELINE), self.model, self.scaler, {"train_rows": 10}, None)
        self.loader = patch.object(api, "load_pipeline", return_value=pipeline).start()
        patch.object(api, "HISTORICAL_SOURCE_FILE", self.source).start()
        patch.object(api, "HISTORICAL_CACHE_DIR", self.cache).start()
        self.addCleanup(patch.stopall)
        self.client = TestClient(api.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def predict(self, index):
        return self.client.post("/api/v1/eta/historical", json={"trip_index": index})

    def test_historical_contract_and_unchanged_cached_sequence(self):
        response = self.predict(0)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["mode"], "offline_historical_route")
        self.assertEqual(result["model_name"], "DeepTTE-inspired")
        self.assertEqual(result["inference_policy"], "length_grouped_unpadded_v1")
        self.assertEqual(result["trip_index"], 0)
        self.assertEqual(result["trip_id"], "test-trip-0")
        self.assertEqual(result["actual_seconds"], 720)
        self.assertEqual(result["eta_seconds"], 600)
        self.assertEqual(result["absolute_error_seconds"], 120)
        self.assertAlmostEqual(result["absolute_percentage_error"], 100 * 120 / 720, places=3)
        self.assertEqual(result["route_geometry"], GEOMETRY)
        self.assertEqual(result["sequence_points"], len(self.sequence))
        np.testing.assert_array_equal(self.model.inputs[-1][0], self.sequence)
        np.testing.assert_array_equal(
            np.asarray([result["tabular_features"][key] for key in api.FEATURES], dtype=np.float32), self.features[0],
        )

    def test_normalization_is_exact_old_dataset_float32_arithmetic(self):
        with patch.object(BASELINE, "ensure_cache", return_value=(self.paths, {"rows": 2, "points": 6})):
            dataset = BASELINE.PortoDataset("test")
        dataset.set_scaler(self.scaler)
        expected_sequence, expected_attributes, _, _ = dataset[0]
        # The chosen fixture distinguishes the old float32 math from sklearn's
        # float64 intermediate calculation followed by a float32 cast.
        other = self.scaler.transform(self.features[[0]]).astype(np.float32)[0]
        self.assertFalse(np.array_equal(expected_attributes.numpy(), other))
        response = self.predict(0)
        self.assertEqual(response.status_code, 200, response.text)
        np.testing.assert_array_equal(self.model.inputs[-1][0], expected_sequence.numpy())
        np.testing.assert_array_equal(self.model.inputs[-1][1], expected_attributes.numpy())
        del dataset

    def test_ground_truth_affects_errors_only(self):
        first = self.predict(0)
        second = self.predict(1)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(first.json()["eta_seconds"], second.json()["eta_seconds"])
        self.assertNotEqual(first.json()["absolute_error_seconds"], second.json()["absolute_error_seconds"])
        for earlier, later in zip(self.model.inputs[-2], self.model.inputs[-1]):
            np.testing.assert_array_equal(earlier, later)

    def test_historical_never_calls_map_services(self):
        with (
            patch.object(api, "fetch_route", side_effect=AssertionError("Unexpected routing")) as route,
            patch.object(api, "fetch_json", side_effect=AssertionError("Unexpected map request")) as fetch,
            patch.object(api, "resample_like_train", side_effect=AssertionError("Unexpected resampling")) as resample,
        ):
            self.assertEqual(self.client.get("/api/v1/historical/info").status_code, 200)
            self.assertEqual(self.predict(0).status_code, 200)
            route.assert_not_called()
            fetch.assert_not_called()
            resample.assert_not_called()

    def test_index_schema_and_bounds(self):
        for index in (-1, 2, True, "0", 0.5, None):
            with self.subTest(index=index):
                self.assertEqual(self.predict(index).status_code, 422)
        self.assertEqual(self.client.post("/api/v1/eta/historical", json={}).status_code, 422)

    def test_info_and_store_are_reused_with_one_model_load(self):
        self.assertIsNone(api.app.state.historical_store)
        first = self.client.get("/api/v1/historical/info")
        self.assertEqual(first.status_code, 200, first.text)
        info = first.json()
        self.assertEqual(info["total_trips"], 2)
        self.assertEqual(info["index_min"], 0)
        self.assertEqual(info["index_max"], 1)
        self.assertEqual(info["split"], "test")
        self.assertEqual(info["geometry_source"], "processed_test_trajectory")
        store = api.app.state.historical_store
        self.assertIsNotNone(store)
        self.assertEqual(self.predict(0).status_code, 200)
        self.assertEqual(self.predict(1).status_code, 200)
        self.assertIs(api.app.state.historical_store, store)
        self.loader.assert_called_once()

    def test_missing_historical_cache_does_not_break_planned_or_health(self):
        self.paths["sequence"].unlink()
        self.assertEqual(self.client.get("/api/v1/historical/info").status_code, 503)
        self.assertEqual(self.predict(0).status_code, 503)
        self.assertEqual(self.client.get("/health").status_code, 200)
        payload = {
            "origin": {"latitude": GEOMETRY[0][1], "longitude": GEOMETRY[0][0]},
            "destination": {"latitude": GEOMETRY[-1][1], "longitude": GEOMETRY[-1][0]},
            "departure_at": "2026-12-03T15:16:00+00:00",
        }
        with patch.object(api, "fetch_route", return_value=(GEOMETRY, 1700, 300)):
            planned = self.client.post("/api/v1/eta/planned", json=payload)
        self.assertEqual(planned.status_code, 200, planned.text)
        self.loader.assert_called_once()

    def test_incompatible_metadata_returns_unavailable_without_rebuild(self):
        metadata = json.loads(self.paths["metadata"].read_text(encoding="utf-8"))
        metadata["source_bytes"] += 1
        self.paths["metadata"].write_text(json.dumps(metadata), encoding="utf-8")
        before = {path: path.read_bytes() for path in [self.source, *self.paths.values()]}
        self.assertEqual(self.predict(0).status_code, 503)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_cache_csv_target_mismatch_is_unavailable(self):
        np.asarray([999, 1200], dtype=np.float32).tofile(self.paths["targets"])
        response = self.predict(0)
        self.assertEqual(response.status_code, 503, response.text)

    def test_truncated_offsets_return_unavailable(self):
        self.paths["offsets"].write_bytes(b"")
        response = self.predict(0)
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_finite_but_wrong_sequence_returns_unavailable_before_inference(self):
        corrupted = np.concatenate([self.sequence, self.sequence]).copy()
        corrupted[1, 0] += 0.01
        corrupted.tofile(self.paths["sequence"])
        response = self.predict(0)
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(self.model.inputs, [])


if __name__ == "__main__":
    unittest.main()
