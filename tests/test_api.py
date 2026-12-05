"""API contract and training-pipeline regressions; no model files or network needed."""

import copy
import importlib.util
import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import requests
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api import main as api


def load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, api.ROOT / "src" / "porto" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = load_source("test_lstm_reference", "train lstm.py")
PREPROCESS = load_source("test_preprocess_reference", "preprocess.py")
GEOMETRY = [
    [-8.6108804, 41.1455104],
    [-8.615, 41.15],
    [-8.622, 41.154],
    [-8.6304804, 41.1587804],
]
PAYLOAD = {
    "origin": {"latitude": 41.14551, "longitude": -8.61088},
    "destination": {"latitude": 41.15878, "longitude": -8.63048},
    "departure_at": "2026-12-03T22:16:00+07:00",
}


def route_response(**changes):
    route = {
        "geometry": {"type": "LineString", "coordinates": copy.deepcopy(GEOMETRY)},
        "distance": 2400.0,
        "duration": 360.0,
    }
    route.update(changes)
    return {"code": "Ok", "routes": [route]}


class FixedModel:
    def __init__(self, seconds=3600.0):
        self.seconds = seconds
        self.last_sequence = None
        self.last_attributes = None

    def __call__(self, sequence, lengths, attributes):
        self.last_sequence = sequence[0].numpy().copy()
        self.last_attributes = attributes[0].numpy().copy()
        assert int(lengths[0]) == sequence.shape[1]
        return torch.tensor([[np.log1p(self.seconds)]], dtype=torch.float64), None


class IdentityScaler:
    def transform(self, values):
        return values.copy()


class ResamplingTests(unittest.TestCase):
    def test_matches_training_resampler_with_duplicate_points(self):
        points = np.asarray([GEOMETRY[0], GEOMETRY[0], *GEOMETRY[1:], GEOMETRY[-1]])
        segments = PREPROCESS.haversine_km(
            points[:-1, 0], points[:-1, 1], points[1:, 0], points[1:, 1]
        )
        cumulative = np.r_[0.0, np.cumsum(segments) * 1000.0]
        expected, _ = PREPROCESS.resample_trajectory(points, cumulative, 300.0)
        sampled, distance_km = api.resample_like_train(points)
        np.testing.assert_array_equal(sampled, expected)
        self.assertAlmostEqual(distance_km, cumulative[-1] / 1000.0, places=12)

    def test_three_resampled_points_are_valid(self):
        sampled, _ = api.resample_like_train([[-8.61, 41.15], [-8.613, 41.15]])
        self.assertEqual(len(sampled), 3)

    def test_short_and_overlong_routes_are_rejected(self):
        for route in (
            [[-8.61, 41.15], [-8.6101, 41.15]],
            [[-8.61, 41.15], [-9.31, 41.15]],
        ):
            with self.subTest(route=route), self.assertRaises(ValueError):
                api.resample_like_train(route)


class PlannedApiTests(unittest.TestCase):
    def setUp(self):
        self.model = FixedModel()
        pipeline = (
            SimpleNamespace(baseline=BASELINE), self.model, IdentityScaler(),
            {"train_rows": 1079454}, None,
        )
        self.loader = patch.object(api, "load_pipeline", return_value=pipeline).start()
        self.addCleanup(patch.stopall)
        self.client = TestClient(api.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def predict(self, payload=None, response=None):
        upstream = route_response() if response is None else response
        with patch.object(api, "fetch_json", return_value=upstream):
            return self.client.post("/api/v1/eta/planned", json=payload or PAYLOAD)

    def test_health_docs_and_single_startup_load(self):
        for _ in range(2):
            response = self.client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["train_rows"], 1079454)
            self.assertEqual(response.json()["inference_policy"], "length_grouped_unpadded_v1")
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertIn("/api/v1/eta/planned", self.client.get("/openapi.json").json()["paths"])
        self.assertEqual(self.predict().status_code, 200)
        self.assertEqual(self.predict().status_code, 200)
        self.loader.assert_called_once()

    def test_prediction_uses_utc_and_unrounded_route_endpoints(self):
        response = self.predict()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["inference_policy"], "length_grouped_unpadded_v1")
        self.assertAlmostEqual(result["eta_seconds"], 3600.0, places=3)
        features = result["tabular_features"]
        self.assertEqual(list(features), api.FEATURES)
        self.assertEqual(features["pickup_hour_utc"], 15)
        self.assertEqual(features["pickup_weekday_utc"], 3)
        self.assertEqual(features["pickup_longitude"], GEOMETRY[0][0])
        self.assertEqual(features["dropoff_latitude"], GEOMETRY[-1][1])
        self.assertAlmostEqual(
            features["straight_line_km"],
            PREPROCESS.haversine_km(*GEOMETRY[0], *GEOMETRY[-1]), places=12,
        )
        sampled, _ = api.resample_like_train(GEOMETRY)
        expected_sequence = BASELINE.make_sequence(json.dumps(sampled.tolist()))
        np.testing.assert_array_equal(self.model.last_sequence, expected_sequence)
        np.testing.assert_array_equal(
            self.model.last_attributes,
            np.asarray([features[key] for key in api.FEATURES], dtype=np.float32),
        )
        self.assertEqual(result["route_geometry"], GEOMETRY)
        self.assertEqual(result["sequence_points"], len(expected_sequence))
        self.assertTrue(result["warnings"])

    def test_osrm_reference_time_is_not_a_model_feature(self):
        self.assertEqual(self.predict(response=route_response(duration=10.0)).status_code, 200)
        first_attributes = self.model.last_attributes.copy()
        self.assertEqual(self.predict(response=route_response(duration=10000.0)).status_code, 200)
        np.testing.assert_array_equal(self.model.last_attributes, first_attributes)

    def test_nonfinite_model_output_returns_internal_error(self):
        self.model.seconds = float("nan")
        self.assertEqual(self.predict().status_code, 500)

    def test_arrival_tracks_elapsed_seconds_across_both_dst_changes(self):
        for departure in ("2026-03-29T00:30:00+00:00", "2026-10-25T00:30:00+00:00"):
            payload = copy.deepcopy(PAYLOAD)
            payload["departure_at"] = departure
            with self.subTest(departure=departure):
                response = self.predict(payload)
                self.assertEqual(response.status_code, 200, response.text)
                arrival = datetime.fromisoformat(response.json()["predicted_arrival_local"])
                expected = datetime.fromisoformat(departure).astimezone(timezone.utc) + timedelta(hours=1)
                self.assertEqual(arrival.astimezone(timezone.utc), expected)

    def test_invalid_inputs_fail_before_routing(self):
        cases = [
            {"departure_at": "2026-12-03T15:16:00"},
            {"origin": {"latitude": 0, "longitude": 0}},
            {"destination": {"latitude": 91, "longitude": -8.63}},
            {"destination": copy.deepcopy(PAYLOAD["origin"])},
            {"origin": {"latitude": "NaN", "longitude": -8.61}},
            {"origin": {"latitude": 41.15, "longitude": "Infinity"}},
        ]
        with patch.object(api, "fetch_route") as routing:
            for change in cases:
                payload = {**copy.deepcopy(PAYLOAD), **change}
                with self.subTest(change=change):
                    self.assertEqual(self.client.post("/api/v1/eta/planned", json=payload).status_code, 422)
            routing.assert_not_called()

    def test_geocode_coordinates_do_not_call_photon(self):
        with patch.object(api, "fetch_json") as photon:
            result = self.client.get("/api/v1/geocode", params={"query": "41.14551, -8.61088"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["latitude"], 41.14551)
            self.assertEqual(self.client.get("/api/v1/geocode", params={"query": "0, 0"}).status_code, 422)
            photon.assert_not_called()

    def test_photon_filters_candidates_outside_porto(self):
        features = [
            {"geometry": {"coordinates": [2.35, 48.86]}, "properties": {"countrycode": "fr"}},
            {"geometry": {"coordinates": [-8.61, 41.15]},
             "properties": {"countrycode": "pt", "name": "São Bento", "city": "Porto"}},
        ]
        with patch.object(api, "fetch_json", return_value={"features": features}):
            response = self.client.get("/api/v1/geocode", params={"query": "São Bento, Porto"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("São Bento", response.json()["label"])

    def test_no_route_returns_validation_error(self):
        response = self.predict(response={"code": "NoRoute", "routes": []})
        self.assertEqual(response.status_code, 422)

    def test_malformed_osrm_payloads_return_bad_gateway(self):
        cases = [
            {"code": "Ok", "routes": [None]},
            {"code": "Ok", "routes": [{}]},
            route_response(distance=None),
            route_response(distance=float("nan")),
            route_response(duration=float("inf")),
            route_response(duration=0),
            route_response(geometry={"type": "LineString", "coordinates": [["bad", 41.15], [-8.63, 41.16]]}),
            route_response(geometry={"type": "LineString", "coordinates": [[181, 41.15], [-8.63, 41.16]]}),
        ]
        for upstream in cases:
            with self.subTest(upstream=upstream):
                response = self.predict(response=upstream)
                self.assertEqual(response.status_code, 502, response.text)


class UpstreamJsonTests(unittest.TestCase):
    def test_nonobject_and_network_failures_return_bad_gateway(self):
        response = Mock()
        for value in ([], None, "not an object"):
            response.json.return_value = value
            with self.subTest(value=value), patch.object(api.requests, "get", return_value=response):
                with self.assertRaises(HTTPException) as error:
                    api.fetch_json("https://example.invalid", {})
                self.assertEqual(error.exception.status_code, 502)
        with patch.object(api.requests, "get", side_effect=requests.Timeout("timeout")):
            with self.assertRaises(HTTPException) as error:
                api.fetch_json("https://example.invalid", {})
            self.assertEqual(error.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()
