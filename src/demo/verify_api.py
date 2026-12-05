r"""Verify real-artifact API inference; optionally check the running map services.

Run from the project root:
    .venv\Scripts\python.exe -X utf8 src/demo/verify_api.py
    .venv\Scripts\python.exe -X utf8 src/demo/verify_api.py --live-url http://127.0.0.1:8000

Planned offline checks replace only OSRM I/O with the saved route. Historical
checks use the real Test cache and compare tensors with the old PortoDataset.
Both use the real model/scaler. No training or cache rebuild is performed.
Live checks never use a saved response or an offline fallback. Step 7.3 results
are saved separately from the earlier api_validation.json report.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
from fastapi.testclient import TestClient
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.api import main as api  # noqa: E402

SNAPSHOT_FILE = ROOT / "results/porto/demo/planned_route_snapshot.json"
REPORT_FILE = ROOT / "results/porto/demo/api_validation_step73.json"
OLD_DEMO_FILE = ROOT / "src/demo/app.py"


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run_check(checks, name, operation):
    try:
        details = operation() or {}
        checks.append({"name": name, "status": "pass", "details": details})
    except Exception as exc:
        checks.append({
            "name": name,
            "status": "fail",
            "error": f"{type(exc).__name__}: {exc}",
        })


def package_versions():
    result = {"python": platform.python_version()}
    for name in (
        "torch", "numpy", "pandas", "scikit-learn", "joblib",
        "fastapi", "pydantic", "httpx", "requests", "streamlit",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def json_response(response):
    require(
        response.status_code == 200,
        f"HTTP {response.status_code}: {response.text[:600]}",
    )
    data = response.json()
    require(isinstance(data, dict), "Expected a JSON object")
    return data


def offline_checks():
    checks = []
    section = {"status": "fail", "checks": checks}
    before_hash = hashlib.sha256(OLD_DEMO_FILE.read_bytes()).hexdigest()
    section["old_demo_sha256"] = before_hash
    saved_scaler_versions = []
    original_setstate = StandardScaler.__setstate__

    def capture_scaler_version(scaler, state):
        saved_scaler_versions.append(state.get("_sklearn_version"))
        original_setstate(scaler, state)

    try:
        snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
        route = snapshot["route_lonlat"]
        departure = datetime.fromisoformat(snapshot["departure_local"])
        payload = {
            "origin": {"longitude": route[0][0], "latitude": route[0][1]},
            "destination": {"longitude": route[-1][0], "latitude": route[-1][1]},
            "departure_at": departure.isoformat(),
        }
        section["snapshot"] = {
            "path": str(SNAPSHOT_FILE.relative_to(ROOT)),
            "departure_at": departure.isoformat(),
            "geometry_points": len(route),
        }
        with (
            warnings.catch_warnings(record=True) as caught,
            patch.object(StandardScaler, "__setstate__", capture_scaler_version),
            patch.object(api, "load_pipeline", wraps=api.load_pipeline) as loader,
        ):
            warnings.simplefilter("always", InconsistentVersionWarning)
            with TestClient(api.app) as client:
                state = api.app.state

                def health_and_docs():
                    health = json_response(client.get("/health"))
                    require(health.get("status") == "ok", "Backend is not healthy")
                    require(state.model is not None, "Real model was not loaded")
                    require(
                        health.get("train_rows") == state.metadata.get("train_rows"),
                        "Health train_rows differs from saved metadata",
                    )
                    docs = client.get("/docs")
                    require(docs.status_code == 200, "Swagger UI is unavailable")
                    require("swagger-ui" in docs.text.lower(), "Swagger HTML missing")
                    schema = json_response(client.get("/openapi.json"))
                    for path in ("/health", "/api/v1/geocode", "/api/v1/eta/planned"):
                        require(path in schema["paths"], f"Missing endpoint {path}")
                    return {"health": health, "swagger_status": docs.status_code}

                run_check(checks, "health_and_swagger", health_and_docs)

                def replay_route():
                    with patch.object(api, "fetch_route", return_value=(
                        route,
                        snapshot["osrm_distance_m"],
                        snapshot["osrm_duration_seconds"],
                    )) as routing:
                        result = json_response(client.post("/api/v1/eta/planned", json=payload))
                    require(routing.call_count == 1, "Expected one routing call")
                    require(result["eta_seconds"] > 0, "ETA must be positive")
                    require(result["route_geometry"] == route, "Route geometry changed")
                    require(bool(result["warnings"]), "Experimental-route warning missing")
                    section["replay_response"] = result
                    return {
                        "eta_seconds": result["eta_seconds"],
                        "osrm_seconds": result["osrm_seconds"],
                        "sequence_points": result["sequence_points"],
                    }

                run_check(checks, "saved_route_real_model_inference", replay_route)

                def feature_contract():
                    result = section["replay_response"]
                    require(
                        list(result["tabular_features"]) == api.FEATURES,
                        "The 10 tabular features or their order changed",
                    )
                    require(len(result["tabular_features"]) == 10, "Expected 10 attributes")
                    require(
                        np.isfinite(list(result["tabular_features"].values())).all(),
                        "Non-finite tabular attributes",
                    )
                    sampled, _ = api.resample_like_train(route)
                    sequence = state.module.baseline.make_sequence(json.dumps(sampled.tolist()))
                    require(sequence.shape == (result["sequence_points"], 4), "Expected N x 4 sequence")
                    require(np.isfinite(sequence).all(), "Non-finite sequence attributes")
                    return {"tabular_features": api.FEATURES, "sequence_shape": list(sequence.shape)}

                run_check(checks, "ten_attributes_and_four_sequence_features", feature_contract)

                def compare_old_demo():
                    old = load_source("verify_old_streamlit_demo", OLD_DEMO_FILE)
                    sampled, sequence, attributes, _ = old.planned_features(state.module, route, departure)
                    scaled = state.scaler.transform(attributes).astype(np.float32)
                    old_eta = old.infer(state.model, sequence, scaled)
                    result = section["replay_response"]
                    delta = result["eta_seconds"] - old_eta
                    require(abs(delta) <= 1.0, f"Old/API ETA differs by {delta:.6f} seconds")
                    api_samples, _ = api.resample_like_train(route)
                    api_sequence = state.module.baseline.make_sequence(json.dumps(api_samples.tolist()))
                    return {
                        "old_demo_eta_seconds": old_eta,
                        "saved_old_demo_eta_seconds": snapshot["estimated_seconds"],
                        "api_eta_seconds": result["eta_seconds"],
                        "api_minus_old_seconds": delta,
                        "tolerance_seconds": 1.0,
                        "maximum_sample_difference_degrees": float(np.abs(sampled - api_samples).max()),
                        "maximum_sequence_difference_km": float(np.abs(sequence - api_sequence).max()),
                        "explanation": "The API rounds resampled coordinates to six decimals, as Train does; the old demo keeps interpolation precision.",
                    }

                run_check(checks, "same_route_and_departure_old_demo_parity", compare_old_demo)

                def compare_training_resampling():
                    train = load_source("verify_porto_preprocessing", ROOT / "src/porto/preprocess.py")
                    points = np.asarray(route, dtype=np.float64)
                    segments = train.haversine_km(
                        points[:-1, 0], points[:-1, 1], points[1:, 0], points[1:, 1]
                    )
                    cumulative_m = np.r_[0.0, np.cumsum(segments) * 1000.0]
                    processed = train.resample_trajectory(points, cumulative_m, (len(points) - 1) * 15)
                    require(processed is not None, "Train rejected the snapshot geometry")
                    expected = np.asarray(processed[0], dtype=np.float64)
                    actual, _ = api.resample_like_train(route)
                    require(np.array_equal(actual, expected), "API/Train resampled coordinates differ")
                    return {"exact_match": True, "points": len(actual), "rounding_decimals": 6}

                run_check(checks, "exact_training_resampling", compare_training_resampling)

                def scaler_compatibility():
                    incompatible = [str(w.message) for w in caught if issubclass(w.category, InconsistentVersionWarning)]
                    runtime = importlib.metadata.version("scikit-learn")
                    require(bool(saved_scaler_versions), "Scaler version was not captured during unpickling")
                    require(saved_scaler_versions == [runtime], f"Saved scaler versions {saved_scaler_versions} differ from runtime {runtime}")
                    require(not incompatible, "; ".join(incompatible))
                    return {
                        "artifact_scikit_learn": saved_scaler_versions[0],
                        "runtime_scikit_learn": runtime,
                        "inconsistent_version_warnings": incompatible,
                    }

                run_check(checks, "scaler_version_compatibility", scaler_compatibility)

                def model_loaded_once():
                    require(loader.call_count == 1, f"Pipeline loaded {loader.call_count} times")
                    return {"load_pipeline_calls": loader.call_count}

                run_check(checks, "lifespan_loads_model_once", model_loaded_once)
    except Exception as exc:
        checks.append({"name": "offline_setup", "status": "fail", "error": f"{type(exc).__name__}: {exc}"})

    def old_demo_unchanged():
        after_hash = hashlib.sha256(OLD_DEMO_FILE.read_bytes()).hexdigest()
        require(before_hash == after_hash, "Old Streamlit demo changed during verification")
        return {"sha256": after_hash}

    run_check(checks, "old_demo_file_unchanged", old_demo_unchanged)
    section["status"] = "pass" if checks and all(c["status"] == "pass" for c in checks) else "fail"
    return section


def live_checks(base_url):
    checks = []
    section = {"status": "fail", "base_url": base_url, "checks": checks}
    with requests.Session() as session:
        def get_json(path, **kwargs):
            return json_response(session.get(f"{base_url}{path}", timeout=(5, 65), **kwargs))

        def health_and_docs():
            health = get_json("/health")
            require(health.get("status") == "ok", "Live backend is not healthy")
            docs = session.get(f"{base_url}/docs", timeout=(5, 15))
            require(docs.status_code == 200 and "swagger-ui" in docs.text.lower(), "Live Swagger UI unavailable")
            return {"health": health, "swagger_status": docs.status_code}

        run_check(checks, "live_health_and_swagger", health_and_docs)

        def coordinates():
            point = get_json("/api/v1/geocode", params={"query": "41.14551, -8.61088"})
            require(abs(point["latitude"] - 41.14551) < 1e-9, "Direct-coordinate latitude changed")
            require(abs(point["longitude"] + 8.61088) < 1e-9, "Direct-coordinate longitude changed")
            return point

        run_check(checks, "live_direct_coordinate_geocode", coordinates)

        def photon():
            point = get_json("/api/v1/geocode", params={"query": "Estação de São Bento, Porto, Portugal"})
            require(api.in_porto((point["longitude"], point["latitude"])), "Photon result outside Porto")
            return point

        run_check(checks, "live_photon_address_geocode", photon)

        def planned():
            payload = {
                "origin": {"latitude": 41.14551, "longitude": -8.61088},
                "destination": {"latitude": 41.15878, "longitude": -8.63048},
                "departure_at": "2026-12-03T15:16:00+00:00",
            }
            response = session.post(f"{base_url}/api/v1/eta/planned", json=payload, timeout=(5, 65))
            result = json_response(response)
            require(result["eta_seconds"] > 0, "Live ETA must be positive")
            require(result["osrm_seconds"] > 0, "Live OSRM duration must be positive")
            require(len(result["route_geometry"]) >= 2, "Live OSRM geometry missing")
            require(len(result["tabular_features"]) == 10, "Live tabular features missing")
            section["request"] = payload
            section["response"] = result
            return {
                key: result[key] for key in (
                    "eta_seconds", "osrm_seconds", "model_route_distance_km",
                    "sequence_points", "model_speed_kmh",
                )
            }

        run_check(checks, "live_osrm_route_and_eta", planned)
    section["status"] = "pass" if all(c["status"] == "pass" for c in checks) else "fail"
    return section


def validated_test_cache(baseline):
    """Validate before using PortoDataset so verification can never rebuild cache."""
    source = baseline.DATA_DIR / "test.csv"
    paths = baseline.cache_paths("test")
    require(source.is_file(), f"Missing processed Test CSV: {source}")
    require(all(path.is_file() for path in paths.values()), "Missing Test cache files")
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    signature = {
        "version": baseline.CACHE_VERSION,
        "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "features": baseline.FEATURES,
        "sequence_features": baseline.SEQUENCE_FEATURES,
    }
    require(all(metadata.get(key) == value for key, value in signature.items()),
            "Test cache signature differs from processed CSV; verification will not rebuild it")
    rows, points = metadata["rows"], metadata["points"]
    require(isinstance(rows, int) and rows > 0, "Invalid Test row count")
    require(isinstance(points, int) and points > 0, "Invalid Test point count")
    for key, expected in (
        ("sequence", points * 4 * 4), ("features", rows * len(baseline.FEATURES) * 4),
        ("targets", rows * 4),
    ):
        require(paths[key].stat().st_size == expected, f"Invalid {key} cache file size")
    offsets = np.load(paths["offsets"], mmap_mode="r", allow_pickle=False)
    require(offsets.shape == (rows + 1,) and offsets.dtype == np.dtype("int64"), "Invalid Test offsets")
    require(paths["offsets"].stat().st_size == offsets.offset + offsets.nbytes, "Invalid Test offset file size")
    require(int(offsets[0]) == 0 and int(offsets[-1]) == points, "Invalid Test offset bounds")
    lengths = np.diff(offsets)
    require(bool(np.all((lengths >= 3) & (lengths <= 256))), "Invalid Test sequence lengths")
    return source, paths, metadata


def historical_checks():
    """Compare real historical API tensors against the unmodified old Dataset."""
    checks = []
    section = {"status": "fail", "checks": checks}
    try:
        with patch.object(api, "load_pipeline", wraps=api.load_pipeline) as loader:
            with TestClient(api.app) as client:
                state = api.app.state
                baseline = state.module.baseline
                source, paths, metadata = validated_test_cache(baseline)
                observed_paths = [source, *paths.values()]
                before = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in observed_paths}
                # The independent Dataset reads existing cache only. Even if its
                # implementation changes, this patched entry point cannot rebuild it.
                with patch.object(baseline, "ensure_cache", return_value=(paths, metadata)):
                    dataset = baseline.PortoDataset("test")
                dataset.set_scaler(state.scaler)

                def info_contract():
                    info = json_response(client.get("/api/v1/historical/info"))
                    require(info["total_trips"] == len(dataset), "Historical row count mismatch")
                    require(info["index_min"] == 0 and info["index_max"] == len(dataset) - 1,
                            "Historical index bounds mismatch")
                    require(info["split"] == "test", "Historical data must use Test split")
                    require(info["geometry_source"] == "processed_test_trajectory", "Unexpected historical geometry source")
                    section["info"] = info
                    return info

                run_check(checks, "historical_info_and_test_cache_contract", info_contract)

                def historical_parity():
                    old = load_source("verify_old_historical_demo", OLD_DEMO_FILE)
                    comparisons = []
                    indices = list(dict.fromkeys([0, 1, min(100, len(dataset) - 1), len(dataset) - 1]))
                    with (
                        patch.object(api, "fetch_route", side_effect=AssertionError("Historical route called OSRM")) as routing,
                        patch.object(api, "fetch_json", side_effect=AssertionError("Historical route called a map service")) as map_json,
                    ):
                        for index in indices:
                            expected_sequence, expected_attributes, _, actual = dataset[index]
                            captured = {}

                            def capture_model_input(_model, inputs):
                                captured["sequence"] = inputs[0][0].detach().cpu().numpy().copy()
                                captured["attributes"] = inputs[2][0].detach().cpu().numpy().copy()

                            handle = state.model.register_forward_pre_hook(capture_model_input)
                            try:
                                result = json_response(client.post("/api/v1/eta/historical", json={"trip_index": index}))
                            finally:
                                handle.remove()
                            require(result["mode"] == "offline_historical_route", "Unexpected historical mode")
                            require(result["trip_index"] == index, "Historical trip index changed")
                            if index == 0:
                                section["replay_response"] = result
                            require(bool(result["trip_id"]), "Historical trip_id missing")
                            require(np.array_equal(captured["sequence"], expected_sequence.numpy()),
                                    f"Cached sequence changed for Test[{index}]")
                            require(np.array_equal(captured["attributes"], expected_attributes.numpy()),
                                    f"Float32 normalization differs for Test[{index}]")
                            geometry_sequence = baseline.make_sequence(json.dumps(result["route_geometry"]))
                            require(np.array_equal(geometry_sequence, expected_sequence.numpy()),
                                    f"Historical geometry and cache sequence disagree for Test[{index}]")
                            returned_features = result["tabular_features"]
                            require(list(returned_features) == baseline.FEATURES, "Historical attribute order changed")
                            require(np.array_equal(
                                np.asarray([returned_features[name] for name in baseline.FEATURES], dtype=np.float32),
                                np.asarray(dataset.features[index]),
                            ), f"Historical raw features differ from cache for Test[{index}]")
                            old_eta = old.infer(state.model, expected_sequence, expected_attributes)
                            delta = result["eta_seconds"] - old_eta
                            require(abs(delta) <= 0.001, f"Historical ETA differs by {delta:.9f}s for Test[{index}]")
                            require(abs(result["actual_seconds"] - float(actual)) <= 0.001, "Historical ground truth mismatch")
                            expected_error = abs(old_eta - float(actual))
                            require(abs(result["absolute_error_seconds"] - expected_error) <= 0.001,
                                    "Historical absolute error mismatch")
                            require(abs(result["absolute_percentage_error"] - expected_error * 100 / float(actual)) <= 0.001,
                                    "Historical percentage error mismatch")
                            comparisons.append({
                                "trip_index": index, "trip_id": result["trip_id"],
                                "sequence_points": len(expected_sequence), "old_eta_seconds": old_eta,
                                "api_eta_seconds": result["eta_seconds"], "api_minus_old_seconds": delta,
                                "actual_seconds": result["actual_seconds"],
                                "cached_sequence_exact_match": True, "normalized_attributes_exact_match": True,
                                "geometry_sequence_exact_match": True,
                            })
                        routing.assert_not_called()
                        map_json.assert_not_called()
                    section["comparisons"] = comparisons
                    return {"trips": comparisons, "eta_tolerance_seconds": 0.001, "external_map_requests": 0}

                run_check(checks, "historical_real_cache_old_demo_exact_input_parity", historical_parity)

                def historical_input_validation():
                    for index in (-1, len(dataset), True, "0", 0.5):
                        response = client.post("/api/v1/eta/historical", json={"trip_index": index})
                        require(response.status_code == 422, f"Historical index {index!r} returned {response.status_code}")
                    return {"invalid_indices_checked": 5}

                run_check(checks, "historical_strict_trip_index_validation", historical_input_validation)

                def historical_model_once():
                    require(loader.call_count == 1, f"Historical checks loaded model {loader.call_count} times")
                    return {"load_pipeline_calls": loader.call_count}

                run_check(checks, "historical_uses_one_shared_model", historical_model_once)

                def cache_unchanged():
                    after = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in observed_paths}
                    require(before == after, "Historical verification changed Test CSV/cache")
                    return {"files_checked": len(after), "cache_rebuilds": 0}

                run_check(checks, "historical_csv_and_cache_not_modified", cache_unchanged)
    except Exception as exc:
        checks.append({"name": "historical_setup", "status": "fail", "error": f"{type(exc).__name__}: {exc}"})
    section["status"] = "pass" if checks and all(check["status"] == "pass" for check in checks) else "fail"
    return section


def live_historical_checks(base_url):
    checks = []
    section = {"status": "fail", "base_url": base_url, "checks": checks}
    with requests.Session() as session:
        def info():
            result = json_response(session.get(f"{base_url}/api/v1/historical/info", timeout=(5, 65)))
            require(result["total_trips"] > 0 and result["index_min"] == 0, "Live historical bounds invalid")
            require(result["split"] == "test", "Live historical split is not Test")
            section["info"] = result
            return result

        run_check(checks, "live_historical_info", info)

        def predict():
            result = json_response(session.post(
                f"{base_url}/api/v1/eta/historical", json={"trip_index": 0}, timeout=(5, 65),
            ))
            require(result["mode"] == "offline_historical_route", "Live historical mode invalid")
            require(result["eta_seconds"] > 0 and result["actual_seconds"] > 0, "Live historical duration invalid")
            require(result["sequence_points"] == len(result["route_geometry"]), "Live historical geometry length differs")
            require(len(result["tabular_features"]) == 10, "Live historical attributes missing")
            section["response"] = result
            return {key: result[key] for key in (
                "trip_index", "trip_id", "eta_seconds", "actual_seconds", "absolute_error_seconds", "sequence_points",
            )}

        run_check(checks, "live_historical_eta", predict)
    section["status"] = "pass" if all(check["status"] == "pass" for check in checks) else "fail"
    return section


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-url", help="Also check a running API and real Photon/OSRM services")
    args = parser.parse_args()
    report = {
        "step": "7.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": package_versions(),
        "offline": offline_checks(),
        "historical": historical_checks(),
        "live": live_checks(args.live_url.rstrip("/")) if args.live_url else {
            "status": "skipped", "reason": "No --live-url supplied; real Photon/OSRM were not checked."
        },
        "live_historical": live_historical_checks(args.live_url.rstrip("/")) if args.live_url else {
            "status": "skipped", "reason": "No --live-url supplied; running historical endpoints were not checked."
        },
    }
    sections = ("offline", "historical", "live", "live_historical")
    failed = any(report[name]["status"] == "fail" for name in sections)
    report["status"] = "fail" if failed else "pass"
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for name in sections:
        section = report[name]
        print(f"{name.capitalize()}: {section['status'].upper()}")
        for check in section.get("checks", []):
            print(f"  {check['status'].upper()}: {check['name']}")
            if check["status"] == "fail":
                print(f"    {check['error']}")
    print(f"Report: {REPORT_FILE}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
