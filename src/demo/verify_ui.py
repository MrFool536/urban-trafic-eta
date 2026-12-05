"""Replay supplied API responses through the real Streamlit interface.

This checks rendering and interaction with AppTest. It does not contact the
backend, load a model, measure browser pixels, or claim live HTTP coverage.
"""

import copy
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests


APP_FILE = Path(__file__).resolve().with_name("app_api.py")
REPLAY_API_URL = "http://127.0.0.1:8000"


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _duration(seconds):
    total = round(float(seconds))
    return f"{total // 60} phút {total % 60:02d} giây"


class _JsonResponse:
    ok = True
    status_code = 200
    text = ""

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return copy.deepcopy(self.payload)


def verify_ui(planned_result, historical_response=None, historical_info=None):
    """Return acceptance checks, without writing reports or calling the network.

    ``planned_result`` must contain ``response`` (the actual planned API JSON),
    its timezone-aware ``departure_at``, and geocoded ``origin``/``destination``
    objects with latitude, longitude, and label. Historical arguments remain
    accepted for existing callers; the Historical API is checked separately
    and is no longer exposed in the main Streamlit interface.

    Transport is replaced only inside this call. Each check reports its own
    failure so an orchestrator can include this section in an acceptance report.
    """
    checks = []
    calls = []
    blocked_calls = []
    report = {
        "scope": "ui_replay_of_real_api_responses",
        "status": "fail",
        "checks": checks,
        "details": {
            "transport": "intercepted requests replay; no live backend HTTP",
            "browser_visual_inspection": False,
        },
    }

    def check(name, operation):
        try:
            details = operation()
            checks.append({"name": name, "status": "pass", "details": details})
            return True
        except Exception as exc:
            checks.append({"name": name, "status": "fail", "error": f"{type(exc).__name__}: {exc}"})
            return False

    def validate_inputs():
        nonlocal planned, origin, destination, departure
        planned = planned_result["response"]
        origin, destination = planned_result["origin"], planned_result["destination"]
        departure = datetime.fromisoformat(planned_result["departure_at"])
        _require(departure.utcoffset() is not None, "Departure must include a UTC offset")
        departure = departure.astimezone(ZoneInfo("Europe/Lisbon"))
        for point in (origin, destination):
            _require(bool(point["label"].strip()), "A geocoded location label is missing")
            float(point["latitude"]), float(point["longitude"])
        _require(len(planned["tabular_features"]) == 10, "Planned response must contain ten features")
        return {
            "departure_at": planned_result["departure_at"],
            "origin_label": origin["label"], "destination_label": destination["label"],
            "planned_eta_seconds": planned["eta_seconds"],
        }

    planned = origin = destination = departure = None
    if not check("supplied_api_replay_inputs", validate_inputs):
        return report

    app = None
    failing_path = None
    geocode_count = 0

    def replay(method, url, **kwargs):
        nonlocal geocode_count
        path = urlsplit(url).path
        call = {"method": method.upper(), "path": path, "outcome": "replayed"}
        if "json" in kwargs:
            call["request_json"] = copy.deepcopy(kwargs["json"])
        calls.append(call)
        _require(url == f"{REPLAY_API_URL}{path}", "Unexpected transport destination")
        if path == failing_path:
            call["outcome"] = "simulated_connection_error"
            raise requests.ConnectionError("Simulated unavailable backend during acceptance replay")
        if method.upper() == "GET" and path == "/api/v1/geocode":
            location = (origin, destination)[geocode_count % 2]
            geocode_count += 1
            _require(kwargs["params"]["query"] == location["label"], "Geocode input changed")
            return _JsonResponse(location)
        if method.upper() == "POST" and path == "/api/v1/eta/planned":
            payload = kwargs["json"]
            for name, point in (("origin", origin), ("destination", destination)):
                _require(payload[name] == {key: point[key] for key in ("latitude", "longitude")},
                         f"Submitted {name} differs from the supplied planned input")
            actual_departure = datetime.fromisoformat(payload["departure_at"])
            _require(actual_departure.astimezone(timezone.utc) == departure.astimezone(timezone.utc),
                     "Submitted departure differs from the supplied planned input")
            return _JsonResponse(planned)
        raise AssertionError(f"Unexpected replay request: {method} {path}")

    def deny_session_request(*args, **kwargs):
        blocked_calls.append("Unexpected requests.Session transport")
        raise AssertionError("External HTTP is disabled during UI acceptance replay")

    def assert_app():
        _require(app is not None, "Streamlit AppTest was not initialized")
        _require(not app.exception, f"Streamlit raised an exception: {app.exception}")

    def submit(label):
        # Replay the supplied request/response pair at its original instant.
        with patch("settings.current_porto_time", return_value=departure):
            next(button for button in app.button if button.label == label).click().run()
        assert_app()

    def metrics(expected):
        actual = {metric.label: metric.value for metric in app.metric}
        _require(actual == expected and len(app.metric) == len(expected),
                 f"Metrics differ: expected {expected}, got {actual}")
        return actual

    def map_without_diagnostics():
        _require(len(app.get("deck_gl_json_chart")) == 1, "Route map is missing")
        _require(not app.dataframe and not app.expander, "Technical feature table is still visible")
        _require(not any("Sequence:" in item.value or "tốc độ DeepTTE" in item.value for item in app.caption),
                 "Technical route statistics are still visible")
        _require(any("Dữ liệu bản đồ:" in item.value for item in app.caption), "Map source attribution is missing")
        return {"route_maps": 1, "technical_diagnostics_visible": False}

    def initial():
        nonlocal app
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(APP_FILE), default_timeout=25).run()
        assert_app()
        _require(not app.radio and not app.number_input, "Main page exposes Historical controls")
        _require(any("Vùng hỗ trợ: Porto" in item.value and "Việt Nam" in item.value for item in app.info),
                 "Supported region is missing")
        _require(not any("tuyến mẫu" in button.label.lower() for button in app.button), "Unrequested sample button")
        _require(not calls, "Initial Planned page called an API before submit")
        _require(not app.metric, "Initial page displayed a stale result")
        return {"initial_api_calls": 0, "main_page": "planned_route_only", "supported_region": "Porto"}

    def planned_submission():
        assert_app()
        for key, point in (("planned_origin", origin), ("planned_destination", destination)):
            field = app.selectbox(key=key)
            # AppTest's serializer only accepts listed options, unlike the browser
            # with accept_new_options=True. Supply the same submitted string.
            if point["label"] not in field.options:
                field.options.append(point["label"])
            field.set_value(point["label"])
        _require(not app.date_input and not app.time_input, "Manual departure controls are still present")
        before = len(calls)
        submit("Tìm đường và dự đoán ETA")
        _require([call["path"] for call in calls[before:]] == [
            "/api/v1/geocode", "/api/v1/geocode", "/api/v1/eta/planned",
        ], "Planned submission used an unexpected endpoint sequence")
        displayed = metrics({
            "ETA DeepTTE": _duration(planned["eta_seconds"]),
            "Chiều dài tuyến": f"{planned['model_route_distance_km']:.2f} km",
        })
        warnings = [warning.value for warning in app.warning]
        _require(not any("Kết quả Porto Test không áp dụng" in warning for warning in warnings),
                 "Removed Planned banner is still visible")
        _require(not any(warning.startswith("ETA DeepTTE và OSRM chênh lệch") for warning in warnings),
                 "OSRM comparison warning was displayed")
        for warning in planned["warnings"]:
            if not warning.startswith(("ETA DeepTTE và OSRM chênh lệch", "Planned route khác GPS lịch sử")):
                _require(warning in warnings, f"A planned warning was lost: {warning}")
            else:
                _require(warning not in warnings, "Redundant diagnostic warning is still visible")
        _require(not any("tốc độ OSRM" in caption.value for caption in app.caption),
                 "OSRM speed was displayed")
        return {"metrics": displayed, **map_without_diagnostics()}

    def result_persistence():
        assert_app()
        before = len(calls)
        app.run()
        assert_app()
        _require(app.session_state["planned_result"]["response"] == planned, "Planned result was lost")
        _require([metric.label for metric in app.metric] == ["ETA DeepTTE", "Chiều dài tuyến"],
                 "Planned metrics did not persist")
        _require(len(calls) == before, "Rerun repeated an API request")
        return {"additional_api_calls": 0}

    def lost_connection():
        nonlocal failing_path
        assert_app()
        failing_path = "/api/v1/eta/planned"
        submit("Tìm đường và dự đoán ETA")
        _require(bool(app.error) and not app.metric, "Failed Planned request kept a stale result")
        _require("planned_result" not in app.session_state, "Stale Planned result remains in state")
        return {"simulated_failures": 1, "stale_metrics_after_failure": 0}

    def connection_recovery():
        nonlocal failing_path
        failing_path = None
        submit("Tìm đường và dự đoán ETA")
        _require(not app.error, "Old connection error survived a successful request")
        displayed = metrics({
            "ETA DeepTTE": _duration(planned["eta_seconds"]),
            "Chiều dài tuyến": f"{planned['model_route_distance_km']:.2f} km",
        })
        return {"metrics": displayed, **map_without_diagnostics()}

    def transport_isolation():
        _require(not blocked_calls, f"Unexpected transport attempts: {blocked_calls}")
        return {"unexpected_session_requests": 0, "live_http_requests": 0}

    environment = {
        "URBAN_ETA_API_HOST": "127.0.0.1", "URBAN_ETA_API_PORT": "8000",
        "URBAN_ETA_UI_HOST": "127.0.0.1", "URBAN_ETA_UI_PORT": "8502",
        "URBAN_ETA_API_URL": REPLAY_API_URL,
    }
    try:
        with (
            patch.dict(os.environ, environment),
            patch("requests.request", side_effect=replay),
            patch("requests.sessions.Session.request", side_effect=deny_session_request),
        ):
            check("planned_initial_without_api_calls", initial)
            check("planned_response_rendering_and_warnings", planned_submission)
            check("result_persists_without_requests", result_persistence)
            check("lost_connection_clears_stale_results", lost_connection)
            check("connection_recovery_restores_results", connection_recovery)
    except Exception as exc:
        checks.append({"name": "ui_replay_setup", "status": "fail", "error": f"{type(exc).__name__}: {exc}"})
    check("external_requests_blocked", transport_isolation)
    report["details"].update({"replayed_calls": calls, "replayed_call_count": len(calls)})
    report["status"] = "pass" if checks and all(item["status"] == "pass" for item in checks) else "fail"
    return report
