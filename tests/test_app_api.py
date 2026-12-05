"""Exercise Streamlit flows without a live backend or network access."""

import ast
import json
import os
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import requests
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "src" / "demo" / "app_api.py"
GEOMETRY = [[-8.61088, 41.14551], [-8.63048, 41.15878]]
FEATURES = {"pickup_hour_utc": 15.0, "route_distance_km": 3.542}
OSRM_COMPARISON_WARNING = (
    "ETA DeepTTE và OSRM chênh lệch trên 2 lần; "
    "đây không phải sai số so với ground truth."
)
PLANNED_SCOPE_WARNING = "Planned route khác GPS lịch sử; Porto Test metrics không áp dụng trực tiếp."


class JsonResponse:
    ok = True
    status_code = 200
    text = ""

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class UnifiedAppTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.fail_path = None
        self.env_patch = patch.dict(os.environ, {"URBAN_ETA_API_URL": "http://127.0.0.1:8000"})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.request_patch = patch("requests.request", side_effect=self.reply)
        self.request_patch.start()
        self.addCleanup(self.request_patch.stop)

    def reply(self, method, url, **kwargs):
        path = url.removeprefix("http://127.0.0.1:8000")
        self.calls.append((method, path, kwargs))
        if path == self.fail_path:
            raise requests.ConnectionError("backend unavailable")
        if path == "/health":
            return JsonResponse({"status": "ok", "model": "DeepTTE-inspired"})
        if path == "/api/v1/historical/info":
            return JsonResponse({
                "total_trips": 5, "index_min": 0, "index_max": 4,
                "split": "test", "geometry_source": "processed_test_trajectory",
                "note": "Processed Porto Test trajectories.",
            })
        if path == "/api/v1/geocode":
            return JsonResponse({
                "latitude": 41.14551, "longitude": -8.61088,
                "label": kwargs["params"]["query"],
            })
        common = {
            "model_name": "DeepTTE-inspired", "eta_seconds": 600.0,
            "model_route_distance_km": 3.542, "sequence_points": 19,
            "route_geometry": GEOMETRY, "tabular_features": FEATURES,
        }
        if path == "/api/v1/eta/planned":
            return JsonResponse({
                **common, "mode": "planned_route_experimental",
                "predicted_arrival_local": "2026-12-03T15:26:00+00:00",
                "osrm_seconds": 326.0, "model_speed_kmh": 21.252,
                "osrm_speed_kmh": 39.0,
                "warnings": [PLANNED_SCOPE_WARNING, "planned-only warning", OSRM_COMPARISON_WARNING],
                "note": "Planned route example.",
            })
        if path == "/api/v1/eta/historical":
            return JsonResponse({
                **common, "mode": "offline_historical_route",
                "trip_index": kwargs["json"]["trip_index"],
                "trip_id": "test-trip-0003", "actual_seconds": 500.0,
                "absolute_error_seconds": 100.0,
                "absolute_percentage_error": 20.0, "warnings": [],
                "note": "Known completed route; historical comparison only.",
            })
        raise AssertionError(f"Unexpected API call: {method} {path}")

    def app(self):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def button(app, label):
        return next(button for button in app.button if button.label == label)

    def submit_planned(self, app):
        with patch("settings.current_porto_time", return_value=datetime.fromisoformat("2026-12-03T15:16:00+00:00")):
            self.button(app, "Tìm đường và dự đoán ETA").click().run()
        self.assertFalse(app.exception)

    def test_initial_planned_does_not_call_backend(self):
        app = self.app()
        self.assertEqual(len(app.radio), 0)
        self.assertEqual(len(app.number_input), 0)
        self.assertTrue(any("Vùng hỗ trợ: Porto" in item.value and "Việt Nam" in item.value for item in app.info))
        self.assertFalse(any("tuyến mẫu" in button.label.lower() for button in app.button))
        self.assertEqual(self.calls, [])
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.date_input), 0)
        self.assertEqual(len(app.time_input), 0)
        self.assertEqual(len(app.selectbox), 2)
        self.assertTrue(all(field.proto.accept_new_options for field in app.selectbox))
        self.assertFalse(app.warning)

    def test_planned_success_uses_api_and_porto_departure(self):
        app = self.app()
        self.submit_planned(app)
        self.assertEqual([path for _, path, _ in self.calls], [
            "/api/v1/geocode", "/api/v1/geocode", "/api/v1/eta/planned",
        ])
        payload = self.calls[-1][2]["json"]
        self.assertEqual(payload["departure_at"], "2026-12-03T15:16:00+00:00")
        self.assertEqual(payload["origin"], {"latitude": 41.14551, "longitude": -8.61088})
        self.assertEqual([metric.label for metric in app.metric], [
            "ETA DeepTTE", "Chiều dài tuyến",
        ])
        self.assertIn("planned-only warning", [warning.value for warning in app.warning])
        self.assertNotIn(OSRM_COMPARISON_WARNING, [warning.value for warning in app.warning])
        self.assertNotIn(PLANNED_SCOPE_WARNING, [warning.value for warning in app.warning])
        self.assertEqual(len(app.dataframe), 0)
        self.assertEqual(len(app.expander), 0)
        self.assertFalse(any("Sequence:" in item.value or "tốc độ DeepTTE" in item.value for item in app.caption))
        self.assertFalse(any(item.value == "Planned route example." for item in app.caption))
        self.assertTrue(any("Dữ liệu bản đồ:" in item.value for item in app.caption))
        self.assertFalse(any("tốc độ OSRM" in item.value for item in app.caption))
        self.assertFalse(any("dự kiến đến:" in item.value for item in app.caption))
        self.assertTrue(app.session_state["planned_result"])
        self.assertFalse(app.success)
        self.assertFalse(any("**Điểm đi:**" in item.value or "**Điểm đến:**" in item.value for item in app.markdown))
        self.assertFalse(any("Ước tính theo thời điểm gửi" in item.value for item in app.caption))
        deck = json.loads(app.get("deck_gl_json_chart")[0].proto.json)
        markers = next(layer for layer in deck["layers"] if layer["@@type"] == "ScatterplotLayer")
        self.assertEqual(markers["radiusUnits"], "pixels")
        self.assertEqual(markers["getRadius"], 5)
        self.assertEqual((markers["radiusMinPixels"], markers["radiusMaxPixels"]), (4, 7))
        self.assertTrue(markers["pickable"])


    def test_result_persists_on_rerun_without_requests(self):
        app = self.app()
        self.submit_planned(app)
        calls = len(self.calls)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(self.calls), calls)
        self.assertEqual(app.metric[1].label, "Chiều dài tuyến")
        self.assertEqual(app.selectbox(key="planned_origin").value, "Estação de São Bento, Porto, Portugal")

    def test_empty_planned_input_does_not_call_backend(self):
        app = self.app()
        field = app.selectbox(key="planned_origin")
        field.options.append(" ")
        field.set_value(" ")
        self.button(app, "Tìm đường và dự đoán ETA").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertEqual(self.calls, [])

    def test_place_selection_and_custom_coordinates_survive_rerun(self):
        app = self.app()
        origin = "Rua do Campo Alegre 1191, Porto, Portugal"
        destination = "41.14551, -8.61088"
        app.selectbox(key="planned_origin").select(origin)
        field = app.selectbox(key="planned_destination")
        # AppTest cannot serialize a newly typed selectbox value unless it is
        # in its local options; the browser submits this string directly.
        field.options.append(destination)
        field.set_value(destination)
        self.submit_planned(app)
        self.assertEqual([call[2]["params"]["query"] for call in self.calls[:2]],
                         [origin, destination])
        count = len(self.calls)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="planned_destination").value, destination)
        self.assertEqual(len(self.calls), count)

    def test_non_object_json_response_is_shown_as_error(self):
        app = self.app()
        with patch("requests.request", return_value=JsonResponse([])):
            self.button(app, "Tìm đường và dự đoán ETA").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertEqual(len(app.metric), 0)

    def test_history_reuses_locations_and_predicts_with_fresh_time(self):
        app = self.app()
        self.submit_planned(app)
        first_pair = dict(app.session_state["planned_defaults"])
        app.selectbox(key="planned_origin").select("Rua do Campo Alegre 1191, Porto, Portugal")
        self.submit_planned(app)
        self.assertEqual(len(app.session_state["planned_search_history"]), 2)
        count = len(self.calls)

        app.selectbox(key="planned_origin").select(first_pair["origin"])
        self.assertFalse(app.exception)
        self.assertEqual(len(self.calls), count)
        self.assertEqual(app.selectbox(key="planned_origin").value, first_pair["origin"])
        self.assertEqual(app.selectbox(key="planned_destination").value, first_pair["destination"])
        self.assertFalse(app.error)

        instant = "2026-12-05T10:00:00+00:00"
        with patch("settings.current_porto_time", return_value=datetime.fromisoformat(instant)):
            self.button(app, "Tìm đường và dự đoán ETA").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.calls[-1][2]["json"]["departure_at"], instant)
        self.assertEqual(app.session_state["planned_search_history"][0], first_pair)
        self.assertEqual(len(app.session_state["planned_search_history"]), 2)

        count = len(self.calls)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["planned_search_history"]), 2)
        self.assertEqual(len(self.calls), count)
        self.assertEqual(len(app.metric), 2)
        self.assertFalse(any(field.key == "planned_history_choice" for field in app.selectbox))

    def test_failed_request_does_not_create_or_change_history(self):
        app = self.app()
        self.fail_path = "/api/v1/eta/planned"
        self.submit_planned(app)
        self.assertNotIn("planned_search_history", app.session_state)
        self.fail_path = None
        self.submit_planned(app)
        previous = list(app.session_state["planned_search_history"])
        self.fail_path = "/api/v1/eta/planned"
        app.selectbox(key="planned_origin").select("Rua do Campo Alegre 1191, Porto, Portugal")
        self.submit_planned(app)
        self.assertEqual(app.session_state["planned_search_history"], previous)

    def test_history_is_bounded_and_separate_for_each_session(self):
        app = self.app()
        app.session_state["planned_search_history"] = [
            {"origin": f"Previous origin {index}", "destination": "Porto, Portugal"}
            for index in range(20)
        ]
        self.submit_planned(app)
        history = app.session_state["planned_search_history"]
        self.assertEqual(len(history), 20)
        self.assertEqual(history[0], app.session_state["planned_defaults"])
        self.assertEqual(history[-1]["origin"], "Previous origin 18")
        self.assertIn("Previous origin 0", app.selectbox(key="planned_origin").options)
        self.assertNotIn("planned_search_history", self.app().session_state)


    def test_failed_resubmission_clears_previous_result(self):
        app = self.app()
        self.submit_planned(app)
        self.assertEqual(len(app.metric), 2)
        self.fail_path = "/api/v1/eta/planned"
        self.button(app, "Tìm đường và dự đoán ETA").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertEqual(len(app.metric), 0)

    def test_resubmission_uses_fresh_current_time(self):
        app = self.app()
        for instant in ("2026-12-03T15:16:00+00:00", "2026-12-04T16:17:00+00:00"):
            with self.subTest(instant=instant), patch("settings.current_porto_time", return_value=datetime.fromisoformat(instant)):
                self.button(app, "Tìm đường và dự đoán ETA").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(self.calls[-1][2]["json"]["departure_at"], instant)

    def test_sidebar_and_introductory_blocks_are_removed(self):
        app = self.app()
        self.assertEqual(self.calls, [])
        self.assertFalse(app.sidebar.button)
        self.assertFalse(app.sidebar.selectbox)
        self.assertFalse(app.sidebar.caption)
        self.assertFalse(app.sidebar.subheader)
        self.assertFalse(app.warning)
        self.assertFalse(any("Chọn địa điểm trong danh sách" in item.value for item in app.caption))
        app.run()
        self.assertEqual(self.calls, [])

    def test_frontend_does_not_import_or_load_models(self):
        source = APP.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or "").split(".")[0])
        self.assertFalse(imports.intersection({"torch", "joblib", "importlib", "src"}))
        self.assertNotIn("model.pth", source)
        self.assertNotIn("scaler.joblib", source)


if __name__ == "__main__":
    unittest.main()
