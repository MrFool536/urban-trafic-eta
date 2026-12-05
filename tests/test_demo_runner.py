"""Local launcher ownership and rollback tests; never spawn or stop real servers."""

import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from scripts import demo
from src.demo.settings import load_settings


class DemoRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.runtime = Path(temporary.name)
        patch.object(demo, "RUNTIME_DIR", self.runtime).start()
        patch.object(demo, "REGISTRY_FILE", self.runtime / "processes.json").start()
        self.addCleanup(patch.stopall)
        self.settings = load_settings({"URBAN_ETA_API_PORT": "8010", "URBAN_ETA_UI_PORT": "8510"})
        self.commands = demo.commands(self.settings)

    def entry(self, name, pid=12001):
        command = self.commands[name]
        return {
            "command": command, "launcher_pid": pid, "log": str(self.runtime / f"{name}.log"),
            "processes": [{"pid": pid, "create_time": 1000.0, "cmdline": command, "cwd": str(demo.ROOT)}],
        }

    def record(self, **entries):
        return {"version": 1, "root": str(demo.ROOT), "configuration": demo.configuration(self.settings), "services": entries}

    @staticmethod
    def ready(name, settings):
        return {"ready": True, "url": settings.api_bind_url if name == "api" else settings.ui_url, "reason": "ok"}

    def test_start_refuses_existing_unowned_port_even_if_app_is_healthy(self):
        with (
            patch.object(demo, "port_open", return_value=True),
            patch.object(demo, "probe_service", side_effect=self.ready),
            patch.object(demo, "launch_service") as launch,
            patch.object(demo, "preflight") as doctor,
        ):
            with self.assertRaises(demo.DemoError):
                demo.start(self.settings)
            launch.assert_not_called()
            doctor.assert_not_called()
        self.assertFalse(demo.REGISTRY_FILE.exists())

    def test_start_is_idempotent_for_verified_ready_services(self):
        demo.write_registry(self.record(api=self.entry("api"), ui=self.entry("ui", 12002)))
        with (
            patch.object(demo, "entry_status", return_value={"owned": True, "states": ["owned"], "pids": [12001]}),
            patch.object(demo, "probe_service", side_effect=self.ready),
            patch.object(demo, "launch_service") as launch,
            patch.object(demo, "preflight") as doctor,
        ):
            report = demo.start(self.settings)
        self.assertEqual(report["status"], "already_running")
        launch.assert_not_called()
        doctor.assert_not_called()

    def test_failure_rolls_back_only_new_ui_and_preserves_existing_api(self):
        before = self.record(api=self.entry("api"))
        demo.write_registry(before)
        new_ui = self.entry("ui", 12002)
        process = Mock()
        process.poll.return_value = 0

        def ownership(entry, _expected):
            api_owned = entry is not None and entry["command"] == self.commands["api"]
            return {"owned": api_owned, "states": ["owned"] if api_owned else ["missing"], "pids": [12001] if api_owned else []}

        with (
            patch.object(demo, "entry_status", side_effect=ownership),
            patch.object(demo, "probe_service", side_effect=self.ready),
            patch.object(demo, "port_open", return_value=False),
            patch.object(demo, "preflight"),
            patch.object(demo, "launch_service", return_value=(process, new_ui)),
            patch.object(demo, "wait_ready", side_effect=demo.DemoError("UI startup failed")),
            patch.object(demo, "terminate_entry", return_value=[]) as terminate,
        ):
            with self.assertRaisesRegex(demo.DemoError, "UI startup failed"):
                demo.start(self.settings)
        terminate.assert_called_once_with(new_ui)
        self.assertEqual(demo.read_registry(), before)

    def test_second_service_failure_rolls_back_both_new_services(self):
        api_entry, ui_entry = self.entry("api"), self.entry("ui", 12002)
        processes = [Mock(), Mock()]
        for process in processes:
            process.poll.return_value = 0
        with (
            patch.object(demo, "port_open", return_value=False),
            patch.object(demo, "preflight"),
            patch.object(demo, "entry_status", return_value={"owned": False}),
            patch.object(demo, "launch_service", side_effect=[(processes[0], api_entry), (processes[1], ui_entry)]),
            patch.object(demo, "wait_ready", side_effect=[None, demo.DemoError("UI failed")]),
            patch.object(demo, "terminate_entry", return_value=[]) as terminate,
        ):
            with self.assertRaisesRegex(demo.DemoError, "UI failed"):
                demo.start(self.settings)
        self.assertEqual([call.args[0] for call in terminate.call_args_list], [ui_entry, api_entry])
        self.assertFalse(demo.REGISTRY_FILE.exists())

    def test_partial_rollback_retains_ownership_metadata(self):
        process = Mock()
        process.poll.return_value = 0
        new_entry = self.entry("api")
        with (
            patch.object(demo, "port_open", return_value=False),
            patch.object(demo, "preflight"),
            patch.object(demo, "launch_service", return_value=(process, new_entry)),
            patch.object(demo, "wait_ready", side_effect=demo.DemoError("not ready")),
            patch.object(demo, "terminate_entry", side_effect=OSError("cannot terminate")),
        ):
            with self.assertRaisesRegex(demo.DemoError, "giữ bản ghi"):
                demo.start(self.settings)
        self.assertEqual(demo.read_registry()["services"]["api"], new_entry)

    def mock_process(self, entry, created=1000.0, command=None):
        process = MagicMock()
        process.pid = entry["launcher_pid"]
        process.is_running.return_value = True
        process.status.return_value = "running"
        process.create_time.return_value = created
        process.cmdline.return_value = command or entry["command"]
        process.cwd.return_value = str(demo.ROOT)
        return process

    def test_stop_refuses_reused_pid_even_with_same_command_and_cwd(self):
        entry = self.entry("api")
        before = self.record(api=entry)
        demo.write_registry(before)
        process = self.mock_process(entry, created=2000.0)
        with patch.object(demo.psutil, "Process", return_value=process):
            self.assertEqual(demo.identity_status(entry["processes"][0], entry["command"]), "identity_changed")
            with self.assertRaises(demo.DemoError):
                demo.stop()
        process.terminate.assert_not_called()
        process.kill.assert_not_called()
        self.assertEqual(demo.read_registry(), before)

    def test_stop_refuses_unrelated_command_with_same_pid_and_time(self):
        entry = self.entry("api")
        demo.write_registry(self.record(api=entry))
        process = self.mock_process(entry, command=[sys.executable, "unrelated.py"])
        with patch.object(demo.psutil, "Process", return_value=process):
            with self.assertRaises(demo.DemoError):
                demo.stop()
        process.terminate.assert_not_called()
        process.kill.assert_not_called()

    def test_refresh_does_not_adopt_unverified_launcher(self):
        entry = self.entry("api")
        before = copy.deepcopy(entry)
        with (
            patch.object(demo, "identity_status", return_value="identity_changed"),
            patch.object(demo.psutil, "Process"),
            patch.object(demo, "capture_identity") as capture,
        ):
            demo.refresh_entry(entry)
        capture.assert_not_called()
        self.assertEqual(entry, before)

    def test_terminate_keeps_the_validated_process_instance(self):
        entry = self.entry("api")
        checked = self.mock_process(entry)
        replacement = self.mock_process(entry, created=2000.0)
        with (
            patch.object(demo, "refresh_entry"),
            patch.object(demo.psutil, "Process", side_effect=[checked, replacement]) as lookup,
            patch.object(demo.psutil, "wait_procs", return_value=([checked], [])),
        ):
            self.assertEqual(demo.terminate_entry(entry), [])
        self.assertEqual(lookup.call_count, 1)
        checked.terminate.assert_called_once()
        replacement.terminate.assert_not_called()
        replacement.kill.assert_not_called()

    def test_refresh_retains_checked_instance_without_adopting_replacement(self):
        entry = self.entry("api")
        checked = self.mock_process(entry)
        checked.children.return_value = []
        replacement = self.mock_process(entry, created=2000.0)
        with patch.object(demo.psutil, "Process", side_effect=[checked, replacement]) as lookup:
            demo.refresh_entry(entry)
        self.assertEqual(lookup.call_count, 1)
        checked.children.assert_called_once_with(recursive=True)
        replacement.children.assert_not_called()
        self.assertEqual([identity["create_time"] for identity in entry["processes"]], [1000.0])

    def test_stop_without_registry_never_signals_processes(self):
        with patch.object(demo, "terminate_entry") as terminate:
            self.assertEqual(demo.stop()["status"], "not_managed")
        terminate.assert_not_called()

    def test_status_reports_ready_but_unowned_servers(self):
        with patch.object(demo, "probe_service", side_effect=self.ready):
            report = demo.status(self.settings)
        for service in report["services"].values():
            self.assertTrue(service["ready"])
            self.assertFalse(service["owned"])

    def test_start_rejects_remote_https_path_port_and_different_loopback(self):
        for url in ("http://example.com:8010", "https://127.0.0.1:8010", "http://127.0.0.1:8010/api",
                    "http://127.0.0.1:8000", "http://127.0.0.2:8010"):
            settings = load_settings({"URBAN_ETA_API_PORT": "8010", "URBAN_ETA_UI_PORT": "8510", "URBAN_ETA_API_URL": url})
            with self.subTest(url=url), self.assertRaises(demo.DemoError):
                demo.validate_pair(settings)
        same_other_loopback = load_settings({"URBAN_ETA_API_HOST": "127.0.0.2", "URBAN_ETA_API_PORT": "8010"})
        demo.validate_pair(same_other_loopback)

    def test_launcher_uses_current_python_project_cwd_and_hidden_windows(self):
        process = Mock(pid=12001)
        with patch.object(demo.subprocess, "Popen", return_value=process) as launch:
            demo.launch_service("api", self.settings, self.commands["api"])
        args, options = launch.call_args
        self.assertEqual(args[0][0], sys.executable)
        self.assertEqual(options["cwd"], str(demo.ROOT))
        self.assertEqual(options["env"]["URBAN_ETA_API_PORT"], "8010")
        self.assertEqual(options["env"]["URBAN_ETA_API_URL"], self.settings.api_url)
        self.assertEqual(options["stdin"], demo.subprocess.DEVNULL)
        if os.name == "nt":
            self.assertTrue(options["creationflags"] & demo.subprocess.CREATE_NO_WINDOW)
        else:
            self.assertTrue(options["start_new_session"])

    def test_command_validation_accepts_versioned_python_and_exact_arguments(self):
        expected = self.commands["api"]
        actual = [str(Path(sys.prefix) / "python3.12"), *expected[1:]]
        self.assertTrue(demo.command_matches(actual, expected))
        self.assertFalse(demo.command_matches([*actual, "--reload"], expected))
        self.assertFalse(demo.command_matches([str(Path(sys.prefix) / "other.exe"), *expected[1:]], expected))

    def test_health_requires_api_identifier_and_supported_modes(self):
        response = MagicMock()
        response.status = 200
        response.read.return_value = json.dumps({"status": "ok", "model": "other"}).encode()
        response.__enter__.return_value = response
        with patch.object(demo, "urlopen", return_value=response):
            self.assertFalse(demo.probe_service("api", self.settings)["ready"])
        response.read.return_value = json.dumps({
            "status": "ok", "model": "DeepTTE-inspired",
            "supported_modes": ["offline_historical_route", "planned_route_experimental"],
        }).encode()
        with patch.object(demo, "urlopen", return_value=response):
            self.assertTrue(demo.probe_service("api", self.settings)["ready"])

    def test_cli_status_uses_recorded_ports_even_with_invalid_current_environment(self):
        demo.write_registry(self.record(api=self.entry("api")))
        with (
            patch.dict(os.environ, {"URBAN_ETA_API_PORT": "invalid"}),
            patch.object(demo, "probe_service", side_effect=self.ready),
            patch.object(demo, "entry_status", return_value={"owned": False, "states": ["missing"], "pids": []}),
            redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(demo.main(["status"]), 0)


if __name__ == "__main__":
    unittest.main()
