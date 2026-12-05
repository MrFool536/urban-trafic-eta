"""Shared runtime configuration validates without loading the ML pipeline."""

import ast
import dataclasses
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from src.demo.settings import ROOT, load_settings


class SettingsTests(unittest.TestCase):
    def test_defaults_are_local_and_mapping_is_isolated(self):
        with patch.dict(os.environ, {"URBAN_ETA_API_PORT": "invalid"}):
            settings = load_settings({})
        self.assertEqual((settings.api_host, settings.api_port), ("127.0.0.1", 8000))
        self.assertEqual((settings.ui_host, settings.ui_port), ("127.0.0.1", 8502))
        self.assertEqual(settings.api_url, "http://127.0.0.1:8000")
        self.assertEqual(settings.api_bind_url, settings.api_url)
        self.assertEqual(settings.ui_url, "http://127.0.0.1:8502")
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])

    def test_custom_ports_derive_client_and_bind_urls(self):
        settings = load_settings({
            "URBAN_ETA_API_HOST": "localhost", "URBAN_ETA_API_PORT": "18000",
            "URBAN_ETA_UI_PORT": "18502",
        })
        self.assertEqual(settings.api_url, "http://localhost:18000")
        self.assertEqual(settings.api_bind_url, settings.api_url)
        self.assertEqual(settings.ui_url, "http://127.0.0.1:18502")

    def test_client_url_override_does_not_change_bind_settings(self):
        settings = load_settings({
            "URBAN_ETA_API_PORT": "18000",
            "URBAN_ETA_API_URL": "https://eta.example.org/porto/api/",
        })
        self.assertEqual(settings.api_url, "https://eta.example.org/porto/api")
        self.assertEqual(settings.api_bind_url, "http://127.0.0.1:18000")
        self.assertEqual(settings.api_port, 18000)

    def test_port_limits(self):
        settings = load_settings({"URBAN_ETA_API_PORT": "1", "URBAN_ETA_UI_PORT": "65535"})
        self.assertEqual((settings.api_port, settings.ui_port), (1, 65535))

    def test_invalid_ports_identify_the_environment_variable(self):
        for name in ("URBAN_ETA_API_PORT", "URBAN_ETA_UI_PORT"):
            for value in ("", "0", "65536", "-1", "8000.0", "+8000", " 8000", "abc", True):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    load_settings({name: value})

    def test_same_bind_address_cannot_use_the_same_port(self):
        cases = [
            {"URBAN_ETA_UI_PORT": "8000"},
            {"URBAN_ETA_API_HOST": "localhost", "URBAN_ETA_UI_PORT": "8000"},
            {
                "URBAN_ETA_API_HOST": "::1", "URBAN_ETA_UI_HOST": "0:0:0:0:0:0:0:1",
                "URBAN_ETA_UI_PORT": "8000",
            },
        ]
        for environ in cases:
            with self.subTest(environ=environ), self.assertRaisesRegex(ValueError, "khác nhau"):
                load_settings(environ)

    def test_distinct_bind_addresses_can_use_the_same_port(self):
        settings = load_settings({"URBAN_ETA_UI_HOST": "::1", "URBAN_ETA_UI_PORT": "8000"})
        self.assertEqual(settings.api_url, "http://127.0.0.1:8000")
        self.assertEqual(settings.ui_url, "http://[::1]:8000")

    def test_loopback_ipv6_urls_are_bracketed(self):
        settings = load_settings({"URBAN_ETA_API_HOST": "0:0:0:0:0:0:0:1"})
        self.assertEqual(settings.api_host, "::1")
        self.assertEqual(settings.api_bind_url, "http://[::1]:8000")
        self.assertEqual(settings.api_url, settings.api_bind_url)

    def test_bind_hosts_are_explicitly_loopback_only(self):
        for name in ("URBAN_ETA_API_HOST", "URBAN_ETA_UI_HOST"):
            for value in ("", "0.0.0.0", "::", "192.168.1.2", "example.org", "[::1]", "localhost ", True):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    load_settings({name: value})

    def test_invalid_client_urls_are_rejected(self):
        urls = [
            "", "localhost:8000", "ftp://localhost:8000", "http:///api",
            " http://localhost:8000", "http://localhost:8000/\n",
            "\x00http://localhost:8000", "http://localhost:8000/\x7f",
            "http://user:secret@localhost:8000", "http://@localhost:8000",
            "http://localhost:8000?token=value", "http://localhost:8000?",
            "http://localhost:8000#section", "http://localhost:8000#",
            "http://localhost:0", "http://localhost:65536", "http://localhost:abc",
            "http://localhost:", "http://localhost\\anotherhost:8000",
        ]
        for value in urls:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "URBAN_ETA_API_URL"):
                load_settings({"URBAN_ETA_API_URL": value})

    def test_https_ipv6_client_override_preserves_its_path(self):
        settings = load_settings({"URBAN_ETA_API_URL": "https://[::1]:18443/porto//"})
        self.assertEqual(settings.api_url, "https://[::1]:18443/porto")
        self.assertEqual(settings.api_port, 8000)

    def test_explicit_validation_reads_current_environment(self):
        with patch.dict(os.environ, {"URBAN_ETA_API_PORT": "invalid"}, clear=True):
            with self.assertRaisesRegex(ValueError, "URBAN_ETA_API_PORT"):
                load_settings()

    def test_settings_are_immutable(self):
        settings = load_settings({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            settings.api_port = 12345

    def test_settings_imports_only_standard_library_modules(self):
        tree = ast.parse((ROOT / "src" / "demo" / "settings.py").read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module.split(".")[0])
        self.assertTrue(modules.issubset(sys.stdlib_module_names))


if __name__ == "__main__":
    unittest.main()
