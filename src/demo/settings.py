"""Shared local-demo configuration; importing this module never reads artifacts.

Bind addresses are loopback-only. ``api_url`` is the frontend's client URL and
may point to a separately managed backend. Local process runners should probe
``api_bind_url`` and validate that the client URL reaches their managed API.
"""

import ipaddress
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = ROOT / "src" / "porto" / "train deeptte.py"
MODEL_DIR = ROOT / "models" / "porto" / "deeptte" / "full"
REFERENCE_FILE = ROOT / "results" / "porto" / "demo" / "audit" / "train_reference.json"
HISTORICAL_SOURCE_FILE = ROOT / "data" / "porto" / "processed" / "test.csv"
HISTORICAL_CACHE_DIR = ROOT / "data" / "porto" / "processed" / "lstm_cache"


def current_porto_time():
    """Capture an unambiguous current instant for the saved model's features."""
    return datetime.now(timezone.utc).astimezone(ZoneInfo("Europe/Lisbon"))


def _http_url(host, port):
    authority = f"[{host}]" if ":" in host else host
    return f"http://{authority}:{port}"


@dataclass(frozen=True)
class Settings:
    api_host: str
    api_port: int
    ui_host: str
    ui_port: int
    api_url: str

    @property
    def api_bind_url(self):
        return _http_url(self.api_host, self.api_port)

    @property
    def ui_url(self):
        return _http_url(self.ui_host, self.ui_port)


def _host(environ, name):
    value = environ.get(name, "127.0.0.1")
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ValueError(f"{name} phải là địa chỉ loopback, không có khoảng trắng.")
    if value.lower() == "localhost":
        return "localhost"
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValueError(f"{name} chỉ hỗ trợ localhost hoặc IP loopback.") from exc
    if not address.is_loopback or "%" in value:
        raise ValueError(f"{name} chỉ hỗ trợ localhost hoặc IP loopback.")
    return str(address)


def _port(environ, name, default):
    value = environ.get(name, str(default))
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{name} phải là số nguyên từ 1 đến 65535.")
    port = int(value)
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} phải là số nguyên từ 1 đến 65535.")
    return port


def _api_url(value):
    name = "URBAN_ETA_API_URL"
    if not isinstance(value, str) or not value or any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value
    ):
        raise ValueError(f"{name} phải là URL HTTP(S), không có khoảng trắng.")
    try:
        parts = urlsplit(value)
        port = parts.port
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or "?" in value
            or "#" in value
            or "\\" in value
            or parts.netloc.endswith(":")
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError("invalid base URL")
    except ValueError as exc:
        raise ValueError(
            f"{name} phải là URL HTTP(S) cơ sở, không có user/password, query hoặc fragment."
        ) from exc
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def _same_bind_host(first, second):
    if first == second:
        return True
    return "localhost" in {first, second} and {first, second}.issubset(
        {"localhost", "127.0.0.1", "::1"}
    )


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Validate an explicit environment mapping, or the current process env.

    Missing keys use local defaults; explicitly empty or malformed values fail
    with ``ValueError``. An API URL override does not change bind host/port.
    """
    environ = os.environ if environ is None else environ
    api_host = _host(environ, "URBAN_ETA_API_HOST")
    api_port = _port(environ, "URBAN_ETA_API_PORT", 8000)
    ui_host = _host(environ, "URBAN_ETA_UI_HOST")
    ui_port = _port(environ, "URBAN_ETA_UI_PORT", 8502)
    if api_port == ui_port and _same_bind_host(api_host, ui_host):
        raise ValueError("URBAN_ETA_API_PORT và URBAN_ETA_UI_PORT phải khác nhau trên cùng host.")
    api_url = _api_url(environ.get("URBAN_ETA_API_URL", _http_url(api_host, api_port)))
    return Settings(
        api_host=api_host, api_port=api_port,
        ui_host=ui_host, ui_port=ui_port, api_url=api_url,
    )
