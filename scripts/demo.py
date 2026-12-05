"""Manage this project's local API/UI pair without taking over existing servers.

Run with the project's virtual-environment Python, from any working directory:
    python scripts/demo.py start
    python scripts/demo.py status
    python scripts/demo.py stop
"""

import argparse
import copy
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil

from src.demo.settings import load_settings

RUNTIME_DIR = ROOT / "results/porto/demo/runtime"
REGISTRY_FILE = RUNTIME_DIR / "processes.json"
SERVICE_NAMES = ("api", "ui")


class DemoError(RuntimeError):
    pass


def configuration(settings):
    return {name: getattr(settings, name) for name in (
        "api_host", "api_port", "ui_host", "ui_port", "api_url",
    )}


def settings_from_record(record):
    values = record.get("configuration")
    if not isinstance(values, dict):
        raise DemoError("Bản ghi runtime thiếu cấu hình hợp lệ.")
    try:
        return load_settings({
            f"URBAN_ETA_{key.upper()}": str(value) for key, value in values.items()
        })
    except (ValueError, TypeError) as exc:
        raise DemoError(f"Cấu hình trong bản ghi runtime không hợp lệ: {exc}") from exc


def commands(settings):
    python = [sys.executable, "-X", "utf8", "-m"]
    return {
        "api": [*python, "uvicorn", "src.api.main:app", "--host", settings.api_host,
                "--port", str(settings.api_port)],
        "ui": [*python, "streamlit", "run", str(ROOT / "src/demo/app_api.py"),
               "--server.address", settings.ui_host, "--server.port", str(settings.ui_port),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"],
    }


def validate_pair(settings):
    parsed = urlsplit(settings.api_url)
    hostname = (parsed.hostname or "").lower()
    bind_host = settings.api_host.lower()
    same_bind = hostname == bind_host or (
        "localhost" in (hostname, bind_host)
        and hostname in ("localhost", "127.0.0.1", "::1")
        and bind_host in ("localhost", "127.0.0.1", "::1")
    )
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if (parsed.scheme != "http" or not same_bind or port != settings.api_port
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or parsed.username or parsed.password):
        raise DemoError(
            "Runner cần URBAN_ETA_API_URL dùng HTTP loopback, cùng API port và không có path. "
            "Bỏ biến này hoặc đặt trùng API cục bộ trước khi start."
        )


def read_registry():
    if not REGISTRY_FILE.is_file():
        return None
    try:
        record = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        valid = (
            isinstance(record, dict) and record.get("version") == 1
            and isinstance(record.get("root"), str)
            and Path(record["root"]).resolve() == ROOT.resolve()
            and isinstance(record.get("services"), dict)
            and set(record["services"]) <= set(SERVICE_NAMES)
        )
        if not valid:
            raise ValueError("sai định dạng hoặc project root")
        settings_from_record(record)
        return record
    except (OSError, ValueError, TypeError) as exc:
        raise DemoError(f"Không đọc được bản ghi {REGISTRY_FILE}: {exc}") from exc


def write_registry(record):
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    temporary = REGISTRY_FILE.with_name(f"{REGISTRY_FILE.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, REGISTRY_FILE)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def registry_lock():
    """OS file locks release on process exit, including an interrupted command."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with (RUNTIME_DIR / "manager.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DemoError("Một lệnh demo khác đang chạy. Hãy thử lại sau.") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def command_matches(actual, expected):
    # Windows venv launchers and their real Python child use different argv[0].
    # The entire module/argument sequence must still match exactly.
    return (
        isinstance(actual, list) and len(actual) == len(expected)
        and all(isinstance(token, str) for token in actual)
        and actual[1:] == expected[1:]
        and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", Path(actual[0]).name.lower()) is not None
    )


def capture_identity(process, expected):
    with process.oneshot():
        command = process.cmdline()
        cwd = process.cwd()
        created = process.create_time()
    if not command_matches(command, expected) or Path(cwd).resolve() != ROOT.resolve():
        return None
    return {"pid": process.pid, "create_time": created, "cmdline": command, "cwd": cwd}


def identity_status(identity, expected, process=None):
    if not isinstance(identity, dict):
        return "invalid"
    pid, created = identity.get("pid"), identity.get("create_time")
    if (type(pid) is not int or pid <= 0 or type(created) not in (int, float)
            or not math.isfinite(created) or created <= 0
            or not command_matches(identity.get("cmdline"), expected)
            or not isinstance(identity.get("cwd"), str)
            or Path(identity["cwd"]).resolve() != ROOT.resolve()):
        return "invalid"
    try:
        if process is None:
            process = psutil.Process(pid)
        if process.pid != pid:
            return "identity_changed"
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return "missing"
        with process.oneshot():
            if (abs(process.create_time() - created) > 0.001
                    or process.cmdline() != identity["cmdline"]
                    or Path(process.cwd()).resolve() != ROOT.resolve()):
                return "identity_changed"
        return "owned"
    except psutil.NoSuchProcess:
        return "missing"
    except (psutil.AccessDenied, OSError):
        return "unverifiable"


def entry_status(entry, expected):
    if not isinstance(entry, dict) or entry.get("command") != expected or not isinstance(entry.get("processes"), list):
        return {"owned": False, "states": ["invalid"], "pids": []}
    states = [identity_status(identity, expected) for identity in entry["processes"]]
    pids = [identity["pid"] for identity, state in zip(entry["processes"], states) if state == "owned"]
    return {"owned": bool(pids), "states": states, "pids": pids}


def refresh_entry(entry, allow_new_launcher=False):
    expected = entry["command"]
    identities = {(item["pid"], item["create_time"]): item for item in entry["processes"]}
    roots = {}
    for identity in entry["processes"]:
        try:
            process = psutil.Process(identity["pid"])
            if identity_status(identity, expected, process=process) == "owned":
                roots[(identity["pid"], identity["create_time"])] = (process, identity)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    if allow_new_launcher:
        # Only called while holding the new Popen handle during startup. A PID
        # read from an older registry must never grant ownership to a new process.
        if not any(identity["pid"] == entry["launcher_pid"] for _, identity in roots.values()):
            try:
                process = psutil.Process(entry["launcher_pid"])
                identity = capture_identity(process, expected)
                if identity is not None:
                    roots[(identity["pid"], identity["create_time"])] = (process, identity)
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
    for process, root_identity in roots.values():
        try:
            if identity_status(root_identity, expected, process=process) != "owned":
                continue
            # Retain the checked Process instance through children(), whose
            # psutil PID-reuse guard refers to this instance's creation time.
            identities[(root_identity["pid"], root_identity["create_time"])] = root_identity
            for candidate in process.children(recursive=True):
                try:
                    identity = capture_identity(candidate, expected)
                    if identity is not None:
                        identities[(identity["pid"], identity["create_time"])] = identity
                except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    entry["processes"] = list(identities.values())


def probe_service(name, settings):
    url = settings.api_bind_url + "/health" if name == "api" else settings.ui_url + "/_stcore/health"
    try:
        with urlopen(url, timeout=1.0) as response:
            body = response.read(65536).decode("utf-8")
            if response.status != 200:
                return {"ready": False, "url": url, "reason": f"HTTP {response.status}"}
        if name == "api":
            result = json.loads(body)
            ready = (isinstance(result, dict) and result.get("status") == "ok"
                     and result.get("model") == "DeepTTE-inspired"
                     and {"offline_historical_route", "planned_route_experimental"}.issubset(result.get("supported_modes", [])))
        else:
            ready = body.strip().lower() == "ok"
        return {"ready": ready, "url": url, "reason": "sẵn sàng" if ready else "phản hồi không đúng ứng dụng"}
    except (OSError, URLError, ValueError, TypeError) as exc:
        return {"ready": False, "url": url, "reason": type(exc).__name__}


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def status(settings):
    record = read_registry()
    tracked = settings_from_record(record) if record else settings
    expected = commands(tracked)
    services = {}
    for name in SERVICE_NAMES:
        ownership = entry_status(record["services"][name], expected[name]) if record and name in record["services"] else {
            "owned": False, "states": [], "pids": [],
        }
        services[name] = {**probe_service(name, tracked), **ownership}
    return {"configuration": configuration(tracked), "services": services, "registry": str(REGISTRY_FILE)}


def preflight(settings):
    from scripts.check_demo import check_environment
    report = check_environment(settings, include_historical=False)
    if report.get("status") != "pass":
        failed = [item["name"] for item in report.get("checks", []) if item.get("status") == "fail"]
        raise DemoError("Kiểm tra môi trường thất bại: " + ", ".join(failed) + ". Chạy scripts/check_demo.py để xem chi tiết.")


def launch_service(name, settings, command):
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    logfile = RUNTIME_DIR / f"{name}.log"
    environment = dict(os.environ)
    environment.update({f"URBAN_ETA_{key.upper()}": str(value) for key, value in configuration(settings).items()})
    environment.update({"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    with logfile.open("ab") as output:
        process = subprocess.Popen(
            command, cwd=str(ROOT), env=environment, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, close_fds=True, **options,
        )
    entry = {"command": command, "launcher_pid": process.pid, "processes": [], "log": str(logfile)}
    return process, entry


def wait_ready(name, settings, entry, process, record, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        refresh_entry(entry, allow_new_launcher=process.poll() is None)
        write_registry(record)
        ownership = entry_status(entry, entry["command"])
        if ownership["owned"] and probe_service(name, settings)["ready"]:
            return
        if process.poll() is not None and not ownership["owned"]:
            break
        time.sleep(0.25)
    raise DemoError(f"{name.upper()} chưa sẵn sàng sau {timeout:g}s. Xem log: {entry['log']}")


def terminate_entry(entry):
    """Verify identity immediately before each signal, including force-kill."""
    refresh_entry(entry)
    refused = []
    identities = list(reversed(entry["processes"]))
    waiting = []
    for identity in identities:
        try:
            process = psutil.Process(identity["pid"])
            state = identity_status(identity, entry["command"], process=process)
            if state == "owned":
                # Use the exact object that was checked. Reconstructing it from
                # a PID here would reset psutil's PID-reuse protection.
                process.terminate()
                waiting.append((process, identity))
            elif state != "missing":
                refused.append(identity.get("pid"))
        except psutil.NoSuchProcess:
            pass
        except (psutil.AccessDenied, OSError):
            refused.append(identity["pid"])
    if waiting:
        _, alive = psutil.wait_procs([process for process, _ in waiting], timeout=3)
        for process, identity in waiting:
            if process in alive:
                if identity_status(identity, entry["command"], process=process) == "owned":
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass
                    except (psutil.AccessDenied, OSError):
                        refused.append(identity["pid"])
                else:
                    refused.append(identity["pid"])
        psutil.wait_procs(alive, timeout=2)
    return list(dict.fromkeys(refused))


def start(settings, timeout=30.0):
    validate_pair(settings)
    with registry_lock():
        previous = read_registry()
        expected = commands(settings)
        record = copy.deepcopy(previous) if previous else {
            "version": 1, "root": str(ROOT), "configuration": configuration(settings), "services": {},
        }
        if previous and configuration(settings_from_record(previous)) != configuration(settings):
            old_commands = commands(settings_from_record(previous))
            if any(entry_status(entry, old_commands[name])["owned"] for name, entry in previous["services"].items()):
                raise DemoError("Runner đang quản lý một cấu hình khác. Dùng status và stop trước khi đổi port.")
            record = {"version": 1, "root": str(ROOT), "configuration": configuration(settings), "services": {}}
        missing = []
        for name in SERVICE_NAMES:
            entry = record["services"].get(name)
            owned = entry_status(entry, expected[name])["owned"] if entry else False
            if owned:
                if not probe_service(name, settings)["ready"]:
                    raise DemoError(f"{name.upper()} do runner quản lý đang chạy nhưng chưa sẵn sàng. Xem status/log hoặc stop rồi start.")
                continue
            host, port = (settings.api_host, settings.api_port) if name == "api" else (settings.ui_host, settings.ui_port)
            if port_open(host, port):
                raise DemoError(f"Port {host}:{port} đang được dùng bởi tiến trình chưa được runner xác nhận. Runner không dừng hoặc nhận quản lý tiến trình này; chọn port khác hoặc tự dừng server đó.")
            missing.append(name)
        if not missing:
            return {"status": "already_running", **status(settings)}
        preflight(settings)
        launched = []
        try:
            for name in missing:
                process, entry = launch_service(name, settings, expected[name])
                launched.append((name, process, entry))
                record["services"][name] = entry
                wait_ready(name, settings, entry, process, record, timeout)
            write_registry(record)
        except BaseException as startup_error:
            survivors = []
            for _, process, entry in reversed(launched):
                try:
                    terminate_entry(entry)
                    # Popen retains the Windows process handle. This fallback
                    # addresses only a just-launched process whose identity was
                    # not available yet, never a PID loaded from disk.
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=2)
                    if entry_status(entry, entry["command"])["owned"]:
                        survivors.append(entry)
                except (OSError, psutil.Error, subprocess.TimeoutExpired):
                    survivors.append(entry)
            if survivors:
                write_registry(record)
                raise DemoError(f"{startup_error} Một số tiến trình mới chưa dừng được; giữ bản ghi để chạy stop.") from startup_error
            elif previous is not None:
                write_registry(previous)
            else:
                REGISTRY_FILE.unlink(missing_ok=True)
            raise
        return {"status": "started", **status(settings)}


def stop():
    with registry_lock():
        record = read_registry()
        if record is None:
            return {"status": "not_managed", "message": "Không có tiến trình do runner ghi nhận; không dừng server khác."}
        settings = settings_from_record(record)
        expected = commands(settings)
        refused = []
        for name in reversed(SERVICE_NAMES):
            entry = record["services"].get(name)
            if entry is None:
                continue
            check = entry_status(entry, expected[name])
            if "invalid" in check["states"]:
                refused.append(name)
                continue
            failed_pids = terminate_entry(entry)
            if failed_pids or entry_status(entry, expected[name])["owned"]:
                refused.append(name)
            else:
                del record["services"][name]
        if record["services"]:
            write_registry(record)
        else:
            REGISTRY_FILE.unlink(missing_ok=True)
        if refused:
            raise DemoError("Không dừng tiến trình chưa xác nhận được danh tính: " + ", ".join(refused) + ". Bản ghi được giữ lại để kiểm tra.")
        return {"status": "stopped", "message": "Đã dừng các tiến trình do runner quản lý."}


def print_status(report):
    labels = {"started": "Đã khởi động demo.", "already_running": "Demo đã chạy sẵn và do runner quản lý."}
    if report.get("status") in labels:
        print(labels[report["status"]])
    if "configuration" in report:
        settings = settings_from_record(report)
        print(f"Giao diện: {settings.ui_url}")
        print(f"Swagger UI: {settings.api_bind_url}/docs")
    for name, service in report.get("services", {}).items():
        ownership = "runner quản lý" if service["owned"] else "chưa có danh tính được runner xác nhận"
        ready = "SẴN SÀNG" if service["ready"] else "CHƯA SẴN SÀNG"
        print(f"{name.upper()}: {ready}; {ownership}; {service['url']}")
        if service["pids"]:
            print("  PID đã xác nhận: " + ", ".join(map(str, service["pids"])))
    if "message" in report:
        print(report["message"])
    print(f"Log và bản ghi: {RUNTIME_DIR}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop"))
    parser.add_argument("--api-port", type=int, help="API port; overrides URBAN_ETA_API_PORT")
    parser.add_argument("--ui-port", type=int, help="Streamlit port; overrides URBAN_ETA_UI_PORT")
    parser.add_argument("--timeout", type=float, default=30.0, help="Readiness timeout per newly started service (seconds)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or not 1 <= args.timeout <= 120:
        parser.error("--timeout phải từ 1 đến 120 giây")
    try:
        if args.action == "stop":
            report = stop()
        else:
            existing = read_registry() if args.action == "status" else None
            if existing is not None:
                settings = settings_from_record(existing)
            else:
                environment = dict(os.environ)
                if args.api_port is not None:
                    environment["URBAN_ETA_API_PORT"] = str(args.api_port)
                if args.ui_port is not None:
                    environment["URBAN_ETA_UI_PORT"] = str(args.ui_port)
                settings = load_settings(environment)
            report = start(settings, args.timeout) if args.action == "start" else status(settings)
        print_status(report)
        if args.action == "status":
            return 0 if all(service["ready"] for service in report["services"].values()) else 1
        return 0
    except (DemoError, OSError, ValueError, ImportError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
