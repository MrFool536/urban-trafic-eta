"""Rebuild the step 7.5 acceptance evidence without training or changing caches.

Run from any directory with the project's Python:
    python scripts/accept_demo.py
    python scripts/accept_demo.py --live-url http://127.0.0.1:8000
The default checks real artifacts locally and replays their API responses in
Streamlit. Only --live-url enables real HTTP/Photon/OSRM checks. Recorded final
Test metrics are included as existing evidence, not recomputed or promoted to
pre-departure accuracy claims.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_demo import check_environment
from src.demo.settings import load_settings

DEFAULT_REPORT = "results/porto/demo/acceptance_current.json"
REQUIRED_SECTIONS = (
    "environment", "unit_tests", "model_evidence", "planned_replay",
    "historical_replay", "ui_replay", "artifact_integrity",
)
ARTIFACTS = (
    "models/porto/deeptte/full/model.pth",
    "models/porto/deeptte/full/scaler.joblib",
    "models/porto/deeptte/full/metadata.json",
    "results/porto/final_test/length_grouped_unpadded_v1/test_summary.json",
    "results/porto/final_test/length_grouped_unpadded_v1/test_comparison.csv",
    "results/porto/demo/inference_policy_freeze.json",
    "results/porto/demo/planned_route_snapshot.json",
    "results/porto/demo/audit/train_reference.json",
)
SOURCES = (
    "src/api/main.py", "src/api/historical.py", "src/demo/app.py",
    "src/demo/app_api.py", "src/demo/settings.py", "src/demo/verify_api.py",
    "src/demo/verify_ui.py", "src/demo/evidence.py",
    "src/porto/train lstm.py", "src/porto/train deeptte.py",
    "src/porto/inference.py",
    "src/porto/source_provenance.py",
    "scripts/accept_demo.py", "scripts/check_demo.py", "scripts/demo.py",
    "requirements-demo.txt",
)


def guarded(operation):
    try:
        result = operation()
        if not isinstance(result, dict) or result.get("status") not in {"pass", "fail", "skipped"}:
            raise ValueError("A check must return an explicit pass/fail/skipped status")
        return result
    except Exception as exc:
        return {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}


def skipped(reason):
    return {"status": "skipped", "reason": reason}


def file_state(relative_path, *, content=True):
    path = ROOT / relative_path
    if not path.is_file():
        return {"missing": True}
    stat = path.stat()
    result = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if content:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    return result


def inventory():
    # The large CSV/sequence cache is checked by metadata/stat here. The real
    # Historical API separately validates its contents and selected trip tensors.
    result = {name: file_state(name) for name in (*ARTIFACTS, *SOURCES)}
    from src.porto.source_provenance import MIGRATION
    for name in (MIGRATION, "results/porto/demo/source_names_20261205/original_sources.zip"):
        if (ROOT / name).is_file():
            result[name] = file_state(name)
    for name in (
        "test.csv", "lstm_cache/test_metadata.json", "lstm_cache/test_offsets.npy",
        "lstm_cache/test_sequence.bin", "lstm_cache/test_features.bin", "lstm_cache/test_targets.bin",
    ):
        relative = f"data/porto/processed/{name}"
        result[relative] = file_state(relative, content=False)
    return result


def unit_checks():
    command = [sys.executable, "-X", "utf8", "-m", "unittest", "discover", "-s", str(ROOT / "tests")]
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120, check=False,
    )
    output = result.stdout + result.stderr
    match = re.search(r"Ran (\d+) tests? in", output)
    count = int(match.group(1)) if match else 0
    return {
        "status": "pass" if result.returncode == 0 and count > 0 else "fail",
        "tests_run": count, "return_code": result.returncode,
        "command": command, "output_tail": output[-5000:],
    }


def api_checks(live_url):
    from src.demo import verify_api

    return {
        "planned_replay": guarded(verify_api.offline_checks),
        "historical_replay": guarded(verify_api.historical_checks),
        "live_planned": guarded(lambda: verify_api.live_checks(live_url)) if live_url else
            skipped("No --live-url supplied; public map services and running HTTP API were not checked."),
        "live_historical": guarded(lambda: verify_api.live_historical_checks(live_url)) if live_url else
            skipped("No --live-url supplied; running Historical HTTP endpoints were not checked."),
    }


def ui_checks(planned, historical):
    from src.demo.verify_ui import verify_ui

    response = planned["replay_response"]
    origin, destination = response["route_geometry"][0], response["route_geometry"][-1]
    planned_result = {
        "response": response, "departure_at": planned["snapshot"]["departure_at"],
        "origin": {"longitude": origin[0], "latitude": origin[1], "label": "Điểm đi Porto"},
        "destination": {"longitude": destination[0], "latitude": destination[1], "label": "Điểm đến Porto"},
    }
    return verify_ui(planned_result, historical["replay_response"], historical["info"])


def final_status(sections, *, live_requested):
    required = REQUIRED_SECTIONS + (("live_planned", "live_historical") if live_requested else ())
    if any(sections.get(name, {}).get("status") != "pass" for name in required):
        return "fail"
    if any(section.get("status") == "fail" for section in sections.values()):
        return "fail"
    return "pass"


def run_acceptance(live_url=None):
    before = inventory()
    settings = load_settings()
    from src.demo.evidence import collect_model_evidence

    sections = {
        "environment": guarded(lambda: check_environment(settings, include_historical=True)),
        "model_evidence": guarded(collect_model_evidence),
    }
    if sections["environment"]["status"] == "pass":
        sections["unit_tests"] = guarded(unit_checks)
        sections.update(api_checks(live_url))
        if all(sections[name]["status"] == "pass" for name in ("planned_replay", "historical_replay")):
            sections["ui_replay"] = guarded(lambda: ui_checks(sections["planned_replay"], sections["historical_replay"]))
        else:
            sections["ui_replay"] = skipped("Real-artifact API replay failed; no substitute UI data was used.")
    else:
        for name in ("unit_tests", "planned_replay", "historical_replay", "ui_replay", "live_planned", "live_historical"):
            sections[name] = skipped("Required environment checks failed.")
    after = inventory()
    changed = [name for name in before if before[name] != after.get(name)]
    sections["artifact_integrity"] = {
        "status": "fail" if changed else "pass", "changed_files": changed,
        "files_checked": len(before), "inventory": after,
        "note": "SHA256 for code/model/evidence; size and mtime for the large Test CSV/cache.",
    }
    return {
        "step": "current_demo", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "local_artifacts_and_live_api" if live_url else "local_artifacts_only",
        "live_requested": bool(live_url), "live_base_url": live_url,
        "status": final_status(sections, live_requested=bool(live_url)),
        "pre_departure_accuracy_verified": False,
        "notes": [
            "Final Test metrics are existing recorded offline-known-route results; full Test evaluation was not rerun.",
            "UI checks replay freshly verified real API responses; they are not browser/network traffic.",
            "Planned Route accuracy against actual trip times remains unverified. OSRM reference times stay hidden in the demo UI.",
        ],
        "sections": sections,
    }


def report_path(value):
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to((ROOT / "results/porto/demo").resolve()) or path.suffix.lower() != ".json":
        raise ValueError("Báo cáo phải là file .json trong results/porto/demo/.")
    return path


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-url", help="Also test the running API and public map services")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="JSON output below project results/porto/demo/")
    args = parser.parse_args(argv)
    try:
        output = report_path(args.report)
        url = load_settings({"URBAN_ETA_API_URL": args.live_url}).api_url if args.live_url is not None else None
        report = run_acceptance(url)
    except Exception as exc:
        print(f"Không thể hoàn tất nghiệm thu: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Acceptance ({report['scope']}): {report['status'].upper()}")
    for name, section in report["sections"].items():
        print(f"  {section['status'].upper()}: {name}")
        if section["status"] == "fail":
            print(f"    {section.get('error', 'Xem chi tiết trong báo cáo JSON.')}")
    print(f"Report: {output}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
