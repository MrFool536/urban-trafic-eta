"""Create a local handover ZIP from an explicit project-file allowlist.

No publishing, uploads, installation, training, or dataset copying occurs.
The environment is represented by requirements-demo.txt, never .venv files.
"""

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "urban-traffic-eta-demo-20261205-no-prefix"
POLICY = "length_grouped_unpadded_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_files():
    paths = [ROOT / name for name in ("README.md", "requirements-demo.txt", "requirements.txt")]
    for folder in ("src/api", "src/demo", "src/porto", "src/nyc", "scripts", "tests"):
        paths += sorted((ROOT / folder).glob("*.py"))
    paths += [ROOT / "src/analysis" / name for name in ("plot inference audit.py", "plot canonical test.py")]
    paths += sorted((ROOT / "results/report").glob("*.png"))
    paths += sorted((ROOT / "results/report").glob("*.csv"))
    # Saved Porto checkpoints and metadata, without any dataset or installed library.
    paths += sorted(p for p in (ROOT / "models/porto").rglob("*")
                    if p.is_file() and p.suffix in {".pth", ".joblib", ".json"})
    for name in (
        "results/report/experiment_summary.md", "results/report/porto_canonical_test_metrics.png",
        "results/report/porto_canonical_figure.json", "results/porto/baselines/run_config.json",
        "results/porto/demo/inference_policy_freeze.json", "results/porto/demo/validation_inference_audit.json",
        "results/porto/demo/final_test_reassessment.json", "results/porto/demo/inference_consistency_validation.png",
        "results/porto/demo/planned_route_snapshot.json", "results/porto/demo/audit/train_reference.json",
        "results/porto/demo/unseen_pair_check.json", "results/porto/demo/unseen_pair_candidates.json",
        "results/porto/demo/source_names_20261205/migration.json",
        "results/porto/demo/source_names_20261205/original_sources.zip",
        "results/porto/demo/source_names_no_prefix_20261205/migration.json",
        "results/porto/demo/source_names_no_prefix_20261205/request.json",
        "results/porto/demo/source_names_no_prefix_20261205/previous_sources.zip",
        f"results/porto/final_test/{POLICY}/test_summary.json",
        f"results/porto/final_test/{POLICY}/test_comparison.csv",
        f"results/porto/final_test/{POLICY}/final_test_report.md",
    ):
        paths.append(ROOT / name)
    return sorted(set(paths))


def main():
    report_file = ROOT / "results/porto/demo/acceptance_20261205_no_prefix.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if report.get("status") != "pass":
        raise ValueError("Successful current acceptance is required")
    if "sections" not in report:
        raise ValueError("Rebuild the package in the original workspace with the full acceptance report; portable summaries are read-only evidence")
    paths = selected_files()
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing or out-of-project handover file: {path}")
        if any(part in {".venv", ".git", "__pycache__", "data", "runtime"} for part in path.relative_to(ROOT).parts):
            raise ValueError("Forbidden handover path")
    sections = report["sections"]
    portable_acceptance = {
        "record_type": "portable_handover_summary",
        "generated_at_utc": report["generated_at_utc"], "status": report["status"],
        "scope": report["scope"], "pre_departure_accuracy_verified": False,
        "section_statuses": {key: value["status"] for key, value in sections.items()},
        "unit_tests": sections["unit_tests"]["tests_run"],
        "environment_checks": len(sections["environment"]["checks"]),
        "ui_replay_checks": len(sections["ui_replay"]["checks"]),
        "inference_policy": sections["model_evidence"]["inference_policy"],
        "recorded_metrics": sections["model_evidence"]["recorded_metrics"],
        "python": sections["environment"]["python"]["version"],
        "dependencies": {item["details"]["distribution"]: item["details"]["version"]
                         for item in sections["environment"]["checks"] if item["name"].startswith("dependency:")},
        "full_local_report_sha256": digest(report_file),
        "note": "Portable summary; absolute machine paths and local process logs are omitted. Full report remains in the original workspace.",
    }
    portable_text = json.dumps(portable_acceptance, ensure_ascii=False, indent=2)
    generated_names = ("results/porto/demo/acceptance_20261205.json",
                       "results/porto/demo/acceptance_20261205_renamed.json",
                       "results/porto/demo/acceptance_20261205_renamed_verified.json",
                       "results/porto/demo/acceptance_20261205_no_prefix.json",
                       "results/porto/demo/acceptance_handover_20261205.json")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "purpose": "local handover; no upload",
        "contents": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)} for p in paths],
        "excluded": ["datasets", ".venv and installed libraries", ".git", ".env", "runtime logs/PIDs", "large per-trip prediction CSVs"],
        "data_requirement": "Planned demo runs without dataset. Full Historical acceptance and Final Test reruns require original Porto CSV/cache and unchanged source timestamps/signatures.",
        "fresh_install_verified": False,
        "generated_contents": [{"path": name, "sha256": hashlib.sha256(portable_text.encode("utf-8")).hexdigest(),
                                "note": "Portable summary, not the full local report"} for name in generated_names],
    }
    output = ROOT / "dist" / f"{NAME}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Existing handover ZIP is preserved; choose a new version name")
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, f"{NAME}/{path.relative_to(ROOT).as_posix()}")
        archive.writestr(f"{NAME}/HANDOVER_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for name in generated_names:
            archive.writestr(f"{NAME}/{name}", portable_text)
    verification = {"path": output.relative_to(ROOT).as_posix(), "bytes": output.stat().st_size,
                    "sha256": digest(output), "project_files": len(paths), "archive_integrity": "not_checked_yet"}
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP integrity failed")
        for item in manifest["contents"]:
            raw = archive.read(f"{NAME}/{item['path']}")
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Packaged file hash differs")
    verification["archive_integrity"] = "pass"
    output.with_suffix(".json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
