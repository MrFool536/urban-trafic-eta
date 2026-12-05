"""Read-only checks for the local demo; no services, installs, or cache rebuilds.

Run with the intended Python environment from any working directory:
    python scripts/check_demo.py [--include-historical] [--json [PATH]]
Relative report paths are resolved from the project root. Reports may only be
written under results/ and only when --json is explicitly supplied.
"""

import argparse
import ast
import csv
import importlib
import importlib.metadata
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEPENDENCIES = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("requests", "requests"),
    ("torch", "torch"),
    ("joblib", "joblib"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("streamlit", "streamlit"),
    ("pydeck", "pydeck"),
    ("tzdata", "tzdata"),
    ("psutil", "psutil"),
    ("httpx", "httpx"),
)
SOURCE_FILES = (
    "src/api/main.py", "src/api/historical.py", "src/demo/app_api.py",
    "src/demo/settings.py", "src/porto/train lstm.py", "src/porto/train deeptte.py",
    "src/porto/inference.py",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _record(checks, name, operation):
    try:
        details = operation()
        checks.append({"name": name, "status": "pass", "details": details})
        return details
    except Exception as exc:
        checks.append({
            "name": name, "status": "fail",
            "details": {"error": f"{type(exc).__name__}: {exc}"},
        })
        return None


def _skip(checks, name, reason, **details):
    checks.append({"name": name, "status": "skip", "details": {"reason": reason, **details}})


def _import_dependencies(checks):
    modules = {}
    for module_name, distribution in DEPENDENCIES:
        def import_one(module_name=module_name, distribution=distribution):
            module = importlib.import_module(module_name)
            version = importlib.metadata.version(distribution)
            if module_name == "pydantic":
                _require(hasattr(module, "AwareDatetime"), "Pydantic phải hỗ trợ AwareDatetime")
            modules[module_name] = module
            return {"module": module_name, "distribution": distribution, "version": version}
        _record(checks, f"dependency:{distribution}", import_one)
    return modules


def _source_files():
    missing = [name for name in SOURCE_FILES if not (ROOT / name).is_file()]
    _require(not missing, "Thiếu mã nguồn: " + ", ".join(missing))
    for name in SOURCE_FILES:
        ast.parse((ROOT / name).read_text(encoding="utf-8-sig"), filename=name)
    return {"files": list(SOURCE_FILES), "syntax": "valid; modules were not executed"}


def _model_files():
    folder = ROOT / "models/porto/deeptte/full"
    names = ("model.pth", "scaler.joblib", "metadata.json")
    missing = [name for name in names if not (folder / name).is_file()]
    _require(not missing, "Thiếu artifact: " + ", ".join(missing))
    sizes = {name: (folder / name).stat().st_size for name in names}
    _require(all(size > 0 for size in sizes.values()), "Artifact rỗng: " + str(sizes))
    return {"directory": str(folder), "files_bytes": sizes, "model_weights_loaded": False}


def _literal_assignment(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Không tìm thấy {name} trong {path.name}")


def _feature_schema():
    baseline = ROOT / "src/porto/train lstm.py"
    features = _literal_assignment(baseline, "FEATURES")
    sequence_features = _literal_assignment(baseline, "SEQUENCE_FEATURES")
    cache_version = _literal_assignment(baseline, "CACHE_VERSION")
    api_features = _literal_assignment(ROOT / "src/api/main.py", "FEATURES")
    metadata = json.loads((ROOT / "models/porto/deeptte/full/metadata.json").read_text(encoding="utf-8"))
    _require(isinstance(metadata, dict), "Model metadata phải là JSON object")
    _require(
        isinstance(features, list) and len(features) == 10
        and all(isinstance(name, str) for name in features)
        and len(set(features)) == 10,
        "Train phải có 10 tabular features không trùng tên",
    )
    _require(sequence_features == ["x_km", "y_km", "dx_km", "dy_km"], "Sai thứ tự sequence features")
    _require(features == api_features == metadata.get("features"), "Thứ tự features của API, Train và model metadata không khớp")
    _require(metadata.get("target_transform") == "log1p", "Model metadata không khai báo target_transform=log1p")
    return {
        "features": features,
        "sequence_features": sequence_features,
        "cache_version": cache_version,
        "train_rows": metadata.get("train_rows"),
        "target_transform": metadata["target_transform"],
    }


def _scaler_compatibility(modules, feature_count):
    np = modules["numpy"]
    joblib = modules["joblib"]
    preprocessing = importlib.import_module("sklearn.preprocessing")
    warning_type = importlib.import_module("sklearn.exceptions").InconsistentVersionWarning
    runtime = importlib.metadata.version("scikit-learn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", warning_type)
        scaler = joblib.load(ROOT / "models/porto/deeptte/full/scaler.joblib")
    mismatches = [item for item in caught if issubclass(item.category, warning_type)]
    if mismatches:
        saved = getattr(mismatches[0].message, "original_sklearn_version", "unknown")
        raise ValueError(f"Scaler scikit-learn={saved}; runtime={runtime}. Dùng môi trường tương thích artifact đã lưu.")
    _require(isinstance(scaler, preprocessing.StandardScaler), "Artifact phải là StandardScaler")
    _require(int(scaler.n_features_in_) == feature_count, "Scaler có số features không tương thích")
    mean = np.asarray(scaler.mean_)
    scale = np.asarray(scaler.scale_)
    _require(
        mean.shape == scale.shape == (feature_count,)
        and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0),
        "Scaler chứa mean/scale không hợp lệ",
    )
    # sklearn's StandardScaler.__setstate__ emits InconsistentVersionWarning
    # whenever the serialized version differs; absence means the versions match.
    return {
        "artifact_scikit_learn": runtime,
        "runtime_scikit_learn": runtime,
        "version_check": "StandardScaler unpickle compatibility warning",
        "inconsistent_version_warnings": [],
        "features": int(scaler.n_features_in_),
    }


def _historical_paths():
    source = ROOT / "data/porto/processed/test.csv"
    cache = ROOT / "data/porto/processed/lstm_cache"
    paths = {
        "metadata": cache / "test_metadata.json",
        "offsets": cache / "test_offsets.npy",
        "sequence": cache / "test_sequence.bin",
        "features": cache / "test_features.bin",
        "targets": cache / "test_targets.bin",
    }
    return source, paths


def _historical_metadata(schema, np):
    source, paths = _historical_paths()
    missing = [str(path.relative_to(ROOT)) for path in [source, *paths.values()] if not path.is_file()]
    _require(not missing, "Thiếu dữ liệu Historical: " + ", ".join(missing))
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    _require(isinstance(metadata, dict), "Test cache metadata phải là JSON object")
    source_stat = source.stat()
    signature = {
        "version": schema["cache_version"],
        "source_bytes": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "features": schema["features"],
        "sequence_features": schema["sequence_features"],
    }
    for name, expected in signature.items():
        _require(metadata.get(name) == expected, f"Test cache không tương thích: {name}")
    rows, points = metadata.get("rows"), metadata.get("points")
    _require(type(rows) is int and rows > 0, "Số dòng Test cache không hợp lệ")
    _require(type(points) is int and points > 0, "Số điểm Test cache không hợp lệ")
    for name, expected in {
        "sequence": points * 4 * 4, "features": rows * 10 * 4, "targets": rows * 4,
    }.items():
        _require(paths[name].stat().st_size == expected, f"Sai kích thước {paths[name].name}")
    offsets = np.load(paths["offsets"], mmap_mode="r", allow_pickle=False)
    try:
        _require(
            offsets.dtype == np.dtype(np.int64) and offsets.shape == (rows + 1,),
            "Sai kiểu hoặc kích thước Test offsets",
        )
        _require(
            paths["offsets"].stat().st_size == offsets.offset + offsets.nbytes,
            "Sai kích thước test_offsets.npy",
        )
        _require(int(offsets[0]) == 0 and int(offsets[-1]) == points, "Sai biên Test offsets")
        lengths = np.diff(offsets)
        _require(np.all((lengths >= 3) & (lengths <= 256)), "Test sequence phải có từ 3 đến 256 điểm")
    finally:
        mapping = getattr(offsets, "_mmap", None)
        if mapping is not None:
            mapping.close()
    with source.open("rb") as handle:
        header = next(csv.reader([handle.readline().decode("utf-8-sig")], strict=True))
    required = set(schema["features"]) | {"trip_id", "trajectory_json", "duration_seconds"}
    _require(required <= set(header), "Test CSV thiếu cột bắt buộc")
    return {
        "rows": rows, "points": points,
        "source_bytes": source_stat.st_size,
        "validation": "metadata, source signature, file sizes, offsets, CSV header",
        "note": "Không quét toàn bộ CSV hoặc nội dung sequence; backend sẽ kiểm tra chi tiết khi mở Historical.",
    }


def check_environment(settings, include_historical=False):
    """Return checks without network, model initialization, or filesystem writes."""
    checks = []
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "historical_required": bool(include_historical),
        "checks": checks,
    }

    def python_version():
        _require(sys.version_info >= (3, 10), "Demo yêu cầu Python >= 3.10; môi trường đã kiểm chứng dùng 3.12.9")
        return {"minimum": "3.10", "tested": "3.12.9", "current": platform.python_version()}

    def configuration():
        values = {name: getattr(settings, name) for name in (
            "api_host", "api_port", "ui_host", "ui_port", "api_url", "api_bind_url", "ui_url",
        )}
        report["configuration"] = values
        return values

    _record(checks, "python_version", python_version)
    _record(checks, "configuration", configuration)
    modules = _import_dependencies(checks)
    _record(checks, "porto_timezone", lambda: {"zone": str(ZoneInfo("Europe/Lisbon"))})
    _record(checks, "source_files", _source_files)
    _record(checks, "model_files", _model_files)
    schema = _record(checks, "model_feature_schema", _feature_schema)
    if schema is not None and all(name in modules for name in ("numpy", "joblib", "sklearn")):
        _record(checks, "scaler_compatibility", lambda: _scaler_compatibility(modules, len(schema["features"])))
    else:
        _skip(checks, "scaler_compatibility", "Cần model metadata và numpy/joblib/scikit-learn hợp lệ")
    if include_historical:
        if schema is not None and "numpy" in modules:
            _record(checks, "historical_metadata", lambda: _historical_metadata(schema, modules["numpy"]))
        else:
            _skip(checks, "historical_metadata", "Cần feature schema và numpy hợp lệ")
    else:
        source, paths = _historical_paths()
        missing = [str(path.relative_to(ROOT)) for path in [source, *paths.values()] if not path.is_file()]
        _skip(
            checks, "historical_metadata",
            "Historical là tùy chọn; dùng --include-historical để yêu cầu kiểm tra.",
            missing_files=missing,
        )
    report["status"] = "fail" if any(item["status"] == "fail" for item in checks) else "pass"
    return report


def _report_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    results_root = (ROOT / "results").resolve()
    _require(path.is_relative_to(results_root) and path.suffix.lower() == ".json", "JSON report phải nằm trong thư mục results/ của dự án và có đuôi .json")
    return path


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-historical", action="store_true", help="Yêu cầu dữ liệu và cache Porto Test hợp lệ")
    parser.add_argument("--json", nargs="?", const="results/porto/demo/environment_check.json", metavar="PATH", help="Ghi JSON report trong results/ (mặc định results/porto/demo/environment_check.json)")
    args = parser.parse_args(argv)
    try:
        output = _report_path(args.json) if args.json is not None else None
    except ValueError as exc:
        parser.error(str(exc))
    try:
        from src.demo.settings import load_settings
        settings = load_settings()
    except ValueError as exc:
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "fail",
            "checks": [{"name": "configuration", "status": "fail", "details": {"error": str(exc)}}],
        }
    else:
        report = check_environment(settings, include_historical=args.include_historical)
    print(f"Environment: {report['status'].upper()}")
    for item in report["checks"]:
        print(f"  {item['status'].upper()}: {item['name']}")
        if item["status"] == "fail":
            print(f"    {item['details']['error']}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Report: {output}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
