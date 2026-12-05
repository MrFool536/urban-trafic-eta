"""Evaluate nine fixed saved models on Test under the frozen inference policy.

    python scripts/evaluate_final_test.py --threads 1 --batch-size 128

No training, cache rebuild, checkpoint selection, or policy selection occurs.
New outputs are kept separate from the archived dynamic-padding evaluation.
"""

import argparse
import csv
import gc
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POLICY = "length_grouped_unpadded_v1"
TRAIN_ROWS, VAL_ROWS, TEST_ROWS = 1079454, 229784, 229849
FREEZE_FILE = ROOT / "results/porto/demo/inference_policy_freeze.json"
METRICS = ("MAE_seconds", "RMSE_seconds", "MAPE_percent", "RMSLE")
SEQUENCE_SPECS = (
    ("LSTM", "lstm/full", "lstm", "TravelTimeLSTM", ()),
    ("Geo-Conv + LSTM", "geoconv_lstm/full", "geo", "GeoConvLSTM", ()),
    ("DeepTTE-inspired", "deeptte/full", "deep", "DeepTTEInspired", ()),
    ("Ablation base", "ablations/full/base", "ablation", "AblationModel", (False, False)),
    ("Ablation attention_only", "ablations/full/attention_only", "ablation", "AblationModel", (True, False)),
    ("Ablation local_only", "ablations/full/local_only", "ablation", "AblationModel", (False, True)),
    ("Ablation full", "ablations/full/full", "ablation", "AblationModel", (True, True)),
)
MODEL_NAMES = ("Random Forest", "ANN", *[spec[0] for spec in SEQUENCE_SPECS])
KNOWN_LEGACY_SCALER_SHA = "2b8503023f7baa79189ef8773bb10522e3fd0c2cde03107d3805a3bcb1b9041c"


class ArtifactVersionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path):
    return str(Path(path).relative_to(ROOT))


def fingerprints(paths):
    return {relative(path): {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in paths}


def stats(paths):
    return {relative(path): {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in paths}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project_path(value):
    path = Path(value)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT.resolve()), "Referenced file must remain inside the project")
    return resolved


def validate_frozen_sources(stored):
    from src.porto.source_provenance import verify_frozen_source
    required = {"models/porto/deeptte/full/model.pth", "models/porto/deeptte/full/scaler.joblib",
                "models/porto/deeptte/full/metadata.json", "src/porto/preprocess.py",
                "src/porto/train lstm.py", "src/porto/train deeptte.py", "src/porto/inference.py"}
    normalized = {name.replace("\\", "/"): entry for name, entry in stored.items()}
    resolved = {}
    for name, entry in normalized.items():
        try:
            path = verify_frozen_source(ROOT, name, entry.get("sha256"))
        except (ValueError, OSError, KeyError) as exc:
            raise ValueError(f"Frozen Validation source differs: {name}") from exc
        resolved[path.relative_to(ROOT).as_posix()] = {
            "bytes": path.stat().st_size, "sha256": sha256(path),
            "frozen_path": name, "frozen_sha256": entry["sha256"],
        }
    require(required <= resolved.keys(), "Frozen Validation source fingerprints are incomplete")
    return resolved


def validate_freeze(path=FREEZE_FILE):
    """This gate runs before any Test source/cache access."""
    freeze = load_json(path)
    require(freeze.get("status") == "frozen" and freeze.get("policy") == POLICY, "Inference policy is not frozen")
    require(freeze.get("selection_uses_targets") is False and freeze.get("selection_uses_test") is False, "Policy selection provenance is not acceptable")
    expected = {
        "inference_source_sha256": ROOT / "src/porto/inference.py",
        "checkpoint_sha256": ROOT / "models/porto/deeptte/full/model.pth",
        "scaler_sha256": ROOT / "models/porto/deeptte/full/scaler.joblib",
    }
    for key, artifact in expected.items():
        require(freeze.get(key) == sha256(artifact), f"Frozen fingerprint differs: {key}")
    audit_file = project_path(freeze["validation_audit"])
    require(sha256(audit_file) == freeze.get("validation_audit_sha256"), "Frozen Validation audit fingerprint differs")
    audit = load_json(audit_file)
    require(audit.get("status") == "pass" and audit.get("canonical_consistent") is True and audit.get("inputs_unchanged") is True, "Validation audit did not pass")
    full = audit.get("full_validation", {})
    require(full.get("status") == "pass" and full.get("scope") == "full_validation"
            and full.get("policy") == POLICY and full.get("rows") == VAL_ROWS and full.get("batch_size") == 128,
            "Frozen canonical full-Validation evidence is incomplete")
    accuracy = full.get("accuracy", {})
    require(accuracy.get("rows") == VAL_ROWS and accuracy.get("scope") == "full_validation"
            and all(np.isfinite(accuracy.get(key, np.nan)) for key in METRICS), "Invalid canonical Validation metrics")
    require(freeze.get("full_validation") == full, "Freeze manifest and Validation audit disagree")
    stored = validate_frozen_sources(audit.get("fingerprints_after", {}))
    for artifact in expected.values():
        key = artifact.relative_to(ROOT).as_posix()
        match = next((entry for name, entry in stored.items() if name.replace("\\", "/") == key), None)
        require(match is not None and match.get("sha256") == sha256(artifact), f"Validation used different artifact: {key}")
    return {"path": relative(path), "sha256": sha256(path), "policy": POLICY,
            "validation_audit": relative(audit_file), "validation_audit_sha256": sha256(audit_file),
            "canonical_validation": {"Model": "DeepTTE-inspired", **accuracy}, "frozen_sources": stored}


def strict_joblib_load(path):
    from sklearn.exceptions import InconsistentVersionWarning
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            return joblib.load(path)
    except InconsistentVersionWarning as exc:
        raise ArtifactVersionError(
            f"Incompatible scikit-learn artifact {path}: saved={exc.original_sklearn_version}, "
            f"runtime={exc.current_sklearn_version}. No artifact or environment was changed."
        ) from exc


def identical_normalization_state(original, reference):
    from sklearn.preprocessing import StandardScaler
    require(type(original) is StandardScaler and type(reference) is StandardScaler, "Compatibility is limited to StandardScaler")
    fields = {}
    for name in ("mean_", "scale_", "var_", "n_samples_seen_", "n_features_in_"):
        require(hasattr(original, name) and hasattr(reference, name), f"Scaler state missing: {name}")
        first, second = np.asarray(getattr(original, name)), np.asarray(getattr(reference, name))
        require(first.dtype == second.dtype and first.shape == second.shape and np.array_equal(first, second), f"Scaler state is not exactly identical: {name}")
        fields[name] = {"dtype": str(first.dtype), "shape": list(first.shape), "exact_equal": True}
    for name in ("with_mean", "with_std", "copy"):
        first, second = getattr(original, name), getattr(reference, name)
        require(type(first) is type(second) and first == second, f"Scaler flag differs: {name}")
        fields[name] = {"value": first, "exact_equal": True}
    first_present, second_present = hasattr(original, "feature_names_in_"), hasattr(reference, "feature_names_in_")
    require(first_present == second_present, "Scaler feature_names_in_ presence differs")
    if first_present:
        first, second = np.asarray(original.feature_names_in_), np.asarray(reference.feature_names_in_)
        require(first.dtype == second.dtype and first.shape == second.shape and np.array_equal(first, second), "Scaler feature names differ")
    fields["feature_names_in_"] = {"present": first_present, "exact_equal": True}
    return fields


def sequence_scaler(path, name, reference, allow_identical, resolutions):
    permitted = {"Ablation local_only": "local_only", "Ablation full": "full"}
    if (not allow_identical or name not in permitted or sha256(path) != KNOWN_LEGACY_SCALER_SHA
            or Path(path).parent.name != permitted[name]):
        return strict_joblib_load(path)
    from sklearn.exceptions import InconsistentVersionWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        original = joblib.load(path)
    warning_records = [{"category": item.category.__name__, "message": str(item.message),
                        "estimator": getattr(item.message, "estimator_name", None),
                        "saved_version": getattr(item.message, "original_sklearn_version", None),
                        "runtime_version": getattr(item.message, "current_sklearn_version", None)} for item in caught]
    require(bool(caught) and all(issubclass(item.category, InconsistentVersionWarning)
            and item.message.estimator_name == "StandardScaler"
            and item.message.original_sklearn_version == "1.9.0"
            and item.message.current_sklearn_version == "1.9.1" for item in caught), "Unapproved artifact compatibility warning")
    equivalence = identical_normalization_state(original, reference)
    validate_scaler(reference)
    reference_file = ROOT / "models/porto/deeptte/full/scaler.joblib"
    resolutions.append({"model": name, "original_artifact": relative(path), "original_sha256": sha256(path),
                        "warnings": warning_records, "normalization_state": equivalence,
                        "resolution": "use_warning_free_frozen_reference_scaler_for_identical_manual_float32_normalization",
                        "replacement_source": relative(reference_file), "replacement_sha256": sha256(reference_file),
                        "fit_or_resave_performed": False, "decision_before_test_access": True})
    return reference


def validate_scaler(scaler):
    mean, scale = np.asarray(scaler.mean_), np.asarray(scaler.scale_)
    require(int(scaler.n_features_in_) == 10 and mean.shape == scale.shape == (10,)
            and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0), "Invalid saved scaler state")


def load_evaluator():
    path = ROOT / "src/porto/evaluate test.py"
    spec = importlib.util.spec_from_file_location("porto_archived_final_test_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifact_paths():
    base = ROOT / "models/porto"
    paths = [base / name for name in ("random_forest.joblib", "ann_model.pth", "ann_scaler.joblib", "ann_metadata.json")]
    for _, folder, _, _, _ in SEQUENCE_SPECS:
        paths.extend(base / folder / name for name in ("model.pth", "scaler.joblib", "metadata.json"))
    paths.extend(ROOT / f"src/porto/{name}" for name in (
        "train baselines.py", "train lstm.py", "train geoconv.py", "train deeptte.py",
        "ablation.py", "evaluate test.py", "inference.py",
    ))
    paths += [ROOT / "scripts/evaluate_final_test.py", ROOT / "src/demo/app.py",
              ROOT / "results/porto/baselines/run_config.json", FREEZE_FILE]
    return paths


def preflight_models(evaluator, allow_identical=False, resolutions=None):
    if resolutions is None:
        resolutions = []
    modules = {key: evaluator.load_module(filename, f"canonical_final_{key}") for key, filename in (
        ("baseline", "train baselines.py"), ("lstm", "train lstm.py"), ("geo", "train geoconv.py"),
        ("deep", "train deeptte.py"), ("ablation", "ablation.py"),
    )}
    features = modules["baseline"].FEATURES
    require(len(features) == 10 and all(modules[name].FEATURES == features for name in ("lstm", "geo", "deep")), "Model feature schemas differ")
    baseline_config = load_json(ROOT / "results/porto/baselines/run_config.json")
    require(baseline_config.get("features") == features and baseline_config.get("train_used") == TRAIN_ROWS
            and baseline_config.get("validation_rows") == VAL_ROWS and baseline_config.get("test_used") is False,
            "Saved baseline selection metadata differs")
    ann_metadata = load_json(ROOT / "models/porto/ann_metadata.json")
    evaluator.verify_metadata(ann_metadata, "ANN", features, check_val=False)
    require(ann_metadata.get("target_transform") == "log1p", "ANN target transform differs")
    for name, folder, _, _, flags in SEQUENCE_SPECS:
        metadata = load_json(ROOT / "models/porto" / folder / "metadata.json")
        evaluator.verify_metadata(metadata, name, features)
        require(metadata.get("test_used") in (None, False), f"{name} metadata declares Test selection")
        if flags:
            require(metadata.get("stage") == "full" and metadata.get("variant") == folder.split("/")[-1]
                    and metadata.get("attention") == flags[0] and metadata.get("local") == flags[1], f"{name} ablation flags differ")
    # Deserialize every sklearn artifact before opening Test. Mismatches are fatal.
    loaded = {"Random Forest": strict_joblib_load(ROOT / "models/porto/random_forest.joblib")}
    rf = loaded["Random Forest"]
    require(isinstance(rf, dict) and rf.get("features") == features and rf.get("train_rows") == TRAIN_ROWS, "Saved Random Forest schema/training rows differ")
    loaded["ANN"] = strict_joblib_load(ROOT / "models/porto/ann_scaler.joblib")
    validate_scaler(loaded["ANN"])
    reference = strict_joblib_load(ROOT / "models/porto/deeptte/full/scaler.joblib")
    validate_scaler(reference)
    for name, folder, _, _, _ in SEQUENCE_SPECS:
        loaded[name] = reference if name == "DeepTTE-inspired" else sequence_scaler(
            ROOT / "models/porto" / folder / "scaler.joblib", name, reference, allow_identical, resolutions)
        validate_scaler(loaded[name])
    # Validate every checkpoint against its declared architecture before Test.
    import torch
    checkpoints = [("ANN", "ann_model.pth", modules["baseline"].TravelTimeANN(len(features)))]
    for name, folder, module_name, class_name, flags in SEQUENCE_SPECS:
        checkpoints.append((name, f"{folder}/model.pth", getattr(modules[module_name], class_name)(*flags)))
    for name, filename, model in checkpoints:
        model.load_state_dict(torch.load(ROOT / "models/porto" / filename, map_location="cpu", weights_only=True), strict=True)
        require(all(torch.isfinite(value).all() for value in model.state_dict().values()), f"Non-finite checkpoint: {name}")
    return modules, features, loaded


class TestCache:
    """Read existing Test arrays; no PortoDataset or ensure_cache call is used."""
    def __init__(self, source, directory, features, sequence_features, cache_version=1, expected_rows=TEST_ROWS):
        self.source, directory = Path(source), Path(directory)
        require(self.source.name == "test.csv", "Final evaluation requires test.csv")
        self.paths = {key: directory / f"test_{filename}" for key, filename in {
            "metadata": "metadata.json", "offsets": "offsets.npy", "sequence": "sequence.bin",
            "features": "features.bin", "targets": "targets.bin",
        }.items()}
        self._mappings = []
        try:
            self._open(features, sequence_features, cache_version, expected_rows)
        except BaseException:
            self.close()
            raise

    def _open(self, features, sequence_features, version, rows):
        require(all(path.is_file() for path in [self.source, *self.paths.values()]), "Saved Test source/cache is missing; no rebuild is permitted")
        metadata = load_json(self.paths["metadata"])
        stat = self.source.stat()
        signature = {"version": version, "source_bytes": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                     "features": list(features), "sequence_features": list(sequence_features)}
        require(isinstance(metadata, dict) and all(metadata.get(key) == value for key, value in signature.items()), "Test cache source/schema signature differs")
        self.rows, points = metadata.get("rows"), metadata.get("points")
        require(type(self.rows) is int and self.rows == rows and type(points) is int and points > 0, "Unexpected Test row/point counts")
        require(len(features) == 10 and list(sequence_features) == ["x_km", "y_km", "dx_km", "dy_km"], "Unexpected Test feature dimensions")
        for key, size in (("sequence", points * 16), ("features", rows * 40), ("targets", rows * 4)):
            require(self.paths[key].stat().st_size == size, f"Test {key} file size differs")
        self.offsets = np.load(self.paths["offsets"], mmap_mode="r", allow_pickle=False)
        self._mappings.append(self.offsets)
        require(self.offsets.dtype == np.dtype("int64") and self.offsets.shape == (rows + 1,)
                and self.paths["offsets"].stat().st_size == self.offsets.offset + self.offsets.nbytes, "Test offset type/size differs")
        require(int(self.offsets[0]) == 0 and int(self.offsets[-1]) == points, "Invalid Test offset bounds")
        self.lengths = np.diff(self.offsets)
        require(np.all((self.lengths >= 3) & (self.lengths <= 256)), "Invalid Test sequence lengths")
        for key, shape in (("sequence", (points, 4)), ("features", (rows, 10)), ("targets", (rows,))):
            mapping = np.memmap(self.paths[key], dtype=np.float32, mode="r", shape=shape)
            self._mappings.append(mapping)
            setattr(self, key, mapping)

    def validate_csv(self, features):
        frame = pd.read_csv(self.source, usecols=["trip_id", "duration_seconds", *features],
                            dtype={"trip_id": "string"}, float_precision="round_trip")
        require(len(frame) == self.rows, "Test CSV/cache row counts differ")
        require(not frame["trip_id"].isna().any() and not frame["trip_id"].duplicated().any(), "Test trip IDs are missing or duplicated")
        attributes = frame[features].to_numpy(dtype=np.float32)
        targets = frame["duration_seconds"].to_numpy(dtype=np.float64)
        require(np.isfinite(attributes).all() and np.isfinite(targets).all() and np.all(targets > 0), "Invalid Test CSV values")
        require(np.array_equal(attributes, np.asarray(self.features)), "Test CSV/cache feature order or values differ")
        require(np.array_equal(targets, np.asarray(self.targets, dtype=np.float64)), "Test CSV/cache targets/order differ")
        return frame["trip_id"].astype(str).to_numpy(), attributes, targets

    def sequence_list(self):
        values = [np.array(self.sequence[int(self.offsets[index]):int(self.offsets[index + 1])], dtype=np.float32, copy=True) for index in range(self.rows)]
        require(all(np.isfinite(value).all() for value in values), "Non-finite Test sequence values")
        return values

    def validate_sequences(self, make_sequence, trip_ids):
        """Reconstruct every row using the frozen transform, without writing a cache."""
        count = 0
        with self.source.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for index, row in enumerate(reader):
                require(index < self.rows and row["trip_id"] == trip_ids[index], "Test trajectory trip ID/order differs")
                expected = make_sequence(row["trajectory_json"])
                actual = self.sequence[int(self.offsets[index]):int(self.offsets[index + 1])]
                require(expected.dtype == np.float32 and np.isfinite(expected).all()
                        and expected.shape == actual.shape and np.array_equal(expected, actual),
                        f"Test sequence differs from frozen CSV transform at row {index}")
                count += 1
                if count % 100000 == 0:
                    print(f"Đã đối chiếu sequence CSV/cache: {count:,}/{self.rows:,}", flush=True)
        require(count == self.rows, "Test trajectory row count differs")
        return {"status": "pass", "rows": count, "comparison": "exact_float32_shape_values_trip_id_and_order",
                "transform": "frozen_src/porto/train lstm.py:make_sequence", "cache_rebuilt": False}

    def close(self):
        for mapping in reversed(self._mappings):
            handle = getattr(mapping, "_mmap", None)
            if handle is not None:
                handle.close()
        self._mappings.clear()


def scaled_attributes(raw, scaler):
    validate_scaler(scaler)
    return np.asarray((np.asarray(raw, dtype=np.float32) - scaler.mean_.astype(np.float32)) / scaler.scale_.astype(np.float32), dtype=np.float32)


def evaluate(targets, predictions):
    targets, predictions = np.asarray(targets, dtype=np.float64), np.asarray(predictions, dtype=np.float64)
    require(targets.ndim == 1 and targets.shape == predictions.shape and len(targets) > 0
            and np.isfinite(targets).all() and np.all(targets > 0)
            and np.isfinite(predictions).all() and np.all(predictions >= 0), "Invalid final evaluation values")
    error = predictions - targets
    return {"MAE_seconds": float(np.mean(np.abs(error))), "RMSE_seconds": float(np.sqrt(np.mean(error ** 2))),
            "MAPE_percent": float(100 * np.mean(np.abs(error) / targets)),
            "RMSLE": float(np.sqrt(np.mean((np.log1p(predictions) - np.log1p(targets)) ** 2)))}


def resolve_output(value=None):
    base = (ROOT / "results/porto/final_test").resolve()
    target = project_path(value) if value else (base / POLICY).resolve()
    require(target != base and target.is_relative_to(base), "Output must be a new subfolder of results/porto/final_test")
    require(not target.exists() or not any(target.iterdir()), "Output folder already contains evidence; choose a new --output-dir")
    return target


def write_summary(output, summary):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "test_summary.json"
    temporary = output / "test_summary.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, target)


def write_report(output, summary):
    lines = ["# Porto Taxi – Final Test với chính sách suy luận đã khóa", "",
             f"Policy: `{POLICY}`; CPU threads: 1; sequence batch: 128.", "",
             f"Train: {TRAIN_ROWS:,}; Validation: {VAL_ROWS:,}; Test: {summary.get('test_rows', 0):,}.", "",
             "Không huấn luyện lại, thay trọng số, điều chỉnh policy hoặc chọn mô hình theo Test. "
             "Đầu vào là GPS hành trình đã hoàn thành (offline known-route), không phải kiểm chứng ETA trước khởi hành.", "",
             "| Model | MAE (s) | RMSE (s) | MAPE (%) | RMSLE |", "|---|---:|---:|---:|---:|"]
    for row in summary["models"]:
        lines.append(f"| {row['Model']} | {row['MAE_seconds']:.6f} | {row['RMSE_seconds']:.6f} | {row['MAPE_percent']:.6f} | {row['RMSLE']:.6f} |")
    val = summary["freeze"]["canonical_validation"]
    lines += ["", "Validation canonical đã được khóa trước khi đọc Test (chỉ DeepTTE-inspired):",
              f"MAE {val['MAE_seconds']:.6f}s; RMSE {val['RMSE_seconds']:.6f}s; MAPE {val['MAPE_percent']:.6f}%; RMSLE {val['RMSLE']:.6f}.", "",
              "Validation cũ của các mô hình khác không được ghép vào bảng như cùng chính sách. "
              "Bảng Test dynamic-padding cũ được giữ nguyên và chỉ dùng làm đối chiếu mô tả trong JSON.", "",
              "Nhãn thời gian dựa trên khoảng ghi GPS 15 giây; kết quả không được chuyển thành cam kết độ chính xác thời gian thực.", ""]
    alignment = summary["sequence_csv_alignment"]
    lines += [f"Đã đối chiếu chính xác từng sequence của {alignment['rows']:,} chuyến với `trajectory_json`, "
              "dùng phép biến đổi float32 có mã nguồn khớp bản Validation đã khóa. Không tạo lại cache. "
              "Checkpoint/scaler, mã nguồn đã khóa, dữ liệu Test và báo cáo legacy đều khớp mã băm trước/sau.", ""]
    if summary["scaler_compatibility_resolutions"]:
        lines += ["Hai scaler ablation `local_only`/`full` lưu bằng scikit-learn 1.9.0, môi trường chạy 1.9.1. "
                  "Trước khi đọc Test, toàn bộ trạng thái chuẩn hóa, dtype, shape và flags được đối chiếu bằng phép bằng tuyệt đối "
                  "với scaler DeepTTE 1.9.1 đã khóa. Hai mô hình dùng scaler tham chiếu có trạng thái giống hệt cho phép chuẩn hóa float32; "
                  "không fit, sửa hoặc lưu đè scaler gốc. Cảnh báo phiên bản và mã băm được lưu đầy đủ trong `test_summary.json`.", ""]
    (output / "final_test_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args, output, summary):
    import torch
    from src.porto.inference import INFERENCE_POLICY, predict_seconds
    require(INFERENCE_POLICY == POLICY, "Runtime inference policy differs")
    summary["freeze"] = validate_freeze()
    paths = artifact_paths() + [project_path(summary["freeze"]["validation_audit"])]
    paths += [project_path(name) for name in summary["freeze"]["frozen_sources"]]
    from src.porto.source_provenance import MIGRATION
    if (ROOT / MIGRATION).is_file():
        migration = load_json(ROOT / MIGRATION)
        paths += [ROOT / MIGRATION, project_path(migration["archive"]), ROOT / "src/porto/source_provenance.py"]
    summary["fingerprints_before"] = fingerprints(paths)
    print("Preflight: xác nhận checkpoint, metadata và phiên bản sklearn trước khi đọc Test...", flush=True)
    evaluator = load_evaluator()
    modules, features, loaded = preflight_models(evaluator, args.allow_identical_scaler_state, summary["scaler_compatibility_resolutions"])
    summary["sklearn_preflight"] = "all_artifacts_compatible_or_explicitly_parameter_identical_reference_resolved"
    summary["preflight_completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_summary(output, summary)
    source, cache_dir = ROOT / "data/porto/processed/test.csv", ROOT / "data/porto/processed/lstm_cache"
    test_paths = [source, *[cache_dir / f"test_{name}" for name in ("metadata.json", "offsets.npy", "sequence.bin", "features.bin", "targets.bin")]]
    archived_paths = sorted((ROOT / "results/porto/final_test/with_ablations").glob("*"))
    archived_paths = [path for path in archived_paths if path.is_file()]
    summary["protected_files_before"] = stats([*test_paths, *archived_paths])
    summary["protected_hashes_before"] = fingerprints([*test_paths, *archived_paths])
    summary["test_data_read"] = True
    baseline = modules["lstm"]
    cache = TestCache(source, cache_dir, features, baseline.SEQUENCE_FEATURES, baseline.CACHE_VERSION)
    try:
        trip_ids, attributes, targets = cache.validate_csv(features)
        summary["sequence_csv_alignment"] = cache.validate_sequences(baseline.make_sequence, trip_ids)
        summary["test_rows"] = len(targets)
        summary["sequence_length_counts"] = {str(length): int(count) for length, count in zip(*np.unique(cache.lengths, return_counts=True))}
        predictions = pd.DataFrame({"trip_id": trip_ids, "actual_seconds": targets})

        def record(name, values, policy, began):
            metrics = evaluate(targets, values)
            predictions[name] = np.asarray(values, dtype=np.float64)
            summary["models"].append({"Model": name, "Train rows": TRAIN_ROWS, "inference_policy": policy,
                                      "elapsed_seconds": time.perf_counter() - began, **metrics})
            write_summary(output, summary)
            print(f"{name}: {json.dumps(metrics)}; {summary['models'][-1]['elapsed_seconds']:.1f}s", flush=True)

        began = time.perf_counter()
        rf = loaded.pop("Random Forest")
        record("Random Forest", np.maximum(rf["model"].predict(attributes), 0), "saved_random_forest_predict_unchanged", began)
        del rf
        gc.collect()
        began = time.perf_counter()
        ann = modules["baseline"].TravelTimeANN(len(features))
        ann.load_state_dict(torch.load(ROOT / "models/porto/ann_model.pth", map_location="cpu", weights_only=True))
        record("ANN", evaluator.predict_ann(ann, loaded.pop("ANN"), attributes, torch.device("cpu")), "saved_tabular_ann_unchanged", began)
        del ann
        gc.collect()
        print("Đang đọc sequence Test từ cache hiện có (chỉ đọc)...", flush=True)
        sequences = cache.sequence_list()
        for name, folder, module_name, class_name, flags in SEQUENCE_SPECS:
            began = time.perf_counter()
            model = getattr(modules[module_name], class_name)(*flags)
            model.load_state_dict(torch.load(ROOT / "models/porto" / folder / "model.pth", map_location="cpu", weights_only=True))
            model.eval()
            scaled = scaled_attributes(cache.features, loaded.pop(name))
            values = predict_seconds(model, sequences, scaled, batch_size=128)
            record(name, values, POLICY, began)
            del model, scaled, values
            gc.collect()
        require(tuple(row["Model"] for row in summary["models"]) == MODEL_NAMES, "All nine predeclared models must complete")
        summary["fingerprints_after"] = fingerprints(paths)
        summary["protected_files_after"] = stats([*test_paths, *archived_paths])
        summary["protected_hashes_after"] = fingerprints([*test_paths, *archived_paths])
        require(summary["fingerprints_before"] == summary["fingerprints_after"], "Saved artifacts/source files changed during evaluation")
        require(summary["protected_files_before"] == summary["protected_files_after"], "Test files or archived reports changed during evaluation")
        require(summary["protected_hashes_before"] == summary["protected_hashes_after"], "Test or archived report content changed during evaluation")
        summary["inputs_unchanged"] = True
        legacy_file = ROOT / "results/porto/final_test/with_ablations/test_comparison.csv"
        if legacy_file.is_file():
            archived = pd.read_csv(legacy_file).set_index("Model")
            summary["archived_dynamic_comparison"] = {"scope": "descriptive_only_no_model_or_policy_selection", "source": relative(legacy_file), "deltas": [
                {"Model": row["Model"], **{f"new_minus_archived_{metric}": float(row[metric] - archived.loc[row["Model"], metric]) for metric in METRICS}}
                for row in summary["models"] if row["Model"] in archived.index
            ]}
        pd.DataFrame(summary["models"]).to_csv(output / "test_comparison.csv", index=False)
        predictions.to_csv(output / "test_predictions.csv", index=False)
        summary["status"] = "pass"
        summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(output, summary)
    finally:
        cache.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=(1,), default=1)
    parser.add_argument("--batch-size", type=int, choices=(128,), default=128)
    parser.add_argument("--output-dir", help="New empty folder below results/porto/final_test; relative paths use project ROOT")
    parser.add_argument("--allow-identical-scaler-state", action="store_true", help="Explicitly resolve only the two known 1.9.0 ablation scalers when all normalization state exactly matches the frozen 1.9.1 reference")
    args = parser.parse_args(argv)
    try:
        output = resolve_output(args.output_dir)
    except (ValueError, OSError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "dataset": "Porto Taxi Trajectory",
               "experiment": "offline_known_route", "policy": POLICY, "train_rows": TRAIN_ROWS, "validation_rows": VAL_ROWS,
               "expected_test_rows": TEST_ROWS, "used_test_for_training": False, "used_test_for_selection": False,
               "weights_retrained": False, "include_ablations": True, "pre_departure_accuracy_verified": False,
               "predeclared_models": list(MODEL_NAMES), "models": [], "test_data_read": False,
               "scaler_compatibility_opt_in": args.allow_identical_scaler_state, "scaler_compatibility_resolutions": [],
               "runtime": {"python": platform.python_version(), "torch_cpu_threads": 1, "sequence_batch_size": 128, "device": "cpu"}}
    summary["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "scikit-learn", "joblib")}
    import torch
    previous_threads = torch.get_num_threads()
    started = time.perf_counter()
    try:
        torch.set_num_threads(1)
        run(args, output, summary)
    except Exception as exc:
        summary.update(status="fail", error=f"{type(exc).__name__}: {exc}")
        print(f"Final Test: FAIL: {summary['error']}", file=sys.stderr, flush=True)
    finally:
        if "fingerprints_before" in summary:
            try:
                summary["fingerprints_after"] = fingerprints([project_path(name) for name in summary["fingerprints_before"]])
                same = summary["fingerprints_before"] == summary["fingerprints_after"]
                if "protected_files_before" in summary:
                    summary["protected_files_after"] = stats([project_path(name) for name in summary["protected_files_before"]])
                    same = same and summary["protected_files_before"] == summary["protected_files_after"]
                if "protected_hashes_before" in summary:
                    summary["protected_hashes_after"] = fingerprints([project_path(name) for name in summary["protected_hashes_before"]])
                    same = same and summary["protected_hashes_before"] == summary["protected_hashes_after"]
                summary["inputs_unchanged"] = same
                if not same:
                    summary.update(status="fail", integrity_error="Input artifacts, sources, Test files or archived reports changed")
            except Exception as exc:
                summary.update(status="fail", integrity_error=f"{type(exc).__name__}: {exc}")
        summary["elapsed_seconds"] = time.perf_counter() - started
        write_summary(output, summary)
        torch.set_num_threads(previous_threads)
    print(f"Final Test: {summary['status'].upper()}; {len(summary['models'])}/9 models; {output}", flush=True)
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
