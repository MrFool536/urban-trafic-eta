"""Check recorded scientific results without importing ML or rerunning a model."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = "length_grouped_unpadded_v1"
MAIN_MODELS = (
    "Random Forest", "ANN", "LSTM", "Geo-Conv + LSTM", "DeepTTE-inspired",
)
METRICS = ("MAE_seconds", "RMSE_seconds", "MAPE_percent", "RMSLE")
FEATURES = [
    "pickup_hour_utc", "pickup_weekday_utc", "pickup_month_utc", "is_weekend_utc",
    "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
    "straight_line_km", "route_distance_km",
]
SOURCES = {
    "test_summary": f"results/porto/final_test/{POLICY}/test_summary.json",
    "test_comparison": f"results/porto/final_test/{POLICY}/test_comparison.csv",
    "model_metadata": "models/porto/deeptte/full/metadata.json",
    "policy_freeze": "results/porto/demo/inference_policy_freeze.json",
}
TOLERANCE = 1e-9


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive_integer(value, label):
    _require(type(value) is int and value > 0, f"{label} phải là số nguyên dương")
    return value


def _positive_metric(value, label, csv_value=False):
    if not csv_value:
        _require(type(value) in (int, float), f"{label} phải là số")
    number = float(value)
    _require(math.isfinite(number) and number > 0, f"{label} phải hữu hạn và dương")
    return number


def _run(checks, name, operation):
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


def collect_model_evidence(root=ROOT):
    """Validate existing Porto result records; never measure new accuracy.

    Counts and training-use flags are declarations in the saved records. This
    checks their consistency; it does not independently audit the training run
    or recount the original dataset. Source hashes identify the exact records.
    """
    root = Path(root).resolve()
    checks = []
    report = {
        "status": "fail",
        "checks": checks,
        "dataset": "Porto Taxi Trajectory",
        "experiment": "offline_known_route",
        "recorded_only": True,
        "pre_departure_accuracy_verified": False,
        "recorded_metrics": {},
        "ablation_metrics": {},
        "sources": [],
        "scope_note": (
            "Các chỉ số đã ghi nhận thuộc Porto offline known-route: mô hình nhận tuyến GPS "
            "của chuyến đi đã hoàn thành. Không xác nhận độ chính xác Planned Route, giao thông "
            "thời gian thực hoặc địa chỉ Việt Nam; không so trực tiếp MAE với NYC. "
            "Lần kiểm tra này không huấn luyện, chạy lại Test hoặc kiểm chứng độc lập cờ sử dụng Test."
        ),
    }
    loaded = {}

    def load_source(name, relative_path):
        raw = (root / relative_path).read_bytes()
        fingerprint = {
            "relative_path": relative_path,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
        }
        report["sources"].append(fingerprint)
        text = raw.decode("utf-8-sig")
        if relative_path.endswith(".json"):
            data = json.loads(text)
            _require(isinstance(data, dict), f"{relative_path} phải là JSON object")
        else:
            reader = csv.DictReader(io.StringIO(text), strict=True)
            columns = reader.fieldnames or []
            _require(len(columns) == len(set(columns)), "Test comparison CSV có cột trùng tên")
            _require(set(["Model", "Train rows", *METRICS]) <= set(columns), "Test comparison CSV thiếu cột bắt buộc")
            data = list(reader)
        loaded[name] = data
        return fingerprint

    for name, relative_path in SOURCES.items():
        _run(checks, f"source:{name}", lambda name=name, path=relative_path: load_source(name, path))

    def training_contract():
        summary, metadata = loaded["test_summary"], loaded["model_metadata"]
        _require(summary.get("dataset") == "Porto Taxi Trajectory", "Sai dataset trong Test summary")
        _require(
            summary.get("experiment") == metadata.get("experiment") == "offline_known_route",
            "Test summary và metadata phải cùng experiment=offline_known_route",
        )
        freeze = loaded["policy_freeze"]
        _require(summary.get("status") == "pass" and summary.get("inputs_unchanged") is True,
                 "Canonical Final Test phải đạt và xác nhận dữ liệu không đổi")
        _require(summary.get("policy") == freeze.get("policy") == POLICY and freeze.get("status") == "frozen",
                 "Sai chính sách suy luận hoặc chưa khóa policy")
        _require(summary.get("used_test_for_selection") is False and summary.get("weights_retrained") is False,
                 "Final Test không xác nhận giữ nguyên lựa chọn/trọng số")
        source_hash = next(item["sha256"] for item in report["sources"] if item["relative_path"] == SOURCES["policy_freeze"])
        _require(summary.get("freeze", {}).get("sha256") == source_hash,
                 "Final Test không tham chiếu đúng bản chốt policy")
        artifacts = {}
        for field, relative in (("checkpoint_sha256", "models/porto/deeptte/full/model.pth"),
                                ("scaler_sha256", "models/porto/deeptte/full/scaler.joblib"),
                                ("inference_source_sha256", "src/porto/inference.py")):
            actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
            _require(freeze.get(field) == actual, f"Artifact khác bản chốt: {relative}")
            artifacts[relative] = actual
        report["inference_policy"] = POLICY
        report["frozen_artifacts"] = artifacts
        if freeze.get("validation_audit"):
            from src.porto.source_provenance import verify_frozen_source
            audit_path = (root / freeze["validation_audit"]).resolve()
            _require(audit_path.is_relative_to(root), "Audit nằm ngoài dự án")
            raw = audit_path.read_bytes()
            _require(hashlib.sha256(raw).hexdigest() == freeze["validation_audit_sha256"], "Audit khác bản chốt")
            audit = json.loads(raw)
            report["frozen_source_checks"] = [
                {"frozen_path": name, "current_path": verify_frozen_source(root, name, value["sha256"]).relative_to(root).as_posix()}
                for name, value in audit["fingerprints_after"].items()
            ]
        _require(summary.get("used_test_for_training") is False, "Test summary không xác nhận used_test_for_training=false")
        _require(metadata.get("test_used") is False, "Model metadata không xác nhận test_used=false")
        _require(metadata.get("features") == FEATURES, "Sai thứ tự 10 training features")
        _require(metadata.get("target") == "duration_seconds", "Sai target của mô hình Porto")
        _require(metadata.get("target_transform") == "log1p", "Sai phép biến đổi target")
        counts = {
            "train": _positive_integer(summary.get("train_rows"), "train_rows"),
            "validation": _positive_integer(summary.get("validation_rows"), "validation_rows"),
            "test": _positive_integer(summary.get("test_rows"), "test_rows"),
        }
        _require(_positive_integer(metadata.get("train_rows"), "metadata.train_rows") == counts["train"], "Train rows không khớp model metadata và Test summary")
        _require(_positive_integer(metadata.get("val_rows"), "metadata.val_rows") == counts["validation"], "Validation rows không khớp model metadata và Test summary")
        report["split_rows"] = counts
        report["training_features"] = list(FEATURES)
        report["used_test_for_training"] = False
        return {
            "split_rows": counts,
            "features": list(FEATURES),
            "training_use_evidence": "Declarations in model metadata and Test summary agree; no training run was audited.",
        }

    contract = None
    if all(name in loaded for name in ("test_summary", "model_metadata", "policy_freeze")):
        contract = _run(checks, "recorded_training_contract", training_contract)
    else:
        checks.append({"name": "recorded_training_contract", "status": "skip", "details": {"reason": "Thiếu nguồn JSON hợp lệ"}})

    validated_metrics = {}

    def metric_consistency():
        summary = loaded["test_summary"]
        json_models = summary.get("models")
        _require(isinstance(json_models, list), "Test summary models phải là danh sách")
        by_json, by_csv = {}, {}
        for row in json_models:
            _require(isinstance(row, dict), "Test summary có dòng model không hợp lệ")
            name = row.get("Model")
            _require(isinstance(name, str) and name and name not in by_json, "Test summary có model thiếu tên hoặc trùng tên")
            by_json[name] = row
        for row in loaded["test_comparison"]:
            name = row.get("Model")
            _require(isinstance(name, str) and name and name not in by_csv, "Test comparison có model thiếu tên hoặc trùng tên")
            by_csv[name] = row
        expected_models = set(MAIN_MODELS) | {f"Ablation {name}" for name in ("base", "attention_only", "local_only", "full")}
        _require(set(by_json) == expected_models, "Canonical Final Test phải có đúng 9 cấu hình đã định trước")
        _require(set(by_json) == set(by_csv), "Danh sách models trong JSON và CSV không khớp")
        if summary.get("include_ablations") is True:
            expected = {f"Ablation {name}" for name in ("base", "attention_only", "local_only", "full")}
            _require(expected <= set(by_json), "Test summary khai báo ablations nhưng thiếu biến thể")
        train_rows = report["split_rows"]["train"]
        for name, row in by_json.items():
            expected_policy = {"Random Forest": "saved_random_forest_predict_unchanged", "ANN": "saved_tabular_ann_unchanged"}.get(name, POLICY)
            _require(row.get("inference_policy") == by_csv[name].get("inference_policy") == expected_policy,
                     f"{name}: policy JSON/CSV không khớp cách suy luận đã khóa")
            _require(_positive_integer(row.get("Train rows"), f"{name}: Train rows") == train_rows, f"{name}: Train rows của model không khớp Test summary")
            csv_train_rows = int(by_csv[name]["Train rows"])
            _require(csv_train_rows == train_rows, f"{name}: Train rows CSV không khớp Test summary")
            validated_metrics[name] = {}
            for metric in METRICS:
                json_value = _positive_metric(row.get(metric), f"{name}.{metric}")
                csv_value = _positive_metric(by_csv[name][metric], f"CSV {name}.{metric}", csv_value=True)
                _require(
                    math.isclose(json_value, csv_value, rel_tol=0.0, abs_tol=TOLERANCE),
                    f"{name}.{metric} không khớp JSON/CSV (tolerance={TOLERANCE})",
                )
                validated_metrics[name][metric] = json_value
        report["recorded_metrics"] = {name: validated_metrics[name] for name in MAIN_MODELS}
        report["ablation_metrics"] = {name: value for name, value in validated_metrics.items() if name.startswith("Ablation ")}
        return {"main_models": list(MAIN_MODELS), "models_checked": len(validated_metrics), "absolute_tolerance": TOLERANCE, "all_metrics_finite_positive": True}

    metrics = None
    if contract is not None and "test_comparison" in loaded:
        metrics = _run(checks, "recorded_metric_consistency", metric_consistency)
    else:
        checks.append({"name": "recorded_metric_consistency", "status": "skip", "details": {"reason": "Cần training contract và Test CSV hợp lệ"}})

    if metrics is not None:
        deep = validated_metrics["DeepTTE-inspired"]
        reductions = {
            name: {metric: (validated_metrics[name][metric] - deep[metric]) / validated_metrics[name][metric] * 100.0 for metric in METRICS}
            for name in MAIN_MODELS if name != "DeepTTE-inspired"
        }
        report["metric_improvement_percent_vs_baseline"] = reductions
        report["mae_reduction_percent"] = {name: value["MAE_seconds"] for name, value in reductions.items()}
        report["comparison_definition"] = {
            "lower_is_better": list(METRICS),
            "formula": "100 * (baseline_metric - DeepTTE_metric) / baseline_metric",
            "interpretation": "Positive values mean a lower error; negative values mean a higher error.",
        }
        local = validated_metrics.get("Ablation local_only")
        full = validated_metrics.get("Ablation full")
        if local is not None and full is not None:
            better = [metric for metric in METRICS if local[metric] < full[metric]]
            report["local_only_better_metrics"] = better
            report["ablation_note"] = (
                "Ablation local_only có lỗi thấp hơn full ở: " + ", ".join(better)
                + ". Không kết luận full tốt nhất trên mọi chỉ số."
                if better else
                "Các biến thể ablation được đối chiếu theo từng chỉ số; không suy ra ý nghĩa thống kê từ một lần chạy."
            )
        else:
            report["local_only_better_metrics"] = []
            report["ablation_note"] = "Không đủ kết quả local_only/full để kết luận đóng góp từng thành phần."
        report["statistical_significance_verified"] = False

    report["status"] = "fail" if any(item["status"] == "fail" for item in checks) else "pass"
    return report
