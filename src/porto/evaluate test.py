
import argparse
import gc
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "src" / "porto"
DATA_DIR = ROOT / "data" / "porto" / "processed"
MODEL_DIR = ROOT / "models" / "porto"
RESULT_DIR = ROOT / "results" / "porto" / "final_test"

EXPECTED_TRAIN_ROWS = 1079454
EXPECTED_VAL_ROWS = 229784
EXPECTED_TEST_ROWS = 229849
BATCH_SIZE = 512

ABLATIONS = {
    "Ablation base": ("base", False, False),
    "Ablation attention_only": ("attention_only", True, False),
    "Ablation local_only": ("local_only", False, True),
    "Ablation full": ("full", True, True),
}


def load_module(filename, module_name):
    path = SOURCE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Không thể tải {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def require_paths(paths):
    missing = [
        str(path)
        for path in paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Thiếu file:\n" + "\n".join(missing)
        )


def verify_metadata(
    metadata,
    model_name,
    feature_names,
    check_val=True
):
    if metadata.get("train_rows") != EXPECTED_TRAIN_ROWS:
        raise ValueError(
            f"{model_name}: số mẫu Train không khớp"
        )

    if check_val:
        value = metadata.get(
            "val_rows",
            metadata.get("validation_rows")
        )

        if value != EXPECTED_VAL_ROWS:
            raise ValueError(
                f"{model_name}: số mẫu Validation không khớp"
            )

    model_features = metadata.get("features")

    if (
        model_features is not None
        and model_features != feature_names
    ):
        raise ValueError(
            f"{model_name}: danh sách feature không khớp"
        )


def evaluate(y_true, y_pred):
    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    if (
        y_pred.shape != y_true.shape
        or not np.isfinite(y_pred).all()
    ):
        raise ValueError(
            "Dự đoán không hợp lệ"
        )

    y_pred = np.maximum(y_pred, 0)
    error = y_pred - y_true

    return {
        "MAE_seconds": float(
            np.mean(np.abs(error))
        ),
        "RMSE_seconds": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "MAPE_percent": float(
            100 * np.mean(
                np.abs(error) / y_true
            )
        ),
        "RMSLE": float(
            np.sqrt(
                np.mean(
                    (
                        np.log1p(y_pred)
                        - np.log1p(y_true)
                    ) ** 2
                )
            )
        ),
    }


def predict_ann(model, scaler, x_test, device):
    scaled = scaler.transform(
        x_test
    ).astype(np.float32)

    outputs = []

    model.to(device)
    model.eval()

    with torch.inference_mode():
        for start in range(
            0,
            len(scaled),
            4096
        ):
            tensor = torch.from_numpy(
                scaled[start:start + 4096]
            ).to(device)

            outputs.append(
                model(tensor)
                .cpu()
                .numpy()
                .ravel()
            )

    log_pred = np.concatenate(
        outputs
    ).astype(np.float64)

    return np.maximum(
        np.expm1(
            np.clip(log_pred, -20, 18)
        ),
        0
    )


def predict_sequence(
    model,
    scaler,
    dataset,
    lstm_module,
    device
):
    dataset.set_scaler(scaler)

    loader = lstm_module.make_loader(
        dataset,
        BATCH_SIZE,
        False,
        device
    )

    model.to(device)
    model.eval()

    predictions = []

    with torch.inference_mode():
        for (
            sequences,
            lengths,
            attributes,
            _,
            _
        ) in loader:
            output = model(
                sequences.to(
                    device,
                    non_blocking=True
                ),
                lengths.to(device),
                attributes.to(
                    device,
                    non_blocking=True
                )
            )

            if isinstance(output, tuple):
                output = output[0]

            log_pred = (
                output.cpu()
                .numpy()
                .ravel()
                .astype(np.float64)
            )

            predictions.append(
                np.maximum(
                    np.expm1(
                        np.clip(log_pred, -20, 18)
                    ),
                    0
                )
            )

    return np.concatenate(predictions)


def read_validation_metrics(model_name):
    if model_name in ("Random Forest", "ANN"):
        file = (
            ROOT / "results" / "porto"
            / "baselines"
            / "validation_comparison.csv"
        )

        table = pd.read_csv(file)

        row = table.loc[
            table["Model"] == model_name
        ]

        if len(row) != 1:
            raise ValueError(
                f"Thiếu Validation cho {model_name}"
            )

        return {
            name: float(row.iloc[0][name])
            for name in (
                "MAE_seconds",
                "RMSE_seconds",
                "MAPE_percent",
                "RMSLE"
            )
        }

    suffixes = {
        "LSTM": "lstm/full",
        "Geo-Conv + LSTM": "geoconv_lstm/full",
        "DeepTTE-inspired": "deeptte/full",
    }

    if model_name in suffixes:
        return load_json(
            ROOT / "results" / "porto"
            / suffixes[model_name]
            / "validation_metrics.json"
        )

    ablation_name = ABLATIONS[model_name][0]

    return load_json(
        ROOT / "results" / "porto"
        / "ablations" / "full"
        / ablation_name
        / "validation_metrics.json"
    )


def write_report(path, comparison, joined):
    lines = [
        "# Porto Taxi – Final Test",
        "",
        f"Train: {EXPECTED_TRAIN_ROWS:,}; Validation: {EXPECTED_VAL_ROWS:,}; Test: {EXPECTED_TEST_ROWS:,}.",
        "",
        "Thiết lập: offline known-route. Các đặc trưng tuyến đường đến từ GPS hành trình thực tế.",
        "Nhãn duration_seconds được suy ra từ GPS ghi khoảng 15 giây/lần.",
        "Không sử dụng Test để điều chỉnh mô hình hoặc chọn hyperparameters.",
        "",
        "## Test metrics",
        "",
        "| Model | MAE (s) | RMSE (s) | MAPE (%) | RMSLE |",
        "|---|---:|---:|---:|---:|",
    ]

    for _, row in comparison.iterrows():
        lines.append(
            f"| {row['Model']} | "
            f"{row['MAE_seconds']:.3f} | "
            f"{row['RMSE_seconds']:.3f} | "
            f"{row['MAPE_percent']:.3f} | "
            f"{row['RMSLE']:.3f} |"
        )

    lines += [
        "",
        "## Validation và Test",
        "",
        "| Model | MAE Val | MAE Test | RMSE Val | RMSE Test | MAPE Val | MAPE Test | RMSLE Val | RMSLE Test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in joined.iterrows():
        lines.append(
            f"| {row['Model']} | "
            f"{row['val_MAE_seconds']:.3f} | "
            f"{row['test_MAE_seconds']:.3f} | "
            f"{row['val_RMSE_seconds']:.3f} | "
            f"{row['test_RMSE_seconds']:.3f} | "
            f"{row['val_MAPE_percent']:.3f} | "
            f"{row['test_MAPE_percent']:.3f} | "
            f"{row['val_RMSLE']:.3f} | "
            f"{row['test_RMSLE']:.3f} |"
        )

    lines += [
        "",
        "## Giới hạn thực nghiệm",
        "",
        "Mô hình dùng tuyến đường thực tế đã hoàn thành làm đầu vào ngoại tuyến; chưa chứng minh triển khai dự đoán trước chuyến đi.",
        "Nhãn thời gian được ước lượng từ khoảng lấy mẫu GPS. Kết quả các mô hình thuộc cùng bộ Porto, không so trực tiếp với NYC.",
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--include-ablations",
        action="store_true"
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    args = parser.parse_args()

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA không khả dụng"
        )

    device = torch.device(
        "cuda"
        if (
            args.device == "cuda"
            or (
                args.device == "auto"
                and torch.cuda.is_available()
            )
        )
        else "cpu"
    )

    artifact_paths = [
        DATA_DIR / "test.csv",
        MODEL_DIR / "random_forest.joblib",
        MODEL_DIR / "ann_model.pth",
        MODEL_DIR / "ann_scaler.joblib",
        MODEL_DIR / "ann_metadata.json",
    ]

    for folder in (
        "lstm",
        "geoconv_lstm",
        "deeptte"
    ):
        artifact_paths += [
            MODEL_DIR / folder / "full" / "model.pth",
            MODEL_DIR / folder / "full" / "scaler.joblib",
            MODEL_DIR / folder / "full" / "metadata.json",
        ]

    if args.include_ablations:
        for variant, _, _ in ABLATIONS.values():
            artifact_paths += [
                MODEL_DIR / "ablations" / "full"
                / variant / "model.pth",
                MODEL_DIR / "ablations" / "full"
                / variant / "scaler.joblib",
                MODEL_DIR / "ablations" / "full"
                / variant / "metadata.json",
            ]

    require_paths(artifact_paths)

    baseline_module = load_module(
        "train baselines.py",
        "porto_baseline_test"
    )

    lstm_module = load_module(
        "train lstm.py",
        "porto_lstm_test"
    )

    geo_module = load_module(
        "train geoconv.py",
        "porto_geo_test"
    )

    deep_module = load_module(
        "train deeptte.py",
        "porto_deep_test"
    )

    ablation_module = (
        load_module(
            "ablation.py",
            "porto_ablation_test"
        )
        if args.include_ablations
        else None
    )

    features = baseline_module.FEATURES

    if (
        lstm_module.FEATURES != features
        or geo_module.FEATURES != features
        or deep_module.FEATURES != features
    ):
        raise ValueError(
            "Feature khác nhau giữa các mô hình"
        )

    for name, folder in (
        ("LSTM", "lstm"),
        ("Geo-Conv + LSTM", "geoconv_lstm"),
        ("DeepTTE-inspired", "deeptte"),
    ):
        meta = load_json(
            MODEL_DIR / folder / "full" / "metadata.json"
        )

        verify_metadata(
            meta,
            name,
            features
        )

    ann_metadata = load_json(
        MODEL_DIR / "ann_metadata.json"
    )

    verify_metadata(
        ann_metadata,
        "ANN",
        features,
        check_val=False
    )

    if args.include_ablations:
        for model_name, (
            variant,
            attention,
            local
        ) in ABLATIONS.items():
            meta = load_json(
                MODEL_DIR / "ablations" / "full"
                / variant / "metadata.json"
            )

            verify_metadata(
                meta,
                model_name,
                features
            )

            if (
                meta.get("stage") != "full"
                or meta.get("variant") != variant
            ):
                raise ValueError(
                    f"{model_name}: metadata không khớp"
                )

            if (
                meta.get("attention") != attention
                or meta.get("local") != local
            ):
                raise ValueError(
                    f"{model_name}: cờ ablation không khớp"
                )

    test_frame = pd.read_csv(
        DATA_DIR / "test.csv",
        usecols=[
            "trip_id",
            "duration_seconds"
        ] + features,
        dtype={"trip_id": "string"}
    )

    if len(test_frame) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"Số hành trình Test bất thường: "
            f"{len(test_frame)}"
        )

    y_true = test_frame[
        "duration_seconds"
    ].to_numpy(dtype=np.float64)

    x_test = test_frame[
        features
    ].to_numpy(dtype=np.float32)

    if (
        not np.isfinite(x_test).all()
        or not np.isfinite(y_true).all()
        or (y_true <= 0).any()
    ):
        raise ValueError(
            "Test chứa giá trị không hợp lệ"
        )

    if (
        test_frame["trip_id"].isna().any()
        or test_frame["trip_id"].duplicated().any()
    ):
        raise ValueError(
            "Test có trip_id thiếu hoặc trùng"
        )

    selected_group = (
        "with_ablations"
        if args.include_ablations
        else "main_models"
    )

    output_dir = RESULT_DIR / selected_group

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions = pd.DataFrame({
        "trip_id": test_frame["trip_id"].astype(str),
        "actual_seconds": y_true,
    })

    scores = []

    def record(model_name, values):
        metrics = evaluate(
            y_true,
            values
        )

        predictions[model_name] = np.asarray(
            values,
            dtype=np.float64
        )

        scores.append({
            "Model": model_name,
            "Train rows": EXPECTED_TRAIN_ROWS,
            **metrics
        })

        print(
            f"\n{model_name}: "
            f"{json.dumps(metrics, ensure_ascii=False)}"
        )

    print(
        f"Device: {device}; "
        f"Test: {len(test_frame):,}; "
        f"Include ablations: {args.include_ablations}"
    )

    rf_artifact = joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )

    if (
        rf_artifact.get("features") != features
        or rf_artifact.get("train_rows")
        != EXPECTED_TRAIN_ROWS
    ):
        raise ValueError(
            "Random Forest không khớp dataset hoặc feature"
        )

    record(
        "Random Forest",
        rf_artifact["model"].predict(x_test)
    )

    del rf_artifact
    gc.collect()

    ann = baseline_module.TravelTimeANN(
        len(features)
    )

    ann.load_state_dict(
        torch.load(
            MODEL_DIR / "ann_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    ann_scaler = joblib.load(
        MODEL_DIR / "ann_scaler.joblib"
    )

    record(
        "ANN",
        predict_ann(
            ann,
            ann_scaler,
            x_test,
            device
        )
    )

    del ann, ann_scaler
    gc.collect()

    test_set = lstm_module.PortoDataset(
        "test"
    )

    if len(test_set) != len(test_frame):
        raise ValueError(
            "Test cache không khớp số chuyến"
        )

    if not np.allclose(
        np.asarray(
            test_set.targets,
            dtype=np.float64
        ),
        y_true,
        rtol=0,
        atol=0.01
    ):
        raise ValueError(
            "Thứ tự target trong test cache "
            "không khớp file CSV"
        )

    main_specs = [
        (
            "LSTM",
            lstm_module.TravelTimeLSTM,
            "lstm"
        ),
        (
            "Geo-Conv + LSTM",
            geo_module.GeoConvLSTM,
            "geoconv_lstm"
        ),
        (
            "DeepTTE-inspired",
            deep_module.DeepTTEInspired,
            "deeptte"
        ),
    ]

    for name, model_class, folder in main_specs:
        directory = (
            MODEL_DIR / folder / "full"
        )

        model = model_class()

        model.load_state_dict(
            torch.load(
                directory / "model.pth",
                map_location="cpu",
                weights_only=True
            )
        )

        scaler = joblib.load(
            directory / "scaler.joblib"
        )

        result = predict_sequence(
            model,
            scaler,
            test_set,
            lstm_module,
            device
        )

        record(name, result)

        del model, scaler, result
        gc.collect()

    if args.include_ablations:
        for name, (
            variant,
            use_attention,
            use_local
        ) in ABLATIONS.items():
            directory = (
                MODEL_DIR / "ablations" / "full"
                / variant
            )

            model = ablation_module.AblationModel(
                use_attention,
                use_local
            )

            model.load_state_dict(
                torch.load(
                    directory / "model.pth",
                    map_location="cpu",
                    weights_only=True
                )
            )

            scaler = joblib.load(
                directory / "scaler.joblib"
            )

            result = predict_sequence(
                model,
                scaler,
                test_set,
                lstm_module,
                device
            )

            record(name, result)

            del model, scaler, result
            gc.collect()

    comparison = pd.DataFrame(scores)

    comparison.to_csv(
        output_dir / "test_comparison.csv",
        index=False
    )

    predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    joined_rows = []

    metric_names = (
        "MAE_seconds",
        "RMSE_seconds",
        "MAPE_percent",
        "RMSLE"
    )

    for row in scores:
        model_name = row["Model"]

        validation = read_validation_metrics(
            model_name
        )

        joined_rows.append({
            "Model": model_name,
            **{
                f"val_{metric}": float(validation[metric])
                for metric in metric_names
            },
            **{
                f"test_{metric}": float(row[metric])
                for metric in metric_names
            },
        })

    joined = pd.DataFrame(
        joined_rows
    )

    joined.to_csv(
        output_dir / "validation_vs_test.csv",
        index=False
    )

    summary = {
        "dataset": "Porto Taxi Trajectory",
        "experiment": "offline_known_route",
        "train_rows": EXPECTED_TRAIN_ROWS,
        "validation_rows": EXPECTED_VAL_ROWS,
        "test_rows": len(test_frame),
        "used_test_for_training": False,
        "include_ablations": args.include_ablations,
        "models": scores,
    }

    (
        output_dir / "test_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    write_report(
        output_dir / "final_test_report.md",
        comparison,
        joined
    )

    print("\nPORTO FINAL TEST")

    print(
        comparison.round(3).to_string(
            index=False
        )
    )

    print("\nVALIDATION VS TEST")

    print(
        joined.round(3).to_string(
            index=False
        )
    )

    print("\nĐã lưu:", output_dir)


if __name__ == "__main__":
    main()
