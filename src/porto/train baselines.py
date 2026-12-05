
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    mean_squared_log_error,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "porto" / "processed"
MODEL_DIR = ROOT / "models" / "porto"
RESULT_DIR = ROOT / "results" / "porto" / "baselines"

SEED = 42
TRAIN_LIMIT = None
RF_TREES = 80
RF_DEPTH = 16
BATCH_SIZE = 1024
EPOCHS = 40
PATIENCE = 6
LEARNING_RATE = 0.001

FEATURES = [
    "pickup_hour_utc",
    "pickup_weekday_utc",
    "pickup_month_utc",
    "is_weekend_utc",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "straight_line_km",
    "route_distance_km",
]

TARGET = "duration_seconds"


class TravelTimeANN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x)


def read_split(name):
    path = DATA_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(
        path,
        usecols=FEATURES + [TARGET]
    )

    frame = frame[FEATURES + [TARGET]]

    values = frame.to_numpy(dtype=np.float64)

    if (
        not np.isfinite(values).all()
        or (frame[TARGET] <= 0).any()
    ):
        raise ValueError(
            f"{name} có dữ liệu không hợp lệ"
        )

    return frame


def evaluate(y_true, y_pred):
    y_pred = np.maximum(
        np.asarray(y_pred, dtype=np.float64),
        0
    )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            "Dự đoán không hợp lệ"
        )

    return {
        "MAE_seconds": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "RMSE_seconds": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),
        "MAPE_percent": float(
            mean_absolute_percentage_error(
                y_true, y_pred
            ) * 100
        ),
        "RMSLE": float(
            np.sqrt(
                mean_squared_log_error(
                    y_true, y_pred
                )
            )
        ),
    }


def make_loader(
    x,
    y_log,
    batch_size,
    shuffle,
    seed
):
    dataset = TensorDataset(
        torch.from_numpy(
            x.astype(np.float32)
        ),
        torch.from_numpy(
            y_log.astype(np.float32)
        ).reshape(-1, 1),
    )

    generator = (
        torch.Generator().manual_seed(seed)
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def train_ann(
    x_train,
    y_train,
    x_val,
    y_val
):
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(
        x_train
    ).astype(np.float32)

    x_val_scaled = scaler.transform(
        x_val
    ).astype(np.float32)

    train_loader = make_loader(
        x_train_scaled,
        np.log1p(y_train),
        BATCH_SIZE,
        True,
        SEED
    )

    val_loader = make_loader(
        x_val_scaled,
        np.log1p(y_val),
        BATCH_SIZE * 4,
        False,
        SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = TravelTimeANN(
        len(FEATURES)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        train_total = 0.0
        train_count = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = loss_fn(
                model(x),
                y
            )

            loss.backward()
            optimizer.step()

            train_total += loss.item() * len(x)
            train_count += len(x)

        model.eval()

        val_total = 0.0
        val_count = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                loss = loss_fn(
                    model(x),
                    y
                )

                val_total += loss.item() * len(x)
                val_count += len(x)

        train_loss = (
            train_total / train_count
        )

        val_loss = (
            val_total / val_count
        )

        history.append({
            "epoch": epoch,
            "train_log_mse": train_loss,
            "val_log_mse": val_loss,
        })

        print(
            f"ANN Epoch {epoch:02d}/{EPOCHS} | "
            f"train_log_mse={train_loss:.5f} | "
            f"val_log_mse={val_loss:.5f}"
        )

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

        elif epoch - best_epoch >= PATIENCE:
            print(
                f"Early stopping tại epoch {epoch}"
            )
            break

    model.load_state_dict(best_state)
    model.eval()

    outputs = []

    with torch.no_grad():
        for start in range(
            0,
            len(x_val_scaled),
            BATCH_SIZE * 4
        ):
            x = torch.from_numpy(
                x_val_scaled[
                    start:start + BATCH_SIZE * 4
                ]
            ).to(device)

            outputs.append(
                model(x).cpu().numpy().ravel()
            )

    log_predictions = np.concatenate(
        outputs
    ).astype(np.float64)

    predictions = np.maximum(
        np.expm1(log_predictions),
        0
    )

    return (
        model,
        scaler,
        predictions,
        history,
        best_epoch,
        str(device)
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train = read_split("train")
    val = read_split("val")

    available_train_rows = len(train)

    if (
        TRAIN_LIMIT is not None
        and len(train) > TRAIN_LIMIT
    ):
        train = train.sample(
            n=TRAIN_LIMIT,
            random_state=SEED
        )

    x_train = train[FEATURES].to_numpy(
        dtype=np.float32
    )

    y_train = train[TARGET].to_numpy(
        dtype=np.float64
    )

    x_val = val[FEATURES].to_numpy(
        dtype=np.float32
    )

    y_val = val[TARGET].to_numpy(
        dtype=np.float64
    )

    print(
        f"Train available: {available_train_rows:,}"
    )

    print(
        f"Train used by both models: {len(train):,}"
    )

    print(
        f"Validation: {len(val):,}"
    )

    print(
        f"Features: {FEATURES}"
    )

    print("\nRANDOM FOREST")

    rf = RandomForestRegressor(
        n_estimators=RF_TREES,
        max_depth=RF_DEPTH,
        min_samples_leaf=5,
        max_features=0.8,
        n_jobs=2,
        random_state=SEED,
    )

    rf.fit(
        x_train,
        y_train
    )

    rf_pred = np.maximum(
        rf.predict(x_val),
        0
    )

    rf_metrics = evaluate(
        y_val,
        rf_pred
    )

    print(
        json.dumps(
            rf_metrics,
            indent=2
        )
    )

    joblib.dump(
        {
            "model": rf,
            "features": FEATURES,
            "train_rows": len(train),
            "seed": SEED,
            "experiment": "offline_known_route",
        },
        MODEL_DIR / "random_forest.joblib",
        compress=3,
    )

    print("\nANN")

    (
        ann,
        scaler,
        ann_pred,
        history,
        best_epoch,
        device
    ) = train_ann(
        x_train,
        y_train,
        x_val,
        y_val
    )

    ann_metrics = evaluate(
        y_val,
        ann_pred
    )

    print(
        json.dumps(
            ann_metrics,
            indent=2
        )
    )

    torch.save(
        ann.cpu().state_dict(),
        MODEL_DIR / "ann_model.pth"
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "ann_scaler.joblib"
    )

    ann_metadata = {
        "features": FEATURES,
        "target": TARGET,
        "target_transform": "log1p",
        "architecture": [
            len(FEATURES),
            128,
            64,
            1
        ],
        "train_rows": len(train),
        "best_epoch": best_epoch,
        "device": device,
        "experiment": "offline_known_route",
    }

    (
        MODEL_DIR / "ann_metadata.json"
    ).write_text(
        json.dumps(
            ann_metadata,
            indent=2
        ),
        encoding="utf-8"
    )

    comparison = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Train rows": len(train),
            **rf_metrics
        },
        {
            "Model": "ANN",
            "Train rows": len(train),
            **ann_metrics
        },
    ])

    comparison.to_csv(
        RESULT_DIR / "validation_comparison.csv",
        index=False
    )

    pd.DataFrame(
        history
    ).to_csv(
        RESULT_DIR / "ann_training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_seconds": y_val,
        "rf_pred_seconds": rf_pred,
        "ann_pred_seconds": ann_pred,
    }).to_csv(
        RESULT_DIR / "validation_predictions.csv",
        index=False
    )

    config = {
        "experiment": "offline_known_route",
        "train_available": available_train_rows,
        "train_used": len(train),
        "validation_rows": len(val),
        "train_limit": TRAIN_LIMIT,
        "features": FEATURES,
        "target": TARGET,
        "seed": SEED,
        "rf_trees": RF_TREES,
        "rf_max_depth": RF_DEPTH,
        "ann_batch_size": BATCH_SIZE,
        "ann_epochs_requested": EPOCHS,
        "ann_patience": PATIENCE,
        "ann_learning_rate": LEARNING_RATE,
        "ann_best_epoch": best_epoch,
        "test_used": False,
    }

    (
        RESULT_DIR / "run_config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        "\nPORTO VALIDATION COMPARISON"
    )

    print(
        comparison.round(3).to_string(
            index=False
        )
    )

    print("\nĐã lưu:", MODEL_DIR)
    print("Đã lưu:", RESULT_DIR)


if __name__ == "__main__":
    main()
