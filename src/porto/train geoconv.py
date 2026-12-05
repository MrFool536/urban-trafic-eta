import importlib.util
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = Path(__file__).with_name("train lstm.py")

MODEL_DIR = ROOT / "models" / "porto" / "geoconv_lstm"
RESULT_DIR = ROOT / "results" / "porto" / "geoconv_lstm"

SEED = 42
TRAIN_LIMIT = None
VAL_LIMIT = None    
RUN_NAME = "full"

BATCH_SIZE = 256
EPOCHS = 35
PATIENCE = 6
LEARNING_RATE = 0.001

CONV_CHANNELS = 64
HIDDEN_SIZE = 64

spec = importlib.util.spec_from_file_location(
    "porto_lstm_reference",
    SOURCE_FILE
)

if spec is None or spec.loader is None:
    raise ImportError(
        f"Không thể tải file {SOURCE_FILE}"
    )

baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

FEATURES = baseline.FEATURES
SEQUENCE_FEATURES = baseline.SEQUENCE_FEATURES


class GeoConvLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.geo_conv = nn.Sequential(
            nn.Conv1d(
                in_channels=4,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.Conv1d(
                in_channels=32,
                out_channels=CONV_CHANNELS,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=CONV_CHANNELS,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True
        )

        self.attribute_network = nn.Sequential(
            nn.Linear(len(FEATURES), 32),
            nn.ReLU()
        )

        self.head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE + 32, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, sequences, lengths, attributes):
        geo_features = self.geo_conv(
            sequences.transpose(1, 2)
        ).transpose(1, 2)

        packed = pack_padded_sequence(
            geo_features,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        sequence_embedding = hidden[-1]

        attribute_embedding = (
            self.attribute_network(attributes)
        )

        combined = torch.cat(
            [
                sequence_embedding,
                attribute_embedding
            ],
            dim=1
        )

        return self.head(combined)


def select_subset(dataset, limit, seed):
    if limit is None or limit >= len(dataset):
        return dataset, None

    selected = np.sort(
        np.random.default_rng(seed).choice(
            len(dataset),
            size=limit,
            replace=False
        )
    )

    return Subset(dataset, selected.tolist()), selected


def create_checkpoint(
    epoch,
    model,
    optimizer,
    best_loss,
    best_epoch,
    best_state,
    history,
    config,
    output_path
):
    temporary = output_path.with_name(
        "checkpoint.tmp.pth"
    )

    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "best_state": best_state,
            "history": history,
            "config": config
        },
        temporary
    )

    temporary.replace(output_path)


def update_comparison(metrics, result_dir, train_rows):
    baseline_path = (
        ROOT / "results" / "porto"
        / "baselines" / "validation_comparison.csv"
    )

    lstm_metrics_path = (
        ROOT / "results" / "porto"
        / "lstm" / "full"
        / "validation_metrics.json"
    )

    lstm_metadata_path = (
        ROOT / "models" / "porto"
        / "lstm" / "full"
        / "metadata.json"
    )

    required = [
        baseline_path,
        lstm_metrics_path,
        lstm_metadata_path
    ]

    if not all(path.exists() for path in required):
        print("Thiếu kết quả baseline để so sánh.")
        return

    comparison = pd.read_csv(baseline_path)

    lstm_metrics = json.loads(
        lstm_metrics_path.read_text(
            encoding="utf-8"
        )
    )

    lstm_metadata = json.loads(
        lstm_metadata_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        not (comparison["Train rows"] == train_rows).all()
        or lstm_metadata["train_rows"] != train_rows
    ):
        print("Số mẫu Train không đồng nhất.")
        return

    additional = pd.DataFrame([
        {
            "Model": "LSTM",
            "Train rows": train_rows,
            **lstm_metrics
        },
        {
            "Model": "Geo-Conv + LSTM",
            "Train rows": train_rows,
            **metrics
        }
    ])

    comparison = pd.concat(
        [comparison, additional],
        ignore_index=True
    )

    comparison.to_csv(
        result_dir / "validation_comparison_all.csv",
        index=False
    )

    print("\nPORTO MODEL COMPARISON")

    print(
        comparison.round(3).to_string(
            index=False
        )
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model_dir = MODEL_DIR / RUN_NAME
    result_dir = RESULT_DIR / RUN_NAME

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train_set = baseline.PortoDataset("train")
    val_set = baseline.PortoDataset("val")

    actual_train_set, train_indices = select_subset(
        train_set,
        TRAIN_LIMIT,
        SEED
    )

    actual_val_set, _ = select_subset(
        val_set,
        VAL_LIMIT,
        SEED + 1
    )

    fit_features = (
        train_set.features
        if train_indices is None
        else train_set.features[train_indices]
    )

    scaler = StandardScaler()
    scaler.fit(fit_features)

    train_set.set_scaler(scaler)
    val_set.set_scaler(scaler)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_loader = baseline.make_loader(
        actual_train_set,
        BATCH_SIZE,
        True,
        device
    )

    val_loader = baseline.make_loader(
        actual_val_set,
        BATCH_SIZE * 2,
        False,
        device
    )

    model = GeoConvLSTM().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    config = {
        "run_name": RUN_NAME,
        "train_rows": len(actual_train_set),
        "validation_rows": len(actual_val_set),
        "train_limit": TRAIN_LIMIT,
        "val_limit": VAL_LIMIT,
        "features": FEATURES,
        "sequence_features": SEQUENCE_FEATURES,
        "batch_size": BATCH_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "conv_channels": CONV_CHANNELS,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "experiment": "offline_known_route"
    }

    checkpoint_path = (
        model_dir / "checkpoint.pth"
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    start_epoch = 1

    if checkpoint_path.exists():
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        if checkpoint["config"] != config:
            raise ValueError(
                "Checkpoint không khớp cấu hình hiện tại"
            )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        best_loss = checkpoint["best_loss"]
        best_epoch = checkpoint["best_epoch"]
        best_state = checkpoint["best_state"]
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1

        print(
            "Khôi phục checkpoint tại epoch",
            checkpoint["epoch"]
        )

    print("\nGEO-CONV + LSTM")
    print("Device:", device)
    print("Train:", len(actual_train_set))
    print("Validation:", len(actual_val_set))
    print("Run:", RUN_NAME)

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss = baseline.epoch_pass(
            model,
            train_loader,
            device,
            optimizer
        )

        val_loss = baseline.epoch_pass(
            model,
            val_loader,
            device
        )

        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError(
                "Loss không hợp lệ"
            )

        history.append({
            "epoch": epoch,
            "train_log_mse": train_loss,
            "val_log_mse": val_loss
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train={train_loss:.5f} | "
            f"val={val_loss:.5f}"
        )

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        create_checkpoint(
            epoch,
            model,
            optimizer,
            best_loss,
            best_epoch,
            best_state,
            history,
            config,
            checkpoint_path
        )

        if epoch - best_epoch >= PATIENCE:
            print("Early stopping")
            break

    if best_state is None:
        raise RuntimeError(
            "Không tìm thấy best model"
        )

    model.load_state_dict(best_state)

    y_val, pred_val = baseline.predict(
        model,
        val_loader,
        device
    )

    metrics = baseline.calculate_metrics(
        y_val,
        pred_val
    )

    torch.save(
        model.cpu().state_dict(),
        model_dir / "model.pth"
    )

    joblib.dump(
        scaler,
        model_dir / "scaler.joblib"
    )

    metadata = {
        **config,
        "best_epoch": best_epoch,
        "best_val_log_mse": best_loss,
        "epochs_completed": len(history),
        "target": "duration_seconds",
        "target_transform": "log1p"
    }

    (
        model_dir / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2
        ),
        encoding="utf-8"
    )

    (
        result_dir / "validation_metrics.json"
    ).write_text(
        json.dumps(
            metrics,
            indent=2
        ),
        encoding="utf-8"
    )

    pd.DataFrame(history).to_csv(
        result_dir / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_seconds": y_val,
        "geoconv_pred_seconds": pred_val
    }).to_csv(
        result_dir / "validation_predictions.csv",
        index=False
    )

    print("\nGEO-CONV VALIDATION")

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )

    if TRAIN_LIMIT is None and VAL_LIMIT is None:
        update_comparison(
            metrics,
            result_dir,
            len(train_set)
        )

    print("\nĐã lưu model:", model_dir)
    print("Đã lưu kết quả:", result_dir)


if __name__ == "__main__":
    main()
