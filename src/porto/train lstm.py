import csv
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "porto" / "processed"
CACHE_DIR = DATA_DIR / "lstm_cache"
MODEL_DIR = ROOT / "models" / "porto" / "lstm"
RESULT_DIR = ROOT / "results" / "porto" / "lstm"
BASELINE_RESULTS = ROOT / "results" / "porto" / "baselines" / "validation_comparison.csv"

SEED = 42
TRAIN_LIMIT = None
RUN_NAME = "full"
CHUNK_SIZE = 2000
BATCH_SIZE = 256
EPOCHS = 35
PATIENCE = 6
LEARNING_RATE = 0.001
HIDDEN_SIZE = 64
NUM_LAYERS = 1
CACHE_VERSION = 1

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

SEQUENCE_FEATURES = ["x_km", "y_km", "dx_km", "dy_km"]


def make_sequence(value):
    points = np.asarray(json.loads(value), dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 256:
        raise ValueError("Kích thước trajectory không hợp lệ")

    if not np.isfinite(points).all():
        raise ValueError("Tọa độ GPS không hợp lệ")

    latitude_rad = np.deg2rad(points[0, 1])

    x_km = (
        (points[:, 0] - points[0, 0])
        * 111.320
        * np.cos(latitude_rad)
    )

    y_km = (
        (points[:, 1] - points[0, 1])
        * 110.574
    )

    dx_km = np.diff(x_km, prepend=x_km[0])
    dy_km = np.diff(y_km, prepend=y_km[0])

    return np.column_stack(
        (x_km, y_km, dx_km, dy_km)
    ).astype(np.float32)


def cache_paths(split):
    return {
        "sequence": CACHE_DIR / f"{split}_sequence.bin",
        "features": CACHE_DIR / f"{split}_features.bin",
        "targets": CACHE_DIR / f"{split}_targets.bin",
        "offsets": CACHE_DIR / f"{split}_offsets.npy",
        "metadata": CACHE_DIR / f"{split}_metadata.json",
    }


def ensure_cache(split):
    source = DATA_DIR / f"{split}.csv"

    if not source.is_file():
        raise FileNotFoundError(source)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths = cache_paths(split)

    signature = {
        "version": CACHE_VERSION,
        "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "features": FEATURES,
        "sequence_features": SEQUENCE_FEATURES,
    }

    if all(path.is_file() for path in paths.values()):
        metadata = json.loads(
            paths["metadata"].read_text(encoding="utf-8")
        )

        if all(metadata.get(k) == v for k, v in signature.items()):
            valid_sizes = (
                paths["sequence"].stat().st_size
                == metadata["points"] * 4 * 4
                and paths["features"].stat().st_size
                == metadata["rows"] * len(FEATURES) * 4
                and paths["targets"].stat().st_size
                == metadata["rows"] * 4
            )

            if valid_sizes:
                print(
                    f"Cache {split.upper()}: "
                    f"{metadata['rows']:,} chuyến"
                )
                return paths, metadata

    offsets = [0]
    rows = 0
    points_total = 0

    required = set(
        FEATURES + ["trajectory_json", "duration_seconds"]
    )

    with (
        source.open("r", encoding="utf-8-sig", newline="") as input_file,
        paths["sequence"].open("wb") as seq_file,
        paths["features"].open("wb") as feature_file,
        paths["targets"].open("wb") as target_file,
    ):
        reader = csv.DictReader(input_file)

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"{split}.csv thiếu cột: {sorted(missing)}"
            )

        seq_buffer = []
        feature_buffer = []
        target_buffer = []

        def flush():
            if not seq_buffer:
                return

            np.concatenate(
                seq_buffer, axis=0
            ).tofile(seq_file)

            np.asarray(
                feature_buffer,
                dtype=np.float32
            ).tofile(feature_file)

            np.asarray(
                target_buffer,
                dtype=np.float32
            ).tofile(target_file)

            seq_buffer.clear()
            feature_buffer.clear()
            target_buffer.clear()

        for row in reader:
            try:
                sequence = make_sequence(
                    row["trajectory_json"]
                )

                features = np.asarray(
                    [float(row[name]) for name in FEATURES],
                    dtype=np.float32
                )

                target = float(
                    row["duration_seconds"]
                )

                if (
                    not np.isfinite(features).all()
                    or not np.isfinite(target)
                    or target <= 0
                ):
                    raise ValueError(
                        "Feature hoặc target không hợp lệ"
                    )

            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"Lỗi dữ liệu {split}, dòng {rows + 2}"
                ) from exc

            seq_buffer.append(sequence)
            feature_buffer.append(features)
            target_buffer.append(target)

            rows += 1
            points_total += len(sequence)
            offsets.append(points_total)

            if len(seq_buffer) >= CHUNK_SIZE:
                flush()

            if rows % 100_000 == 0:
                print(
                    f"Đã đọc {split.upper()}: "
                    f"{rows:,} chuyến"
                )

        flush()

    np.save(
        paths["offsets"],
        np.asarray(offsets, dtype=np.int64)
    )

    metadata = {
        **signature,
        "rows": rows,
        "points": points_total,
    }

    paths["metadata"].write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print(
        f"Tạo cache {split.upper()}: "
        f"{rows:,} chuyến, "
        f"{points_total:,} GPS points"
    )

    return paths, metadata


class PortoDataset(Dataset):
    def __init__(self, split):
        paths, metadata = ensure_cache(split)

        self.count = metadata["rows"]

        self.offsets = np.load(
            paths["offsets"],
            mmap_mode="r"
        )

        self.sequences = np.memmap(
            paths["sequence"],
            dtype="float32",
            mode="r",
            shape=(metadata["points"], 4)
        )

        self.features = np.memmap(
            paths["features"],
            dtype="float32",
            mode="r",
            shape=(self.count, len(FEATURES))
        )

        self.targets = np.memmap(
            paths["targets"],
            dtype="float32",
            mode="r",
            shape=(self.count,)
        )

        self.mean = np.zeros(
            len(FEATURES),
            dtype=np.float32
        )

        self.scale = np.ones(
            len(FEATURES),
            dtype=np.float32
        )

    def set_scaler(self, scaler):
        self.mean = scaler.mean_.astype(np.float32)
        self.scale = scaler.scale_.astype(np.float32)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])

        sequence = np.array(
            self.sequences[start:end],
            dtype=np.float32,
            copy=True
        )

        attributes = (
            np.asarray(self.features[index]) - self.mean
        ) / self.scale

        target = float(self.targets[index])

        return (
            torch.from_numpy(sequence),
            torch.from_numpy(
                np.asarray(
                    attributes,
                    dtype=np.float32
                ).copy()
            ),
            torch.tensor(
                np.log1p(target),
                dtype=torch.float32
            ),
            torch.tensor(
                target,
                dtype=torch.float32
            ),
        )


def collate(batch):
    sequences, attributes, log_targets, targets = zip(
        *batch
    )

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long
    )

    padded = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0.0
    )

    return (
        padded,
        lengths,
        torch.stack(attributes),
        torch.stack(log_targets).unsqueeze(1),
        torch.stack(targets),
    )


class TravelTimeLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=4,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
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
        packed = pack_padded_sequence(
            sequences,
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
            (sequence_embedding, attribute_embedding),
            dim=1
        )

        return self.head(combined)


def make_loader(dataset, batch_size, shuffle, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(SEED),
    )


def epoch_pass(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    count = 0

    with (
        torch.enable_grad()
        if training
        else torch.inference_mode()
    ):
        for sequences, lengths, attributes, log_targets, _ in loader:
            sequences = sequences.to(
                device,
                non_blocking=True
            )

            attributes = attributes.to(
                device,
                non_blocking=True
            )

            log_targets = log_targets.to(
                device,
                non_blocking=True
            )

            output = model(
                sequences,
                lengths,
                attributes
            )

            loss = nn.functional.mse_loss(
                output,
                log_targets
            )

            if training:
                optimizer.zero_grad(
                    set_to_none=True
                )

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=2.0
                )

                optimizer.step()

            total_loss += loss.item() * len(sequences)
            count += len(sequences)

    return total_loss / count


def predict(model, loader, device):
    model.eval()

    predicted = []
    actual = []

    with torch.inference_mode():
        for sequences, lengths, attributes, _, targets in loader:
            log_pred = model(
                sequences.to(device),
                lengths,
                attributes.to(device)
            ).cpu().numpy().ravel()

            pred = np.maximum(
                np.expm1(
                    np.clip(
                        log_pred.astype(np.float64),
                        -20,
                        18
                    )
                ),
                0
            )

            predicted.append(pred)

            actual.append(
                targets.numpy().astype(np.float64)
            )

    return (
        np.concatenate(actual),
        np.concatenate(predicted)
    )


def calculate_metrics(y, pred):
    errors = pred - y

    return {
        "MAE_seconds": float(
            np.mean(np.abs(errors))
        ),
        "RMSE_seconds": float(
            np.sqrt(np.mean(errors ** 2))
        ),
        "MAPE_percent": float(
            100 * np.mean(np.abs(errors) / y)
        ),
        "RMSLE": float(
            np.sqrt(
                np.mean(
                    (
                        np.log1p(y)
                        - np.log1p(pred)
                    ) ** 2
                )
            )
        ),
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if TRAIN_LIMIT is not None and TRAIN_LIMIT <= 0:
        raise ValueError(
            "TRAIN_LIMIT phải là số dương hoặc None"
        )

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

    train_set = PortoDataset("train")
    val_set = PortoDataset("val")

    rng = np.random.default_rng(SEED)

    if (
        TRAIN_LIMIT is not None
        and TRAIN_LIMIT < len(train_set)
    ):
        selected = np.sort(
            rng.choice(
                len(train_set),
                size=TRAIN_LIMIT,
                replace=False
            )
        )

        fit_features = train_set.features[selected]

        actual_train_set = Subset(
            train_set,
            selected.tolist()
        )

    else:
        fit_features = train_set.features
        actual_train_set = train_set

    scaler = StandardScaler()
    scaler.fit(fit_features)

    train_set.set_scaler(scaler)
    val_set.set_scaler(scaler)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_loader = make_loader(
        actual_train_set,
        BATCH_SIZE,
        True,
        device
    )

    val_loader = make_loader(
        val_set,
        BATCH_SIZE * 2,
        False,
        device
    )

    model = TravelTimeLSTM().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print(
        f"Device: {device} | "
        f"Train: {len(actual_train_set):,} | "
        f"Val: {len(val_set):,}"
    )

    print("Sequence features:", SEQUENCE_FEATURES)
    print("Tabular features:", FEATURES)
    print("Target: duration_seconds (train on log1p)")

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = epoch_pass(
            model,
            train_loader,
            device,
            optimizer
        )

        val_loss = epoch_pass(
            model,
            val_loader,
            device
        )

        history.append({
            "epoch": epoch,
            "train_log_mse": train_loss,
            "val_log_mse": val_loss,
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
                for key, value
                in model.state_dict().items()
            }

        elif epoch - best_epoch >= PATIENCE:
            print("Early stopping")
            break

    model.load_state_dict(best_state)

    y_val, pred_val = predict(
        model,
        val_loader,
        device
    )

    metrics = calculate_metrics(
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
        "experiment": "offline_known_route",
        "run": RUN_NAME,
        "features": FEATURES,
        "sequence_features": SEQUENCE_FEATURES,
        "target": "duration_seconds",
        "target_transform": "log1p",
        "train_rows": len(actual_train_set),
        "val_rows": len(val_set),
        "best_epoch": best_epoch,
        "best_val_log_mse": best_loss,
        "device": str(device),
        "lstm_hidden_size": HIDDEN_SIZE,
        "lstm_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
    }

    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    (result_dir / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    pd.DataFrame(history).to_csv(
        result_dir / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_seconds": y_val,
        "lstm_pred_seconds": pred_val,
    }).to_csv(
        result_dir / "validation_predictions.csv",
        index=False
    )

    print("\nLSTM VALIDATION")
    print(json.dumps(metrics, indent=2))

    if TRAIN_LIMIT is None and BASELINE_RESULTS.is_file():
        comparison = pd.read_csv(BASELINE_RESULTS)

        comparable = (
            "Train rows" in comparison.columns
            and (
                comparison["Train rows"] == len(train_set)
            ).all()
        )

        if comparable:
            new_row = {
                "Model": "LSTM",
                "Train rows": len(train_set),
                **metrics
            }

            comparison = pd.concat(
                [
                    comparison,
                    pd.DataFrame([new_row])
                ],
                ignore_index=True
            )

            comparison.to_csv(
                result_dir / "validation_comparison_all.csv",
                index=False
            )

            print(
                "\nPORTO FULL-TRAIN VALIDATION COMPARISON"
            )

            print(
                comparison.round(3).to_string(index=False)
            )

        else:
            print(
                "Baseline dùng số mẫu Train khác nhau; "
                "không tạo bảng so sánh chung"
            )

    print("\nĐã lưu model:", model_dir)
    print("Đã lưu kết quả:", result_dir)


if __name__ == "__main__":
    main()
