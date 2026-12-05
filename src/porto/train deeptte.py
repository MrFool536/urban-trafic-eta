import importlib.util
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = Path(__file__).with_name("train lstm.py")
DATA_DIR = ROOT / "data" / "porto" / "processed"
CACHE_DIR = DATA_DIR / "lstm_cache"
MODEL_DIR = ROOT / "models" / "porto" / "deeptte"
RESULT_DIR = ROOT / "results" / "porto" / "deeptte"

SEED = 42
TRAIN_LIMIT = None
VAL_LIMIT = None
RUN_NAME = "full"
BATCH_SIZE = 256
EPOCHS = 35
PATIENCE = 6
LEARNING_RATE = 0.001
HIDDEN_SIZE = 64
LOCAL_WINDOW = 5
LOCAL_WEIGHT = 0.1
LOCAL_SPEED_LIMIT_KMH = 180.0
CHUNK_SIZE = 10_000

spec = importlib.util.spec_from_file_location(
    "porto_lstm_reference",
    SOURCE_FILE
)

if spec is None or spec.loader is None:
    raise ImportError(f"Không thể tải {SOURCE_FILE}")

baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

FEATURES = baseline.FEATURES


def build_elapsed_cache(split, base):
    source = DATA_DIR / f"{split}.csv"
    path = CACHE_DIR / f"{split}_elapsed.bin"
    metadata_path = CACHE_DIR / f"{split}_elapsed_metadata.json"

    signature = {
        "version": 1,
        "source_bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns,
        "rows": len(base),
        "points": len(base.sequences),
    }

    if path.is_file() and metadata_path.is_file():
        saved = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if (
            saved == signature
            and path.stat().st_size == signature["points"] * 4
        ):
            print(
                f"Elapsed cache {split.upper()}: sẵn sàng"
            )

            return np.memmap(
                path,
                dtype=np.float32,
                mode="r",
                shape=(signature["points"],)
            )

    print(f"Tạo elapsed cache {split.upper()}...")

    temporary = path.with_suffix(".tmp")
    count = 0

    try:
        with temporary.open("wb") as handle:
            reader = pd.read_csv(
                source,
                usecols=["elapsed_seconds_json"],
                chunksize=CHUNK_SIZE
            )

            for chunk in reader:
                batch = []

                for raw in chunk["elapsed_seconds_json"]:
                    elapsed = np.asarray(
                        json.loads(raw),
                        dtype=np.float32
                    )

                    expected = int(
                        base.offsets[count + 1]
                        - base.offsets[count]
                    )

                    duration = float(
                        base.targets[count]
                    )

                    if (
                        elapsed.ndim != 1
                        or len(elapsed) != expected
                        or not np.isfinite(elapsed).all()
                        or abs(float(elapsed[0])) > 0.01
                        or abs(
                            float(elapsed[-1]) - duration
                        ) > 0.02
                        or np.any(
                            np.diff(elapsed) < -0.01
                        )
                    ):
                        raise ValueError(
                            f"Nhãn elapsed không hợp lệ: "
                            f"{split}, dòng {count + 2}"
                        )

                    batch.append(elapsed)
                    count += 1

                if batch:
                    np.concatenate(batch).tofile(handle)

                if count % 100_000 < len(chunk):
                    print(
                        f"  {count:,} hành trình"
                    )

        if (
            count != len(base)
            or temporary.stat().st_size
            != signature["points"] * 4
        ):
            raise ValueError(
                f"Cache elapsed sai kích thước: {split}"
            )

        os.replace(temporary, path)

        metadata_path.write_text(
            json.dumps(signature, indent=2),
            encoding="utf-8"
        )

    finally:
        temporary.unlink(missing_ok=True)

    return np.memmap(
        path,
        dtype=np.float32,
        mode="r",
        shape=(signature["points"],)
    )


class DeepTTEDataset(Dataset):
    def __init__(self, split):
        self.base = baseline.PortoDataset(split)
        self.elapsed = build_elapsed_cache(
            split,
            self.base
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sequence, attributes, log_target, target = (
            self.base[index]
        )

        start = int(self.base.offsets[index])
        end = int(self.base.offsets[index + 1])

        elapsed = torch.from_numpy(
            np.array(
                self.elapsed[start:end],
                copy=True
            )
        )

        return (
            sequence,
            attributes,
            log_target,
            target,
            elapsed
        )


def collate(batch):
    sequences, attributes, log_targets, targets, elapsed = (
        zip(*batch)
    )

    lengths = torch.tensor(
        [len(s) for s in sequences],
        dtype=torch.long
    )

    return (
        pad_sequence(
            sequences,
            batch_first=True
        ),
        lengths,
        torch.stack(attributes),
        torch.stack(log_targets).unsqueeze(1),
        torch.stack(targets),
        pad_sequence(
            elapsed,
            batch_first=True
        ),
    )


class DeepTTEInspired(nn.Module):
    def __init__(self):
        super().__init__()

        self.geo_conv = nn.Sequential(
            nn.Conv1d(
                4, 32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.Conv1d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            64,
            HIDDEN_SIZE,
            batch_first=True
        )

        self.attribute_network = nn.Sequential(
            nn.Linear(len(FEATURES), 32),
            nn.ReLU()
        )

        self.attention_hidden = nn.Linear(
            HIDDEN_SIZE, 64
        )

        self.attention_attribute = nn.Linear(
            32, 64
        )

        self.attention_score = nn.Linear(
            64, 1
        )

        self.entire_head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE + 32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.local_head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        sequences,
        lengths,
        attributes
    ):
        conv = self.geo_conv(
            sequences.transpose(1, 2)
        ).transpose(1, 2)

        packed = pack_padded_sequence(
            conv,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.lstm(packed)

        hidden, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=sequences.shape[1]
        )

        attribute_embedding = (
            self.attribute_network(attributes)
        )

        attention_features = torch.tanh(
            self.attention_hidden(hidden)
            + self.attention_attribute(
                attribute_embedding
            ).unsqueeze(1)
        )

        scores = self.attention_score(
            attention_features
        ).squeeze(-1)

        valid = (
            torch.arange(
                hidden.shape[1],
                device=lengths.device
            )[None, :]
            < lengths[:, None]
        )

        scores = scores.masked_fill(
            ~valid,
            torch.finfo(scores.dtype).min
        )

        attention = torch.softmax(
            scores,
            dim=1
        )

        context = torch.sum(
            hidden * attention.unsqueeze(-1),
            dim=1
        )

        entire_log = self.entire_head(
            torch.cat(
                [context, attribute_embedding],
                dim=1
            )
        )

        if hidden.shape[1] <= LOCAL_WINDOW:
            local_log = hidden.new_empty(
                (hidden.shape[0], 0)
            )

        else:
            pairs = torch.cat(
                [
                    hidden[:, :-LOCAL_WINDOW],
                    hidden[:, LOCAL_WINDOW:]
                ],
                dim=-1
            )

            local_log = self.local_head(
                pairs
            ).squeeze(-1)

        return entire_log, local_log


def make_loader(
    dataset,
    batch_size,
    shuffle,
    device
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=(
            torch.Generator().manual_seed(SEED)
        ),
    )


def batch_loss(model, batch, device):
    (
        sequences,
        lengths,
        attributes,
        log_target,
        _,
        elapsed
    ) = batch

    sequences = sequences.to(
        device,
        non_blocking=True
    )

    lengths = lengths.to(
        device,
        non_blocking=True
    )

    attributes = attributes.to(
        device,
        non_blocking=True
    )

    log_target = log_target.to(
        device,
        non_blocking=True
    )

    elapsed = elapsed.to(
        device,
        non_blocking=True
    )

    global_log, local_log = model(
        sequences,
        lengths,
        attributes
    )

    global_loss = nn.functional.mse_loss(
        global_log,
        log_target
    )

    local_loss = global_loss.new_zeros(())
    used = 0
    discarded = 0

    if local_log.shape[1] > 0:
        local_seconds = (
            elapsed[:, LOCAL_WINDOW:]
            - elapsed[:, :-LOCAL_WINDOW]
        )

        step_km = torch.linalg.vector_norm(
            sequences[:, :, 2:4],
            dim=-1
        )

        cumulative_km = torch.cumsum(
            step_km,
            dim=1
        )

        local_distance_km = (
            cumulative_km[:, LOCAL_WINDOW:]
            - cumulative_km[:, :-LOCAL_WINDOW]
        )

        positions = torch.arange(
            local_log.shape[1],
            device=device
        )[None, :]

        in_range = (
            positions + LOCAL_WINDOW
            < lengths[:, None]
        )

        valid = (
            in_range
            & (local_seconds > 0.01)
            & (local_distance_km > 0.01)
            & (
                local_distance_km * 3600
                / local_seconds.clamp_min(0.01)
                <= LOCAL_SPEED_LIMIT_KMH
            )
        )

        used = int(valid.sum().item())

        discarded = int(
            (in_range & ~valid).sum().item()
        )

        if used:
            local_loss = (
                nn.functional.smooth_l1_loss(
                    local_log[valid],
                    torch.log1p(
                        local_seconds[valid]
                    ),
                    beta=0.2
                )
            )

    combined = (
        global_loss
        + LOCAL_WEIGHT * local_loss
    )

    return (
        combined,
        float(global_loss.item()),
        float(local_loss.item()),
        used,
        discarded
    )


def run_epoch(
    model,
    loader,
    device,
    optimizer=None
):
    training = optimizer is not None
    model.train(training)

    total = 0.0
    global_total = 0.0
    local_total = 0.0
    total_rows = 0
    used_windows = 0
    discarded_windows = 0

    with (
        torch.enable_grad()
        if training
        else torch.inference_mode()
    ):
        for batch in loader:
            (
                loss,
                global_value,
                local_value,
                used,
                discarded
            ) = batch_loss(
                model,
                batch,
                device
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Loss không hữu hạn"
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

            size = len(batch[0])

            total += loss.item() * size
            global_total += global_value * size
            local_total += local_value * size
            total_rows += size

            used_windows += used
            discarded_windows += discarded

    return {
        "loss": total / total_rows,
        "global_mse": global_total / total_rows,
        "local_huber": local_total / total_rows,
        "local_windows_used": used_windows,
        "local_windows_skipped": discarded_windows,
    }


def predict(model, loader, device):
    model.eval()

    targets = []
    predictions = []

    with torch.inference_mode():
        for (
            sequences,
            lengths,
            attributes,
            _,
            actual,
            _
        ) in loader:

            log_pred, _ = model(
                sequences.to(device),
                lengths.to(device),
                attributes.to(device)
            )

            log_values = (
                log_pred.cpu()
                .numpy()
                .ravel()
                .astype(np.float64)
            )

            output = np.maximum(
                np.expm1(
                    np.clip(
                        log_values,
                        -20,
                        18
                    )
                ),
                0
            )

            targets.append(
                actual.numpy().astype(
                    np.float64
                )
            )

            predictions.append(output)

    return (
        np.concatenate(targets),
        np.concatenate(predictions)
    )


def choose(dataset, limit, seed):
    if limit is None or limit >= len(dataset):
        return dataset, None

    indices = np.sort(
        np.random.default_rng(seed).choice(
            len(dataset),
            size=limit,
            replace=False
        )
    )

    return (
        Subset(dataset, indices.tolist()),
        indices
    )


def compare_full(
    metrics,
    result_dir,
    train_rows,
    val_rows
):
    baseline_path = (
        ROOT / "results" / "porto"
        / "baselines"
        / "validation_comparison.csv"
    )

    lstm_metric_path = (
        ROOT / "results" / "porto"
        / "lstm" / "full"
        / "validation_metrics.json"
    )

    lstm_meta_path = (
        ROOT / "models" / "porto"
        / "lstm" / "full"
        / "metadata.json"
    )

    geo_metric_path = (
        ROOT / "results" / "porto"
        / "geoconv_lstm" / "full"
        / "validation_metrics.json"
    )

    geo_meta_path = (
        ROOT / "models" / "porto"
        / "geoconv_lstm" / "full"
        / "metadata.json"
    )

    required = [
        baseline_path,
        lstm_metric_path,
        lstm_meta_path,
        geo_metric_path,
        geo_meta_path
    ]

    if not all(path.is_file() for path in required):
        print(
            "Chưa đủ kết quả cũ để tạo bảng 5 mô hình"
        )
        return

    comparison = pd.read_csv(
        baseline_path
    )

    lstm_meta = json.loads(
        lstm_meta_path.read_text(
            encoding="utf-8"
        )
    )

    geo_meta = json.loads(
        geo_meta_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        not (
            comparison["Train rows"]
            == train_rows
        ).all()
        or lstm_meta["train_rows"] != train_rows
        or geo_meta["train_rows"] != train_rows
        or lstm_meta.get("val_rows") != val_rows
        or geo_meta.get("validation_rows") != val_rows
    ):
        print(
            "Số mẫu huấn luyện hoặc đánh giá "
            "không đồng nhất"
        )
        return

    result_rows = [
        {
            "Model": "LSTM",
            "Train rows": train_rows,
            **json.loads(
                lstm_metric_path.read_text(
                    encoding="utf-8"
                )
            )
        },
        {
            "Model": "Geo-Conv + LSTM",
            "Train rows": train_rows,
            **json.loads(
                geo_metric_path.read_text(
                    encoding="utf-8"
                )
            )
        },
        {
            "Model": "DeepTTE-inspired",
            "Train rows": train_rows,
            **metrics
        },
    ]

    comparison = pd.concat(
        [
            comparison,
            pd.DataFrame(result_rows)
        ],
        ignore_index=True
    )

    comparison.to_csv(
        result_dir / "validation_comparison_all.csv",
        index=False
    )

    print(
        "\nPORTO VALIDATION – 5 MODELS"
    )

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

    train = DeepTTEDataset("train")
    val = DeepTTEDataset("val")

    train_used, train_indices = choose(
        train,
        TRAIN_LIMIT,
        SEED
    )

    val_used, _ = choose(
        val,
        VAL_LIMIT,
        SEED + 1
    )

    fit_features = (
        train.base.features
        if train_indices is None
        else train.base.features[train_indices]
    )

    scaler = StandardScaler().fit(
        fit_features
    )

    train.base.set_scaler(scaler)
    val.base.set_scaler(scaler)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_loader = make_loader(
        train_used,
        BATCH_SIZE,
        True,
        device
    )

    val_loader = make_loader(
        val_used,
        BATCH_SIZE * 2,
        False,
        device
    )

    model = DeepTTEInspired().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    config = {
        "run_name": RUN_NAME,
        "train_rows": len(train_used),
        "val_rows": len(val_used),
        "features": FEATURES,
        "hidden_size": HIDDEN_SIZE,
        "local_window": LOCAL_WINDOW,
        "local_weight": LOCAL_WEIGHT,
        "local_speed_limit_kmh": (
            LOCAL_SPEED_LIMIT_KMH
        ),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "experiment": "offline_known_route",
    }

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    start_epoch = 1

    checkpoint_path = (
        model_dir / "checkpoint.pth"
    )

    if checkpoint_path.is_file():
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        if checkpoint["config"] != config:
            raise ValueError(
                "Checkpoint không khớp cấu hình"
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
            "Khôi phục checkpoint epoch",
            checkpoint["epoch"]
        )

    print(
        f"Device: {device} | "
        f"Train: {len(train_used):,} | "
        f"Val: {len(val_used):,}"
    )

    print(
        f"Local supervision: "
        f"{LOCAL_WINDOW} GPS intervals | "
        f"weight={LOCAL_WEIGHT}"
    )

    for epoch in range(
        start_epoch,
        EPOCHS + 1
    ):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_global_log_mse": (
                val_metrics["global_mse"]
            ),
            "val_local_huber": (
                val_metrics["local_huber"]
            ),
            "val_local_windows_used": (
                val_metrics["local_windows_used"]
            ),
            "val_local_windows_skipped": (
                val_metrics["local_windows_skipped"]
            ),
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train={train_metrics['loss']:.5f} | "
            f"val={val_metrics['loss']:.5f} | "
            f"global={val_metrics['global_mse']:.5f} | "
            f"local={val_metrics['local_huber']:.5f}"
        )

        if val_metrics["loss"] < best_loss - 1e-5:
            best_loss = val_metrics["loss"]
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

        temporary = checkpoint_path.with_suffix(
            ".tmp"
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
                "config": config,
            },
            temporary
        )

        os.replace(
            temporary,
            checkpoint_path
        )

        if epoch - best_epoch >= PATIENCE:
            print("Early stopping")
            break

    if best_state is None:
        raise RuntimeError(
            "Chưa có checkpoint hợp lệ"
        )

    model.load_state_dict(best_state)

    actual, predicted = predict(
        model,
        val_loader,
        device
    )

    metrics = baseline.calculate_metrics(
        actual,
        predicted
    )

    torch.save(
        model.cpu().state_dict(),
        model_dir / "model.pth"
    )

    joblib.dump(
        scaler,
        model_dir / "scaler.joblib"
    )

    (
        model_dir / "metadata.json"
    ).write_text(
        json.dumps(
            {
                **config,
                "best_epoch": best_epoch,
                "best_val_combined_loss": best_loss,
                "target": "duration_seconds",
                "target_transform": "log1p",
                "test_used": False,
            },
            indent=2
        ),
        encoding="utf-8"
    )

    (
        result_dir / "validation_metrics.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    pd.DataFrame(history).to_csv(
        result_dir / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual_seconds": actual,
        "deeptte_pred_seconds": predicted
    }).to_csv(
        result_dir / "validation_predictions.csv",
        index=False
    )

    print(
        "\nDEEPTTE-INSPIRED VALIDATION"
    )

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )

    if TRAIN_LIMIT is None and VAL_LIMIT is None:
        compare_full(
            metrics,
            result_dir,
            len(train),
            len(val)
        )

    print("Đã lưu model:", model_dir)
    print("Đã lưu kết quả:", result_dir)


if __name__ == "__main__":
    main()
