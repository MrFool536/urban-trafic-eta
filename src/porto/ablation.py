import argparse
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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = Path(__file__).with_name("train deeptte.py")
MODEL_ROOT = ROOT / "models" / "porto" / "ablations"
RESULT_ROOT = ROOT / "results" / "porto" / "ablations"
DATA_DIR = ROOT / "data" / "porto" / "processed"
SEED = 42

VARIANTS = {
    "base": (False, False),
    "attention_only": (True, False),
    "local_only": (False, True),
    "full": (True, True),
}

spec = importlib.util.spec_from_file_location(
    "porto_deeptte_reference",
    SOURCE_FILE
)

if spec is None or spec.loader is None:
    raise ImportError(f"Không thể tải {SOURCE_FILE}")

reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

class AblationModel(reference.DeepTTEInspired):
    def __init__(self, use_attention, use_local):
        super().__init__()
        self.use_attention = use_attention
        self.use_local = use_local

    def forward(self, sequences, lengths, attributes):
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

        if self.use_attention:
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
                    device=hidden.device
                )[None, :]
                < lengths.to(hidden.device)[:, None]
            )

            scores = scores.masked_fill(
                ~valid,
                torch.finfo(scores.dtype).min
            )

            weights = torch.softmax(
                scores,
                dim=1
            )

            context = (
                hidden * weights.unsqueeze(-1)
            ).sum(dim=1)

        else:
            indices = (
                lengths.to(hidden.device) - 1
            ).view(-1, 1, 1)

            context = hidden.gather(
                1,
                indices.expand(
                    -1,
                    1,
                    hidden.shape[-1]
                )
            ).squeeze(1)

        entire_log = self.entire_head(
            torch.cat(
                [context, attribute_embedding],
                dim=1
            )
        )

        if (
            self.use_local
            and hidden.shape[1] > reference.LOCAL_WINDOW
        ):
            pairs = torch.cat(
                [
                    hidden[:, :-reference.LOCAL_WINDOW],
                    hidden[:, reference.LOCAL_WINDOW:]
                ],
                dim=-1
            )

            local_log = self.local_head(
                pairs
            ).squeeze(-1)

        else:
            local_log = hidden.new_empty(
                (hidden.shape[0], 0)
            )

        return entire_log, local_log

def select_data(dataset, limit, seed):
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

def save_checkpoint(path, contents):
    temporary = path.with_name(
        "checkpoint.tmp.pth"
    )

    torch.save(contents, temporary)
    os.replace(temporary, path)

def compare_variants(stage):
    rows = []
    signatures = []

    for name, (attention, local) in VARIANTS.items():
        metric_path = (
            RESULT_ROOT / stage / name
            / "validation_metrics.json"
        )

        meta_path = (
            MODEL_ROOT / stage / name
            / "metadata.json"
        )

        if not (
            metric_path.exists()
            and meta_path.exists()
        ):
            return

        metrics = json.loads(
            metric_path.read_text(encoding="utf-8")
        )

        meta = json.loads(
            meta_path.read_text(encoding="utf-8")
        )

        signatures.append(
            (
                meta["stage"],
                meta["train_rows"],
                meta["val_rows"],
                meta["seed"],
                meta["selection_metric"],
                meta["data_signature"],
            )
        )

        rows.append({
            "Variant": name,
            "Attention": attention,
            "Local": local,
            **metrics
        })

    if any(
        signature != signatures[0]
        for signature in signatures[1:]
    ):
        raise ValueError(
            "Các lượt Ablation không dùng cùng điều kiện"
        )

    table = pd.DataFrame(rows)
    directory = RESULT_ROOT / stage

    table.to_csv(
        directory / "ablation_comparison.csv",
        index=False
    )

    print("\nABLATION COMPARISON")
    print(
        table.round(3).to_string(index=False)
    )

    indexed = table.set_index("Variant")
    effects = []

    for metric in (
        "MAE_seconds",
        "RMSE_seconds",
        "MAPE_percent",
        "RMSLE"
    ):
        m = indexed[metric]

        effects.extend([
            {
                "Metric": metric,
                "Effect": "Attention without local",
                "Improvement": float(
                    m["base"] - m["attention_only"]
                )
            },
            {
                "Metric": metric,
                "Effect": "Attention with local",
                "Improvement": float(
                    m["local_only"] - m["full"]
                )
            },
            {
                "Metric": metric,
                "Effect": "Local without attention",
                "Improvement": float(
                    m["base"] - m["local_only"]
                )
            },
            {
                "Metric": metric,
                "Effect": "Local with attention",
                "Improvement": float(
                    m["attention_only"] - m["full"]
                )
            },
        ])

    pd.DataFrame(effects).to_csv(
        directory / "ablation_effects.csv",
        index=False
    )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        required=True,
        choices=VARIANTS
    )

    parser.add_argument(
        "--stage",
        choices=("smoke", "full"),
        default="smoke"
    )

    args = parser.parse_args()

    smoke = args.stage == "smoke"

    train_limit = 20_000 if smoke else None
    val_limit = 5_000 if smoke else None
    batch_size = 128 if smoke else 256
    epochs = 3 if smoke else 35
    patience = 2 if smoke else 6
    learning_rate = 0.001

    use_attention, use_local = VARIANTS[
        args.variant
    ]

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model_dir = (
        MODEL_ROOT / args.stage / args.variant
    )

    result_dir = (
        RESULT_ROOT / args.stage / args.variant
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train = reference.DeepTTEDataset("train")
    val = reference.DeepTTEDataset("val")

    train_used, train_indices = select_data(
        train,
        train_limit,
        SEED
    )

    val_used, _ = select_data(
        val,
        val_limit,
        SEED + 1
    )

    features = (
        train.base.features
        if train_indices is None
        else train.base.features[train_indices]
    )

    scaler = StandardScaler().fit(features)

    train.base.set_scaler(scaler)
    val.base.set_scaler(scaler)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_loader = reference.make_loader(
        train_used,
        batch_size,
        True,
        device
    )

    val_loader = reference.make_loader(
        val_used,
        batch_size * 2,
        False,
        device
    )

    reference.LOCAL_WEIGHT = (
        0.1 if use_local else 0.0
    )

    model = AblationModel(
        use_attention,
        use_local
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    data_signature = {
        split: {
            "bytes": (
                DATA_DIR / f"{split}.csv"
            ).stat().st_size,
            "mtime_ns": (
                DATA_DIR / f"{split}.csv"
            ).stat().st_mtime_ns,
        }
        for split in ("train", "val")
    }

    config = {
        "stage": args.stage,
        "variant": args.variant,
        "attention": use_attention,
        "local": use_local,
        "train_rows": len(train_used),
        "val_rows": len(val_used),
        "seed": SEED,
        "batch_size": batch_size,
        "epochs": epochs,
        "patience": patience,
        "learning_rate": learning_rate,
        "local_window": reference.LOCAL_WINDOW,
        "local_weight": reference.LOCAL_WEIGHT,
        "selection_metric": "val_global_log_mse",
        "data_signature": data_signature,
    }

    best_score = float("inf")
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
                "Checkpoint không khớp cấu hình hoặc dữ liệu"
            )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        best_score = checkpoint["best_score"]
        best_epoch = checkpoint["best_epoch"]
        best_state = checkpoint["best_state"]
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1

        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )

        train_loader.generator.set_state(
            checkpoint["train_loader_state"].cpu()
        )

        val_loader.generator.set_state(
            checkpoint["val_loader_state"].cpu()
        )

        if (
            device.type == "cuda"
            and "cuda_rng_states" in checkpoint
        ):
            torch.cuda.set_rng_state_all([
                state.cpu()
                for state in checkpoint["cuda_rng_states"]
            ])

        print(
            "Khôi phục checkpoint tại epoch",
            checkpoint["epoch"]
        )

    print("\nABLATION")
    print(
        "Variant:", args.variant,
        "| Stage:", args.stage
    )
    print(
        "Device:", device,
        "| Train:", len(train_used),
        "| Val:", len(val_used)
    )
    print(
        "Attention:", use_attention,
        "| Local:", use_local
    )

    for epoch in range(start_epoch, epochs + 1):
        train_result = reference.run_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        val_result = reference.run_epoch(
            model,
            val_loader,
            device
        )

        selection = val_result["global_mse"]

        if not np.isfinite(selection):
            raise RuntimeError(
                "Validation global loss không hữu hạn"
            )

        history.append({
            "epoch": epoch,
            "train_total_loss": train_result["loss"],
            "val_total_loss": val_result["loss"],
            "val_global_log_mse": selection,
            "val_local_huber": val_result["local_huber"],
            "local_windows_used": (
                val_result["local_windows_used"]
            ),
            "local_windows_skipped": (
                val_result["local_windows_skipped"]
            ),
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train={train_result['loss']:.5f} | "
            f"val_global={selection:.5f} | "
            f"val_local={val_result['local_huber']:.5f}"
        )

        if selection < best_score - 1e-5:
            best_score = selection
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_state": best_state,
            "history": history,
            "config": config,
            "torch_rng_state": torch.get_rng_state(),
            "train_loader_state": (
                train_loader.generator.get_state()
            ),
            "val_loader_state": (
                val_loader.generator.get_state()
            ),
        }

        if device.type == "cuda":
            checkpoint["cuda_rng_states"] = (
                torch.cuda.get_rng_state_all()
            )

        save_checkpoint(
            checkpoint_path,
            checkpoint
        )

        if epoch - best_epoch >= patience:
            print("Early stopping")
            break

    if best_state is None:
        raise RuntimeError(
            "Chưa chọn được best model"
        )

    model.load_state_dict(best_state)

    actual, predicted = reference.predict(
        model,
        val_loader,
        device
    )

    metrics = reference.baseline.calculate_metrics(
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

    metadata = {
        **config,
        "best_epoch": best_epoch,
        "best_val_global_log_mse": best_score,
        "completed_epochs": len(history),
        "test_used": False,
    }

    (
        model_dir / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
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
        "predicted_seconds": predicted
    }).to_csv(
        result_dir / "validation_predictions.csv",
        index=False
    )

    print("\nABLATION VALIDATION")
    print(
        json.dumps(
            metrics,
            indent=2
        )
    )
    print("Best epoch:", best_epoch)

    compare_variants(args.stage)

    print("Đã lưu:", model_dir)
    print("Đã lưu:", result_dir)

if __name__ == "__main__":
    main()