
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# 1. CẤU HÌNH
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "nyc" / "processed" / "filtered_4h"
MODEL_DIR = ROOT / "models" / "nyc" / "filtered_4h"
RESULT_DIR = ROOT / "results" / "nyc" / "filtered_4h" / "ann"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_LIMIT = None
BATCH_SIZE = 1024
EPOCHS = 40
PATIENCE = 6
LEARNING_RATE = 0.001

# Chỉ bật khi đã chốt cấu hình cuối cùng
RUN_FINAL_TEST = False

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Thiết bị:", device)

# 2. ĐỌC DỮ LIỆU
train_df = pd.read_csv(
    DATA_DIR / "train_features.csv"
)
val_df = pd.read_csv(
    DATA_DIR / "val_features.csv"
)
test_df = pd.read_csv(
    DATA_DIR / "test_features.csv"
)

TARGET = "trip_duration"

FEATURES = [
    col for col in train_df.columns
    if col != TARGET
]

# Lấy cùng số mẫu và seed như Random Forest
if TRAIN_LIMIT is not None:
    train_df = train_df.sample(
        n=min(TRAIN_LIMIT, len(train_df)),
        random_state=42
    )

X_train_raw = train_df[FEATURES]
X_val_raw = val_df[FEATURES]
X_test_raw = test_df[FEATURES]

y_train = train_df[TARGET].to_numpy(
    dtype=np.float64
)
y_val = val_df[TARGET].to_numpy(
    dtype=np.float64
)
y_test = test_df[TARGET].to_numpy(
    dtype=np.float64
)

# Kiểm tra dữ liệu
for name, X, y in [
    ("Train", X_train_raw, y_train),
    ("Validation", X_val_raw, y_val),
    ("Test", X_test_raw, y_test)
]:
    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError(f"{name}: Feature lỗi")

    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError(f"{name}: Target lỗi")

print("Train:", X_train_raw.shape)
print("Validation:", X_val_raw.shape)
print("Test:", X_test_raw.shape)

# 3. CHUẨN HÓA FEATURES
scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train_raw
).astype(np.float32)

X_val = scaler.transform(
    X_val_raw
).astype(np.float32)

X_test = scaler.transform(
    X_test_raw
).astype(np.float32)

# Lưu scaler để sử dụng khi dự đoán
joblib.dump(
    scaler,
    MODEL_DIR / "ann_scaler.joblib"
)

# 4. BIẾN ĐỔI TARGET
# ANN học log1p(trip_duration)
y_train_log = np.log1p(y_train).astype(
    np.float32
).reshape(-1, 1)

y_val_log = np.log1p(y_val).astype(
    np.float32
).reshape(-1, 1)

# 5. TẠO DATALOADER
train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train_log)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val_log)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# 6. ĐỊNH NGHĨA MÔ HÌNH ANN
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

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)


model = TravelTimeANN(
    input_dim=len(FEATURES)
).to(device)

# 7. LOSS VÀ OPTIMIZER
criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# 8. TRAINING LOOP
best_val_loss = float("inf")
best_epoch = 0
wait = 0

history = []

MODEL_PATH = MODEL_DIR / "ann_model.pth"

for epoch in range(1, EPOCHS + 1):

    # --- Training ---
    model.train()
    train_loss_sum = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(X_batch)

        loss = criterion(
            predictions, y_batch
        )

        loss.backward()
        optimizer.step()

        train_loss_sum += (
            loss.item() * len(X_batch)
        )

    train_loss = (
        train_loss_sum / len(train_dataset)
    )

    # --- Validation ---
    model.eval()
    val_loss_sum = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)

            loss = criterion(
                predictions, y_batch
            )

            val_loss_sum += (
                loss.item() * len(X_batch)
            )

    val_loss = val_loss_sum / len(val_dataset)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train: {train_loss:.5f} | "
        f"Val: {val_loss:.5f}"
    )

    # Lưu trọng số có Validation Loss tốt nhất
    if val_loss < best_val_loss - 1e-5:
        best_val_loss = val_loss
        best_epoch = epoch
        wait = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )
    else:
        wait += 1

    # Early Stopping
    if wait >= PATIENCE:
        print("Early Stopping!")
        break

print("Best epoch:", best_epoch)

# 9. TẢI LẠI MÔ HÌNH TỐT NHẤT
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()

# 10. HÀM DỰ ĐOÁN
def predict_seconds(X):
    outputs = []

    with torch.no_grad():
        for start in range(0, len(X), 4096):
            batch = torch.from_numpy(
                X[start:start + 4096]
            ).to(device)

            pred_log = model(batch)
            outputs.append(
                pred_log.cpu().numpy().ravel()
            )

    pred_log = np.concatenate(outputs)

    if not np.isfinite(pred_log).all():
        raise ValueError("ANN dự đoán NaN/Inf")

    # Đổi từ log1p về giây
    predictions = np.expm1(
        pred_log.astype(np.float64)
    )

    return np.maximum(predictions, 0)

# 11. TÍNH METRICS
def evaluate(y_true, y_pred, label):

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    mape = (
        mean_absolute_percentage_error(
            y_true, y_pred
        ) * 100
    )

    rmsle = np.sqrt(np.mean(
        (
            np.log1p(y_true)
            - np.log1p(y_pred)
        ) ** 2
    ))

    metrics = {
        "MAE_seconds": float(mae),
        "RMSE_seconds": float(rmse),
        "MAPE_percent": float(mape),
        "RMSLE": float(rmsle)
    }

    print(f"\n{label}")
    print(f"MAE:   {mae:.2f} giây")
    print(f"RMSE:  {rmse:.2f} giây")
    print(f"MAPE:  {mape:.2f}%")
    print(f"RMSLE: {rmsle:.4f}")

    return metrics

# 12. ĐÁNH GIÁ VALIDATION
val_predictions = predict_seconds(X_val)

val_metrics = evaluate(
    y_val,
    val_predictions,
    "ANN VALIDATION"
)

with open(
    RESULT_DIR / "validation_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(val_metrics, f, indent=4)

# 13. LƯU THÔNG TIN MÔ HÌNH
metadata = {
    "model": "Feed Forward Neural Network",
    "features": FEATURES,
    "target": TARGET,
    "target_transform": "log1p",
    "architecture": [len(FEATURES), 128, 64, 1],
    "train_samples": len(X_train),
    "best_epoch": best_epoch,
    "best_val_loss": best_val_loss,
    "seed": SEED
}

with open(
    MODEL_DIR / "ann_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

# 14. VẼ BIỂU ĐỒ LOSS
history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.plot(
    history_df["epoch"],
    history_df["train_loss"],
    label="Train Loss"
)

plt.plot(
    history_df["epoch"],
    history_df["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss on log1p(duration)")
plt.title("ANN Training History")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "training_loss.png"
)
plt.close()

# 15. ĐÁNH GIÁ TEST CUỐI CÙNG
if RUN_FINAL_TEST:
    test_predictions = predict_seconds(X_test)

    test_metrics = evaluate(
        y_test,
        test_predictions,
        "ANN TEST"
    )

    with open(
        RESULT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(test_metrics, f, indent=4)

print("\nHOÀN THÀNH HUẤN LUYỆN ANN!")
print("Model:", MODEL_PATH)
