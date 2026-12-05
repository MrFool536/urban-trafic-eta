
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

# 1. CẤU HÌNH
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "nyc" / "processed" / "filtered_4h"
MODEL_DIR = ROOT / "models" / "nyc" / "filtered_4h"
RESULT_DIR = ROOT / "results" / "nyc" / "filtered_4h"

TARGET = "trip_duration"

# 2. ĐỌC TẬP TEST
test_df = pd.read_csv(
    DATA_DIR / "test_features.csv"
)

y_test = test_df[TARGET].to_numpy(dtype=float)

print("TEST DATASET")
print("Số chuyến:", len(test_df))

# 3. TẢI RANDOM FOREST
rf_artifact = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

rf_model = rf_artifact["model"]
rf_features = rf_artifact["features"]

# 4. TẢI THÔNG TIN ANN
with open(
    MODEL_DIR / "ann_metadata.json",
    encoding="utf-8"
) as f:
    ann_metadata = json.load(f)

ann_features = ann_metadata["features"]

# Kiểm tra tính nhất quán
assert rf_features == ann_features, (
    "Hai mô hình sử dụng features khác nhau!"
)

assert (
    rf_artifact["training_rows"]
    == ann_metadata["train_samples"]
), "Hai mô hình dùng số mẫu Train khác nhau!"

assert ann_metadata["target_transform"] == "log1p"

features = rf_features

X_test = test_df[features]

if (
    not np.isfinite(
        X_test.to_numpy(dtype=float)
    ).all()
    or not np.isfinite(y_test).all()
    or (y_test <= 0).any()
):
    raise ValueError("Test chứa giá trị không hợp lệ")

# 5. DỰ ĐOÁN RANDOM FOREST
rf_pred = rf_model.predict(X_test)
rf_pred = np.maximum(rf_pred, 0)

# 6. ĐỊNH NGHĨA ANN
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

# 7. TẢI ANN VÀ SCALER
scaler = joblib.load(
    MODEL_DIR / "ann_scaler.joblib"
)

X_ann = scaler.transform(
    X_test
).astype(np.float32)

device = torch.device("cpu")

ann_model = TravelTimeANN(
    len(ann_features)
).to(device)

ann_model.load_state_dict(
    torch.load(
        MODEL_DIR / "ann_model.pth",
        map_location=device,
        weights_only=True
    )
)

ann_model.eval()

# 8. DỰ ĐOÁN ANN
predictions = []

with torch.no_grad():
    for start in range(0, len(X_ann), 4096):
        batch = torch.from_numpy(
            X_ann[start:start + 4096]
        ).to(device)

        pred = ann_model(batch)

        predictions.append(
            pred.cpu().numpy().ravel()
        )

pred_log = np.concatenate(predictions)

# Đưa dự đoán từ log về giây
ann_pred = np.maximum(
    np.expm1(pred_log.astype(np.float64)), 0
)

# Kiểm tra dự đoán
if (
    not np.isfinite(rf_pred).all()
    or not np.isfinite(ann_pred).all()
):
    raise ValueError("Mô hình tạo dự đoán không hợp lệ")

# 9. HÀM ĐÁNH GIÁ
def evaluate(y_true, y_pred):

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

    rmsle = np.sqrt(
        np.mean(
            (
                np.log1p(y_true)
                - np.log1p(y_pred)
            ) ** 2
        )
    )

    return {
        "MAE_seconds": float(mae),
        "RMSE_seconds": float(rmse),
        "MAPE_percent": float(mape),
        "RMSLE": float(rmsle)
    }

# 10. ĐÁNH GIÁ HAI MÔ HÌNH
rf_metrics = evaluate(y_test, rf_pred)
ann_metrics = evaluate(y_test, ann_pred)

comparison = pd.DataFrame([
    {"Model": "Random Forest", **rf_metrics},
    {"Model": "ANN", **ann_metrics}
])

print("\nFINAL TEST COMPARISON")
print(
    comparison.round(3).to_string(index=False)
)

# 11. LƯU KẾT QUẢ
rf_dir = RESULT_DIR / "random_forest"
ann_dir = RESULT_DIR / "ann"

rf_dir.mkdir(parents=True, exist_ok=True)
ann_dir.mkdir(parents=True, exist_ok=True)

for path, metrics in [
    (rf_dir / "test_metrics.json", rf_metrics),
    (ann_dir / "test_metrics.json", ann_metrics)
]:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

comparison.to_csv(
    RESULT_DIR / "model_comparison_test.csv",
    index=False
)

# Lưu dự đoán để phục vụ Error Analysis
predictions_df = pd.DataFrame({
    "actual_seconds": y_test,
    "rf_pred_seconds": rf_pred,
    "ann_pred_seconds": ann_pred
})

predictions_df.to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)

print("\nHOÀN THÀNH TEST EVALUATION!")
