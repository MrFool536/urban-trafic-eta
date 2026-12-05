
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn

# 1. CẤU HÌNH
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "nyc" / "processed" / "filtered_4h"
MODEL_DIR = ROOT / "models" / "nyc" / "filtered_4h"
RESULT_DIR = ROOT / "results" / "nyc" / "filtered_4h" / "error_analysis"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 2. ĐỌC VALIDATION DATASET
df = pd.read_csv(DATA_DIR / "val_features.csv")

y_true = df["trip_duration"].to_numpy(dtype=float)

print("Số chuyến Validation:", len(df))

# 3. RANDOM FOREST
rf_artifact = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

rf_model = rf_artifact["model"]
rf_features = rf_artifact["features"]

X_rf = df[rf_features]

rf_pred = rf_model.predict(X_rf)
rf_pred = np.maximum(rf_pred, 0)

# 4. ĐỊNH NGHĨA ANN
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

# 5. TẢI ANN VÀ SCALER
with open(
    MODEL_DIR / "ann_metadata.json",
    encoding="utf-8"
) as f:
    ann_metadata = json.load(f)

ann_features = ann_metadata["features"]

# Kiểm tra hai mô hình dùng cùng feature
assert rf_features == ann_features, (
    "Random Forest và ANN dùng features khác nhau!"
)

print(
    "Số mẫu Train RF:",
    rf_artifact["training_rows"]
)
print(
    "Số mẫu Train ANN:",
    ann_metadata["train_samples"]
)

scaler = joblib.load(
    MODEL_DIR / "ann_scaler.joblib"
)

X_ann = scaler.transform(
    df[ann_features]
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

# 6. DỰ ĐOÁN ANN THEO BATCH
ann_outputs = []

with torch.no_grad():
    for start in range(0, len(X_ann), 4096):
        batch = torch.from_numpy(
            X_ann[start:start + 4096]
        ).to(device)

        output = ann_model(batch)
        ann_outputs.append(
            output.cpu().numpy().ravel()
        )

pred_log = np.concatenate(ann_outputs)

ann_pred = np.maximum(
    np.expm1(pred_log.astype(np.float64)), 0
)

# 7. KIỂM TRA DỰ ĐOÁN
if not np.isfinite(rf_pred).all():
    raise ValueError("Random Forest dự đoán không hợp lệ")

if not np.isfinite(ann_pred).all():
    raise ValueError("ANN dự đoán không hợp lệ")

# 8. CHIA NHÓM THỜI GIAN
df["duration_group"] = pd.cut(
    df["trip_duration"] / 60,
    bins=[0, 5, 15, 30, 240],
    labels=[
        "< 5 phút",
        "5-15 phút",
        "15-30 phút",
        "30-240 phút"
    ],
    right=False
)

# 9. PHÂN TÍCH SAI SỐ
results = []

for name, predictions in [
    ("Random Forest", rf_pred),
    ("ANN", ann_pred)
]:
    temp = pd.DataFrame({
        "group": df["duration_group"],
        "actual": y_true,
        "predicted": predictions
    })

    for group, subset in temp.groupby(
        "group", observed=True
    ):
        actual = subset["actual"].to_numpy()
        pred = subset["predicted"].to_numpy()

        errors = np.abs(actual - pred)

        mae = np.mean(errors)

        rmse = np.sqrt(
            np.mean((actual - pred) ** 2)
        )

        mape = np.mean(
            errors / actual
        ) * 100

        results.append({
            "Model": name,
            "Duration Group": str(group),
            "Trips": len(subset),
            "MAE (s)": mae,
            "RMSE (s)": rmse,
            "MAPE (%)": mape
        })

result_df = pd.DataFrame(results)

print("\nERROR ANALYSIS")
print(result_df.round(2).to_string(index=False))

# 10. LƯU KẾT QUẢ
result_df.to_csv(
    RESULT_DIR / "error_by_duration.csv",
    index=False
)

# 11. VẼ BIỂU ĐỒ SO SÁNH MAE
pivot = result_df.pivot(
    index="Duration Group",
    columns="Model",
    values="MAE (s)"
)

pivot = pivot.reindex([
    "< 5 phút",
    "5-15 phút",
    "15-30 phút",
    "30-240 phút"
])

ax = pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("MAE by Trip Duration")
ax.set_xlabel("Trip Duration Group")
ax.set_ylabel("MAE (seconds)")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "mae_by_duration.png"
)
plt.close()

print("\nHOÀN THÀNH ERROR ANALYSIS!")
