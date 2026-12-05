
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    mean_squared_log_error
)

# 1. CẤU HÌNH
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "nyc" / "processed" / "filtered_4h"
MODEL_DIR = ROOT / "models"/ "nyc" / "filtered_4h"
RESULT_DIR = (ROOT / "results" / "nyc" / "filtered_4h" / "random_forest")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "trip_duration"

# Chỉ dùng 100.000 dòng để chạy thử
# Đặt None để sử dụng toàn bộ Train
TRAIN_LIMIT = None

# Chỉ bật khi đã chốt mô hình cuối cùng
RUN_FINAL_TEST = True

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

# Lấy mẫu từ TRAIN, không trộn các tập
if TRAIN_LIMIT is not None:
    train_df = train_df.sample(
        n=min(TRAIN_LIMIT, len(train_df)),
        random_state=42
    )

FEATURES = [
    col for col in train_df.columns
    if col != TARGET
]

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("DATASET")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# Kiểm tra dữ liệu trước khi train
for name, X, y in [
    ("Train", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} có NaN hoặc Inf")

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} có target không hợp lệ")

    if (y <= 0).any():
        raise ValueError(f"{name} có trip_duration <= 0")

# 3. KHỞI TẠO RANDOM FOREST
model = RandomForestRegressor(
    n_estimators=80,
    max_depth=16,
    min_samples_leaf=5,
    max_features=0.8,
    n_jobs=2,
    random_state=42
)

# 4. HUẤN LUYỆN
print("\nĐang huấn luyện Random Forest...")

model.fit(X_train, y_train)

print("Training hoàn tất!")

# 5. HÀM ĐÁNH GIÁ
def evaluate(y_true, y_pred, name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(
        np.asarray(y_pred, dtype=float), 0
    )

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    mape = (
        mean_absolute_percentage_error(
            y_true, y_pred
        ) * 100
    )

    rmsle = np.sqrt(
        mean_squared_log_error(
            y_true, y_pred
        )
    )

    metrics = {
        "MAE_seconds": float(mae),
        "RMSE_seconds": float(rmse),
        "MAPE_percent": float(mape),
        "RMSLE": float(rmsle)
    }

    print(f"\n{name}")
    print(f"MAE:   {mae:.2f} giây")
    print(f"RMSE:  {rmse:.2f} giây")
    print(f"MAPE:  {mape:.2f}%")
    print(f"RMSLE: {rmsle:.4f}")
    print(f"MAE:   {mae / 60:.2f} phút")

    print(
        "Số chuyến dưới 60 giây:",
        int((y_true < 60).sum())
    )

    return metrics

# 6. ĐÁNH GIÁ TRÊN VALIDATION
val_pred = model.predict(X_val)

val_metrics = evaluate(
    y_val, val_pred, "VALIDATION"
)

# 7. LƯU MÔ HÌNH
model_path = MODEL_DIR / "random_forest.joblib"

artifact = {
    "model": model,
    "features": FEATURES,
    "target": TARGET,
    "training_rows": len(X_train),
    "parameters": model.get_params()
}

joblib.dump(artifact, model_path)

print("\nĐã lưu mô hình:", model_path)

# 8. LƯU KẾT QUẢ VALIDATION
with open(
    RESULT_DIR / "validation_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(val_metrics, f, indent=4)

# Lưu feature importance
importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "importance", ascending=False
)

importance_df.to_csv(
    RESULT_DIR / "feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df)

# 9. ĐÁNH GIÁ TEST CUỐI CÙNG
if RUN_FINAL_TEST:
    test_pred = model.predict(X_test)

    test_metrics = evaluate(
        y_test, test_pred, "TEST"
    )

    with open(
        RESULT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(test_metrics, f, indent=4)

print("\nHOÀN THÀNH RANDOM FOREST!")
