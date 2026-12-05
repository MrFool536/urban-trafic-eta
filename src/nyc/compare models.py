
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

rf_path = (
    RESULTS / "nyc" / "filtered_4h"
    / "random_forest" / "validation_metrics.json"
)

ann_path = (
    RESULTS / "nyc" / "filtered_4h"
    / "ann" / "validation_metrics.json"
)

with open(rf_path, encoding="utf-8") as f:
    rf = json.load(f)

with open(ann_path, encoding="utf-8") as f:
    ann = json.load(f)

comparison = pd.DataFrame({
    "Model": ["Random Forest", "ANN"],
    "MAE (seconds)": [
        rf["MAE_seconds"], ann["MAE_seconds"]
    ],
    "RMSE (seconds)": [
        rf["RMSE_seconds"], ann["RMSE_seconds"]
    ],
    "MAPE (%)": [
        rf["MAPE_percent"], ann["MAPE_percent"]
    ],
    "RMSLE": [
        rf["RMSLE"], ann["RMSLE"]
    ]
})

print("\nMODEL COMPARISON")
print(comparison.round(3).to_string(index=False))

comparison.to_csv(
    RESULTS / "model_comparison.csv",
    index=False
)

print("\nĐã lưu bảng so sánh.")
