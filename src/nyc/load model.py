
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

artifact = joblib.load(
    ROOT / "models" / "nyc" / "filtered_4h" / "random_forest.joblib"
)

model = artifact["model"]
features = artifact["features"]

df = pd.read_csv(
    ROOT / "data" / "nyc" / "processed" / "val_features.csv",
    nrows=5
)

X = df[features]
predictions = model.predict(X)

print("Dự đoán 5 chuyến đầu tiên:")

for i, prediction in enumerate(predictions, 1):
    print(
        f"Chuyến {i}: "
        f"{prediction / 60:.2f} phút"
    )
