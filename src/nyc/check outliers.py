import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

for name in [
    "train_features.csv",
    "val_features.csv",
    "test_features.csv"
]:
    df = pd.read_csv(
        ROOT / "data" / "processed" / name
    )

    y = df["trip_duration"]

    print(f"\n{name}")
    print("Số chuyến:", len(y))
    print("Median (phút):", round(y.median() / 60, 2))
    print("P95 (phút):", round(y.quantile(.95) / 60, 2))
    print("P99 (phút):", round(y.quantile(.99) / 60, 2))
    print("Max (giây):", y.max())
    print("Trên 4 giờ:", (y > 14400).sum())
    print("Trên 12 giờ:", (y > 43200).sum())
    print("Dưới 60 giây:", (y < 60).sum())
