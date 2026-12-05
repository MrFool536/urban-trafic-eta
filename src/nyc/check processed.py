
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "nyc" / "processed"

for name in [
    "train_features.csv",
    "val_features.csv",
    "test_features.csv"
]:
    df = pd.read_csv(DATA_DIR / name)

    X = df.drop(columns=["trip_duration"])
    y = df["trip_duration"]

    print(f"\n{name}")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Missing:", df.isnull().sum().sum())
    print("Duration min:", y.min())
    print("Duration median:", y.median())
    print("Duration max:", y.max())
