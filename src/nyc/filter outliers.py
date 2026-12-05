
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "nyc" / "processed"
OUTPUT_DIR = INPUT_DIR / "filtered_4h"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_DURATION = 4 * 3600

files = [
    "train_features.csv",
    "val_features.csv",
    "test_features.csv"
]

for filename in files:
    df = pd.read_csv(INPUT_DIR / filename)

    before = len(df)

    # Giữ các chuyến từ trên 0 đến tối đa 4 giờ
    df = df[
        (df["trip_duration"] > 0)
        & (df["trip_duration"] <= MAX_DURATION)
    ].copy()

    after = len(df)

    df.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

    print(f"\n{filename}")
    print("Trước lọc:", before)
    print("Sau lọc:", after)
    print("Đã loại:", before - after)
    print("Tỷ lệ loại:", round(
        100 * (before - after) / before, 3
    ), "%")

print("\nHOÀN THÀNH LỌC OUTLIERS!")
