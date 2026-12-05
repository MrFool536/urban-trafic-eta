
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "nyc" / "raw" / "train.csv"

df = pd.read_csv(
    DATA_PATH,
    parse_dates=[
        "pickup_datetime",
        "dropoff_datetime"
    ]
)

# Lọc các chuyến trên 4 giờ
outliers = df[
    df["trip_duration"] > 4 * 3600
].copy()

print("OUTLIER ANALYSIS")
print("Tổng số:", len(outliers))

# Kiểm tra thời gian từ timestamp
outliers["calculated_duration"] = (
    outliers["dropoff_datetime"]
    - outliers["pickup_datetime"]
).dt.total_seconds()

outliers["duration_difference"] = (
    outliers["trip_duration"]
    - outliers["calculated_duration"]
)

# Kiểm tra những chuyến gần 24 giờ
near_24h = df[
    df["trip_duration"].between(86000, 86400)
]

print("Số chuyến gần 24 giờ:", len(near_24h))

# Hiển thị 10 chuyến dài nhất
columns = [
    "id",
    "pickup_datetime",
    "dropoff_datetime",
    "trip_duration",
    "calculated_duration",
    "duration_difference"
]

print("\n10 CHUYẾN DÀI NHẤT")

print(
    outliers.sort_values(
        "trip_duration",
        ascending=False
    )[columns].head(10).to_string(index=False)
)

print("\nSố chuyến lệch nhãn trên 60 giây:")
print(
    (outliers["duration_difference"].abs() > 60).sum()
)
