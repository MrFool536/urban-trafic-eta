
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "porto" / "raw" / "train.csv"
)

SAMPLE_SIZE = 10000

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Không tìm thấy dataset: {DATA_PATH}"
    )

df = pd.read_csv(
    DATA_PATH,
    nrows=SAMPLE_SIZE
)

print("PORTO DATASET")
print("Kích thước:", df.shape)

print("\nDanh sách cột:")
print(df.columns.tolist())

print("\nMISSING VALUES")
print(df.isnull().sum())

def parse_polyline(value):
    try:
        points = json.loads(value)

        if not isinstance(points, list):
            return []

        return points

    except (TypeError, ValueError):
        return []


df["gps_points"] = df["POLYLINE"].apply(
    parse_polyline
)

df["gps_count"] = df["gps_points"].apply(len)

missing_flag = (
    df["MISSING_DATA"]
    .astype(str)
    .str.lower()
    .eq("true")
)

print("\nGPS STATISTICS")

print("Số chuyến:", len(df))

print(
    "GPS thiếu theo flag:",
    missing_flag.sum()
)

print(
    "Chuyến không có GPS:",
    (df["gps_count"] == 0).sum()
)

print(
    "Chuyến dưới 3 GPS point:",
    (df["gps_count"] < 3).sum()
)

print("\nSố GPS point mỗi chuyến:")
print(df["gps_count"].describe())

df["start_datetime"] = pd.to_datetime(
    df["TIMESTAMP"],
    unit="s",
    utc=True
)

print("\nTIME RANGE")

print(
    "Từ:",
    df["start_datetime"].min()
)

print(
    "Đến:",
    df["start_datetime"].max()
)
valid = (
    (~missing_flag)
    & (df["gps_count"] >= 2)
)

df["duration_seconds"] = (
    (df["gps_count"] - 1) * 15
).where(valid)

print("\nESTIMATED TRIP DURATION")

print(
    df["duration_seconds"].describe()
)
print("\nSAMPLE DATA")

print(
    df[
        [
            "TRIP_ID",
            "TAXI_ID",
            "TIMESTAMP",
            "gps_count",
            "duration_seconds"
        ]
    ].head(5).to_string(index=False)
)
non_empty = df[df["gps_count"] > 0]

if not non_empty.empty:
    sample = non_empty.iloc[0]

    print("\nSAMPLE GPS TRAJECTORY")

    print("Trip ID:", sample["TRIP_ID"])

    print(
        "Số GPS point:",
        sample["gps_count"]
    )

    print("5 tọa độ đầu tiên:")

    for point in sample["gps_points"][:5]:
        print(point)

print("\nHOÀN THÀNH KIỂM TRA PORTO!")
