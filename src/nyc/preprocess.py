
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "nyc" / "raw" / "train.csv"
OUTPUT_DIR = ROOT / "data" / "nyc" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_PATH)

print("Số dòng ban đầu:", len(df))

df["pickup_datetime"] = pd.to_datetime(
    df["pickup_datetime"], errors="coerce"
)

df["dropoff_datetime"] = pd.to_datetime(
    df["dropoff_datetime"], errors="coerce"
)

print("Duration <= 0:",
      (df["trip_duration"] <= 0).sum())

print("Duration > 4 giờ:",
      (df["trip_duration"] > 14400).sum())

print("Passenger = 0:",
      (df["passenger_count"] == 0).sum())

df = df.drop_duplicates(subset=["id"])

required_cols = [
    "pickup_datetime",
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
    "passenger_count",
    "vendor_id",
    "trip_duration",
]

df = df.dropna(subset=required_cols)

df = df[df["trip_duration"] > 0]

geo_valid = (
    df["pickup_latitude"].between(40, 42)
    & df["dropoff_latitude"].between(40, 42)
    & df["pickup_longitude"].between(-75, -72)
    & df["dropoff_longitude"].between(-75, -72)
)

print("Ngoài phạm vi NYC:", (~geo_valid).sum())

df = df.loc[geo_valid].copy()

df = df[df["passenger_count"] >= 0].copy()

print("Số dòng sau lọc:", len(df))

df["pickup_hour"] = df["pickup_datetime"].dt.hour

df["pickup_weekday"] = (
    df["pickup_datetime"].dt.dayofweek
)

df["pickup_month"] = (
    df["pickup_datetime"].dt.month
)

df["is_weekend"] = (
    df["pickup_weekday"] >= 5
).astype(int)

df["latitude_diff"] = (
    df["dropoff_latitude"]
    - df["pickup_latitude"]
)

df["longitude_diff"] = (
    df["dropoff_longitude"]
    - df["pickup_longitude"]
)

lat1 = np.radians(df["pickup_latitude"])
lon1 = np.radians(df["pickup_longitude"])
lat2 = np.radians(df["dropoff_latitude"])
lon2 = np.radians(df["dropoff_longitude"])

dlat = lat2 - lat1
dlon = lon2 - lon1

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1)
    * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
)

a = np.clip(a, 0, 1)

df["haversine_km"] = (
    2 * 6371.0088 * np.arcsin(np.sqrt(a))
)

print("Haversine = 0 km:",
      (df["haversine_km"] == 0).sum())

FEATURES = [
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
    "passenger_count",
    "vendor_id",
    "pickup_hour",
    "pickup_weekday",
    "pickup_month",
    "is_weekend",
    "haversine_km",
    "latitude_diff",
    "longitude_diff",
]

TARGET = "trip_duration"

df = df.sort_values(
    ["pickup_datetime", "id"]
).reset_index(drop=True)

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

columns = FEATURES + [TARGET]

splits = {
    "train_features.csv": train_df,
    "val_features.csv": val_df,
    "test_features.csv": test_df,
}

for filename, data in splits.items():
    output_path = OUTPUT_DIR / filename

    data[columns].to_csv(
        output_path, index=False
    )

    print(f"\n{filename}")
    print("Số dòng:", len(data))
    print("Từ:", data["pickup_datetime"].min())
    print("Đến:", data["pickup_datetime"].max())

