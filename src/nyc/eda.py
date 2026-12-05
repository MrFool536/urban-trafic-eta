
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data"/ "nyc" / "raw" / "train.csv"

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["pickup_datetime", "dropoff_datetime"]
)

print("THÔNG TIN DATASET")
print("Kích thước:", df.shape)
print("\nTên các cột:")
print(df.columns.tolist())

print("\nKiểu dữ liệu:")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATES")
print("Dòng trùng:", df.duplicated().sum())
print("Trip ID trùng:", df["id"].duplicated().sum())

print("\nTRIP DURATION")
print(
    df["trip_duration"].describe(
        percentiles=[0.01, 0.05, 0.95, 0.99]
    )
)

print("Duration <= 0:",
      (df["trip_duration"] <= 0).sum())

print("Duration > 4 giờ:",
      (df["trip_duration"] > 14400).sum())

print("\nPASSENGER COUNT")
print(df["passenger_count"].value_counts().sort_index())

geo_valid = (
    df["pickup_latitude"].between(40, 42)
    & df["dropoff_latitude"].between(40, 42)
    & df["pickup_longitude"].between(-75, -72)
    & df["dropoff_longitude"].between(-75, -72)
)

print("\nGPS CHECK")
print("Tọa độ nghi vấn:", (~geo_valid).sum())

actual_seconds = (
    df["dropoff_datetime"] - df["pickup_datetime"]
).dt.total_seconds()

print("\nTIME CHECK")
print("Thời gian kết thúc trước xuất phát:",
      (actual_seconds < 0).sum())

print("Chênh lệch nhãn quá 60 giây:",
      ((actual_seconds - df["trip_duration"]).abs() > 60).sum())

print("\nDATE RANGE")
print("Từ:", df["pickup_datetime"].min())
print("Đến:", df["pickup_datetime"].max())

RESULTS_DIR = ROOT / "results" / "eda"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

positive_duration = df.loc[
    df["trip_duration"] > 0, "trip_duration"
]

upper = positive_duration.quantile(0.99)
plot_data = positive_duration[
    positive_duration <= upper
] / 60

plt.figure(figsize=(9, 5))
plt.hist(plot_data, bins=50)
plt.xlabel("Trip Duration (minutes)")
plt.ylabel("Number of Trips")
plt.title("Trip Duration Distribution")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "trip_duration.png")
plt.close()

df["pickup_hour"] = df["pickup_datetime"].dt.hour

hourly_trips = (
    df["pickup_hour"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(9, 5))
hourly_trips.plot(kind="bar")
plt.xlabel("Pickup Hour")
plt.ylabel("Number of Trips")
plt.title("Trip Count by Pickup Hour")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "pickup_hour.png")
plt.close()


# 3. Thời gian di chuyển trung vị theo giờ
valid_df = df[df["trip_duration"] > 0].copy()

median_duration = (
    valid_df.groupby("pickup_hour")["trip_duration"]
    .median() / 60
)

plt.figure(figsize=(10, 5))
median_duration.plot(kind="line", marker="o")

plt.xlabel("Pickup Hour")
plt.ylabel("Median Trip Duration (minutes)")
plt.title("Median Trip Duration by Pickup Hour")
plt.xticks(range(24))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "median_duration_by_hour.png"
)
plt.close()
