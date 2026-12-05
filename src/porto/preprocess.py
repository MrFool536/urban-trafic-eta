
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "porto" / "raw" / "train.csv"
OUT_DIR = ROOT / "data" / "porto" / "processed"

CHUNK_SIZE = 20_000
SAMPLE_FRACTION = 1.0
RANDOM_SEED = 42
GPS_INTERVAL_SECONDS = 15
MIN_GPS_POINTS = 5
MIN_DURATION_SECONDS = 60
MAX_DURATION_SECONDS = 4 * 3600
MAX_SEGMENT_SPEED_KMH = 180
RESAMPLE_STEP_METERS = 200
MAX_RESAMPLED_POINTS = 256
SPLIT_GAP_SECONDS = 4 * 3600

COLUMNS = [
    "trip_id",
    "start_timestamp",
    "pickup_hour_utc",
    "pickup_weekday_utc",
    "pickup_month_utc",
    "is_weekend_utc",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "straight_line_km",
    "route_distance_km",
    "trajectory_json",
    "elapsed_seconds_json",
    "duration_seconds",
]


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(
        np.radians, (lon1, lat1, lon2, lat2)
    )

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat / 2) ** 2 + (
        np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 6371.0088 * 2 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )


def resample_trajectory(
    points, cumulative_m, duration_seconds
):
    route_m = float(cumulative_m[-1])

    distances_m = np.arange(
        0,
        route_m,
        RESAMPLE_STEP_METERS,
        dtype=float
    )

    if (
        len(distances_m) == 0
        or route_m - distances_m[-1] > 1e-6
    ):
        distances_m = np.r_[distances_m, route_m]

    if not 3 <= len(distances_m) <= MAX_RESAMPLED_POINTS:
        return None

    unique_distances, first_indices, counts = np.unique(
        cumulative_m,
        return_index=True,
        return_counts=True
    )

    last_indices = first_indices + counts - 1

    unique_points = points[last_indices]

    unique_elapsed = (
        last_indices.astype(float)
        * GPS_INTERVAL_SECONDS
    )

    unique_elapsed[0] = 0.0
    unique_elapsed[-1] = float(duration_seconds)

    longitude = np.interp(
        distances_m,
        unique_distances,
        unique_points[:, 0]
    )

    latitude = np.interp(
        distances_m,
        unique_distances,
        unique_points[:, 1]
    )

    elapsed = np.interp(
        distances_m,
        unique_distances,
        unique_elapsed
    )

    trajectory = np.column_stack(
        [longitude, latitude]
    ).round(6).tolist()

    elapsed = elapsed.round(3).tolist()

    elapsed[0] = 0.0
    elapsed[-1] = float(duration_seconds)

    if (
        len(trajectory) != len(elapsed)
        or not np.isfinite(elapsed).all()
        or not np.all(np.diff(elapsed) >= 0)
        or elapsed[-1] != duration_seconds
    ):
        return None

    return trajectory, elapsed


def process_row(row, counts):
    if str(row.MISSING_DATA).strip().lower() != "false":
        counts["missing_data_flag"] += 1
        return None

    try:
        points = np.asarray(
            json.loads(row.POLYLINE),
            dtype=np.float64
        )
    except (ValueError, TypeError):
        counts["invalid_polyline"] += 1
        return None

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < MIN_GPS_POINTS
    ):
        counts["too_few_points"] += 1
        return None

    if not np.isfinite(points).all() or (
        (np.abs(points[:, 0]) > 180).any()
        or (np.abs(points[:, 1]) > 90).any()
    ):
        counts["invalid_coordinates"] += 1
        return None

    duration_seconds = (
        len(points) - 1
    ) * GPS_INTERVAL_SECONDS

    if not (
        MIN_DURATION_SECONDS
        <= duration_seconds
        <= MAX_DURATION_SECONDS
    ):
        counts["duration_out_of_range"] += 1
        return None

    segments_km = haversine_km(
        points[:-1, 0],
        points[:-1, 1],
        points[1:, 0],
        points[1:, 1]
    )

    max_speed = (
        np.max(segments_km)
        * 3600
        / GPS_INTERVAL_SECONDS
    )

    if max_speed > MAX_SEGMENT_SPEED_KMH:
        counts["gps_jump"] += 1
        return None

    cumulative_m = np.r_[
        0.0,
        np.cumsum(segments_km) * 1000
    ]

    route_m = float(cumulative_m[-1])

    if route_m < RESAMPLE_STEP_METERS:
        counts["too_short_route"] += 1
        return None

    resampled = resample_trajectory(
        points,
        cumulative_m,
        duration_seconds
    )

    if resampled is None:
        counts["resampled_length_out_of_range"] += 1
        return None

    trajectory, elapsed = resampled

    ts = pd.Timestamp(
        int(row.TIMESTAMP),
        unit="s",
        tz="UTC"
    )

    straight_km = float(
        haversine_km(
            points[0, 0],
            points[0, 1],
            points[-1, 0],
            points[-1, 1]
        )
    )

    return {
        "trip_id": str(row.TRIP_ID),
        "start_timestamp": int(row.TIMESTAMP),
        "pickup_hour_utc": ts.hour,
        "pickup_weekday_utc": ts.day_of_week,
        "pickup_month_utc": ts.month,
        "is_weekend_utc": int(ts.day_of_week >= 5),
        "pickup_longitude": float(points[0, 0]),
        "pickup_latitude": float(points[0, 1]),
        "dropoff_longitude": float(points[-1, 0]),
        "dropoff_latitude": float(points[-1, 1]),
        "straight_line_km": straight_km,
        "route_distance_km": route_m / 1000,
        "trajectory_json": json.dumps(
            trajectory,
            separators=(",", ":")
        ),
        "elapsed_seconds_json": json.dumps(
            elapsed,
            separators=(",", ":")
        ),
        "duration_seconds": duration_seconds,
    }


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy: {RAW_FILE}"
        )

    if not 0 < SAMPLE_FRACTION <= 1:
        raise ValueError(
            "SAMPLE_FRACTION phải nằm trong (0, 1]"
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamps = pd.read_csv(
        RAW_FILE,
        usecols=["TIMESTAMP"]
    )["TIMESTAMP"]

    timestamps = pd.to_numeric(
        timestamps,
        errors="coerce"
    ).dropna().to_numpy()

    train_end, val_end = np.quantile(
        timestamps,
        [0.70, 0.85]
    )

    print(
        "Train ends (UTC):",
        pd.to_datetime(
            train_end,
            unit="s",
            utc=True
        )
    )

    print(
        "Val ends (UTC):",
        pd.to_datetime(
            val_end,
            unit="s",
            utc=True
        )
    )

    files = {
        name: OUT_DIR / f"{name}.csv"
        for name in ("train", "val", "test")
    }

    for path in files.values():
        pd.DataFrame(
            columns=COLUMNS
        ).to_csv(
            path,
            index=False
        )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    counts = Counter()
    seen_trip_ids = set()

    reader = pd.read_csv(
        RAW_FILE,
        usecols=[
            "TRIP_ID",
            "TIMESTAMP",
            "MISSING_DATA",
            "POLYLINE"
        ],
        dtype={
            "TRIP_ID": "string"
        },
        chunksize=CHUNK_SIZE
    )

    for chunk_index, chunk in enumerate(
        reader,
        start=1
    ):
        counts["raw_rows"] += len(chunk)

        chunk = chunk.loc[
            rng.random(len(chunk))
            < SAMPLE_FRACTION
        ]

        counts["sampled_rows"] += len(chunk)

        outputs = {
            name: []
            for name in files
        }

        for row in chunk.itertuples(
            index=False
        ):
            try:
                ts = int(row.TIMESTAMP)
            except (
                TypeError,
                ValueError,
                OverflowError
            ):
                counts["invalid_timestamp"] += 1
                continue

            if (
                abs(ts - train_end) <= SPLIT_GAP_SECONDS
                or abs(ts - val_end) <= SPLIT_GAP_SECONDS
            ):
                counts["split_boundary_gap"] += 1
                continue

            split = (
                "train"
                if ts < train_end
                else "val"
                if ts < val_end
                else "test"
            )

            result = process_row(
                row,
                counts
            )

            if result is not None:
                trip_id = result["trip_id"]

                if trip_id in seen_trip_ids:
                    counts["duplicate_trip_id"] += 1
                    continue

                seen_trip_ids.add(trip_id)

                outputs[split].append(result)
                counts[f"{split}_kept"] += 1

        for split, rows in outputs.items():
            if rows:
                pd.DataFrame(
                    rows,
                    columns=COLUMNS
                ).to_csv(
                    files[split],
                    mode="a",
                    index=False,
                    header=False
                )

        if chunk_index % 10 == 0:
            print(
                f"Đã đọc {counts['raw_rows']:,} chuyến..."
            )

    summary = {
        "configuration": {
            "sample_fraction": SAMPLE_FRACTION,
            "random_seed": RANDOM_SEED,
            "gps_interval_seconds": GPS_INTERVAL_SECONDS,
            "resample_step_meters": RESAMPLE_STEP_METERS,
            "max_resampled_points": MAX_RESAMPLED_POINTS,
            "train_split_cutoff_timestamp": float(
                train_end
            ),
            "val_split_cutoff_timestamp": float(
                val_end
            ),
            "split_gap_seconds": SPLIT_GAP_SECONDS,
            "elapsed_time_labels": (
                "interpolated_from_original_gps_15s"
            ),
        },
        "counts": dict(counts),
    }

    summary_path = (
        OUT_DIR / "preprocess_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nPREPROCESS SUMMARY")
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nĐã lưu:", OUT_DIR)


if __name__ == "__main__":
    main()
