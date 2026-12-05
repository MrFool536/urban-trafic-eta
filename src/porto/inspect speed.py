
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "porto" / "processed"
RAW_FILE = ROOT / "data" / "porto" / "raw" / "train.csv"
RESULT_DIR = ROOT / "results" / "porto" / "data_quality"

SPLITS = ("train", "val", "test")
CHUNK_SIZE = 10000
RAW_CHUNK_SIZE = 50000
GPS_INTERVAL_SECONDS = 15
SPEED_THRESHOLD_KMH = 180.0


def haversine_m(points):
    longitude = np.radians(points[:, 0])
    latitude = np.radians(points[:, 1])

    dlon = np.diff(longitude)
    dlat = np.diff(latitude)

    a = np.sin(dlat / 2) ** 2 + (
        np.cos(latitude[:-1])
        * np.cos(latitude[1:])
        * np.sin(dlon / 2) ** 2
    )

    return (
        6371008.8
        * 2
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


def inspect_processed():
    totals = Counter()
    fast_by_split = Counter()
    trip_records = []
    segment_records = []

    for split in SPLITS:
        path = DATA_DIR / f"{split}.csv"

        if not path.is_file():
            raise FileNotFoundError(path)

        reader = pd.read_csv(
            path,
            usecols=[
                "trip_id",
                "start_timestamp",
                "duration_seconds",
                "trajectory_json",
                "elapsed_seconds_json",
            ],
            dtype={"trip_id": "string"},
            chunksize=CHUNK_SIZE,
        )

        for chunk in reader:
            for row in chunk.itertuples(index=False):
                totals["trips"] += 1

                points = np.asarray(
                    json.loads(row.trajectory_json),
                    dtype=float
                )

                elapsed = np.asarray(
                    json.loads(row.elapsed_seconds_json),
                    dtype=float
                )

                segment_distance_m = haversine_m(points)
                segment_seconds = np.diff(elapsed)

                valid = segment_seconds > 0.001
                speeds = np.full(
                    len(segment_seconds),
                    np.nan
                )

                speeds[valid] = (
                    segment_distance_m[valid]
                    * 3.6
                    / segment_seconds[valid]
                )

                totals["segments"] += len(speeds)

                flagged_indices = np.flatnonzero(
                    speeds > SPEED_THRESHOLD_KMH
                )

                if len(flagged_indices) == 0:
                    continue

                totals["fast_trips"] += 1
                totals["fast_segments"] += len(flagged_indices)
                fast_by_split[split] += 1

                max_index = int(np.nanargmax(speeds))
                trip_id = str(row.trip_id)

                max_speed = float(
                    speeds[max_index]
                )

                trip_records.append({
                    "split": split,
                    "trip_id": trip_id,
                    "start_timestamp": int(
                        row.start_timestamp
                    ),
                    "duration_seconds": float(
                        row.duration_seconds
                    ),
                    "resampled_points": len(points),
                    "fast_segment_count": len(
                        flagged_indices
                    ),
                    "max_processed_speed_kmh": max_speed,
                    "fastest_segment_index": max_index,
                    "fastest_segment_distance_m": float(
                        segment_distance_m[max_index]
                    ),
                    "fastest_segment_elapsed_seconds": float(
                        segment_seconds[max_index]
                    ),
                    "max_raw_speed_kmh": None,
                    "raw_points": None,
                    "raw_match_count": 0,
                    "raw_duration_matches": None,
                })

                for index in flagged_indices:
                    i = int(index)

                    segment_records.append({
                        "split": split,
                        "trip_id": trip_id,
                        "segment_index": i,
                        "speed_kmh": float(speeds[i]),
                        "distance_m": float(
                            segment_distance_m[i]
                        ),
                        "elapsed_seconds": float(
                            segment_seconds[i]
                        ),
                        "start_elapsed_seconds": float(
                            elapsed[i]
                        ),
                        "end_elapsed_seconds": float(
                            elapsed[i + 1]
                        ),
                        "start_longitude": float(
                            points[i, 0]
                        ),
                        "start_latitude": float(
                            points[i, 1]
                        ),
                        "end_longitude": float(
                            points[i + 1, 0]
                        ),
                        "end_latitude": float(
                            points[i + 1, 1]
                        ),
                    })

        print(
            f"Đã kiểm tra {split.upper()}: "
            f"{fast_by_split[split]} chuyến cảnh báo"
        )

    return (
        totals,
        fast_by_split,
        trip_records,
        segment_records
    )


def inspect_raw(trip_records):
    if not trip_records:
        return

    if not RAW_FILE.is_file():
        raise FileNotFoundError(RAW_FILE)

    by_id = {
        record["trip_id"]: record
        for record in trip_records
    }

    candidates = {
        trip_id: []
        for trip_id in by_id
    }

    reader = pd.read_csv(
        RAW_FILE,
        usecols=[
            "TRIP_ID",
            "TIMESTAMP",
            "POLYLINE"
        ],
        dtype={"TRIP_ID": "string"},
        chunksize=RAW_CHUNK_SIZE,
    )

    for chunk in reader:
        matches = chunk[
            chunk["TRIP_ID"].isin(by_id)
        ]

        for row in matches.itertuples(index=False):
            trip_id = str(row.TRIP_ID)

            try:
                points = np.asarray(
                    json.loads(row.POLYLINE),
                    dtype=float
                )

                if (
                    points.ndim != 2
                    or points.shape[1] != 2
                    or len(points) < 2
                ):
                    continue

                if not np.isfinite(points).all():
                    continue

                maximum = float(
                    np.max(haversine_m(points))
                    * 3.6
                    / GPS_INTERVAL_SECONDS
                )

                candidates[trip_id].append({
                    "max_speed": maximum,
                    "count": len(points),
                    "timestamp": int(row.TIMESTAMP),
                })

            except (
                TypeError,
                ValueError,
                OverflowError
            ):
                continue

    for record in trip_records:
        options = candidates[
            record["trip_id"]
        ]

        record["raw_match_count"] = len(options)

        if not options:
            continue

        selected = min(
            options,
            key=lambda item: (
                item["timestamp"]
                != record["start_timestamp"],
                abs(
                    (item["count"] - 1)
                    * GPS_INTERVAL_SECONDS
                    - record["duration_seconds"]
                ),
            ),
        )

        record["max_raw_speed_kmh"] = (
            selected["max_speed"]
        )

        record["raw_points"] = (
            selected["count"]
        )

        record["raw_duration_matches"] = (
            (selected["count"] - 1)
            * GPS_INTERVAL_SECONDS
            == record["duration_seconds"]
        )


def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    totals, by_split, trips, segments = (
        inspect_processed()
    )

    inspect_raw(trips)

    trip_df = pd.DataFrame(trips)
    segment_df = pd.DataFrame(segments)

    if len(trip_df):
        trip_df = trip_df.sort_values(
            "max_processed_speed_kmh",
            ascending=False
        )

    if len(segment_df):
        segment_df = segment_df.sort_values(
            "speed_kmh",
            ascending=False
        )

    trip_df.to_csv(
        RESULT_DIR / "fast_trips.csv",
        index=False
    )

    segment_df.to_csv(
        RESULT_DIR / "fast_segments.csv",
        index=False
    )

    bands = Counter()

    for trip in trips:
        speed = trip["max_processed_speed_kmh"]

        if speed <= 200:
            bands["180_to_200"] += 1
        elif speed <= 250:
            bands["200_to_250"] += 1
        elif speed <= 400:
            bands["250_to_400"] += 1
        else:
            bands["over_400"] += 1

    raw_matches = [
        trip for trip in trips
        if trip["max_raw_speed_kmh"] is not None
    ]

    summary = {
        "total_processed_trips": totals["trips"],
        "total_processed_segments": totals["segments"],
        "fast_trip_count": totals["fast_trips"],
        "fast_segment_count": totals["fast_segments"],
        "fast_trip_percentage": round(
            100
            * totals["fast_trips"]
            / max(1, totals["trips"]),
            6
        ),
        "fast_trips_by_split": dict(by_split),
        "processed_max_speed_bands_kmh": dict(
            bands
        ),
        "raw_matched_trips": len(raw_matches),
        "raw_unmatched_trips": (
            len(trips) - len(raw_matches)
        ),
        "raw_max_speed_over_180_trips": sum(
            item["max_raw_speed_kmh"]
            > SPEED_THRESHOLD_KMH
            for item in raw_matches
        ),
        "processed_over_180_raw_at_most_180_trips": sum(
            item["max_raw_speed_kmh"]
            <= SPEED_THRESHOLD_KMH
            for item in raw_matches
        ),
        "raw_duration_mismatch_trips": sum(
            not item["raw_duration_matches"]
            for item in raw_matches
        ),
        "max_processed_speed_kmh": max(
            (
                item["max_processed_speed_kmh"]
                for item in trips
            ),
            default=None,
        ),
    }

    output_path = (
        RESULT_DIR / "speed_warning_summary.json"
    )

    output_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nGPS SPEED WARNINGS")

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )
    )

    print("\n10 chuyến có tốc độ lớn nhất:")

    if len(trip_df):
        print(
            trip_df[
                [
                    "split",
                    "trip_id",
                    "max_processed_speed_kmh",
                    "max_raw_speed_kmh"
                ]
            ].head(10).to_string(index=False)
        )

    print("\nĐã lưu:", RESULT_DIR)


if __name__ == "__main__":
    main()
