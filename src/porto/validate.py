
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "porto" / "processed"
RESULT_DIR = ROOT / "results" / "porto" / "data_quality"

SPLITS = ("train", "val", "test")
CHUNK_SIZE = 5000
MAX_EXAMPLES = 40
MIN_POINTS = 3
MAX_POINTS = 256
MAX_DURATION = 14400
MAX_SEGMENT_SPEED_KMH = 180

TABULAR_FEATURES = (
    "pickup_hour_utc",
    "pickup_weekday_utc",
    "pickup_month_utc",
    "is_weekend_utc",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "straight_line_km",
)

KNOWN_ROUTE_FEATURES = (
    "route_distance_km",
    "trajectory_json",
)

LABEL_COLUMNS = (
    "duration_seconds",
    "elapsed_seconds_json",
)

REQUIRED_COLUMNS = {
    "trip_id",
    "start_timestamp",
    *TABULAR_FEATURES,
    *KNOWN_ROUTE_FEATURES,
    *LABEL_COLUMNS,
}


def haversine_m(points):
    lon1 = np.radians(points[:-1, 0])
    lat1 = np.radians(points[:-1, 1])
    lon2 = np.radians(points[1:, 0])
    lat2 = np.radians(points[1:, 1])

    a = np.sin((lat2 - lat1) / 2) ** 2 + (
        np.cos(lat1)
        * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    return (
        6371008.8
        * 2
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


def validate_row(row):
    errors = []
    warnings = []

    try:
        timestamp = float(row.start_timestamp)
        duration = float(row.duration_seconds)
        route_km = float(row.route_distance_km)
        straight_km = float(row.straight_line_km)

        points = np.asarray(
            json.loads(row.trajectory_json),
            dtype=float
        )

        elapsed = np.asarray(
            json.loads(row.elapsed_seconds_json),
            dtype=float
        )

    except (ValueError, TypeError, OverflowError):
        return ["invalid_values_or_json"], warnings, None

    numbers = [
        timestamp,
        duration,
        route_km,
        straight_km
    ]

    if not np.isfinite(numbers).all():
        return ["nonfinite_numeric"], warnings, None

    if not (
        points.ndim == 2
        and points.shape[1] == 2
        and elapsed.ndim == 1
        and MIN_POINTS <= len(points) <= MAX_POINTS
        and len(points) == len(elapsed)
    ):
        return ["invalid_sequence_shape"], warnings, None

    if (
        not np.isfinite(points).all()
        or not np.isfinite(elapsed).all()
    ):
        return ["nonfinite_sequence"], warnings, None

    if (
        (np.abs(points[:, 0]) > 180).any()
        or (np.abs(points[:, 1]) > 90).any()
    ):
        errors.append("invalid_gps_coordinates")

    if not 60 <= duration <= MAX_DURATION:
        errors.append("duration_out_of_range")

    if (
        route_km <= 0
        or straight_km < 0
        or straight_km > route_km + 0.001
    ):
        errors.append("distance_inconsistent")

    if abs(elapsed[0]) > 0.001:
        errors.append("elapsed_not_starting_at_zero")

    if abs(elapsed[-1] - duration) > 0.001:
        errors.append("elapsed_end_mismatch")

    differences = np.diff(elapsed)

    if np.any(differences < -0.001):
        errors.append("elapsed_not_monotonic")

    if (
        np.any(elapsed < -0.001)
        or np.any(elapsed > duration + 0.001)
    ):
        errors.append("elapsed_out_of_range")

    if abs(duration / 15 - round(duration / 15)) > 0.001:
        warnings.append("duration_not_multiple_of_15")

    try:
        first = np.array(
            [
                row.pickup_longitude,
                row.pickup_latitude
            ],
            dtype=float
        )

        last = np.array(
            [
                row.dropoff_longitude,
                row.dropoff_latitude
            ],
            dtype=float
        )

        if not (
            np.allclose(
                points[0],
                first,
                atol=2e-5,
                rtol=0
            )
            and np.allclose(
                points[-1],
                last,
                atol=2e-5,
                rtol=0
            )
        ):
            errors.append("endpoint_mismatch")

    except (TypeError, ValueError):
        errors.append("invalid_endpoint_values")

    segment_m = haversine_m(points)

    if np.any(
        (differences <= 0.001)
        & (segment_m > 1)
    ):
        errors.append("movement_without_elapsed_time")

    valid_time = differences > 0.001

    if valid_time.any():
        speeds = (
            segment_m[valid_time]
            * 3.6
            / differences[valid_time]
        )

        if np.any(speeds > MAX_SEGMENT_SPEED_KMH):
            warnings.append("very_fast_local_segment")

    if np.any(segment_m > 450):
        warnings.append("large_resampled_segment")

    return (
        errors,
        warnings,
        (int(timestamp), int(timestamp + duration))
    )


def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if (
        set(TABULAR_FEATURES + KNOWN_ROUTE_FEATURES)
        & set(LABEL_COLUMNS)
    ):
        raise ValueError(
            "Feature chứa nhãn thời gian"
        )

    global_ids = set()
    examples = []
    report = {}
    critical_count = 0

    for split in SPLITS:
        path = DATA_DIR / f"{split}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        counters = Counter()

        earliest_start = None
        latest_start = None
        latest_end = None

        reader = pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            dtype={"trip_id": "string"}
        )

        for chunk in reader:
            missing = REQUIRED_COLUMNS - set(chunk.columns)

            if missing:
                raise ValueError(
                    f"{path.name} thiếu cột: "
                    f"{sorted(missing)}"
                )

            for row in chunk.itertuples(index=False):
                counters["rows"] += 1

                trip_id = str(row.trip_id)

                errors, warnings, interval = validate_row(
                    row
                )

                if (
                    not trip_id
                    or trip_id == "<NA>"
                    or trip_id == "nan"
                ):
                    errors.append("missing_trip_id")

                elif trip_id in global_ids:
                    errors.append("duplicate_trip_id")

                else:
                    global_ids.add(trip_id)

                for reason in errors:
                    counters[reason] += 1

                for reason in warnings:
                    counters[reason] += 1

                if errors:
                    critical_count += 1

                    if len(examples) < MAX_EXAMPLES:
                        examples.append({
                            "split": split,
                            "trip_id": trip_id,
                            "errors": ";".join(errors)
                        })

                else:
                    counters["valid_rows"] += 1

                if interval is not None:
                    start, end = interval

                    earliest_start = (
                        start
                        if earliest_start is None
                        else min(earliest_start, start)
                    )

                    latest_start = (
                        start
                        if latest_start is None
                        else max(latest_start, start)
                    )

                    latest_end = (
                        end
                        if latest_end is None
                        else max(latest_end, end)
                    )

        report[split] = {
            "counters": dict(counters),
            "earliest_start": earliest_start,
            "latest_start": latest_start,
            "latest_end": latest_end,
        }

        print(
            f"{split.upper()}: "
            f"{counters['rows']:,} rows | "
            f"{counters['valid_rows']:,} valid"
        )

    train_val_gap = (
        report["val"]["earliest_start"]
        - report["train"]["latest_end"]
        if (
            report["val"]["earliest_start"] is not None
            and report["train"]["latest_end"] is not None
        )
        else None
    )

    val_test_gap = (
        report["test"]["earliest_start"]
        - report["val"]["latest_end"]
        if (
            report["test"]["earliest_start"] is not None
            and report["val"]["latest_end"] is not None
        )
        else None
    )

    split_ok = (
        train_val_gap is not None
        and val_test_gap is not None
        and train_val_gap > 0
        and val_test_gap > 0
    )

    passed = critical_count == 0 and split_ok

    result = {
        "status": "PASS" if passed else "FAIL",
        "critical_invalid_rows": critical_count,
        "split_time_check": {
            "passed": split_ok,
            "train_to_val_gap_after_last_trip_seconds":
                train_val_gap,
            "val_to_test_gap_after_last_trip_seconds":
                val_test_gap,
        },
        "feature_contract": {
            "tabular_features": list(
                TABULAR_FEATURES
            ),
            "offline_known_route_features": list(
                KNOWN_ROUTE_FEATURES
            ),
            "training_labels_only": list(
                LABEL_COLUMNS
            ),
        },
        "splits": report,
    }

    output_path = (
        RESULT_DIR / "validation_report.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    pd.DataFrame(
        examples,
        columns=[
            "split",
            "trip_id",
            "errors"
        ]
    ).to_csv(
        RESULT_DIR / "invalid_examples.csv",
        index=False
    )

    print("\nLABEL VALIDATION")
    print("Status:", result["status"])
    print("Invalid rows:", critical_count)
    print("Train -> Val gap:", train_val_gap)
    print("Val -> Test gap:", val_test_gap)
    print("Report:", output_path)


if __name__ == "__main__":
    main()
