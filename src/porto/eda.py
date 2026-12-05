
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "porto" / "processed"
RESULT_DIR = ROOT / "results" / "porto" / "eda"

SPLITS = ("train", "val", "test")
CHUNK_SIZE = 20_000
PLOT_SAMPLE_PER_CHUNK = 1_500
RANDOM_SEED = 42

REQUIRED_COLUMNS = [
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
    "duration_seconds",
]


def parse_trajectory(value):
    try:
        points = np.asarray(json.loads(value), dtype=float)
    except (TypeError, ValueError):
        return None

    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return None

    if not np.isfinite(points).all():
        return None

    if (np.abs(points[:, 0]) > 180).any():
        return None

    if (np.abs(points[:, 1]) > 90).any():
        return None

    return points


def save_histogram(data, column, title, xlabel, filename, bins=50, p99=True):
    fig, ax = plt.subplots(figsize=(9, 5))

    values = data[column].dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]

    if p99 and len(values):
        upper = np.percentile(values, 99)
        values = values[values <= upper]

    if len(values):
        ax.hist(values, bins=bins)

    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel="Number of trips"
    )

    fig.tight_layout()
    fig.savefig(RESULT_DIR / filename, dpi=150)
    plt.close(fig)


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        path = DATA_DIR / f"{split}.csv"

        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy: {path}")

    metadata_path = DATA_DIR / "preprocess_summary.json"

    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )

    split_stats = {}
    plot_frames = []
    sample_trajectories = []

    hour_counts = {
        split: Counter() for split in SPLITS
    }

    month_counts = {
        split: Counter() for split in SPLITS
    }

    for split_index, split in enumerate(SPLITS):
        stats = {
            "rows": 0,
            "min_start_timestamp": None,
            "max_start_timestamp": None,
            "duration_sum_seconds": 0.0,
            "distance_sum_km": 0.0,
            "missing_cells": Counter(),
            "invalid_duration": 0,
            "invalid_distance": 0,
            "route_shorter_than_straight_line": 0,
            "avg_speed_over_120_kmh": 0,
            "avg_speed_under_1_kmh": 0,
            "sampled_invalid_trajectories": 0,
            "sampled_endpoint_mismatches": 0,
            "sampled_rows_checked": 0,
        }

        path = DATA_DIR / f"{split}.csv"

        for chunk_index, chunk in enumerate(
            pd.read_csv(path, chunksize=CHUNK_SIZE),
            start=1
        ):
            missing = sorted(
                set(REQUIRED_COLUMNS) - set(chunk.columns)
            )

            if missing:
                raise ValueError(
                    f"{path.name} thiếu cột: {missing}"
                )

            n = len(chunk)
            stats["rows"] += n

            stats["missing_cells"].update(
                chunk.isna().sum().to_dict()
            )

            numeric_columns = [
                "start_timestamp",
                "duration_seconds",
                "route_distance_km",
                "straight_line_km",
                "pickup_hour_utc",
                "pickup_longitude",
                "pickup_latitude",
                "dropoff_longitude",
                "dropoff_latitude",
            ]

            for column in numeric_columns:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce"
                )

            times = chunk["start_timestamp"].dropna()

            if len(times):
                minimum = int(times.min())
                maximum = int(times.max())

                stats["min_start_timestamp"] = (
                    minimum
                    if stats["min_start_timestamp"] is None
                    else min(
                        minimum,
                        stats["min_start_timestamp"]
                    )
                )

                stats["max_start_timestamp"] = (
                    maximum
                    if stats["max_start_timestamp"] is None
                    else max(
                        maximum,
                        stats["max_start_timestamp"]
                    )
                )

            duration = chunk["duration_seconds"]
            distance = chunk["route_distance_km"]
            straight = chunk["straight_line_km"]

            valid_duration = (
                duration.notna() & (duration > 0)
            )

            valid_distance = (
                distance.notna() & (distance > 0)
            )

            stats["invalid_duration"] += int(
                (~valid_duration).sum()
            )

            stats["invalid_distance"] += int(
                (~valid_distance).sum()
            )

            stats["duration_sum_seconds"] += float(
                duration[valid_duration].sum()
            )

            stats["distance_sum_km"] += float(
                distance[valid_distance].sum()
            )

            stats["route_shorter_than_straight_line"] += int(
                (
                    (distance + 0.0001 < straight)
                    & distance.notna()
                    & straight.notna()
                ).sum()
            )

            speed = (
                distance * 3600
                / duration.replace(0, np.nan)
            )

            speed = speed.where(
                valid_duration & valid_distance
            )

            stats["avg_speed_over_120_kmh"] += int(
                (speed > 120).sum()
            )

            stats["avg_speed_under_1_kmh"] += int(
                (speed < 1).sum()
            )

            hour_counts[split].update(
                chunk["pickup_hour_utc"]
                .dropna()
                .astype(int)
                .value_counts()
                .to_dict()
            )

            months = pd.to_datetime(
                chunk["start_timestamp"],
                unit="s",
                utc=True,
                errors="coerce"
            ).dt.strftime("%Y-%m")

            month_counts[split].update(
                months.dropna().value_counts().to_dict()
            )

            if n:
                sampled = chunk.sample(
                    n=min(n, PLOT_SAMPLE_PER_CHUNK),
                    random_state=(
                        RANDOM_SEED
                        + split_index * 100_000
                        + chunk_index
                    )
                ).copy()

                sampled["split"] = split

                sampled["speed_kmh"] = speed.loc[
                    sampled.index
                ]

                parsed = [
                    parse_trajectory(value)
                    for value in sampled["trajectory_json"]
                ]

                sampled["gps_points"] = [
                    len(points) if points is not None else 0
                    for points in parsed
                ]

                stats["sampled_rows_checked"] += len(sampled)

                stats["sampled_invalid_trajectories"] += sum(
                    points is None for points in parsed
                )

                for (_, row), points in zip(
                    sampled.iterrows(),
                    parsed
                ):
                    if points is None:
                        continue

                    pickup = np.array(
                        [
                            row["pickup_longitude"],
                            row["pickup_latitude"]
                        ],
                        dtype=float
                    )

                    dropoff = np.array(
                        [
                            row["dropoff_longitude"],
                            row["dropoff_latitude"]
                        ],
                        dtype=float
                    )

                    endpoints_match = (
                        np.allclose(
                            points[0],
                            pickup,
                            atol=2e-5,
                            rtol=0
                        )
                        and np.allclose(
                            points[-1],
                            dropoff,
                            atol=2e-5,
                            rtol=0
                        )
                    )

                    if not endpoints_match:
                        stats["sampled_endpoint_mismatches"] += 1

                    if (
                        split == "train"
                        and len(sample_trajectories) < 5
                        and 10 <= len(points) <= 100
                    ):
                        sample_trajectories.append(points)

                plot_frames.append(
                    sampled[
                        [
                            "split",
                            "duration_seconds",
                            "route_distance_km",
                            "straight_line_km",
                            "gps_points",
                            "speed_kmh",
                        ]
                    ]
                )

        stats["missing_cells"] = {
            name: int(value)
            for name, value in stats["missing_cells"].items()
            if value
        }

        if stats["rows"]:
            duration_count = (
                stats["rows"] - stats["invalid_duration"]
            )

            distance_count = (
                stats["rows"] - stats["invalid_distance"]
            )

            stats["mean_duration_seconds"] = (
                stats["duration_sum_seconds"] / duration_count
                if duration_count
                else None
            )

            stats["mean_route_distance_km"] = (
                stats["distance_sum_km"] / distance_count
                if distance_count
                else None
            )
        else:
            stats["mean_duration_seconds"] = None
            stats["mean_route_distance_km"] = None

        stats.pop("duration_sum_seconds")
        stats.pop("distance_sum_km")

        split_stats[split] = stats

        print(
            f"{split.upper()}: "
            f"{stats['rows']:,} trips | "
            f"{stats['sampled_rows_checked']:,} GPS samples checked"
        )

    train_max = split_stats["train"]["max_start_timestamp"]
    val_min = split_stats["val"]["min_start_timestamp"]
    val_max = split_stats["val"]["max_start_timestamp"]
    test_min = split_stats["test"]["min_start_timestamp"]

    train_val_gap = (
        val_min - train_max
        if train_max is not None and val_min is not None
        else None
    )

    val_test_gap = (
        test_min - val_max
        if val_max is not None and test_min is not None
        else None
    )

    chronological_valid = (
        train_val_gap is not None
        and val_test_gap is not None
        and train_val_gap > 0
        and val_test_gap > 0
    )

    plot_data = (
        pd.concat(plot_frames, ignore_index=True)
        if plot_frames
        else pd.DataFrame()
    )

    if not plot_data.empty:
        plot_data["duration_minutes"] = (
            plot_data["duration_seconds"] / 60
        )

        save_histogram(
            plot_data,
            "duration_minutes",
            "Trip duration (sample, up to P99)",
            "Duration (minutes)",
            "duration_distribution.png"
        )

        save_histogram(
            plot_data,
            "route_distance_km",
            "Route distance (sample, up to P99)",
            "Distance (km)",
            "route_distance_distribution.png"
        )

        save_histogram(
            plot_data,
            "gps_points",
            "Resampled GPS points per trip (sample)",
            "GPS points",
            "gps_count_distribution.png"
        )

        save_histogram(
            plot_data,
            "speed_kmh",
            "Average speed (sample, up to P99)",
            "Speed (km/h)",
            "average_speed_distribution.png"
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        for split in SPLITS:
            part = plot_data.loc[
                plot_data["split"] == split
            ]

            ax.scatter(
                part["route_distance_km"],
                part["duration_minutes"],
                s=3,
                alpha=0.2,
                label=split
            )

        ax.set(
            xlabel="Route distance (km)",
            ylabel="Duration (minutes)",
            title="Distance vs. duration (sample)"
        )

        ax.legend()
        fig.tight_layout()

        fig.savefig(
            RESULT_DIR / "distance_vs_duration.png",
            dpi=150
        )

        plt.close(fig)

        if sample_trajectories:
            fig, ax = plt.subplots(figsize=(8, 7))

            for i, points in enumerate(
                sample_trajectories,
                start=1
            ):
                ax.plot(
                    points[:, 0],
                    points[:, 1],
                    linewidth=1.4,
                    label=f"Trip {i}"
                )

                ax.scatter(
                    points[0, 0],
                    points[0, 1],
                    marker="o",
                    s=20
                )

                ax.scatter(
                    points[-1, 0],
                    points[-1, 1],
                    marker="x",
                    s=25
                )

            ax.set(
                xlabel="Longitude",
                ylabel="Latitude",
                title="Example resampled GPS trajectories"
            )

            ax.legend()
            fig.tight_layout()

            fig.savefig(
                RESULT_DIR / "trajectory_examples.png",
                dpi=150
            )

            plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    hours = np.arange(24)

    for split in SPLITS:
        counts = hour_counts[split]
        total = sum(counts.values())

        proportions = [
            counts.get(int(h), 0) / total if total else 0
            for h in hours
        ]

        ax.plot(
            hours,
            proportions,
            marker="o",
            markersize=3,
            label=split
        )

    ax.set(
        xlabel="Pickup hour (UTC)",
        ylabel="Fraction of trips",
        title="Pickup-hour distribution",
        xticks=list(range(0, 24, 2))
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / "pickup_hour_distribution.png",
        dpi=150
    )

    plt.close(fig)

    all_months = sorted(
        set().union(
            *(
                set(month_counts[split])
                for split in SPLITS
            )
        )
    )

    if all_months:
        fig, ax = plt.subplots(figsize=(11, 5))

        x = np.arange(len(all_months))
        bottom = np.zeros(len(all_months))

        for split in SPLITS:
            values = np.array(
                [
                    month_counts[split].get(month, 0)
                    for month in all_months
                ]
            )

            ax.bar(
                x,
                values,
                bottom=bottom,
                label=split
            )

            bottom += values

        ax.set(
            xlabel="Month (UTC)",
            ylabel="Trips",
            title="Chronological dataset split"
        )

        ax.set_xticks(
            x,
            all_months,
            rotation=45,
            ha="right"
        )

        ax.legend()
        fig.tight_layout()

        fig.savefig(
            RESULT_DIR / "chronological_split.png",
            dpi=150
        )

        plt.close(fig)

    correlations = {}

    if not plot_data.empty:
        for label, column in [
            (
                "resampled_gps_count_vs_duration_pearson",
                "gps_points"
            ),
            (
                "route_distance_vs_duration_pearson",
                "route_distance_km"
            ),
        ]:
            subset = plot_data[
                [column, "duration_seconds"]
            ].dropna()

            correlations[label] = (
                float(
                    subset[column].corr(
                        subset["duration_seconds"]
                    )
                )
                if (
                    len(subset) > 1
                    and subset[column].nunique() > 1
                    and subset["duration_seconds"].nunique() > 1
                )
                else None
            )

    result = {
        "total_rows": sum(
            stats["rows"]
            for stats in split_stats.values()
        ),
        "splits": split_stats,
        "split_checks": {
            "chronological_order_valid": chronological_valid,
            "train_to_val_gap_seconds": train_val_gap,
            "val_to_test_gap_seconds": val_test_gap,
        },
        "plot_sample_rows": int(len(plot_data)),
        "sample_correlations": correlations,
        "preprocess_configuration": metadata.get(
            "configuration", {}
        ),
    }

    output_path = RESULT_DIR / "eda_summary.json"

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nPORTO EDA SUMMARY")

    print(
        json.dumps(
            {
                "total_rows": result["total_rows"],
                "split_checks": result["split_checks"],
                "sample_correlations": correlations,
            },
            indent=2,
            ensure_ascii=False
        )
    )

    print(
        "\nĐã lưu biểu đồ và thống kê tại:",
        RESULT_DIR
    )


if __name__ == "__main__":
    main()
