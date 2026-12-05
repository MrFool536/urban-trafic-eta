
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "porto" / "processed"
CACHE = DATA / "lstm_cache"
OUT = ROOT / "results" / "porto" / "demo" / "audit"
SNAPSHOT = OUT.parent / "planned_route_snapshot.json"
SOURCE = ROOT / "src" / "porto" / "train lstm.py"

FEATURES = [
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
]

SEQ_FEATURES = [
    "x_km",
    "y_km",
    "dx_km",
    "dy_km",
]

SEED = 42


def haversine(points):
    p = np.radians(
        np.asarray(points, dtype=np.float64)
    )

    dl = np.diff(p[:, 0])
    da = np.diff(p[:, 1])

    x = (
        np.sin(da / 2) ** 2
        + np.cos(p[:-1, 1])
        * np.cos(p[1:, 1])
        * np.sin(dl / 2) ** 2
    )

    return (
        12742017.6
        * np.arcsin(np.sqrt(np.clip(x, 0, 1)))
    )


def resample_like_train(route):
    points = np.asarray(
        route,
        dtype=np.float64
    )

    if (
        points.ndim != 2
        or points.shape[1] < 2
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            "Tuyến OSRM không hợp lệ"
        )

    points = points[:, :2]

    distance = np.r_[
        0.0,
        np.cumsum(haversine(points))
    ]

    total = float(distance[-1])

    if total < 200:
        raise ValueError(
            "Tuyến ngắn hơn 200 m"
        )

    targets = np.arange(
        0,
        total,
        200.0
    )

    if total - targets[-1] > 1e-6:
        targets = np.r_[targets, total]

    unique = np.r_[
        True,
        np.diff(distance) > 1e-7
    ]

    clean_d = distance[unique]
    clean_p = points[unique]

    sampled = np.column_stack([
        np.interp(
            targets,
            clean_d,
            clean_p[:, 0]
        ),
        np.interp(
            targets,
            clean_d,
            clean_p[:, 1]
        ),
    ]).round(6)

    return (
        sampled,
        total,
        3 <= len(sampled) <= 256
    )


def stats(values):
    a = np.asarray(
        values,
        dtype=np.float64
    ).ravel()

    a = a[np.isfinite(a)]

    if len(a) == 0:
        raise ValueError(
            "Không có dữ liệu thống kê"
        )

    q = np.quantile(
        a,
        [0.01, 0.05, 0.5, 0.95, 0.99]
    )

    result = dict(
        zip(
            ["p01", "p05", "p50", "p95", "p99"],
            map(float, q)
        )
    )

    result.update({
        "count": len(a),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
    })

    return result


def status(value, dist):
    if (
        value < dist["p01"]
        or value > dist["p99"]
    ):
        return "OUTSIDE_P01_P99"

    if (
        value < dist["p05"]
        or value > dist["p95"]
    ):
        return "TAIL_P05_P95"

    return "WITHIN_P05_P95"


def train_reference():
    train = DATA / "train.csv"
    meta_file = CACHE / "train_metadata.json"
    offsets_file = CACHE / "train_offsets.npy"
    sequence_file = CACHE / "train_sequence.bin"

    for file in (
        train,
        meta_file,
        offsets_file,
        sequence_file
    ):
        if not file.is_file():
            raise FileNotFoundError(file)

    meta = json.loads(
        meta_file.read_text(
            encoding="utf-8"
        )
    )

    if (
        meta["source_bytes"] != train.stat().st_size
        or meta["source_mtime_ns"]
        != train.stat().st_mtime_ns
    ):
        raise ValueError(
            "Train cache đã cũ so với train.csv"
        )

    offsets = np.load(
        offsets_file,
        mmap_mode="r"
    )

    n = int(meta["rows"])

    if (
        len(offsets) != n + 1
        or int(offsets[-1]) != int(meta["points"])
    ):
        raise ValueError(
            "Offsets hoặc Train cache không khớp"
        )

    if (
        sequence_file.stat().st_size
        != int(meta["points"]) * 16
    ):
        raise ValueError(
            "train_sequence.bin có kích thước sai"
        )

    rng = np.random.default_rng(SEED)
    frames = []
    total = 0

    for chunk in pd.read_csv(
        train,
        usecols=FEATURES + ["duration_seconds"],
        chunksize=50000
    ):
        total += len(chunk)

        chosen = (
            rng.random(len(chunk)) < 0.05
        )

        if chosen.any():
            frames.append(
                chunk.loc[chosen]
            )

    if total != n:
        raise ValueError(
            "CSV và Train cache không khớp"
        )

    frame = pd.concat(
        frames,
        ignore_index=True
    )

    if (
        not np.isfinite(
            frame.to_numpy(dtype=float)
        ).all()
        or (frame["duration_seconds"] <= 0).any()
    ):
        raise ValueError(
            "Train có giá trị không hợp lệ"
        )

    dist = {
        name: stats(frame[name])
        for name in FEATURES
    }

    dist["resampled_length"] = stats(
        np.diff(offsets)
    )

    dist["historical_speed_kmh"] = stats(
        frame["route_distance_km"]
        * 3600
        / frame["duration_seconds"]
    )

    seq = np.memmap(
        sequence_file,
        dtype="float32",
        mode="r",
        shape=(int(meta["points"]), 4)
    )

    trip_indices = rng.choice(
        n,
        size=min(12000, n),
        replace=False
    )

    sampled_seq = np.concatenate([
        np.array(
            seq[
                int(offsets[i]):
                int(offsets[i + 1])
            ]
        )
        for i in trip_indices
    ], axis=0)

    for j, name in enumerate(SEQ_FEATURES):
        dist[name] = stats(
            sampled_seq[:, j]
        )

    return {
        "train_rows": n,
        "tabular_sample_rows": len(frame),
        "sequence_sample_trips": len(trip_indices),
        "sequence_sample_points": len(sampled_seq),
        "distributions": dist,
    }


def load_sequence_function():
    spec = importlib.util.spec_from_file_location(
        "porto_lstm_audit",
        SOURCE
    )

    if spec is None or spec.loader is None:
        raise ImportError(SOURCE)

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    if module.FEATURES != FEATURES:
        raise ValueError(
            "FEATURES khác code huấn luyện"
        )

    return module.make_sequence


def audit(snapshot, reference, make_sequence):
    actual = np.asarray(
        snapshot["sampled_lonlat"],
        dtype=float
    )

    route = np.asarray(
        snapshot["route_lonlat"],
        dtype=float
    )

    seq_actual = np.asarray(
        snapshot["sequence_features"],
        dtype=float
    )

    attrs = snapshot["tabular_features"]

    if (
        set(attrs) != set(FEATURES)
        or seq_actual.shape != (len(actual), 4)
    ):
        raise ValueError(
            "Snapshot thiếu hoặc sai feature"
        )

    expected, length_m, supported = (
        resample_like_train(route)
    )

    same_length = (
        len(expected) == len(actual)
    )

    position_error_m = None
    seq_error_km = None

    if same_length:
        position_error_m = float(
            max(
                haversine(
                    np.vstack([a, b])
                )[0]
                for a, b in zip(actual, expected)
            )
        )

    if supported and same_length:
        seq_expected = make_sequence(
            json.dumps(
                expected.tolist()
            )
        )

        seq_error_km = float(
            np.max(
                np.abs(
                    seq_expected - seq_actual
                )
            )
        )

    departure = datetime.fromisoformat(
        snapshot["departure_local"]
    )

    if departure.tzinfo is None:
        raise ValueError(
            "Thời gian thiếu timezone"
        )

    utc = departure.astimezone(
        timezone.utc
    )

    day = utc.weekday()

    computed = {
        "pickup_hour_utc": utc.hour,
        "pickup_weekday_utc": day,
        "pickup_month_utc": utc.month,
        "is_weekend_utc": int(day >= 5),
        "pickup_longitude": float(expected[0, 0]),
        "pickup_latitude": float(expected[0, 1]),
        "dropoff_longitude": float(expected[-1, 0]),
        "dropoff_latitude": float(expected[-1, 1]),
        "straight_line_km": float(
            haversine(expected[[0, -1]])[0]
            / 1000
        ),
        "route_distance_km": length_m / 1000,
    }

    distributions = reference["distributions"]
    tab_rows = []

    for name in FEATURES:
        dist = distributions[name]
        value = float(attrs[name])
        delta = abs(
            value - computed[name]
        )

        tab_rows.append({
            "feature": name,
            "planned": value,
            "recomputed": computed[name],
            "difference": delta,
            "train_p01": dist["p01"],
            "train_p50": dist["p50"],
            "train_p99": dist["p99"],
            "status": (
                "CALENDAR"
                if name in FEATURES[:4]
                else status(value, dist)
            ),
        })

    seq_rows = []

    for j, name in enumerate(SEQ_FEATURES):
        values = seq_actual[:, j]
        dist = distributions[name]

        seq_rows.append({
            "feature": name,
            "planned_min": float(values.min()),
            "planned_median": float(
                np.median(values)
            ),
            "planned_max": float(values.max()),
            "train_p01": dist["p01"],
            "train_p50": dist["p50"],
            "train_p99": dist["p99"],
            "outside_train_p01_p99_percent": float(
                100 * np.mean(
                    (values < dist["p01"])
                    | (values > dist["p99"])
                )
            ),
        })

    eta = float(
        snapshot["estimated_seconds"]
    )

    osrm_eta = float(
        snapshot["osrm_duration_seconds"]
    )

    osrm_m = float(
        snapshot["osrm_distance_m"]
    )

    if min(eta, osrm_eta, osrm_m) <= 0:
        raise ValueError(
            "ETA hoặc distance phải lớn hơn 0"
        )

    model_speed = (
        float(attrs["route_distance_km"])
        * 3600
        / eta
    )

    osrm_speed = (
        osrm_m * 3.6 / osrm_eta
    )

    speed_dist = distributions[
        "historical_speed_kmh"
    ]

    warnings = []

    if not supported:
        warnings.append(
            "Tuyến không đáp ứng 3–256 điểm của Train"
        )

    if (
        not same_length
        or (
            position_error_m is not None
            and position_error_m > 0.2
        )
    ):
        warnings.append(
            "Resampling demo lệch quy tắc Train"
        )

    if (
        seq_error_km is not None
        and seq_error_km > 0.0002
    ):
        warnings.append(
            "Sequence features lệch trên 0,2 m"
        )

    if (
        abs(length_m - osrm_m) / osrm_m
        > 0.1
    ):
        warnings.append(
            "Khoảng cách hình học lệch trên 10% "
            "so với OSRM distance"
        )

    if status(
        len(actual),
        distributions["resampled_length"]
    ) == "OUTSIDE_P01_P99":
        warnings.append(
            "Sequence length ngoài p01–p99 Train"
        )

    if status(
        model_speed,
        speed_dist
    ) == "OUTSIDE_P01_P99":
        warnings.append(
            "Tốc độ dự đoán ngoài p01–p99 Train"
        )

    if any(
        row["status"] == "OUTSIDE_P01_P99"
        for row in tab_rows
    ):
        warnings.append(
            "Có tabular feature ngoài p01–p99 Train"
        )

    if any(
        row["outside_train_p01_p99_percent"] > 20
        for row in seq_rows
    ):
        warnings.append(
            "Có sequence feature với hơn 20% "
            "điểm ngoài p01–p99 Train"
        )

    return {
        "resampling": {
            "original_geometry_points": len(route),
            "demo_points": len(actual),
            "train_reference_points": len(expected),
            "compatible_point_count": supported,
            "max_position_difference_m": position_error_m,
            "max_sequence_difference_km": seq_error_km,
            "geometry_distance_km": length_m / 1000,
            "osrm_distance_km": osrm_m / 1000,
        },
        "speed": {
            "deeptte_seconds": eta,
            "osrm_seconds": osrm_eta,
            "deeptte_speed_kmh": model_speed,
            "osrm_speed_kmh": osrm_speed,
            "train_speed_p05": speed_dist["p05"],
            "train_speed_p50": speed_dist["p50"],
            "train_speed_p95": speed_dist["p95"],
            "status": status(
                model_speed,
                speed_dist
            ),
        },
        "length": {
            "planned": len(actual),
            "train_p01": distributions[
                "resampled_length"
            ]["p01"],
            "train_p50": distributions[
                "resampled_length"
            ]["p50"],
            "train_p99": distributions[
                "resampled_length"
            ]["p99"],
        },
        "tabular": tab_rows,
        "sequence": seq_rows,
        "warnings": warnings,
    }


def main():
    if not SNAPSHOT.is_file():
        raise FileNotFoundError(
            f"Chưa có {SNAPSHOT}. "
            "Hãy lưu snapshot từ app.py và chạy lại demo"
        )

    snapshot = json.loads(
        SNAPSHOT.read_text(
            encoding="utf-8"
        )
    )

    reference = train_reference()

    result = audit(
        snapshot,
        reference,
        load_sequence_function()
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        OUT / "train_reference.json"
    ).write_text(
        json.dumps(
            reference,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    (
        OUT / "route_audit.json"
    ).write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    pd.DataFrame(
        result["tabular"]
    ).to_csv(
        OUT / "tabular_10_features.csv",
        index=False
    )

    pd.DataFrame(
        result["sequence"]
    ).to_csv(
        OUT / "sequence_4_features.csv",
        index=False
    )

    report = [
        "# Planned Route Audit",
        "",
        f"Train trips: {reference['train_rows']:,}",
        f"Tabular samples: {reference['tabular_sample_rows']:,}",
        f"Sequence sample trips: {reference['sequence_sample_trips']:,}",
        "",
        "## Resampling",
        "",
        json.dumps(
            result["resampling"],
            ensure_ascii=False,
            indent=2
        ),
        "",
        "## Length",
        "",
        json.dumps(
            result["length"],
            ensure_ascii=False,
            indent=2
        ),
        "",
        "## Speed",
        "",
        json.dumps(
            result["speed"],
            ensure_ascii=False,
            indent=2
        ),
        "",
        "## Warnings",
        "",
        *(
            [
                f"- {text}"
                for text in result["warnings"]
            ]
            if result["warnings"]
            else [
                "- Không có cảnh báo theo ngưỡng đã kiểm tra"
            ]
        ),
        "",
        "Quantiles tabular và sequence được ước lượng theo mẫu. Length dùng toàn bộ Train.",
        "Tốc độ Train suy ra từ GPS-derived duration, không phải đo tốc độ giao thông độc lập.",
        "Thời gian OSRM không phải ground truth.",
    ]

    (
        OUT / "route_audit.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nRESAMPLING")
    print(
        json.dumps(
            result["resampling"],
            ensure_ascii=False,
            indent=2
        )
    )

    print("\n10 TABULAR FEATURES")
    print(
        pd.DataFrame(
            result["tabular"]
        ).round(5).to_string(index=False)
    )

    print("\n4 SEQUENCE FEATURES")
    print(
        pd.DataFrame(
            result["sequence"]
        ).round(5).to_string(index=False)
    )

    print("\nLENGTH")
    print(
        json.dumps(
            result["length"],
            ensure_ascii=False,
            indent=2
        )
    )

    print("\nSPEED")
    print(
        json.dumps(
            result["speed"],
            ensure_ascii=False,
            indent=2
        )
    )

    print("\nWARNINGS")

    print(
        "\n".join(result["warnings"])
        if result["warnings"]
        else "Không có cảnh báo theo ngưỡng đã kiểm tra"
    )

    print("\nĐã lưu:", OUT)


if __name__ == "__main__":
    main()
