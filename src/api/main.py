import importlib.util
import json
import re
from contextlib import asynccontextmanager
from datetime import timedelta, timezone
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import requests
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, Field

from src.api.historical import HistoricalStore, HistoricalUnavailable
from src.porto.inference import INFERENCE_POLICY, predict_one_seconds

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = ROOT / "src" / "porto" / "train deeptte.py"
MODEL_DIR = ROOT / "models" / "porto" / "deeptte" / "full"
REFERENCE_FILE = ROOT / "results" / "porto" / "demo" / "audit" / "train_reference.json"
HISTORICAL_SOURCE_FILE = ROOT / "data" / "porto" / "processed" / "test.csv"
HISTORICAL_CACHE_DIR = ROOT / "data" / "porto" / "processed" / "lstm_cache"

PHOTON_URL = "https://photon.komoot.io/api/"
OSRM_URL = "https://router.project-osrm.org"
PORTO_TIMEZONE = ZoneInfo("Europe/Lisbon")
PORTO_BOUNDS = (-8.95, 40.95, -8.30, 41.40)

STEP_M = 200.0
MAX_POINTS = 256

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


class Point(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class PlannedRequest(BaseModel):
    origin: Point
    destination: Point
    departure_at: AwareDatetime = Field(
        description="Thời điểm khởi hành có múi giờ (UTC offset).",
        examples=["2026-12-03T15:16:00+00:00"],
    )


class LocationResult(Point):
    label: str


class PlannedResponse(BaseModel):
    mode: str
    model_name: str
    inference_policy: str = INFERENCE_POLICY
    eta_seconds: float
    predicted_arrival_local: str
    osrm_seconds: float
    model_speed_kmh: float
    osrm_speed_kmh: float
    model_route_distance_km: float
    osrm_route_distance_km: float
    straight_line_km: float
    sequence_points: int
    route_geometry: list[list[float]]
    tabular_features: dict[str, float]
    warnings: list[str]
    note: str


class HistoricalRequest(BaseModel):
    trip_index: int = Field(strict=True, ge=0)


class HistoricalInfo(BaseModel):
    total_trips: int
    index_min: int
    index_max: int
    split: str
    geometry_source: str
    note: str


class HistoricalResponse(BaseModel):
    mode: str
    model_name: str
    inference_policy: str = INFERENCE_POLICY
    trip_index: int
    trip_id: str
    eta_seconds: float
    actual_seconds: float
    absolute_error_seconds: float
    absolute_percentage_error: float
    model_route_distance_km: float
    sequence_points: int
    route_geometry: list[list[float]]
    tabular_features: dict[str, float]
    warnings: list[str]
    note: str


def haversine_m(points):
    coords = np.radians(
        np.asarray(points, dtype=np.float64)
    )

    dlon = np.diff(coords[:, 0])
    dlat = np.diff(coords[:, 1])

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(coords[:-1, 1])
        * np.cos(coords[1:, 1])
        * np.sin(dlon / 2) ** 2
    )

    return (
        12742017.6
        * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )
    )


def in_porto(point):
    lon, lat = point
    west, south, east, north = PORTO_BOUNDS

    return (
        west <= lon <= east
        and south <= lat <= north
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
    ):
        raise ValueError(
            "Tuyến đường không có đủ tọa độ"
        )

    points = points[:, :2]

    if not np.isfinite(points).all():
        raise ValueError(
            "Tuyến đường chứa tọa độ không hợp lệ"
        )

    if (
        np.any(np.abs(points[:, 0]) > 180)
        or np.any(np.abs(points[:, 1]) > 90)
    ):
        raise ValueError(
            "Tuyến đường chứa kinh độ hoặc vĩ độ sai"
        )

    cumulative = np.r_[
        0.0,
        np.cumsum(haversine_m(points))
    ]

    total = float(cumulative[-1])

    if total < STEP_M:
        raise ValueError(
            "Tuyến quá ngắn so với giới hạn dữ liệu Train"
        )

    distances = np.arange(
        0.0,
        total,
        STEP_M,
        dtype=float
    )

    if (
        len(distances) == 0
        or total - distances[-1] > 1e-6
    ):
        distances = np.r_[
            distances,
            total
        ]

    if (
        len(distances) < 3
        or len(distances) > MAX_POINTS
    ):
        raise ValueError(
            "Tuyến cần từ 3 đến 256 điểm "
            "sau resampling 200 m"
        )

    usable_distances, first_indices, counts = np.unique(
        cumulative, return_index=True, return_counts=True
    )
    # Match preprocess.py, which keeps the last point at each distance.
    usable_points = points[first_indices + counts - 1]

    sampled = np.column_stack([
        np.interp(
            distances,
            usable_distances,
            usable_points[:, 0]
        ),
        np.interp(
            distances,
            usable_distances,
            usable_points[:, 1]
        ),
    ]).round(6)

    return sampled, total / 1000.0


def fetch_json(url, params):
    try:
        response = requests.get(
            url,
            params=params,
            headers={
                "User-Agent": "UrbanTrafficETA-AcademicDemo/1.0",
                "Accept": "application/json",
            },
            timeout=(5, 30),
        )

        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data

    except (
        requests.RequestException,
        ValueError
    ) as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Dịch vụ bản đồ không phản hồi hợp lệ. "
                "Hãy thử lại sau."
            ),
        ) from exc


def fetch_route(origin, destination):
    coordinates = ";".join(
        (
            f"{point.longitude:.6f},"
            f"{point.latitude:.6f}"
        )
        for point in (origin, destination)
    )

    data = fetch_json(
        f"{OSRM_URL}/route/v1/driving/{coordinates}",
        {
            "overview": "full",
            "geometries": "geojson",
            "steps": "false"
        },
    )

    if data.get("code") in {"NoRoute", "NoSegment"}:
        raise HTTPException(
            status_code=422,
            detail="Không tìm được tuyến đường ô tô"
        )

    try:
        routes = data["routes"]
        if data.get("code") != "Ok" or not isinstance(routes, list) or not routes:
            raise ValueError("Missing OSRM route")
        route = routes[0]
        geometry = route["geometry"]["coordinates"]
        points = np.asarray(geometry, dtype=np.float64)
        distance_m = float(route["distance"])
        duration_s = float(route["duration"])
        if (
            route["geometry"].get("type") != "LineString"
            or points.ndim != 2
            or points.shape[1] != 2
            or not 2 <= len(points) <= 30000
            or not np.isfinite(points).all()
            or np.any(np.abs(points[:, 0]) > 180)
            or np.any(np.abs(points[:, 1]) > 90)
            or not np.isfinite([distance_m, duration_s]).all()
            or distance_m <= 0
            or duration_s <= 0
        ):
            raise ValueError("Invalid OSRM route")
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(
            status_code=502,
            detail="OSRM trả về thông tin tuyến không hợp lệ"
        ) from exc

    return (
        geometry,
        distance_m,
        duration_s
    )


def infer_eta(model, sequence, scaled):
    """Share exact-length inference with the canonical Validation evaluator."""
    try:
        return predict_one_seconds(model, sequence, scaled)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail="Đầu vào hoặc kết quả suy luận mô hình không hợp lệ") from exc


def load_pipeline():
    required = [
        SOURCE_FILE,
        MODEL_DIR / "model.pth",
        MODEL_DIR / "scaler.joblib",
        MODEL_DIR / "metadata.json",
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Thiếu file mô hình: "
            + ", ".join(missing)
        )

    spec = importlib.util.spec_from_file_location(
        "eta_deeptte_inference",
        SOURCE_FILE
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Không thể tải {SOURCE_FILE}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    metadata = json.loads(
        (MODEL_DIR / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata.get("features") != FEATURES
        or module.FEATURES != FEATURES
    ):
        raise ValueError(
            "Thứ tự 10 tabular features "
            "không khớp với mô hình"
        )

    model = module.DeepTTEInspired()

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    scaler = joblib.load(
        MODEL_DIR / "scaler.joblib"
    )

    if scaler.n_features_in_ != len(FEATURES):
        raise ValueError(
            "Scaler có số đặc trưng không tương thích"
        )

    reference = None

    if REFERENCE_FILE.is_file():
        reference = json.loads(
            REFERENCE_FILE.read_text(
                encoding="utf-8"
            )
        )

    return (
        module,
        model,
        scaler,
        metadata,
        reference
    )


@asynccontextmanager
async def lifespan(app):
    module, model, scaler, metadata, reference = (
        load_pipeline()
    )

    app.state.module = module
    app.state.model = model
    app.state.scaler = scaler
    app.state.metadata = metadata
    app.state.reference = reference
    app.state.historical_store = None
    app.state.historical_lock = Lock()

    try:
        yield
    finally:
        try:
            with app.state.historical_lock:
                if app.state.historical_store is not None:
                    app.state.historical_store.close()
                    app.state.historical_store = None
        finally:
            app.state.model = None
            app.state.scaler = None


app = FastAPI(
    title="Urban Traffic ETA API",
    version="0.3.0",
    description=(
        "Porto DeepTTE-inspired offline-trained model "
        "with historical Test and planned-route inference"
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model": "DeepTTE-inspired",
        "inference_policy": INFERENCE_POLICY,
        "train_rows": (
            request.app.state.metadata.get(
                "train_rows"
            )
        ),
        "runtime_device": "cpu",
        "mode": "offline_trained_planned_route_demo",
        "supported_modes": ["offline_historical_route", "planned_route_experimental"],
        "historical_loaded": request.app.state.historical_store is not None,
    }


def get_historical_store(request: Request):
    state = request.app.state
    try:
        if state.historical_store is None:
            with state.historical_lock:
                if state.historical_store is None:
                    state.historical_store = HistoricalStore(
                        HISTORICAL_SOURCE_FILE,
                        HISTORICAL_CACHE_DIR,
                        FEATURES,
                        state.module.baseline.SEQUENCE_FEATURES,
                        state.scaler,
                        cache_version=state.module.baseline.CACHE_VERSION,
                    )
        return state.historical_store
    except HistoricalUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Dữ liệu Historical Test chưa sẵn sàng hoặc không tương thích. Kiểm tra Test CSV và cache đã lưu.",
        ) from exc


@app.get("/api/v1/historical/info", response_model=HistoricalInfo)
def historical_info(request: Request):
    try:
        return get_historical_store(request).info()
    except HistoricalUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Dữ liệu Historical Test đã thay đổi hoặc không tương thích. Hãy kiểm tra cache và khởi động lại API.",
        ) from exc


@app.post("/api/v1/eta/historical", response_model=HistoricalResponse)
def predict_historical(payload: HistoricalRequest, request: Request):
    store = get_historical_store(request)
    try:
        trip = store.get(payload.trip_index)
        # Validate cache/CSV alignment with the training function. Inference
        # below still uses trip.sequence from the existing read-only cache.
        expected_sequence = request.app.state.module.baseline.make_sequence(
            json.dumps(trip.geometry)
        )
        if not np.array_equal(trip.sequence, expected_sequence):
            raise HistoricalUnavailable("Test sequence không khớp trajectory CSV")
    except IndexError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"trip_index phải nằm trong khoảng 0–{store.count - 1}",
        ) from exc
    except HistoricalUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Hành trình Historical không khớp dữ liệu Test cache. Hãy kiểm tra các tệp Test đã lưu.",
        ) from exc
    eta = infer_eta(request.app.state.model, trip.sequence, trip.attributes)
    absolute_error = abs(eta - trip.target)
    return HistoricalResponse(
        mode="offline_historical_route",
        model_name="DeepTTE-inspired",
        trip_index=payload.trip_index,
        trip_id=trip.trip_id,
        eta_seconds=round(eta, 3),
        actual_seconds=trip.target,
        absolute_error_seconds=round(absolute_error, 3),
        absolute_percentage_error=round(absolute_error / trip.target * 100.0, 3),
        model_route_distance_km=round(trip.tabular_features["route_distance_km"], 6),
        sequence_points=len(trip.sequence),
        route_geometry=trip.geometry,
        tabular_features=trip.tabular_features,
        warnings=[],
        note=(
            "Dự đoán trên hành trình GPS Porto Test đã hoàn thành; mô hình sử dụng toàn bộ tuyến lịch sử. "
            "Thời lượng thực tế chỉ dùng đối chiếu, không đưa vào đầu vào mô hình. "
            "Bản đồ nối các điểm GPS đã xử lý, không nắn tuyến theo đường phố."
        ),
    )


@app.get(
    "/api/v1/geocode",
    response_model=LocationResult
)
def geocode(
    query: str = Query(
        min_length=3,
        max_length=180
    )
):
    direct = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*",
        query
    )

    if direct:
        lat, lon = map(
            float,
            direct.groups()
        )

        if not in_porto((lon, lat)):
            raise HTTPException(
                status_code=422,
                detail="Tọa độ nằm ngoài Porto"
            )

        return LocationResult(
            latitude=lat,
            longitude=lon,
            label=f"{lat:.6f}, {lon:.6f}"
        )

    data = fetch_json(
        PHOTON_URL,
        {
            "q": query,
            "lon": -8.61,
            "lat": 41.15,
            "limit": 10
        },
    )

    candidates = data.get("features")
    if not isinstance(candidates, list):
        raise HTTPException(status_code=502, detail="Photon trả về dữ liệu không hợp lệ")

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        geometry = candidate.get("geometry")
        properties = candidate.get("properties")
        if not isinstance(geometry, dict) or not isinstance(properties, dict):
            continue
        coordinates = geometry.get("coordinates")
        try:
            if not isinstance(coordinates, list) or len(coordinates) < 2:
                continue
            coordinates = [float(value) for value in coordinates[:2]]
        except (TypeError, ValueError, OverflowError):
            continue

        if (
            len(coordinates) < 2
            or not in_porto(coordinates[:2])
        ):
            continue

        country = str(
            properties.get("countrycode") or ""
        ).lower()

        if country and country != "pt":
            continue

        label = ", ".join(
            dict.fromkeys(
                str(properties[key])
                for key in (
                    "name",
                    "street",
                    "city",
                    "country"
                )
                if properties.get(key)
            )
        ) or query

        return LocationResult(
            longitude=float(coordinates[0]),
            latitude=float(coordinates[1]),
            label=label,
        )

    raise HTTPException(
        status_code=404,
        detail=(
            "Không tìm thấy địa chỉ phù hợp quanh Porto"
        )
    )


@app.post(
    "/api/v1/eta/planned",
    response_model=PlannedResponse
)
def predict_planned(
    payload: PlannedRequest,
    request: Request
):
    if payload.departure_at.utcoffset() is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "departure_at phải có múi giờ, "
                "ví dụ +00:00"
            )
        )

    if not in_porto((
        payload.origin.longitude,
        payload.origin.latitude
    )):
        raise HTTPException(
            status_code=422,
            detail=(
                "Điểm đi nằm ngoài vùng Porto thử nghiệm"
            )
        )

    if not in_porto((
        payload.destination.longitude,
        payload.destination.latitude
    )):
        raise HTTPException(
            status_code=422,
            detail=(
                "Điểm đến nằm ngoài vùng Porto thử nghiệm"
            )
        )

    if haversine_m([
        [
            payload.origin.longitude,
            payload.origin.latitude
        ],
        [
            payload.destination.longitude,
            payload.destination.latitude
        ]
    ])[0] < 20:
        raise HTTPException(
            status_code=422,
            detail=(
                "Điểm đi và điểm đến quá gần nhau"
            )
        )

    geometry, osrm_distance_m, osrm_seconds = (
        fetch_route(
            payload.origin,
            payload.destination
        )
    )

    try:
        sampled, distance_km = (
            resample_like_train(
                geometry
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    raw_points = np.asarray(
        geometry,
        dtype=np.float64
    )[:, :2]

    if (
        not in_porto(raw_points[0])
        or not in_porto(raw_points[-1])
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "Tuyến nằm ngoài vùng Porto thử nghiệm"
            )
        )

    utc_departure = (
        payload.departure_at.astimezone(
            timezone.utc
        )
    )

    weekday = utc_departure.weekday()

    straight_km = float(
        haversine_m(
            raw_points[[0, -1]]
        )[0] / 1000
    )

    attributes = {
        "pickup_hour_utc": float(
            utc_departure.hour
        ),
        "pickup_weekday_utc": float(
            weekday
        ),
        "pickup_month_utc": float(
            utc_departure.month
        ),
        "is_weekend_utc": float(
            int(weekday >= 5)
        ),
        "pickup_longitude": float(
            raw_points[0, 0]
        ),
        "pickup_latitude": float(
            raw_points[0, 1]
        ),
        "dropoff_longitude": float(
            raw_points[-1, 0]
        ),
        "dropoff_latitude": float(
            raw_points[-1, 1]
        ),
        "straight_line_km": straight_km,
        "route_distance_km": distance_km,
    }

    module = request.app.state.module
    model = request.app.state.model
    scaler = request.app.state.scaler

    sequence = (
        module.baseline.make_sequence(
            json.dumps(sampled.tolist())
        )
    )

    raw_features = np.asarray(
        [[
            attributes[key]
            for key in FEATURES
        ]],
        dtype=np.float32
    )

    scaled = scaler.transform(
        raw_features
    ).astype(np.float32)

    eta = infer_eta(model, sequence, scaled)

    if (
        osrm_seconds <= 0
        or osrm_distance_m <= 0
    ):
        raise HTTPException(
            status_code=502,
            detail=(
                "OSRM trả về thông tin tuyến không hợp lệ"
            )
        )

    model_speed = (
        distance_km * 3600.0 / eta
    )

    osrm_speed = (
        osrm_distance_m * 3.6 / osrm_seconds
    )

    warnings = [
        (
            "Planned route khác GPS lịch sử; "
            "Porto Test metrics không áp dụng trực tiếp."
        )
    ]

    if (
        eta > 2 * osrm_seconds
        or osrm_seconds > 2 * eta
    ):
        warnings.append(
            "ETA DeepTTE và OSRM chênh lệch "
            "trên 2 lần; đây không phải sai số "
            "so với ground truth."
        )

    if eta > 14400:
        warnings.append(
            "ETA vượt giới hạn thời lượng "
            "hành trình được dùng khi huấn luyện."
        )

    if np.max(np.abs(scaled)) > 5:
        warnings.append(
            "Ít nhất một đặc trưng dạng bảng "
            "có z-score lớn hơn 5."
        )

    reference = (
        request.app.state.reference
    )

    if reference:
        reference_speed = (
            reference.get(
                "distributions",
                {}
            ).get(
                "historical_speed_kmh",
                {}
            )
        )

        low = reference_speed.get("p05")
        high = reference_speed.get("p95")

        if (
            low is not None
            and high is not None
            and not low <= model_speed <= high
        ):
            warnings.append(
                "Tốc độ ETA nằm ngoài khoảng "
                "phân vị 5%–95% Porto Train."
            )

    return PlannedResponse(
        mode="planned_route_experimental",
        model_name="DeepTTE-inspired",
        eta_seconds=round(eta, 3),
        predicted_arrival_local=(
            utc_departure + timedelta(seconds=eta)
        ).astimezone(PORTO_TIMEZONE).isoformat(),
        osrm_seconds=round(
            osrm_seconds,
            3
        ),
        model_speed_kmh=round(
            model_speed,
            3
        ),
        osrm_speed_kmh=round(
            osrm_speed,
            3
        ),
        model_route_distance_km=round(
            distance_km,
            6
        ),
        osrm_route_distance_km=round(
            osrm_distance_m / 1000.0,
            6
        ),
        straight_line_km=round(
            straight_km,
            6
        ),
        sequence_points=len(sequence),
        route_geometry=raw_points.tolist(),
        tabular_features=attributes,
        warnings=warnings,
        note=(
            "Đây là dự đoán dựa trên tuyến đường dự kiến, "
            "không phải ETA thời gian thực "
            "đã được kiểm chứng."
        ),
    )
