import csv
import importlib.util
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "porto" / "train deeptte.py"
MODEL_DIR = ROOT / "models" / "porto" / "deeptte" / "full"
TEST_FILE = ROOT / "data" / "porto" / "processed" / "test.csv"
RAW_FILE = ROOT / "data" / "porto" / "raw" / "train.csv"
PHOTON_URL = "https://photon.komoot.io/api/"
OSRM_URL = "https://router.project-osrm.org"
PORTO_ZONE = ZoneInfo("Europe/Lisbon")
PORTO_BOUNDS = (-8.95, 40.95, -8.30, 41.40)
RESAMPLE_METERS = 200.0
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


def haversine_m(points):
    p = np.radians(np.asarray(points, dtype=np.float64))
    dlon = np.diff(p[:, 0])
    dlat = np.diff(p[:, 1])
    a = np.sin(dlat / 2) ** 2 + np.cos(p[:-1, 1]) * np.cos(p[1:, 1]) * np.sin(dlon / 2) ** 2
    return 12742017.6 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def normalize_points(points):
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2 or len(array) < 2:
        raise ValueError("Tuyến đường thiếu tọa độ.")
    array = array[:, :2]
    if not np.isfinite(array).all() or np.any(np.abs(array[:, 0]) > 180) or np.any(np.abs(array[:, 1]) > 90):
        raise ValueError("Tuyến đường chứa tọa độ không hợp lệ.")
    keep = np.r_[True, haversine_m(array) > 0.01]
    array = array[keep]
    if len(array) < 2:
        raise ValueError("Điểm đầu và điểm cuối trùng nhau.")
    return array


def in_porto(point):
    lon, lat = point
    west, south, east, north = PORTO_BOUNDS
    return west <= lon <= east and south <= lat <= north


def resample_route(points):
    points = normalize_points(points)
    cumulative = np.r_[0.0, np.cumsum(haversine_m(points))]
    total = float(cumulative[-1])
    distances = np.arange(0.0, total, RESAMPLE_METERS)
    distances = np.r_[distances, total]
    if len(distances) > MAX_POINTS:
        distances = np.linspace(0.0, total, MAX_POINTS)
    if len(distances) < 5:
        raise ValueError("Tuyến dự kiến quá ngắn để tạo ít nhất 5 điểm sau resampling.")
    sampled = np.column_stack([
        np.interp(distances, cumulative, points[:, 0]),
        np.interp(distances, cumulative, points[:, 1]),
    ])
    return sampled, total / 1000.0


@st.cache_resource(show_spinner="Đang tải mô hình DeepTTE...")
def load_pipeline():
    files = [SOURCE, MODEL_DIR / "model.pth", MODEL_DIR / "scaler.joblib", MODEL_DIR / "metadata.json"]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu file: " + ", ".join(missing))
    spec = importlib.util.spec_from_file_location("porto_deeptte_demo", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("features") != FEATURES or module.FEATURES != FEATURES:
        raise ValueError("Thứ tự features không khớp với mô hình đã lưu.")
    model = module.DeepTTEInspired()
    model.load_state_dict(torch.load(MODEL_DIR / "model.pth", map_location="cpu", weights_only=True))
    model.eval()
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    return module, model, scaler


def infer(model, sequence, attributes):
    seq = torch.tensor(np.asarray(sequence, dtype=np.float32)).unsqueeze(0)
    attrs = torch.tensor(np.asarray(attributes, dtype=np.float32)).reshape(1, -1)
    with torch.inference_mode():
        log_value, _ = model(seq, torch.tensor([seq.shape[1]], dtype=torch.long), attrs)
    result = float(np.maximum(np.expm1(np.clip(log_value.item(), -20, 18)), 0))
    if not np.isfinite(result):
        raise ValueError("Mô hình trả về ETA không hợp lệ.")
    return result


def format_duration(value):
    total = max(0, int(round(value)))
    return f"{total // 60} phút {total % 60:02d} giây"


def render_map(raw_points, aligned_paths=None):
    source = normalize_points(raw_points)
    layers = []
    if aligned_paths:
        clean_paths = [normalize_points(path) for path in aligned_paths if len(path) >= 2]
        layers.append(pdk.Layer(
            "PathLayer",
            data=[{"path": path.tolist()} for path in clean_paths],
            get_path="path",
            get_color=[36, 144, 239, 235],
            get_width=7,
            width_min_pixels=4,
            pickable=False,
        ))
        layers.append(pdk.Layer(
            "PathLayer",
            data=[{"path": source.tolist()}],
            get_path="path",
            get_color=[245, 171, 54, 105],
            get_width=2,
            width_min_pixels=1,
            pickable=False,
        ))
    else:
        layers.append(pdk.Layer(
            "PathLayer",
            data=[{"path": source.tolist()}],
            get_path="path",
            get_color=[36, 144, 239, 235],
            get_width=6,
            width_min_pixels=3,
            pickable=False,
        ))
    layers.append(pdk.Layer(
        "ScatterplotLayer",
        data=[
            {"coordinates": source[0].tolist(), "label": "Xuất phát", "color": [36, 166, 99]},
            {"coordinates": source[-1].tolist(), "label": "Điểm đến", "color": [226, 70, 77]},
        ],
        get_position="coordinates",
        get_fill_color="color",
        get_radius=23,
        radius_min_pixels=5,
        radius_max_pixels=10,
        pickable=True,
    ))
    center_lat = float(np.mean([source[:, 1].min(), source[:, 1].max()]))
    center_lon = float(np.mean([source[:, 0].min(), source[:, 0].max()]))
    span_lon = max(float(np.ptp(source[:, 0])), 0.002)
    span_lat = max(float(np.ptp(source[:, 1])), 0.002)
    zoom_lon = np.log2(360 * 1200 / (512 * span_lon * 1.5))
    zoom_lat = np.log2(360 * 560 * np.cos(np.radians(center_lat)) / (512 * span_lat * 1.5))
    zoom = float(np.clip(min(zoom_lon, zoom_lat), 9, 16))
    state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=0,
    )
    st.pydeck_chart(
        pdk.Deck(map_style=None, initial_view_state=state, layers=layers, tooltip={"text": "{label}"}),
        use_container_width=True,
    )


@st.cache_data(ttl=86400, max_entries=100, show_spinner=False)
def geocode(query):
    pattern = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", query)
    if pattern:
        lat, lon = map(float, pattern.groups())
        if not in_porto([lon, lat]):
            raise ValueError("Tọa độ nằm ngoài vùng demo Porto. Nhập theo thứ tự latitude, longitude.")
        return [lon, lat], f"{lat:.6f}, {lon:.6f}"
    response = requests.get(
        PHOTON_URL,
        params={"q": query, "lat": 41.15, "lon": -8.61, "limit": 10},
        headers={"User-Agent": "UrbanTrafficETA-ResearchDemo/1.0", "Accept": "application/json"},
        timeout=20,
    )
    response.raise_for_status()
    candidates = response.json().get("features", [])
    for item in candidates:
        coord = item.get("geometry", {}).get("coordinates", [])
        props = item.get("properties", {})
        if len(coord) < 2 or not in_porto(coord):
            continue
        country = (props.get("countrycode") or "").lower()
        if country and country != "pt":
            continue
        fields = [props.get(key) for key in ("name", "street", "city", "country")]
        label = ", ".join(dict.fromkeys(str(field) for field in fields if field)) or query
        return list(map(float, coord[:2])), label
    raise ValueError(f"Không tìm thấy địa chỉ trong khu vực Porto: {query}. Thử nhập latitude, longitude.")


@st.cache_data(ttl=86400, max_entries=100, show_spinner=False)
def route_osrm(start, end):
    path = ";".join(f"{p[0]:.6f},{p[1]:.6f}" for p in (start, end))
    response = requests.get(
        f"{OSRM_URL}/route/v1/driving/{path}",
        params={"overview": "full", "geometries": "geojson", "steps": "false"},
        timeout=35,
    )
    response.raise_for_status()
    body = response.json()
    if body.get("code") != "Ok" or not body.get("routes"):
        raise ValueError("Không tìm được tuyến xe hơi: " + str(body.get("message", body.get("code"))))
    route = body["routes"][0]
    coordinates = route.get("geometry", {}).get("coordinates", [])
    return coordinates, float(route["distance"]), float(route["duration"])


@st.cache_data(ttl=86400, max_entries=50, show_spinner=False)
def match_osrm(points_tuple):
    points = np.asarray(points_tuple, dtype=np.float64)
    if len(points) > 80:
        points = points[np.unique(np.linspace(0, len(points) - 1, 80).astype(int))]
    path = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in points)
    response = requests.get(
        f"{OSRM_URL}/match/v1/driving/{path}",
        params={"geometries": "geojson", "overview": "full", "tidy": "true"},
        timeout=35,
    )
    response.raise_for_status()
    body = response.json()
    if body.get("code") != "Ok":
        raise ValueError("Map matching không thành công: " + str(body.get("message", body.get("code"))))
    matches = body.get("matchings", [])
    result = [m.get("geometry", {}).get("coordinates", []) for m in matches]
    result = [r for r in result if len(r) >= 2]
    if not result:
        raise ValueError("OSRM không xác định được tuyến đường tương ứng GPS.")
    return result


@st.cache_data(show_spinner=False)
def read_test_index():
    return pd.read_csv(TEST_FILE, usecols=["trip_id", "duration_seconds"], dtype={"trip_id": "string"})


@st.cache_resource(show_spinner="Đang mở cache hành trình Test...")
def load_test_dataset(_module, _scaler):
    ds = _module.baseline.PortoDataset("test")
    ds.set_scaler(_scaler)
    return ds


@st.cache_resource(show_spinner="Đang lập chỉ mục tọa độ GPS Test...")
def test_line_index():
    offsets = []
    with TEST_FILE.open("rb") as handle:
        header = next(csv.reader([handle.readline().decode("utf-8-sig").strip()]))
        while True:
            position = handle.tell()
            line = handle.readline()
            if not line:
                break
            offsets.append(position)
    return header, np.asarray(offsets, dtype=np.int64)


@st.cache_data(max_entries=30, show_spinner=False)
def get_processed_trajectory(index):
    header, offsets = test_line_index()
    with TEST_FILE.open("rb") as handle:
        handle.seek(int(offsets[index]))
        values = next(csv.reader([handle.readline().decode("utf-8").strip()]))
    row = dict(zip(header, values))
    points = normalize_points(json.loads(row["trajectory_json"]))
    return points, row["trip_id"]


@st.cache_data(max_entries=20, show_spinner=False)
def get_original_trajectory(trip_id):
    if not RAW_FILE.is_file():
        return None
    reader = pd.read_csv(RAW_FILE, usecols=["TRIP_ID", "POLYLINE"], dtype={"TRIP_ID": "string"}, chunksize=50000)
    for chunk in reader:
        rows = chunk.loc[chunk["TRIP_ID"] == trip_id]
        if len(rows):
            return normalize_points(json.loads(rows.iloc[0]["POLYLINE"]))
    return None


def run_offline(module, model, scaler):
    st.subheader("Offline – Historical Route")
    st.info("Dự đoán trên hành trình Porto Test. GPS dùng cho mô hình không thay đổi; map matching chỉ phục vụ hiển thị.")
    index_frame = read_test_index()
    index = st.number_input("Chọn chỉ số hành trình", min_value=0, max_value=len(index_frame)-1, value=0, step=1)
    use_original = st.checkbox("Ưu tiên GPS gốc 15 giây/lần để hiển thị bản đồ", value=True)
    align = st.checkbox("Nắn tuyến theo đường phố bằng OSRM Map Matching", value=True)
    if not st.button("Dự đoán hành trình", type="primary", key="offline_run"):
        return
    try:
        dataset = load_test_dataset(module, scaler)
        if len(dataset) != len(index_frame):
            raise ValueError("Số hàng Test trong cache không khớp file CSV.")
        sequence, attributes, _, target = dataset[int(index)]
        row = index_frame.iloc[int(index)]
        if abs(float(row["duration_seconds"]) - float(target)) > 0.01:
            raise ValueError("Thứ tự Test cache không khớp dữ liệu.")
        coords, trip_id = get_processed_trajectory(int(index))
        if str(row["trip_id"]) != trip_id:
            raise ValueError("Chỉ mục tọa độ GPS và trip_id không khớp.")
        if len(coords) != len(sequence):
            raise ValueError("Độ dài trajectory và sequence không khớp.")
        display_points = coords
        if use_original:
            with st.spinner("Đang tìm GPS gốc của hành trình..."):
                original = get_original_trajectory(trip_id)
            if original is not None and haversine_m(np.vstack([coords[0], original[0]]))[0] < 150 and haversine_m(np.vstack([coords[-1], original[-1]]))[0] < 150:
                display_points = original
            else:
                st.warning("Không tìm được GPS gốc phù hợp; hiển thị GPS đã resample.")
        matched = None
        if align:
            try:
                with st.spinner("Đang nắn tuyến GPS theo mạng lưới đường..."):
                    matched = match_osrm(tuple(map(tuple, display_points.tolist())))
            except (requests.RequestException, ValueError) as exc:
                st.warning(f"Không map matching được: {exc}. Hiển thị đường nối GPS.")
        predicted = infer(model, sequence.numpy(), attributes.numpy())
        actual = float(target)
        st.write("Trip ID:", trip_id)
        c1, c2, c3 = st.columns(3)
        c1.metric("ETA dự đoán", format_duration(predicted))
        c2.metric("Thực tế", format_duration(actual))
        c3.metric("Sai số tuyệt đối", format_duration(abs(predicted - actual)))
        render_map(display_points, matched)
        if matched:
            st.caption("Xanh: tuyến ước lượng bám đường theo OSRM; cam mờ: GPS gốc/đã xử lý. Map matching có thể chọn nhầm đường và không phải ground truth.")
        else:
            st.caption("Xanh: đoạn thẳng nối các điểm GPS; không phải hình học đường bộ đầy đủ.")
        st.caption(f"GPS dùng vẽ bản đồ: {len(display_points)} điểm. GPS đưa vào mô hình: {len(sequence)} điểm.")
    except (ValueError, KeyError, IndexError, FileNotFoundError, json.JSONDecodeError) as exc:
        st.error(str(exc))


def planned_features(module, route, departure):
    sampled, route_km = resample_route(route)
    origin, destination = sampled[0], sampled[-1]
    departure_utc = departure.astimezone(timezone.utc)
    weekday = departure_utc.weekday()
    straight_km = float(haversine_m(np.vstack([origin, destination]))[0] / 1000.0)
    data = {
        "pickup_hour_utc": departure_utc.hour,
        "pickup_weekday_utc": weekday,
        "pickup_month_utc": departure_utc.month,
        "is_weekend_utc": int(weekday >= 5),
        "pickup_longitude": float(origin[0]),
        "pickup_latitude": float(origin[1]),
        "dropoff_longitude": float(destination[0]),
        "dropoff_latitude": float(destination[1]),
        "straight_line_km": straight_km,
        "route_distance_km": route_km,
    }
    x = np.array([[data[name] for name in FEATURES]], dtype=np.float32)
    seq = module.baseline.make_sequence(json.dumps(sampled.tolist()))
    return sampled, seq, x, data


def run_planned(module, model, scaler):
    st.subheader("Pre-departure – Planned Route")
    st.warning("Demo ngoài phân phối huấn luyện: dùng tuyến đường dự kiến thay cho GPS lịch sử. Metrics Porto Test không áp dụng trực tiếp.")
    st.caption("Dùng Photon tìm địa chỉ và OSRM tìm tuyến xe hơi. Có thể nhập trực tiếp 'latitude, longitude' để bỏ qua geocoding.")
    now = datetime.now(PORTO_ZONE)
    with st.form("planned_form"):
        left, right = st.columns(2)
        with left:
            start_text = st.text_input("Điểm xuất phát", value="Estação de São Bento, Porto, Portugal")
            departure_date = st.date_input("Ngày khởi hành (Porto)", now.date())
        with right:
            end_text = st.text_input("Điểm đến", value="Casa da Música, Porto, Portugal")
            departure_time = st.time_input("Giờ khởi hành (Porto)", now.time().replace(second=0, microsecond=0))
        submitted = st.form_submit_button("Tìm tuyến và dự đoán ETA", type="primary")
    if not submitted:
        return
    if not start_text.strip() or not end_text.strip():
        st.error("Nhập đủ điểm xuất phát và điểm đến.")
        return
    try:
        with st.spinner("Đang tìm tọa độ và tuyến đường..."):
            start, start_name = geocode(start_text.strip())
            end, end_name = geocode(end_text.strip())
            if haversine_m(np.asarray([start, end]))[0] < 20:
                raise ValueError("Hai địa điểm quá gần hoặc trùng nhau.")
            geometry, osrm_distance, osrm_duration = route_osrm(start, end)
            departure = datetime.combine(departure_date, departure_time, tzinfo=PORTO_ZONE)
            sampled, sequence, tabular, features = planned_features(module, geometry, departure)
            transformed = scaler.transform(tabular).astype(np.float32)
            estimated = infer(model, sequence, transformed)

            snapshot_dir = ROOT / "results" / "porto" / "demo"
            snapshot_dir.mkdir(parents=True, exist_ok=True)

            snapshot = {
                "route_lonlat": geometry,
                "sampled_lonlat": sampled.tolist(),
                "sequence_features": sequence.tolist(),
                "tabular_features": features,
                "departure_local": departure.isoformat(),
                "estimated_seconds": float(estimated),
                "osrm_duration_seconds": float(osrm_duration),
                "osrm_distance_m": float(osrm_distance),
                "start_label": start_name,
                "end_label": end_name,
            }

            (
                snapshot_dir / "planned_route_snapshot.json"
            ).write_text(
                json.dumps(
                    snapshot,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )
        st.success("Đã tạo tuyến đường dự kiến và dự đoán ETA.")
        st.write("**Điểm đi:**", start_name)
        st.write("**Điểm đến:**", end_name)
        c1, c2, c3 = st.columns(3)
        c1.metric("DeepTTE-inspired ETA", format_duration(estimated))
        c2.metric("Chiều dài tuyến", f"{features['route_distance_km']:.2f} km")
        c3.metric("Thời gian OSRM tham khảo", format_duration(osrm_duration))
        render_map(geometry)
        st.caption(f"Hình học tuyến đường: {len(geometry)} điểm; đưa vào mô hình sau resampling: {len(sampled)} điểm; khoảng cách do OSRM trả về: {osrm_distance / 1000:.2f} km.")
        st.caption("Thời gian OSRM chỉ hiển thị để tham khảo, không đi vào đầu vào DeepTTE và không phải ground truth.")
        with st.expander("Kiểm tra input theo Porto Train"):
            st.dataframe(pd.DataFrame([features]), use_container_width=True)
            st.dataframe(pd.DataFrame(sequence, columns=["x_km", "y_km", "dx_km", "dy_km"]).head(20), use_container_width=True)
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
        st.error(f"Không xử lý được tuyến đường: {exc}")
        st.info("Nếu Photon hoặc OSRM tạm thời từ chối request, hãy thử lại sau; hoặc nhập tọa độ trực tiếp để bỏ qua bước tìm địa chỉ.")


def main():
    st.set_page_config(page_title="Urban Traffic ETA – Porto", layout="wide")
    st.title("Urban Traffic ETA – Porto")
    st.caption("DeepTTE-inspired | Historical GPS và Planned Route | Mô hình đã huấn luyện")
    module, model, scaler = load_pipeline()
    historical, planned = st.tabs(["Offline – Historical Route", "Pre-departure – Planned Route"])
    with historical:
        run_offline(module, model, scaler)
    with planned:
        run_planned(module, model, scaler)
    st.caption("© OpenStreetMap contributors. Geocoding: Photon/komoot. Routing và Map Matching: OSRM Demo Server. Chỉ dùng thử nghiệm, không dành cho lưu lượng production.")


if __name__ == "__main__":
    main()
