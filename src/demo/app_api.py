import pydeck as pdk
import requests
import streamlit as st

if globals().get("__package__"):
    from .settings import load_settings, current_porto_time
else:
    from settings import load_settings, current_porto_time

API_ROOT = "http://127.0.0.1:8000"
PORTO_PLACES = (
    "Estação de São Bento, Porto, Portugal",
    "Casa da Música, Porto, Portugal",
    "Rua do Campo Alegre 1191, Porto, Portugal",
    "Alameda Basílio Teles 51, Porto, Portugal",
)
SEARCH_HISTORY_LIMIT = 20


def call_api(method, path, **kwargs):
    try:
        response = requests.request(
            method,
            f"{API_ROOT}{path}",
            timeout=60,
            **kwargs,
        )

        if not response.ok:
            try:
                error = response.json()
                detail = (
                    error.get("detail", response.text)
                    if isinstance(error, dict) else response.text
                )
            except ValueError:
                detail = response.text

            raise RuntimeError(
                f"API {response.status_code}: {detail}"
            )

        try:
            result = response.json()
        except ValueError as exc:
            raise RuntimeError("FastAPI trả về dữ liệu JSON không hợp lệ.") from exc
        if not isinstance(result, dict):
            raise RuntimeError("FastAPI trả về dữ liệu không đúng định dạng.")
        return result

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Không kết nối được FastAPI: {exc}"
        ) from exc


def format_time(seconds):
    total = round(float(seconds))

    return (
        f"{total // 60} phút "
        f"{total % 60:02d} giây"
    )


def route_map(route):
    points = [
        list(map(float, pair))
        for pair in route
    ]

    lon_values = [
        point[0]
        for point in points
    ]

    lat_values = [
        point[1]
        for point in points
    ]

    center_lon = (
        min(lon_values) + max(lon_values)
    ) / 2

    center_lat = (
        min(lat_values) + max(lat_values)
    ) / 2

    span = max(
        max(lon_values) - min(lon_values),
        max(lat_values) - min(lat_values)
    )

    zoom = (
        13 if span < 0.02
        else 12 if span < 0.05
        else 11
    )

    path_layer = pdk.Layer(
        "PathLayer",
        data=[
            {
                "path": points
            }
        ],
        get_path="path",
        get_color=[40, 145, 235, 240],
        get_width=7,
        width_min_pixels=4,
    )

    markers = pdk.Layer(
        "ScatterplotLayer",
        data=[
            {
                "position": points[0],
                "color": [27, 161, 103],
                "label": "Điểm đi"
            },
            {
                "position": points[-1],
                "color": [219, 67, 67],
                "label": "Điểm đến"
            },
        ],
        get_position="position",
        get_fill_color="color",
        radius_units=pdk.types.String("pixels"),
        get_radius=5,
        radius_min_pixels=4,
        radius_max_pixels=7,
        stroked=True,
        get_line_color=[255, 255, 255, 255],
        get_line_width=1,
        line_width_units=pdk.types.String("pixels"),
        line_width_min_pixels=1,
        pickable=True,
    )

    st.pydeck_chart(
        pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(
                longitude=center_lon,
                latitude=center_lat,
                zoom=zoom,
            ),
            layers=[
                path_layer,
                markers
            ],
            tooltip={
                "text": "{label}"
            },
        ),
        width="stretch"
    )


def render_planned(result):
    response = result["response"]
    a, b = st.columns(2)
    a.metric("ETA DeepTTE", format_time(response["eta_seconds"]))
    b.metric("Chiều dài tuyến", f"{response['model_route_distance_km']:.2f} km")
    for warning in response["warnings"]:
        if warning.startswith(("ETA DeepTTE và OSRM chênh lệch", "Planned route khác GPS lịch sử")):
            continue
        st.warning(warning)
    route_map(response["route_geometry"])


def remember_search(origin, destination):
    entry = {"origin": origin.strip(), "destination": destination.strip()}
    pair = tuple(value.casefold() for value in entry.values())
    previous = st.session_state.get("planned_search_history", [])
    st.session_state["planned_search_history"] = [entry, *(
        item for item in previous
        if (item["origin"].casefold(), item["destination"].casefold()) != pair
    )][:SEARCH_HISTORY_LIMIT]


def location_input(label, key, default):
    recent_places = [
        item[field]
        for item in st.session_state.get("planned_search_history", [])
        for field in ("origin", "destination")
    ]
    options = list(dict.fromkeys([*recent_places, *PORTO_PLACES, default]))
    current = st.session_state.get(key)
    if current and current not in options:
        options.append(current)
    return st.selectbox(
        label,
        options=options,
        index=options.index(default),
        accept_new_options=True,
        placeholder="Nhập địa chỉ hoặc chọn địa điểm",
        help="Gõ để lọc danh sách. Với địa chỉ hoặc tọa độ khác trong vùng Porto, nhập rồi nhấn Enter.",
        key=key,
    ) or ""


def run_planned():
    st.info("Vùng hỗ trợ: Porto, Bồ Đào Nha. Chưa hỗ trợ địa chỉ Việt Nam hoặc ngoài vùng Porto.")
    defaults = st.session_state.get("planned_defaults", {})
    with st.form("route_form"):
        first, second = st.columns(2)
        with first:
            start_text = location_input(
                "Điểm xuất phát",
                "planned_origin",
                defaults.get("origin", "Estação de São Bento, Porto, Portugal"),
            )
        with second:
            end_text = location_input(
                "Điểm đến",
                "planned_destination",
                defaults.get("destination", "Casa da Música, Porto, Portugal"),
            )
        submitted = st.form_submit_button(
            "Tìm đường và dự đoán ETA",
            type="primary",
        )
    if submitted:
        st.session_state["planned_defaults"] = {
            "origin": start_text, "destination": end_text,
        }
        st.session_state.pop("planned_result", None)
        st.session_state.pop("planned_error", None)
        try:
            if not start_text.strip() or not end_text.strip():
                raise RuntimeError("Vui lòng nhập điểm xuất phát và điểm đến.")
            departure = current_porto_time()
            with st.spinner("Đang tìm địa điểm, tuyến đường và dự đoán..."):
                origin = call_api(
                    "GET", "/api/v1/geocode", params={"query": start_text.strip()}
                )
                destination = call_api(
                    "GET", "/api/v1/geocode", params={"query": end_text.strip()}
                )
                response = call_api(
                    "POST", "/api/v1/eta/planned",
                    json={
                        "origin": {key: origin[key] for key in ("latitude", "longitude")},
                        "destination": {
                            key: destination[key] for key in ("latitude", "longitude")
                        },
                        "departure_at": departure.isoformat(),
                    },
                )
            st.session_state["planned_result"] = {
                "origin": origin, "destination": destination,
                "departure_at": departure.isoformat(), "response": response,
            }
            remember_search(start_text, end_text)
        except RuntimeError as exc:
            st.session_state["planned_error"] = str(exc)

    if st.session_state.get("planned_error"):
        st.error(st.session_state["planned_error"])
    if st.session_state.get("planned_result"):
        render_planned(st.session_state["planned_result"])


def main():
    global API_ROOT
    st.set_page_config(page_title="Urban Traffic ETA API Demo", layout="wide")
    st.title("Urban Traffic ETA – FastAPI Demo")
    try:
        API_ROOT = load_settings().api_url
    except ValueError as exc:
        st.error(f"Cấu hình demo không hợp lệ: {exc}")
        return
    run_planned()
    st.caption(
        "Dữ liệu bản đồ: [OpenStreetMap](https://www.openstreetmap.org/copyright). "
        "Tìm địa chỉ: [Photon](https://photon.komoot.io). "
        "Định tuyến dự kiến: [OSRM](https://project-osrm.org)."
    )


if __name__ == "__main__":
    main()
