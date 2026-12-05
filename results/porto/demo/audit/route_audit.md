# Planned Route Audit

Train trips: 1,079,454
Tabular samples: 53,700
Sequence sample trips: 12,000

## Resampling

{
  "original_geometry_points": 215,
  "demo_points": 19,
  "train_reference_points": 19,
  "compatible_point_count": true,
  "max_position_difference_m": 0.06769890624242735,
  "max_sequence_difference_km": 0.00010196119546890259,
  "geometry_distance_km": 3.5422597445737347,
  "osrm_distance_km": 3.5458000000000003
}

## Length

{
  "planned": 19,
  "train_p01": 5.0,
  "train_p50": 21.0,
  "train_p99": 110.0
}

## Speed

{
  "deeptte_seconds": 882.8091975748426,
  "osrm_seconds": 326.0,
  "deeptte_speed_kmh": 14.444950410005609,
  "osrm_speed_kmh": 39.156073619631904,
  "train_speed_p05": 11.44292941770567,
  "train_speed_p50": 23.60565838929626,
  "train_speed_p95": 52.83410965409493,
  "status": "WITHIN_P05_P95"
}

## Warnings

- Không có cảnh báo theo ngưỡng đã kiểm tra

Quantiles tabular và sequence được ước lượng theo mẫu. Length dùng toàn bộ Train.
Tốc độ Train suy ra từ GPS-derived duration, không phải đo tốc độ giao thông độc lập.
Thời gian OSRM không phải ground truth.