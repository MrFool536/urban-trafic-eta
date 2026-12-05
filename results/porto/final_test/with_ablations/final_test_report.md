# Porto Taxi – Final Test

Train: 1,079,454; Validation: 229,784; Test: 229,849.

Thiết lập: offline known-route. Các đặc trưng tuyến đường đến từ GPS hành trình thực tế.
Nhãn duration_seconds được suy ra từ GPS ghi khoảng 15 giây/lần.
Không sử dụng Test để điều chỉnh mô hình hoặc chọn hyperparameters.

## Test metrics

| Model | MAE (s) | RMSE (s) | MAPE (%) | RMSLE |
|---|---:|---:|---:|---:|
| Random Forest | 161.175 | 329.068 | 22.872 | 0.288 |
| ANN | 161.512 | 351.835 | 20.869 | 0.291 |
| LSTM | 134.949 | 285.852 | 17.553 | 0.253 |
| Geo-Conv + LSTM | 130.168 | 259.396 | 17.281 | 0.245 |
| DeepTTE-inspired | 123.828 | 244.956 | 16.955 | 0.235 |
| Ablation base | 128.174 | 255.658 | 17.137 | 0.242 |
| Ablation attention_only | 127.278 | 256.773 | 17.040 | 0.240 |
| Ablation local_only | 123.957 | 243.602 | 16.994 | 0.235 |
| Ablation full | 123.828 | 244.956 | 16.955 | 0.235 |

## Validation và Test

| Model | MAE Val | MAE Test | RMSE Val | RMSE Test | MAPE Val | MAPE Test | RMSLE Val | RMSLE Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 160.710 | 161.175 | 329.165 | 329.068 | 23.023 | 22.872 | 0.288 | 0.288 |
| ANN | 160.518 | 161.512 | 354.501 | 351.835 | 21.100 | 20.869 | 0.289 | 0.291 |
| LSTM | 131.883 | 134.949 | 280.001 | 285.852 | 17.588 | 17.553 | 0.248 | 0.253 |
| Geo-Conv + LSTM | 128.141 | 130.168 | 258.152 | 259.396 | 17.470 | 17.281 | 0.241 | 0.245 |
| DeepTTE-inspired | 123.032 | 123.828 | 243.022 | 244.956 | 17.212 | 16.955 | 0.233 | 0.235 |
| Ablation base | 126.980 | 128.174 | 255.190 | 255.658 | 17.443 | 17.137 | 0.239 | 0.242 |
| Ablation attention_only | 125.525 | 127.278 | 254.193 | 256.773 | 17.169 | 17.040 | 0.236 | 0.240 |
| Ablation local_only | 123.292 | 123.957 | 242.908 | 243.602 | 17.273 | 16.994 | 0.233 | 0.235 |
| Ablation full | 123.032 | 123.828 | 243.022 | 244.956 | 17.212 | 16.955 | 0.233 | 0.235 |

## Giới hạn thực nghiệm

Mô hình dùng tuyến đường thực tế đã hoàn thành làm đầu vào ngoại tuyến; chưa chứng minh triển khai dự đoán trước chuyến đi.
Nhãn thời gian được ước lượng từ khoảng lấy mẫu GPS. Kết quả các mô hình thuộc cùng bộ Porto, không so trực tiếp với NYC.
