# UrbanTTE — Dự đoán thời gian di chuyển trong giao thông đô thị

**UrbanTTE (Urban Traffic Travel Time Estimation)** là đồ án ứng dụng **Machine Learning** và **Deep Learning** để dự đoán thời gian hoàn thành chuyến đi dựa trên dữ liệu không gian và thời gian. Dự án bắt đầu với bộ dữ liệu **NYC Taxi Trip Duration** và xây dựng quy trình có thể tái hiện, từ khám phá dữ liệu, tiền xử lý đến huấn luyện và đánh giá mô hình.

> **Phạm vi hiện tại:** Dự đoán thời lượng chuyến đi dựa trên vị trí đón/trả khách và các thông tin có sẵn tại thời điểm xuất phát. Dự án **chưa** dự đoán toàn bộ tuyến đường GPS và **chưa** tái hiện kiến trúc DeepTTE nguyên bản.

## 1. Mục tiêu dự án

- Tìm hiểu bài toán **Travel Time Estimation (TTE)** dưới dạng **hồi quy có giám sát (Supervised Regression)**.
- Khám phá, kiểm tra chất lượng và làm sạch dữ liệu giao thông thực tế.
- Xây dựng các đặc trưng về vị trí địa lý và thời gian.
- Huấn luyện và so sánh mô hình **Random Forest Regressor** với **Feed Forward Neural Network (ANN)**.
- Đánh giá kết quả bằng các chỉ số **MAE, RMSE, MAPE và RMSLE**.
- Nghiên cứu **DeepTTE** làm cơ sở khoa học và xem xét các mô hình dựa trên chuỗi GPS khi có bộ dữ liệu phù hợp.

## 2. Bộ dữ liệu

**Bộ dữ liệu chính:** [NYC Taxi Trip Duration — Kaggle](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data)

Tập huấn luyện có nhãn bao gồm tọa độ điểm đón/trả khách, thời gian xuất phát, số hành khách và thời gian di chuyển thực tế. Các trường quan trọng:

| Trường dữ liệu | Vai trò |
| --- | --- |
| `pickup_latitude`, `pickup_longitude` | Vị trí xuất phát (Input) |
| `dropoff_latitude`, `dropoff_longitude` | Vị trí điểm đến (Input) |
| `pickup_datetime` | Thời gian xuất phát; dùng để trích xuất đặc trưng thời gian (Input) |
| `passenger_count`, `vendor_id` | Các đặc trưng đầu vào bổ sung |
| `trip_duration` | Nhãn cần dự đoán (Target), đơn vị **giây** |
| `dropoff_datetime` | **Không dùng làm Input** vì chỉ biết sau khi kết thúc chuyến đi |

**Lưu ý:** Dataset Kaggle này chỉ chứa tọa độ điểm đầu/cuối, **không có chuỗi GPS kèm timestamp của từng chuyến đi**. Vì vậy, chưa thể tái hiện trực tiếp kiến trúc DeepTTE nguyên bản (Geo-Conv + LSTM + Attention + Multi-task Learning) từ dataset này.

File `test.csv` của cuộc thi Kaggle không có nhãn `trip_duration`. Để đánh giá nội bộ, dự án chia file `train.csv` có nhãn thành ba tập Train/Validation/Test.

## 3. Phương pháp thực hiện

```text
Dữ liệu NYC Taxi gốc
         |
         v
Khám phá dữ liệu (EDA)
         |
         v
Làm sạch dữ liệu + Feature Engineering
         |
         v
Chia Train / Validation / Test theo thời gian
         |
         v
Random Forest Baseline -> Feed Forward Neural Network
         |
         v
Đánh giá + Phân tích sai số + So sánh mô hình
```

### 3.1. Xây dựng đặc trưng (Feature Engineering)

Những đặc trưng chuẩn bị cho mô hình baseline gồm:

- Kinh độ và vĩ độ của điểm xuất phát, điểm đến
- `pickup_hour`, `pickup_weekday`, `pickup_month` và `is_weekend`
- `haversine_km`: khoảng cách địa lý đường chim bay, **không phải** quãng đường thực tế của phương tiện
- `latitude_diff` và `longitude_diff`
- `passenger_count` và `vendor_id`

Chỉ dùng những thông tin có thể biết tại thời điểm đưa ra dự đoán. Đặc biệt, **không đưa `dropoff_datetime`, thời lượng chuyến đi thực tế hoặc các thông tin chỉ quan sát được sau khi kết thúc chuyến đi vào Input** để tránh **Data Leakage** (rò rỉ dữ liệu).

### 3.2. Chia tập dữ liệu

Dự án chia dữ liệu theo **thứ tự thời gian**, với tỷ lệ dự kiến:

| Tập dữ liệu | Tỷ lệ | Mục đích |
| --- | --- | --- |
| Train | 70% | Huấn luyện mô hình |
| Validation | 15% | Lựa chọn mô hình và điều chỉnh tham số |
| Test | 15% | Đánh giá cuối cùng |

Không sử dụng tập Test để lựa chọn hyperparameters.

## 4. Cấu trúc thư mục

```text
urban-traffic-eta/
├── data/
│   ├── raw/                   # CSV gốc tải từ Kaggle (lưu trên máy)
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/             # Dữ liệu sau tiền xử lý
│       ├── train_features.csv
│       ├── val_features.csv
│       └── test_features.csv
├── notebooks/                 # Notebook phân tích dữ liệu (nếu sử dụng)
├── src/
│   ├── 01_read_data.py        # Đọc và kiểm tra dữ liệu gốc
│   ├── 02_eda.py              # Thống kê chất lượng dữ liệu, vẽ biểu đồ
│   ├── 03_preprocess.py       # Làm sạch, tạo features, chia dữ liệu
│   └── 04_check_processed.py  # Kiểm tra dữ liệu đã xử lý
├── models/                    # Lưu mô hình sau huấn luyện
├── results/                   # Biểu đồ EDA và kết quả đánh giá
├── requirements.txt
└── README.md
```

> File huấn luyện Random Forest (`src/05_train_random_forest.py`) và các file mạng neural đang trong kế hoạch hoặc quá trình phát triển; chưa được liệt kê như những thành phần đã hoàn tất.

## 5. Hướng dẫn cài đặt và chạy dự án

### 5.1. Yêu cầu môi trường

- **Python 3.11 hoặc 3.12**

### 5.2. Tạo và kích hoạt môi trường ảo (Windows PowerShell)

Mở Terminal tại thư mục gốc của project, sau đó chạy:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu máy không nhận lệnh `py`, thay bằng `python -m venv .venv`.

Nếu chưa có file `requirements.txt` phù hợp, có thể cài các thư viện cơ bản:

```powershell
python -m pip install pandas numpy matplotlib scikit-learn jupyter ipykernel joblib
```

### 5.3. Đọc và tiền xử lý dữ liệu

Chạy các lệnh từ **thư mục gốc của dự án**:

```powershell
python src\01_read_data.py
python src\02_eda.py
python src\03_preprocess.py
python src\04_check_processed.py
```

Sau khi chạy:

- Dữ liệu đã xử lý được lưu tại `data/processed/`.
- Các biểu đồ EDA được lưu tại `results/eda/`.

## 6. Mô hình và đánh giá

| Mô hình | Vai trò | Trạng thái |
| --- | --- | --- |
| **Random Forest Regressor** | Baseline Machine Learning | Giai đoạn huấn luyện/đánh giá |
| **Feed Forward Neural Network (PyTorch)** | So sánh với mô hình Deep Learning cơ bản | Dự kiến triển khai |
| **LSTM / Mô hình lấy cảm hứng từ DeepTTE** | Mở rộng khi có dữ liệu GPS dạng chuỗi | Đang nghiên cứu; cần dataset trajectory phù hợp |

**Các chỉ số đánh giá:**

- **MAE (Mean Absolute Error):** Sai số tuyệt đối trung bình, tính bằng giây hoặc phút.
- **RMSE (Root Mean Squared Error):** Sai số căn bậc hai trung bình, nhạy hơn với các dự đoán sai lệch lớn.
- **MAPE (Mean Absolute Percentage Error):** Sai số phần trăm tuyệt đối trung bình; cần chú ý các chuyến đi rất ngắn.
- **RMSLE (Root Mean Squared Logarithmic Error):** Sai số trên thang logarithm, sử dụng với các giá trị dự đoán không âm.

Kết quả thực nghiệm sẽ được bổ sung sau khi hoàn thành huấn luyện và đánh giá. **README hiện chưa công bố số liệu độ chính xác của mô hình.**

## 7. Tài liệu nghiên cứu tham khảo

D. Wang, J. Zhang, W. Cao, J. Li, and Y. Zheng, **“When Will You Arrive? Estimating Travel Time Based on Deep Neural Networks,”** *Proceedings of the AAAI Conference on Artificial Intelligence*, 2018.

- **DOI:** https://doi.org/10.1609/aaai.v32i1.11877
- **Mã nguồn gốc:** https://github.com/UrbComp/DeepTTE

**DeepTTE hiện là công trình tham khảo khoa học**, chưa phải mô hình đã được tái hiện trong repository này.

## 8. Tiến độ dự án

- [x] Xác định bài toán và nghiên cứu bài báo DeepTTE
- [x] Lựa chọn và tải bộ dữ liệu NYC Taxi Trip Duration
- [x] Thiết lập Python và đọc dữ liệu bằng Pandas
- [ ] Thực hiện EDA ban đầu và tạo các biểu đồ phân tích
- [ ] Tiền xử lý, tạo đặc trưng và chia dữ liệu Train/Validation/Test
- [ ] Hoàn thành và kiểm chứng mô hình Random Forest
- [ ] Huấn luyện Feed Forward Neural Network bằng PyTorch
- [ ] So sánh các mô hình và phân tích sai số
- [ ] Hoàn thiện báo cáo và chương trình demo