# UrbanTTE — Ước lượng thời gian di chuyển

## Giới thiệu

UrbanTTE là đồ án ứng dụng học máy và học sâu để ước lượng thời gian di chuyển của chuyến taxi. Dự án gồm các mô hình cơ sở trên dữ liệu NYC Taxi và mô hình DeepTTE-inspired sử dụng chuỗi GPS của các hành trình tại Porto.

Demo hiện hỗ trợ **Porto, Bồ Đào Nha**. Người dùng nhập điểm đi và điểm đến để xem thời gian di chuyển dự đoán, chiều dài tuyến và bản đồ. Thời điểm hiện tại theo giờ Porto được ứng dụng lấy tự động làm đầu vào cho mô hình.

## Cài đặt

Môi trường đã kiểm thử là **Windows với Python 3.12.9**. Danh sách thư viện và phiên bản dùng cho demo nằm trong [requirements-demo.txt](requirements-demo.txt). Các thư viện phục vụ nghiên cứu và phân tích dữ liệu được liệt kê trong [requirements.txt](requirements.txt).

Mở PowerShell tại thư mục chứa `README.md`, tạo môi trường ảo và cài thư viện:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Đặt ba tệp mô hình đã huấn luyện vào các đường dẫn sau:

```text
models/porto/deeptte/full/model.pth
models/porto/deeptte/full/scaler.joblib
models/porto/deeptte/full/metadata.json
```

Trọng số và bộ chuẩn hóa (`scaler`) cần được bổ sung riêng vì không được lưu trong Git. Bộ chuẩn hóa của demo sử dụng scikit-learn **1.9.1**; nên cài đúng phiên bản trong `requirements-demo.txt`.

Demo không yêu cầu dataset trên máy, nhưng cần Internet để tìm địa chỉ, lấy tuyến đường và tải nền bản đồ. Việc cài mới toàn bộ thư viện trên một máy trống chưa được kiểm thử.

## Cách chạy

Kiểm tra môi trường, sau đó khởi động API FastAPI và giao diện Streamlit:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\check_demo.py
.\.venv\Scripts\python.exe -X utf8 scripts\demo.py start
```

- Giao diện: [http://127.0.0.1:8502](http://127.0.0.1:8502/)
- Tài liệu API: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Trên giao diện, chọn điểm đi và điểm đến từ danh sách Porto có sẵn; gõ để lọc danh sách hoặc nhập địa chỉ khác rồi nhấn Enter. Bạn cũng có thể nhập tọa độ theo thứ tự **vĩ độ, kinh độ** (`latitude, longitude`). Sau đó bấm **Tìm đường và dự đoán ETA**. Danh sách gợi ý được chuẩn bị sẵn, chưa tìm kiếm địa điểm trực tiếp khi gõ.

Địa chỉ từ tối đa 20 cặp điểm đi–điểm đến đã dự đoán thành công được giữ trong danh sách gợi ý của hai ô nhập. Chọn lại địa chỉ rồi bấm dự đoán để tính theo thời điểm hiện tại. Lịch sử chỉ nằm trong phiên Streamlit, không lưu qua lần mở lại ứng dụng.

Có thể dùng cặp địa chỉ sau:

| Ô nhập | Nội dung |
| --- | --- |
| Điểm xuất phát | `Rua do Campo Alegre 1191, Porto, Portugal` |
| Điểm đến | `Alameda Basílio Teles 51, Porto, Portugal` |

Kết quả gồm thời gian di chuyển do DeepTTE dự đoán, chiều dài tuyến và bản đồ. Thời điểm tính được cập nhật mỗi lần bấm dự đoán; người dùng không cần chọn ngày hoặc giờ khởi hành.

Kiểm tra trạng thái hoặc dừng các dịch vụ đã khởi động bằng script:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\demo.py status
.\.venv\Scripts\python.exe -X utf8 scripts\demo.py stop
```

## Cấu trúc dự án

```text
src/
  api/          FastAPI và truy cập dữ liệu kiểm chứng
  demo/         Giao diện Streamlit, cấu hình và công cụ kiểm tra
  porto/        Xử lý GPS và các mô hình trên dữ liệu Porto
  nyc/          Các mô hình cơ sở NYC và phân tích sai số
  analysis/     Tạo biểu đồ từ kết quả đã lưu
scripts/        Chạy dịch vụ, kiểm tra môi trường và đánh giá
tests/          Kiểm thử tự động
models/         Trọng số, bộ chuẩn hóa và thông tin mô hình
data/           Dữ liệu và bộ nhớ đệm cục bộ
results/        Số liệu, biểu đồ và báo cáo thực nghiệm
dist/           Các tệp sinh ra cục bộ
```

Tên file Python không có tiền tố số thứ tự. Khi chạy file có dấu cách trong tên, đặt đường dẫn trong dấu nháy, ví dụ `python "src/nyc/read data.py"`.

| File chính | Vai trò |
| --- | --- |
| [src/api/main.py](src/api/main.py) | API tìm địa chỉ và dự đoán |
| [src/demo/app_api.py](src/demo/app_api.py) | Giao diện chính |
| [src/demo/settings.py](src/demo/settings.py) | Cấu hình dịch vụ và đường dẫn |
| [train deeptte.py](<src/porto/train deeptte.py>) | Kiến trúc và mã huấn luyện DeepTTE-inspired |
| [inference.py](src/porto/inference.py) | Suy luận theo quy tắc đã chốt |
| [evaluate_final_test.py](scripts/evaluate_final_test.py) | Đánh giá các mô hình đã lưu trên tập Test |

## Kết quả

Dữ liệu Porto sau xử lý được chia theo thời gian thành **1.079.454 chuyến huấn luyện (Train)**, **229.784 chuyến xác thực (Validation)** và **229.849 chuyến kiểm thử (Test)**.

Bảng dưới trình bày kết quả đánh giá trên toàn bộ tập Test theo quy tắc suy luận **`length_grouped_unpadded_v1`**. Các chuỗi có cùng độ dài được xử lý trong cùng lô, không thêm điểm đệm ngoài độ dài thực. Trọng số mô hình được giữ nguyên trong lượt đánh giá này.

| Mô hình | MAE (giây) | RMSE (giây) | MAPE (%) | RMSLE |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 161,175 | 329,068 | 22,872 | 0,288147 |
| ANN | 161,512 | 351,835 | 20,869 | 0,290653 |
| LSTM | 134,949 | 285,852 | 17,553 | 0,253201 |
| Geo-Conv + LSTM | 133,896 | 264,401 | 17,484 | 0,250271 |
| DeepTTE-inspired | 123,869 | 244,878 | 16,978 | 0,235301 |
| Ablation base | 133,932 | 264,409 | 17,401 | 0,251880 |
| Ablation attention_only | 127,347 | 256,949 | 16,998 | 0,240116 |
| Ablation local_only | 128,129 | 252,551 | 16,918 | 0,243367 |
| Ablation full | 123,869 | 244,878 | 16,978 | 0,235301 |

DeepTTE-inspired có MAE thấp hơn Random Forest khoảng **23,15%** trong cùng thiết lập đánh giá. DeepTTE-inspired và biến thể `full` có MAE, RMSE và RMSLE thấp nhất trong chín cấu hình; `local_only` có MAPE thấp nhất.

![Kết quả đánh giá trên tập Test](results/report/porto_canonical_test_metrics.png)

Bản nghiệm thu hiện tại đạt **9/9 nhóm kiểm tra**, gồm **135/135 kiểm thử tự động**, **22/22 kiểm tra môi trường** và **7/7 kiểm tra giao diện bằng phản hồi API phát lại**. Chạy bộ kiểm thử với dữ liệu giả nhỏ bằng lệnh:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

- [Báo cáo nghiên cứu](results/report/experiment_summary.md)
- [Kết quả Final Test chi tiết](results/porto/final_test/length_grouped_unpadded_v1/test_comparison.csv)
- [Báo cáo nghiệm thu](results/porto/demo/acceptance_20261205_no_prefix.json)

Kết quả NYC được lưu riêng trong `results/nyc/` và báo cáo nghiên cứu. Hai bộ dữ liệu có phân phối và đặc trưng khác nhau, nên không dùng MAE để so sánh trực tiếp chất lượng mô hình giữa NYC và Porto.

## Giới hạn của mô hình

- Thực nghiệm sử dụng **toàn bộ GPS của hành trình lịch sử đã hoàn thành** (`offline_known_route`). Kết quả trên tập Test chưa xác nhận độ chính xác của demo khi dự đoán trước khởi hành.
- Nhãn thời gian Porto được suy ra từ chu kỳ ghi GPS 15 giây. Đây là giới hạn đo lường cần lưu ý khi diễn giải kết quả.
- MAE là sai lệch trung bình trên tập dữ liệu, không phải biên sai số cho từng chuyến. MAPE không phải tỷ lệ dự đoán đúng. So sánh mô hình chưa có kiểm định ý nghĩa thống kê từ nhiều lần huấn luyện.
- Mô hình được huấn luyện bằng dữ liệu taxi Porto. Chưa kiểm chứng khả năng áp dụng tại Việt Nam hoặc cho phương tiện khác; đầu vào hiện chưa có thông tin giao thông và thời tiết trực tiếp.
- Dự đoán có thể thay đổi theo thời điểm tính và tuyến do dịch vụ định tuyến trả về. Khả năng tìm địa chỉ và hiển thị bản đồ còn phụ thuộc dịch vụ bên ngoài.
- DeepTTE-inspired chưa phải bản tái hiện đầy đủ mô hình DeepTTE nguyên bản.
