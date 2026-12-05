# Porto Taxi – Final Test với chính sách suy luận đã khóa

Policy: `length_grouped_unpadded_v1`; CPU threads: 1; sequence batch: 128.

Train: 1,079,454; Validation: 229,784; Test: 229,849.

Không huấn luyện lại, thay trọng số, điều chỉnh policy hoặc chọn mô hình theo Test. Đầu vào là GPS hành trình đã hoàn thành (offline known-route), không phải kiểm chứng ETA trước khởi hành.

| Model | MAE (s) | RMSE (s) | MAPE (%) | RMSLE |
|---|---:|---:|---:|---:|
| Random Forest | 161.174719 | 329.067647 | 22.871710 | 0.288147 |
| ANN | 161.512333 | 351.834582 | 20.869371 | 0.290653 |
| LSTM | 134.948708 | 285.852198 | 17.552624 | 0.253201 |
| Geo-Conv + LSTM | 133.896217 | 264.400790 | 17.483984 | 0.250271 |
| DeepTTE-inspired | 123.869077 | 244.878256 | 16.977850 | 0.235301 |
| Ablation base | 133.932340 | 264.409332 | 17.400867 | 0.251880 |
| Ablation attention_only | 127.347061 | 256.948971 | 16.998211 | 0.240116 |
| Ablation local_only | 128.128572 | 252.550699 | 16.918089 | 0.243367 |
| Ablation full | 123.869077 | 244.878256 | 16.977850 | 0.235301 |

Validation canonical đã được khóa trước khi đọc Test (chỉ DeepTTE-inspired):
MAE 123.122429s; RMSE 243.016865s; MAPE 17.244564%; RMSLE 0.233012.

Validation cũ của các mô hình khác không được ghép vào bảng như cùng chính sách. Bảng Test dynamic-padding cũ được giữ nguyên và chỉ dùng làm đối chiếu mô tả trong JSON.

Nhãn thời gian dựa trên khoảng ghi GPS 15 giây; kết quả không được chuyển thành cam kết độ chính xác thời gian thực.

Đã đối chiếu chính xác từng sequence của 229,849 chuyến với `trajectory_json`, dùng phép biến đổi float32 có mã nguồn khớp bản Validation đã khóa. Không tạo lại cache. Checkpoint/scaler, mã nguồn đã khóa, dữ liệu Test và báo cáo legacy đều khớp mã băm trước/sau.

Hai scaler ablation `local_only`/`full` lưu bằng scikit-learn 1.9.0, môi trường chạy 1.9.1. Trước khi đọc Test, toàn bộ trạng thái chuẩn hóa, dtype, shape và flags được đối chiếu bằng phép bằng tuyệt đối với scaler DeepTTE 1.9.1 đã khóa. Hai mô hình dùng scaler tham chiếu có trạng thái giống hệt cho phép chuẩn hóa float32; không fit, sửa hoặc lưu đè scaler gốc. Cảnh báo phiên bản và mã băm được lưu đầy đủ trong `test_summary.json`.
