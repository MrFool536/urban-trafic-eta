import pandas as pd
from pathlib import Path

# 1. Xác định đường dẫn dataset
data_path = Path("data/raw/train.csv")

if not data_path.exists():
    raise FileNotFoundError(f"Không tìm thấy: {data_path}")

# 2. Đọc thử 10.000 dòng đầu tiên
df = pd.read_csv(data_path, nrows=10000)

# 3. Kiểm tra kích thước dữ liệu
print("Kích thước dữ liệu:", df.shape)

# 4. Xem 5 dòng đầu tiên
print("\n5 dòng dữ liệu đầu tiên:")
print(df.head())

# 5. Liệt kê tên các cột
print("\nDanh sách cột:")
print(df.columns.tolist())

# 6. Kiểm tra kiểu dữ liệu
print("\nKiểu dữ liệu:")
print(df.dtypes)

# 7. Kiểm tra giá trị bị thiếu
print("\nSố giá trị thiếu:")
print(df.isnull().sum())
