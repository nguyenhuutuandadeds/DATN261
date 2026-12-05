# Hướng dẫn chạy SCAFFOLD + CNFGNN và STGCN (GCN + GRU)

Tài liệu này hướng dẫn cài đặt môi trường, chuẩn bị dữ liệu và chạy huấn luyện, đánh giá, dự báo cho hai mô hình dự báo lưu lượng giao thông ngắn hạn (hệ quy chiếu `3:1`, bước thời gian `5` phút, tỉ lệ chia tập dữ liệu `80/20` theo ngày):

1. **`SCAFFOLD_CNFGNN`**: Học liên kết (Federated Learning) kết hợp thuật toán **SCAFFOLD** và **CNFGNN** (On-node Encoder-Decoder `GRU`/`LSTM` + Server-side 2-layer Graph Network).
2. **`STGCN_GRU_GCN`**: Mô hình tập trung (Centralized) **STGCN** gồm 2 lớp GCN + GRU thuần (many-to-one).

---

## 1. Yêu cầu môi trường & Dữ liệu

### 1.1. Kích hoạt môi trường ảo & Cài đặt thư viện

Từ thư mục gốc `DATN261/`:

**Windows PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows CMD:**
```cmd
.\.venv\Scripts\activate.bat
pip install -r requirements.txt
```

*(Nếu chưa có `.venv`, tạo mới bằng `python -m venv .venv` trước khi kích hoạt và cài đặt `requirements.txt`.)*

### 1.2. Dữ liệu đầu vào

Cả hai thư mục đều đọc dữ liệu JSON từ thư mục `data/` ở gốc dự án (`DATN261/data/`), đặt tên theo hậu tố khung giờ:
- `*_S.json` (`sang`): Buổi sáng (`6:30–7:30`)
- `*_T.json` (`trua`): Buổi trưa (`12:00–13:00`)
- `*_C.json` (`chieu`): Buổi chiều (`17:00–18:00`)

---

## 2. Hướng dẫn chạy `SCAFFOLD_CNFGNN`

Di chuyển vào thư mục `SCAFFOLD_CNFGNN`:

```powershell
cd SCAFFOLD_CNFGNN
```

### 2.1. Huấn luyện & Đánh giá (`run_pipeline.py`)

Nếu model đã được lưu trong `saved_models/`, pipeline sẽ tự động nạp lại để đánh giá (trừ khi truyền `--force-retrain`).

```powershell
# Chạy đầy đủ (GRU + LSTM trên cả 3 khung giờ: sang, trua, chieu)
python run_pipeline.py

# Chỉ chạy một hoặc nhiều khung giờ cụ thể
python run_pipeline.py --session sang
python run_pipeline.py --session sang chieu

# Chỉ chạy một backbone cụ thể (gru hoặc lstm)
python run_pipeline.py --method gru
python run_pipeline.py --session sang --method lstm

# Chế độ nhanh để kiểm thử (LOCAL_EPOCHS=5, FL_ROUNDS=3, FL_LOCAL_EPOCHS=2, FL_SERVER_ROUNDS=2)
# Model khi chạy --quick sẽ lưu riêng ở saved_models_quick/
python run_pipeline.py --quick

# Huấn luyện lại từ đầu và ghi đè model đã lưu
python run_pipeline.py --force-retrain

# Tắt log chi tiết từng node
python run_pipeline.py --no-verbose
```

*(Có thể chạy `python compare_all.py` để chạy toàn bộ `GRU` + `LSTM` cho cả 3 khung giờ tương đương `python run_pipeline.py`.)*

### 2.2. Dự báo (`predict.py`)

Dự báo tốc độ giao thông ở các mốc thời gian tương lai (mặc định `5 15 30 60` phút) và phân loại mức độ ùn tắc:

```powershell
# Dự báo mặc định (backbone gru, cả 3 khung giờ, các mốc 5 15 30 60 phút)
python predict.py

# Chọn khung giờ, backbone và các mốc thời gian tùy chỉnh (trong khoảng (0, 60] phút)
python predict.py --session sang --method gru --horizon 5 15 30
python predict.py --session trua chieu --method lstm --horizon 15 60

# Bỏ qua model đã lưu, train lại trước khi dự báo
python predict.py --force-retrain

# Giảm log đầu ra
python predict.py --quiet
```

### 2.3. Vẽ lại biểu đồ Loss từ kết quả đã chạy (`plot_loss.py`)

```powershell
# Vẽ lại biểu đồ từ các file fl_rounds.csv có trong output/
python plot_loss.py

# Chỉ định khung giờ hoặc phương pháp
python plot_loss.py --session sang --method gru
```

### 2.4. Kết quả đầu ra (`SCAFFOLD_CNFGNN/output/`)

- `output/comparison_all_scaffold_cnfgnn_byday.csv`: Bảng tổng hợp MAE, RMSE, MAPE (Trước FL và Sau FL) cho tất cả khung giờ & phương pháp.
- `output/loss_fl_rounds_all_scaffold_cnfgnn_byday.png`: Biểu đồ tổng hợp loss theo vòng FL.
- `output/<session>/traffic_data.csv`: Dữ liệu bản ghi đã trích xuất theo khung giờ.
- `output/<session>/<method>_scaffold_cnfgnn_byday/`:
  - `local_results.csv`, `fl_results.csv`, `fl_rounds.csv`
  - `loss_fl_rounds.png`, `summary.json`
- `output/predictions/prediction_<session>.csv` và `prediction_all_sessions.csv`: Kết quả dự báo chi tiết theo từng đoạn đường.

---

## 3. Hướng dẫn chạy `STGCN_GRU_GCN`

Di chuyển vào thư mục `STGCN_GRU_GCN`:

```powershell
cd STGCN_GRU_GCN
```

### 3.1. Huấn luyện & Đánh giá (`run_pipeline.py`)

```powershell
# Chạy đầy đủ cả 3 khung giờ (sang, trua, chieu)
python run_pipeline.py

# Chỉ chạy một hoặc nhiều khung giờ cụ thể
python run_pipeline.py --session sang
python run_pipeline.py --session sang trua

# Chỉ định phương pháp (mặc định là stgcn)
python run_pipeline.py --method stgcn

# Chế độ nhanh để kiểm thử (EPOCHS=15, model lưu riêng ở saved_models_quick/)
python run_pipeline.py --quick

# Huấn luyện lại từ đầu và ghi đè model đã lưu
python run_pipeline.py --force-retrain

# Tắt log chi tiết
python run_pipeline.py --no-verbose
```

*(Có thể chạy `python compare_all.py` để chạy toàn bộ 3 khung giờ tương đương `python run_pipeline.py`.)*

### 3.2. Dự báo (`predict.py`)

```powershell
# Dự báo mặc định (cả 3 khung giờ, các mốc 5 15 30 60 phút)
python predict.py

# Chọn khung giờ và các mốc thời gian tùy chỉnh (trong khoảng (0, 60] phút)
python predict.py --session sang --horizon 5 15 30
python predict.py --session chieu --horizon 15 60

# Bỏ qua model đã lưu, train lại trước khi dự báo
python predict.py --force-retrain

# Giảm log đầu ra
python predict.py --quiet
```

### 3.3. Kết quả đầu ra (`STGCN_GRU_GCN/output/`)

- `output/comparison_all_stgcn_byday.csv`: Bảng tổng hợp MAE, RMSE, MAPE cho các khung giờ.
- `output/<session>/traffic_data.csv`: Dữ liệu bản ghi đã trích xuất theo khung giờ.
- `output/<session>/stgcn_byday/`:
  - `test_results.csv`, `train_history.csv`, `summary.json`
- `output/predictions/prediction_<session>.csv` và `prediction_all_sessions.csv`: Kết quả dự báo chi tiết theo từng đoạn đường.

---

## 4. Cấu hình tham số

Các siêu tham số (số epochs, số vòng FL, learning rate, batch size, kích thước ẩn, ngưỡng ma trận kề, v.v.) có thể chỉnh sửa trực tiếp trong:
- [SCAFFOLD_CNFGNN/config.py](SCAFFOLD_CNFGNN/config.py)
- [STGCN_GRU_GCN/config.py](STGCN_GRU_GCN/config.py)
