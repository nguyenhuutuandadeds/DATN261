# DATN261 — Dự báo lưu lượng giao thông ngắn hạn (Federated Learning & GNN)

Tài liệu này hướng dẫn người dùng mới cài đặt môi trường, chuẩn bị dữ liệu, kiểm tra hệ thống và chạy thử từng thuật toán có trong mã nguồn dự án.

Tất cả các thuật toán đều giải bài toán dự báo lưu lượng/tốc độ giao thông ngắn hạn với hệ quy chiếu `3:1` (3 bước đầu vào → dự báo 1 bước tiếp theo, bước thời gian `5` phút, chia tập train/test `80/20` theo từng ngày).

---

## 1. Tổng quan các thuật toán trong dự án

| Thư mục | Thuật toán / Kiến trúc | Backbone hỗ trợ (`--method`) | Thư mục đọc dữ liệu (`DATA_DIR`) | Script vẽ loss / API |
| :--- | :--- | :--- | :--- | :--- |
| `3trainFedAvg` | Node-Agent FL — **FedAvg** | `gru`, `lstm`, `bilstm` | `3trainFedAvg/data/` *(xem lưu ý mục 3)* | `api.py` |
| `3trainFedProx` | Node-Agent FL — **FedProx** | `gru`, `lstm`, `bilstm` | `3trainFedProx/data/` *(xem lưu ý mục 3)* | `api.py` |
| `3trainScaf` | Node-Agent FL — **SCAFFOLD** | `gru`, `lstm`, `bilstm` | `DATN261/data/` | `api.py` |
| `CNFGNN` | **CNFGNN thuần** (FedAvg + Server 2-layer GN) | `gru`, `lstm` | `DATN261/data/` | `plot_loss.py` |
| `SCAFFOLD_CNFGNN` | **SCAFFOLD + CNFGNN** (Encoder-Decoder + Server 2-layer GN) | `gru`, `lstm` | `DATN261/data/` | `plot_loss.py` |
| `SCAFFOLD_CNFGNN_ATTN_GCN` | **SCAFFOLD + CNFGNN (Server Multi-Head Attention + 1-layer GCN)** | `gru`, `lstm` *(có `--dropout`)* | `DATN261/data/` | `plot_loss.py` |
| `STGCN_GRU_GCN` | **STGCN tập trung** (2-layer GCN + GRU) | `stgcn` | `DATN261/data/` | — |

---

## 2. Cài đặt môi trường & Kiểm tra nhanh

Yêu cầu: **Python >= 3.10**.

### 2.1. Tạo và kích hoạt môi trường ảo

Từ thư mục gốc `DATN261/`:

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows CMD:**
```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý về GPU (NVIDIA CUDA):** Mặc định `pip install -r requirements.txt` có thể cài bản PyTorch CPU. Nếu máy có GPU NVIDIA, hãy cài PyTorch đúng phiên bản CUDA tại [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) (ví dụ CUDA 12.8):
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cu128
> ```

### 2.2. Kiểm tra môi trường trước khi chạy

Chạy lệnh sau tại thư mục gốc `DATN261/` để xác nhận các thư viện đã sẵn sàng:

```powershell
python -c "import torch, numpy, pandas, matplotlib; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('NumPy:', numpy.__version__, '| Pandas:', pandas.__version__)"
```

Nếu không có lỗi và hiện phiên bản `PyTorch`, `NumPy`, `Pandas` thì môi trường đã sẵn sàng.

---

## 3. Chuẩn bị dữ liệu đầu vào

Đặt các file dữ liệu JSON vào thư mục `data/` ở gốc dự án (`DATN261/data/`). Các file được phân loại tự động theo hậu tố khung giờ:
- `*_S.json` (`sang`): Buổi sáng (`6:30–7:30`)
- `*_T.json` (`trua`): Buổi trưa (`12:00–13:00`)
- `*_C.json` (`chieu`): Buổi chiều (`17:00–18:00`)

> **Lưu ý quan trọng cho `3trainFedAvg` và `3trainFedProx`:**
> Trong [3trainFedAvg/config.py](3trainFedAvg/config.py) và [3trainFedProx/config.py](3trainFedProx/config.py), biến `DATA_DIR` hiện đang trỏ tới `data/` nằm **bên trong thư mục con** (`3trainFedAvg/data/` và `3trainFedProx/data/`). Trước khi chạy 2 thuật toán này, hãy chọn **1 trong 2 cách**:
> 1. Copy thư mục `DATN261/data/` vào bên trong `3trainFedAvg/` và `3trainFedProx/`, **hoặc**
> 2. Sửa `DATA_DIR` trong `config.py` của 2 thư mục đó thành `os.path.join(os.path.dirname(BASE_DIR), "data")` giống các thuật toán còn lại.

---

## 4. Kiểm tra & Chạy thử nhanh (Quick Test)

Mọi thuật toán đều có hàm `check_environment()` tự kiểm tra PyTorch, NumPy và số lượng file JSON đầu vào khi bắt đầu, đồng thời hỗ trợ cờ `--quick` để chạy thử nhanh (giảm số epochs và số vòng FL). Model sinh ra khi chạy `--quick` sẽ được lưu riêng ở `saved_models_quick/` để không ghi đè model chính.

Ví dụ chạy thử nhanh trên 1 khung giờ buổi sáng (`sang`) cho bất kỳ thuật toán nào:

```powershell
cd SCAFFOLD_CNFGNN
python run_pipeline.py --session sang --method gru --quick
```

Nếu chạy thành công, terminal sẽ in bảng kết quả `MAE`, `RMSE`, `MAPE` và lưu kết quả vào thư mục `output/` tương ứng.

---

## 5. Hướng dẫn chạy chi tiết từng thuật toán

> **Cơ chế nạp model tự động:** Nếu thư mục `saved_models/` đã có trọng số hợp lệ, `run_pipeline.py` và `predict.py` sẽ tự động nạp lại để đánh giá/dự báo. Muốn huấn luyện lại từ đầu và ghi đè model cũ, hãy thêm cờ `--force-retrain`.

---

### 5.1. Nhóm Node-Agent FL cơ bản (`3trainFedAvg`, `3trainFedProx`, `3trainScaf`)

Ba thư mục này có cùng cấu trúc lệnh CLI (hỗ trợ 3 backbone: `gru`, `lstm`, `bilstm`). Thay `<folder>` bằng `3trainFedAvg`, `3trainFedProx` hoặc `3trainScaf`:

```powershell
cd <folder>
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ (GRU + LSTM + BiLSTM trên cả 3 khung giờ: sang, trua, chieu)
python run_pipeline.py

# Chạy thử nhanh 1 khung giờ và 1 backbone
python run_pipeline.py --session sang --method gru --quick

# Chỉ chạy một hoặc nhiều phương pháp cụ thể
python run_pipeline.py --method gru lstm
python run_pipeline.py --session sang chieu --method bilstm

# Huấn luyện lại từ đầu (bỏ qua model đã lưu)
python run_pipeline.py --force-retrain

# Tắt log chi tiết từng node
python run_pipeline.py --no-verbose
```
*(Có thể chạy `python compare_all.py` để chạy toàn bộ các phương pháp trên cả 3 khung giờ.)*

**Dự báo (`predict.py`):**
```powershell
# Dự báo mặc định (cả 3 khung giờ, các mốc 5 15 30 60 phút)
python predict.py

# Chọn khung giờ và các mốc thời gian tùy chỉnh trong khoảng (0, 60] phút
python predict.py --session sang --horizon 5 15 30
python predict.py --session trua --horizon 7 25 --quiet

# Train lại trước khi dự báo
python predict.py --force-retrain
```

**Chạy REST API dự báo (`api.py`, tùy chọn):**
```powershell
# Đảm bảo đã cài fastapi & uvicorn (có sẵn trong requirements.txt)
# Lưu ý: api.py mặc định mount thư mục static/ nếu có giao diện frontend
uvicorn api:app --reload --port 8000
```
Endpoint chính: `GET /predict?horizon=15`, `GET /predict/status`, `POST /predict/reset`.

---

### 5.2. `CNFGNN` (CNFGNN thuần — FedAvg)

```powershell
cd CNFGNN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ (GRU + LSTM × 3 khung giờ)
python run_pipeline.py

# Chạy thử nhanh
python run_pipeline.py --session sang --method gru --quick

# Chọn khung giờ / backbone cụ thể
python run_pipeline.py --session sang chieu --method lstm

# Train lại từ đầu / tắt log chi tiết
python run_pipeline.py --force-retrain --no-verbose
```

**Dự báo (`predict.py`):**
```powershell
python predict.py
python predict.py --session sang --method gru --horizon 5 15 30
python predict.py --session trua chieu --method lstm --horizon 15 60 --quiet
```

**Vẽ lại biểu đồ Loss (`plot_loss.py`):**
```powershell
python plot_loss.py
python plot_loss.py --session sang --method gru
```

---

### 5.3. `SCAFFOLD_CNFGNN`

```powershell
cd SCAFFOLD_CNFGNN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ (GRU + LSTM × 3 khung giờ)
python run_pipeline.py

# Chạy thử nhanh (LOCAL_EPOCHS=5, FL_ROUNDS=3, FL_LOCAL_EPOCHS=2, FL_SERVER_ROUNDS=2)
python run_pipeline.py --session sang --method gru --quick

# Chọn khung giờ hoặc backbone cụ thể
python run_pipeline.py --session sang chieu
python run_pipeline.py --method lstm

# Train lại từ đầu và ghi đè model đã lưu
python run_pipeline.py --force-retrain
```

**Dự báo (`predict.py`) & Vẽ biểu đồ Loss (`plot_loss.py`):**
```powershell
python predict.py
python predict.py --session sang --method gru --horizon 5 15 30
python predict.py --session trua chieu --method lstm --horizon 15 60 --quiet

python plot_loss.py
python plot_loss.py --session sang --method gru
```

---

### 5.4. `SCAFFOLD_CNFGNN_ATTN_GCN`

Tương tự `SCAFFOLD_CNFGNN`, bổ sung thêm tham số `--dropout` cho `ServerAttnGCN` (mặc định `0.1`; truyền `0.0` để chạy bản không dropout và tự động lưu riêng với hậu tố `_nodrop`).

```powershell
cd SCAFFOLD_CNFGNN_ATTN_GCN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ với dropout mặc định (0.1)
python run_pipeline.py

# Chạy bản không dropout (lưu kết quả riêng với hậu tố _nodrop)
python run_pipeline.py --dropout 0.0

# Chạy thử nhanh
python run_pipeline.py --session sang --method gru --quick

# Train lại từ đầu
python run_pipeline.py --force-retrain --no-verbose
```

**Dự báo (`predict.py`) & Vẽ biểu đồ Loss (`plot_loss.py`):**
```powershell
python predict.py
python predict.py --session sang --method gru --horizon 5 15 30
python predict.py --dropout 0.0 --session sang --method gru

python plot_loss.py
python plot_loss.py --dropout 0.0 --session sang --method gru
```

---

### 5.5. `STGCN_GRU_GCN` (Mô hình tập trung)

```powershell
cd STGCN_GRU_GCN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ cả 3 khung giờ (sang, trua, chieu)
python run_pipeline.py

# Chạy thử nhanh (EPOCHS=15, lưu tại saved_models_quick/)
python run_pipeline.py --session sang --quick

# Chọn khung giờ cụ thể hoặc train lại từ đầu
python run_pipeline.py --session sang trua --force-retrain
```

**Dự báo (`predict.py`):**
```powershell
python predict.py
python predict.py --session sang --horizon 5 15 30
python predict.py --session chieu --horizon 15 60 --quiet
```

---

## 6. Cấu trúc kết quả đầu ra

Mỗi thư mục thuật toán sau khi chạy sẽ tự tạo 2 thư mục cục bộ (được bỏ qua trong `.gitignore`):

- `output/`:
  - `comparison_all_<algo>_byday.csv`: Bảng tổng hợp `MAE`, `RMSE`, `MAPE` (trước và sau FL đối với các mô hình FL) trên các khung giờ và phương pháp.
  - `loss_fl_rounds_all_<algo>_byday.png`: Biểu đồ tổng hợp loss theo vòng FL *(ở các thuật toán có `plot_loss.py`)*.
  - `<session>/traffic_data.csv`: Dữ liệu bản ghi đã trích xuất theo khung giờ.
  - `<session>/<method>_<algo>_byday/`: Chứa `local_results.csv`, `fl_results.csv`, `fl_rounds.csv` (hoặc `test_results.csv`, `train_history.csv` với STGCN), `summary.json` và biểu đồ `loss_fl_rounds.png`.
  - `predictions/`: Chứa `prediction_<session>.csv` và `prediction_all_sessions*.csv` khi chạy `predict.py`.
- `saved_models/` (và `saved_models_quick/` khi dùng `--quick`):
  - Lưu trọng số mô hình đã huấn luyện và metadata để tái sử dụng khi đánh giá hoặc dự báo.

---

## 7. Tùy chỉnh siêu tham số

Các siêu tham số (số epochs, số vòng FL, learning rate, batch size, kích thước ẩn, dropout, ngưỡng ma trận kề, v.v.) có thể chỉnh sửa trực tiếp trong file `config.py` của từng thư mục:

- [3trainFedAvg/config.py](3trainFedAvg/config.py)
- [3trainFedProx/config.py](3trainFedProx/config.py)
- [3trainScaf/config.py](3trainScaf/config.py)
- [CNFGNN/config.py](CNFGNN/config.py)
- [SCAFFOLD_CNFGNN/config.py](SCAFFOLD_CNFGNN/config.py)
- [SCAFFOLD_CNFGNN_ATTN_GCN/config.py](SCAFFOLD_CNFGNN_ATTN_GCN/config.py)
- [STGCN_GRU_GCN/config.py](STGCN_GRU_GCN/config.py)
