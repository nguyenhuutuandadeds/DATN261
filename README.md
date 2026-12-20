# Dự báo lưu lượng giao thông ngắn hạn — Federated Learning & GNN

Tài liệu này là hướng dẫn toàn diện để cài đặt môi trường, chuẩn bị dữ liệu, kiểm tra hệ thống, chạy thử từng thuật toán, đánh giá đa seed và tùy chỉnh siêu tham số cho toàn bộ mã nguồn trong dự án.

> **Lưu ý về tên thư mục gốc:** Toàn bộ đường dẫn trong mã nguồn đều được tính động từ vị trí file (`__file__`). Bạn có thể **đặt tên hoặc đổi tên thư mục gốc tùy ý** (trong tài liệu này gọi là `<thu-muc-du-an>` — chính là thư mục chứa `README.md`, `requirements.txt` và `run_multiseed_eval.py`) mà **không ảnh hưởng** tới việc cài đặt hay chạy chương trình.

Tất cả các thuật toán đều giải bài toán dự báo tốc độ/lưu lượng giao thông ngắn hạn từ dữ liệu TomTom với hệ quy chiếu đồng bộ:
- Cửa sổ trượt **`3:1`** theo từng ngày (3 bước đầu vào → dự báo 1 bước tiếp theo)
- Khoảng cách giữa 2 snapshot liên tiếp: **`5` phút**
- Tỷ lệ chia tập huấn luyện / kiểm thử (train / test): **`80/20`** theo từng ngày
- Thước đo đánh giá: **`MAE` (km/h)**, **`RMSE` (km/h)**, **`MAPE` (%)**

---

## Mục lục

1. [Tổng quan các thuật toán](#1-tổng-quan-các-thuật-toán)
2. [Cấu trúc thư mục dự án](#2-cấu-trúc-thư-mục-dự-án)
3. [Yêu cầu hệ thống & Cài đặt môi trường](#3-yêu-cầu-hệ-thống--cài-đặt-môi-trường)
4. [Chuẩn bị dữ liệu đầu vào](#4-chuẩn-bị-dữ-liệu-đầu-vào)
5. [Kiểm tra nhanh & Chạy thử (`--quick`)](#5-kiểm-tra-nhanh--chạy-thử---quick)
6. [Hướng dẫn chạy chi tiết từng thuật toán](#6-hướng-dẫn-chạy-chi-tiết-từng-thuật-toán)
7. [Đánh giá đa seed toàn bộ 7 thuật toán](#7-đánh-giá-đa-seed-toàn-bộ-7-thuật-toán)
8. [Cấu trúc kết quả đầu ra](#8-cấu-trúc-kết-quả-đầu-ra)
9. [Tùy chỉnh siêu tham số & Biến môi trường](#9-tùy-chỉnh-siêu-tham-số--biến-môi-trường)
10. [Xử lý sự cố thường gặp](#10-xử-lý-sự-cố-thường-gặp)

---

## 1. Tổng quan các thuật toán

| Thư mục | Thuật toán / Kiến trúc | Backbone hỗ trợ (`--method`) | Thư mục `DATA_DIR` mặc định | Công cụ bổ sung |
| :--- | :--- | :--- | :--- | :--- |
| `3trainFedAvg` | Node-Agent FL — **FedAvg** | `gru`, `lstm`, `bilstm` | `3trainFedAvg/data/` *(xem mục 4.2)* | `compare_all.py`, `api.py` |
| `3trainFedProx` | Node-Agent FL — **FedProx** (`FL_MU=0.01`) | `gru`, `lstm`, `bilstm` | `3trainFedProx/data/` *(xem mục 4.2)* | `compare_all.py`, `api.py` |
| `3trainScaf` | Node-Agent FL — **SCAFFOLD** | `gru`, `lstm`, `bilstm` | `<thu-muc-du-an>/data/` | `compare_all.py`, `api.py` |
| `CNFGNN` | **CNFGNN thuần** (FedAvg + Server 2-layer GN) | `gru`, `lstm` | `<thu-muc-du-an>/data/` | `compare_all.py`, `plot_loss.py` |
| `SCAFFOLD_CNFGNN` | **SCAFFOLD + CNFGNN** (Encoder-Decoder + Server 2-layer GN) | `gru`, `lstm` | `<thu-muc-du-an>/data/` | `compare_all.py`, `plot_loss.py` |
| `SCAFFOLD_CNFGNN_ATTN_GCN` | **SCAFFOLD + CNFGNN** (Server Multi-Head Attention + 1-layer GCN) | `gru`, `lstm` *(có `--dropout`)* | `<thu-muc-du-an>/data/` | `compare_all.py`, `plot_loss.py` |
| `STGCN_GRU_GCN` | **STGCN tập trung** (2-layer GCN + GRU) | `stgcn` | `<thu-muc-du-an>/data/` | `compare_all.py` |

---

## 2. Cấu trúc thư mục dự án

```text
<thu-muc-du-an>/
├── README.md                    # Tài liệu hướng dẫn này
├── requirements.txt             # Danh sách thư viện Python cần thiết
├── run_multiseed_eval.py        # Chạy toàn bộ 7 thuật toán trên 5 random seeds & tổng hợp
├── data/                        # Thư mục dữ liệu JSON đầu vào (tự tạo nếu chưa có, gitignore)
├── multiseed_results/           # Kết quả tổng hợp từ run_multiseed_eval.py (tự tạo khi chạy, gitignore)
├── 3trainFedAvg/                # Node-Agent FL: FedAvg (+ api.py, predict_api.py)
├── 3trainFedProx/               # Node-Agent FL: FedProx (+ api.py, predict_api.py)
├── 3trainScaf/                  # Node-Agent FL: SCAFFOLD (+ api.py, predict_api.py)
├── CNFGNN/                      # CNFGNN thuần (FedAvg + 2-layer GN)
├── SCAFFOLD_CNFGNN/             # SCAFFOLD + CNFGNN (2-layer GN)
├── SCAFFOLD_CNFGNN_ATTN_GCN/    # SCAFFOLD + CNFGNN (Multi-Head Attention + 1-layer GCN)
└── STGCN_GRU_GCN/               # STGCN tập trung (2-layer GCN + GRU)
```

Bên trong mỗi thư mục thuật toán gồm các file chính:
- `config.py`: Toàn bộ cấu hình đường dẫn, khung giờ và siêu tham số (có hỗ trợ ghi đè bằng biến môi trường).
- `data_loader.py`: Đọc file JSON, lọc theo ngày/khung giờ, tạo chuỗi trượt `3:1`, chuẩn hóa min-max và tính metric.
- `models.py`: Định nghĩa kiến trúc mô hình PyTorch.
- `federated.py`: Cài đặt vòng lặp học liên kết (riêng `STGCN_GRU_GCN` là mô hình tập trung nên không có file này).
- `train_evaluate.py`: Huấn luyện, lưu/nạp model và đánh giá.
- `compare_all.py`: Chạy so sánh tất cả backbone trên các khung giờ.
- `run_pipeline.py`: Script CLI chính để huấn luyện & đánh giá.
- `predict.py`: Script CLI để dự báo ở các mốc thời gian (`horizon`) trong `(0, 60]` phút.
- `plot_loss.py`: Vẽ lại biểu đồ loss theo vòng FL *(chỉ có ở nhóm `CNFGNN`, `SCAFFOLD_CNFGNN`, `SCAFFOLD_CNFGNN_ATTN_GCN`)*.
- `api.py` & `predict_api.py`: REST API FastAPI *(chỉ có ở nhóm `3trainFedAvg`, `3trainFedProx`, `3trainScaf`)*.

---

## 3. Yêu cầu hệ thống & Cài đặt môi trường

- **Python >= 3.10**
- Hệ điều hành: Windows (PowerShell / CMD), Linux hoặc macOS.
- Khuyến nghị tạo môi trường ảo (`.venv`) ngay tại `<thu-muc-du-an>/`.

### 3.1. Tạo môi trường ảo và cài thư viện

Mở terminal tại `<thu-muc-du-an>/` (thư mục chứa `requirements.txt`):

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Nếu PowerShell báo lỗi chính sách thực thi script (`ExecutionPolicy`), chạy lệnh sau rồi kích hoạt lại:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

**Windows CMD:**
```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3.2. Cài PyTorch hỗ trợ GPU NVIDIA CUDA (tùy chọn)

Mặc định `pip install -r requirements.txt` có thể cài bản PyTorch CPU. Nếu máy có GPU NVIDIA, hãy cài PyTorch đúng phiên bản CUDA tại [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) (ví dụ CUDA 12.8):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 3.3. Kiểm tra môi trường sau khi cài

Chạy tại `<thu-muc-du-an>/`:

```powershell
python -c "import torch, numpy, pandas, matplotlib; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('NumPy:', numpy.__version__, '| Pandas:', pandas.__version__, '| Matplotlib:', matplotlib.__version__)"
```

Nếu không có lỗi import và in ra đầy đủ phiên bản các thư viện thì môi trường đã sẵn sàng. *(Nếu định chạy `api.py`, kiểm tra thêm `import fastapi, uvicorn`.)*

---

## 4. Chuẩn bị dữ liệu đầu vào

### 4.1. Quy tắc đặt tên file

Tạo thư mục `data/` ngay bên trong `<thu-muc-du-an>/` (nếu chưa có) và đặt các file JSON theo đúng mẫu **`data_reduce_*.json`**. Hệ thống tự động phân loại khung giờ theo ký tự cuối trước `.json`:

| Hậu tố file | Khóa khung giờ (`--session`) | Khung giờ |
| :--- | :---: | :--- |
| `data_reduce_*_S.json` | `sang` | Buổi sáng (`6:30–7:30`) |
| `data_reduce_*_T.json` | `trua` | Buổi trưa (`12:00–13:00`) |
| `data_reduce_*_C.json` | `chieu` | Buổi chiều (`17:00–18:00`) |

Ví dụ: `data_reduce_20260406_S.json`, `data_reduce_20260406_T.json`, `data_reduce_20260406_C.json`.

> **Lưu ý:** Thư mục `data/` mặc định được bỏ qua trong `.gitignore`, nên khi clone repository về máy mới bạn cần tự chép dữ liệu vào.

### 4.2. Lưu ý riêng cho `3trainFedAvg` và `3trainFedProx`

Trong [3trainFedAvg/config.py](3trainFedAvg/config.py) và [3trainFedProx/config.py](3trainFedProx/config.py), biến `DATA_DIR` mặc định trỏ tới `data/` nằm **bên trong thư mục con** (`3trainFedAvg/data/` và `3trainFedProx/data/`), khác với 5 thuật toán còn lại (mặc định trỏ ra `<thu-muc-du-an>/data/`).

Trước khi chạy trực tiếp 2 thuật toán này, chọn **1 trong 3 cách**:

1. **Dùng biến môi trường `DATN_DATA_DIR` (khuyến nghị — không cần copy dữ liệu, không cần sửa code):**
   - Windows PowerShell (khi đang đứng trong `3trainFedAvg/` hoặc `3trainFedProx/`):
     ```powershell
     $env:DATN_DATA_DIR = (Resolve-Path "..\data").Path
     ```
   - Windows CMD:
     ```cmd
     set "DATN_DATA_DIR=%CD%\..\data"
     ```
   - Linux / macOS:
     ```bash
     export DATN_DATA_DIR="$(realpath ../data)"
     ```
2. **Copy thư mục dữ liệu:** Sao chép `<thu-muc-du-an>/data/` vào bên trong `3trainFedAvg/` và `3trainFedProx/`.
3. **Sửa `config.py`:** Trong cả 2 file `config.py`, đổi giá trị mặc định của `DATA_DIR` thành `os.path.join(os.path.dirname(BASE_DIR), "data")` giống các thuật toán còn lại.

*(Khi chạy qua `run_multiseed_eval.py`, script sẽ tự động truyền `DATN_DATA_DIR` trỏ tới `<thu-muc-du-an>/data/` cho cả 7 thuật toán.)*

---

## 5. Kiểm tra nhanh & Chạy thử (`--quick`)

Tất cả các thuật toán đều có hàm `check_environment()` tự động kiểm tra PyTorch, NumPy và số lượng file JSON đầu vào khi khởi động, đồng thời hỗ trợ cờ `--quick` để giảm số epochs / vòng FL nhằm kiểm tra luồng chạy nhanh.

Model khi chạy `--quick` được lưu riêng vào **`saved_models_quick/`** để không ghi đè model huấn luyện đầy đủ trong `saved_models/`.

Ví dụ từ `<thu-muc-du-an>/`:

```powershell
cd SCAFFOLD_CNFGNN
python run_pipeline.py --session sang --method gru --quick
```

Nếu chạy thành công, terminal sẽ in bảng kết quả `MAE`, `RMSE`, `MAPE` và lưu các file kết quả vào thư mục `output/` bên trong `SCAFFOLD_CNFGNN/`.

---

## 6. Hướng dẫn chạy chi tiết từng thuật toán

> **Cơ chế nạp model tự động:** Nếu thư mục `saved_models/` đã có trọng số hợp lệ, `run_pipeline.py` và `predict.py` sẽ tự động nạp lại để đánh giá/dự báo thay vì train lại. Muốn huấn luyện lại từ đầu và ghi đè model cũ, hãy thêm cờ **`--force-retrain`**.
>
> **Lưu ý:** Luôn `cd` vào đúng thư mục của thuật toán trước khi chạy các lệnh bên dưới.

---

### 6.1. Nhóm Node-Agent FL (`3trainFedAvg`, `3trainFedProx`, `3trainScaf`)

Ba thư mục này dùng chung cú pháp CLI và hỗ trợ 3 backbone: `gru`, `lstm`, `bilstm`. Thay `<thu-muc-thuat-toan>` bằng `3trainFedAvg`, `3trainFedProx` hoặc `3trainScaf`:

```powershell
cd <thu-muc-thuat-toan>
```

*(Nếu là `3trainFedAvg` hoặc `3trainFedProx`, đảm bảo đã thiết lập dữ liệu theo mục 4.2.)*

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ (GRU + LSTM + BiLSTM trên cả 3 khung giờ: sang, trua, chieu)
python run_pipeline.py

# Chạy thử nhanh 1 khung giờ và 1 backbone
python run_pipeline.py --session sang --method gru --quick

# Chọn một hoặc nhiều phương pháp / khung giờ cụ thể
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
# Dự báo mặc định (cả 3 khung giờ, các mốc 5, 15, 30, 60 phút)
python predict.py

# Chọn khung giờ và các mốc thời gian tùy chỉnh trong khoảng (0, 60] phút
python predict.py --session sang --horizon 5 15 30
python predict.py --session trua --horizon 7 25 --quiet

# Train lại trước khi dự báo
python predict.py --force-retrain
```

**Chạy REST API dự báo (`api.py`, tùy chọn):**
```powershell
# Cần fastapi & uvicorn (đã khai báo trong requirements.txt)
# Lưu ý: api.py mặc định mount thư mục static/ nếu có giao diện frontend
uvicorn api:app --reload --port 8000
```
Các endpoint chính: `GET /predict?horizon=15`, `GET /predict/status`, `POST /predict/reset`.

---

### 6.2. `CNFGNN` (CNFGNN thuần — FedAvg + Server 2-layer GN)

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

**Dự báo (`predict.py`) & Vẽ biểu đồ Loss (`plot_loss.py`):**
```powershell
python predict.py
python predict.py --session sang --method gru --horizon 5 15 30
python predict.py --session trua chieu --method lstm --horizon 15 60 --quiet

python plot_loss.py
python plot_loss.py --session sang --method gru
```

---

### 6.3. `SCAFFOLD_CNFGNN` (SCAFFOLD + CNFGNN 2-layer GN)

```powershell
cd SCAFFOLD_CNFGNN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ (GRU + LSTM × 3 khung giờ)
python run_pipeline.py

# Chạy thử nhanh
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

### 6.4. `SCAFFOLD_CNFGNN_ATTN_GCN` (Multi-Head Attention + 1-layer GCN)

Tương tự `SCAFFOLD_CNFGNN`, bổ sung cờ `--dropout` cho `ServerAttnGCN` (mặc định `0.1`; truyền `0.0` để chạy bản không dropout và tự động lưu riêng với hậu tố `_nodrop`).

```powershell
cd SCAFFOLD_CNFGNN_ATTN_GCN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ với dropout mặc định (0.1)
python run_pipeline.py

# Chạy bản không dropout (lưu riêng với hậu tố _nodrop)
python run_pipeline.py --dropout 0.0

# Chạy thử nhanh
python run_pipeline.py --session sang --method gru --quick

# Train lại từ đầu và tắt log chi tiết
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

### 6.5. `STGCN_GRU_GCN` (Mô hình tập trung: 2-layer GCN + GRU)

```powershell
cd STGCN_GRU_GCN
```

**Huấn luyện & Đánh giá (`run_pipeline.py`):**
```powershell
# Chạy đầy đủ cả 3 khung giờ (sang, trua, chieu)
python run_pipeline.py

# Chạy thử nhanh (lưu model tại saved_models_quick/)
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

## 7. Đánh giá đa seed toàn bộ 7 thuật toán

Từ `<thu-muc-du-an>/`, script [run_multiseed_eval.py](run_multiseed_eval.py) tự động chạy lại toàn bộ 7 thuật toán trên **5 random seeds** (`42, 123, 999, 2024, 2025`), sau đó tính trung bình và độ lệch chuẩn mẫu (`mean ± std`, `ddof=1`) cho `MAE`, `RMSE`, `MAPE`.

```powershell
# Chạy toàn bộ 7 thuật toán × 5 seeds và tổng hợp kết quả
python run_multiseed_eval.py

# Bỏ qua các lượt chạy đã có sẵn file CSV kết quả trong multiseed_results/
python run_multiseed_eval.py --skip-existing

# Chỉ tổng hợp lại từ các file CSV đã sinh sẵn trong multiseed_results/ (không train lại)
python run_multiseed_eval.py --aggregate-only
```

> **Lưu ý:** Thư mục `multiseed_results/` được bỏ qua trong `.gitignore` nên sẽ **không có sẵn** khi clone repo về máy mới. Hãy chạy `python run_multiseed_eval.py` trước (chỉ dùng `--aggregate-only` hoặc `--skip-existing` sau khi đã có kết quả trong `multiseed_results/`).

Script này tự động truyền `DATN_SEED`, `DATN_DATA_DIR`, `DATN_OUTPUT_DIR`, `DATN_MODEL_DIR` cho từng tiến trình con, nên chạy được ngay cả khi bạn chưa copy `data/` vào `3trainFedAvg/` và `3trainFedProx/`.

---

## 8. Cấu trúc kết quả đầu ra

Mỗi thư mục thuật toán sau khi chạy sẽ tự tạo các thư mục cục bộ (trong đó `output/`, `saved_models/` và `multiseed_results/` đều được bỏ qua trong `.gitignore`; `saved_models_quick/` chưa nằm trong `.gitignore`):

- `output/`:
  - `comparison_all_<algo>_byday.csv`: Bảng tổng hợp `MAE`, `RMSE`, `MAPE` (trước và sau FL đối với các mô hình FL) trên các khung giờ và phương pháp.
  - `loss_fl_rounds_all_<algo>_byday.png`: Biểu đồ tổng hợp loss theo vòng FL *(ở các thuật toán có `plot_loss.py`)*.
  - `<session>/traffic_data.csv`: Dữ liệu bản ghi đã trích xuất theo khung giờ.
  - `<session>/<method>_<algo>_byday/`: Chứa `local_results.csv`, `fl_results.csv`, `fl_rounds.csv` (hoặc `test_results.csv`, `train_history.csv` với STGCN), `summary.json` và biểu đồ `loss_fl_rounds.png`.
  - `predictions/`: Chứa `prediction_<session>.csv` và `prediction_all_sessions*.csv` khi chạy `predict.py`.
- `saved_models/` (và `saved_models_quick/` khi dùng `--quick`):
  - Lưu trọng số mô hình đã huấn luyện và metadata để tái sử dụng khi đánh giá hoặc dự báo.
- `multiseed_results/` *(từ `run_multiseed_eval.py`)*:
  - `seed_<seed>/<algo>/output/` và `seed_<seed>/<algo>/saved_models/`: Kết quả và trọng số riêng theo từng seed.
  - `summary_5seeds_by_session.csv`: Chi tiết theo từng khung giờ, phương pháp và giai đoạn.
  - `summary_5seeds_final_by_session.csv`: Chỉ gồm giai đoạn cuối (`Sau FL` / `Centralized`) theo từng khung giờ.
  - `summary_5seeds_overall_by_model.csv`: Trung bình cả 3 khung giờ cho từng mô hình.
  - `summary_5seeds_final_overall.csv`: Bảng tổng hợp cuối cùng (chỉ `Sau FL` / `Centralized`).
  - `summary_5seeds_report.md`: Báo cáo Markdown định dạng `mean ± std`. *(Ngoài ra thư mục cũng có thể lưu bộ `summary_3seeds_*` từ đợt chạy 3 seeds trước đó.)*

---

## 9. Tùy chỉnh siêu tham số & Biến môi trường

### 9.1. Siêu tham số mặc định trong `config.py`

| Nhóm thuật toán | `LOCAL_EPOCHS` / `EPOCHS` | `FL_ROUNDS` | `FL_LOCAL_EPOCHS` | `FL_SERVER_ROUNDS` | `BATCH_SIZE` | `LEARNING_RATE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `3trainFedAvg`, `3trainFedProx`, `3trainScaf` | `30` | `15` | `5` | — | `16` | `0.01` |
| `CNFGNN`, `SCAFFOLD_CNFGNN`, `SCAFFOLD_CNFGNN_ATTN_GCN` | `30` | `25` | `5` | `5` | `16` | `0.01` *(FL: `0.003`)* |
| `STGCN_GRU_GCN` | `60` | — | — | — | `32` | `0.003` |

Bạn có thể chỉnh trực tiếp các siêu tham số (số epochs, số vòng FL, learning rate, hidden size, dropout, ngưỡng ma trận kề `ADJ_THRESHOLD`, `FL_MU` của FedProx, v.v.) trong từng file:
- [3trainFedAvg/config.py](3trainFedAvg/config.py)
- [3trainFedProx/config.py](3trainFedProx/config.py)
- [3trainScaf/config.py](3trainScaf/config.py)
- [CNFGNN/config.py](CNFGNN/config.py)
- [SCAFFOLD_CNFGNN/config.py](SCAFFOLD_CNFGNN/config.py)
- [SCAFFOLD_CNFGNN_ATTN_GCN/config.py](SCAFFOLD_CNFGNN_ATTN_GCN/config.py)
- [STGCN_GRU_GCN/config.py](STGCN_GRU_GCN/config.py)

### 9.2. Ghi đè nhanh bằng biến môi trường

Cả 7 file `config.py` đều hỗ trợ 4 biến môi trường sau:

| Biến môi trường | Ý nghĩa | Giá trị mặc định |
| :--- | :--- | :--- |
| `DATN_SEED` | Random seed khi huấn luyện/đánh giá | `42` |
| `DATN_DATA_DIR` | Đường dẫn thư mục dữ liệu JSON đầu vào | `<thu-muc-du-an>/data/` *(riêng `3trainFedAvg`, `3trainFedProx`: `<thư-mục-con>/data/`)* |
| `DATN_OUTPUT_DIR` | Đường dẫn thư mục lưu kết quả CSV/PNG/JSON | `<thư-mục-con>/output/` |
| `DATN_MODEL_DIR` | Đường dẫn thư mục lưu trọng số mô hình | `<thư-mục-con>/saved_models/` |

Ví dụ chạy `3trainFedAvg` với seed `123` và đọc dữ liệu từ `<thu-muc-du-an>/data/` (PowerShell):
```powershell
cd 3trainFedAvg
$env:DATN_SEED = "123"
$env:DATN_DATA_DIR = (Resolve-Path "..\data").Path
python run_pipeline.py --session sang --method gru
```

---

## 10. Xử lý sự cố thường gặp

- **Không tìm thấy file dữ liệu JSON (`0 files`)**:
  - Kiểm tra tên file có đúng mẫu `data_reduce_*_S.json`, `data_reduce_*_T.json`, `data_reduce_*_C.json` hay không.
  - Nếu chạy `3trainFedAvg` hoặc `3trainFedProx`, kiểm tra lại mục 4.2 (`DATN_DATA_DIR` hoặc `data/` nội bộ).
- **`ModuleNotFoundError: No module named 'fastapi'` (hoặc `'uvicorn'`) khi chạy `api.py`**:
  - Chạy lại `pip install -r requirements.txt` trong đúng môi trường ảo `.venv` đang kích hoạt.
- **`CUDA available: False` dù máy có GPU NVIDIA**:
  - Gỡ/cài lại PyTorch bản CUDA theo lệnh ở mục 3.2. Chương trình vẫn chạy được trên CPU nếu không có GPU.
- **Lỗi `PowerShell` không cho kích hoạt `.venv\Scripts\Activate.ps1`**:
  - Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` hoặc chuyển sang CMD dùng `.venv\Scripts\activate.bat`.
- **Chạy lại `run_pipeline.py` nhưng không thấy huấn luyện mới**:
  - Do cơ chế nạp model tự động từ `saved_models/`. Thêm cờ `--force-retrain` để huấn luyện lại từ đầu.
