# Skill / Prompt Hướng Dẫn AI Agent: Triển Khai `SCAFFOLD + CNFGNN` và `STGCN (GRU + GCN)`

Tài liệu này là hướng dẫn chi tiết (skill/prompt) dành cho AI Agent thực hiện trong workspace `DATN261`. Hãy thực hiện tuần tự từng bước, kiểm tra kỹ kết quả sau mỗi giai đoạn và tuân thủ các quy tắc của project (đặc biệt **không** đọc toàn bộ file trong `output/` hay `saved_models/`).

---

## 1. Thiết lập môi trường (`venv`) và cài đặt thư viện

1. Kiểm tra phiên bản Python hiện có trên hệ thống (`python --version`).
2. Tạo virtual environment tại thư mục gốc project:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Nâng cấp `pip` và cài đặt các thư viện cần thiết cho Deep Learning, Graph Neural Network, xử lý dữ liệu và đánh giá:
   - `torch` (cài bản phù hợp với CUDA nếu có GPU, hoặc CPU)
   - `numpy`, `pandas`, `scipy`, `scikit-learn`
   - `pyyaml`, `tqdm`, `matplotlib`
4. Lưu danh sách thư viện đã cài vào `requirements.txt` (`pip freeze > requirements.txt`) để đảm bảo tái lập môi trường.

---

## 2. Thư mục 1: `SCAFFOLD_CNFGNN/` (Kết hợp SCAFFOLD + CNFGNN)

Tạo thư mục mới `SCAFFOLD_CNFGNN/` tại thư mục gốc. Tham khảo logic thuật toán **SCAFFOLD** hiện có trong `3trainScaf/` (đặc biệt `3trainScaf/federated.py`, `3trainScaf/data_loader.py`, `3trainScaf/config.py`) và kết hợp với kiến trúc **CNFGNN** (Cross-Node Federated Graph Neural Network - Meng et al., KDD '21).

### 2.1. Yêu cầu kiến trúc & dữ liệu
- **Không sử dụng BiLSTM** ở từng node.
- **Temporal module trên mỗi node (Client)**:
  - Cho phép sử dụng **GRU hoặc LSTM** làm kiến trúc **Encoder-Decoder** (1 lớp, cấu hình linh hoạt qua `config.py`).
  - **Thu nhỏ chiều ẩn (hidden dimension)** ở từng node (ví dụ `16` hoặc `32`) cho phù hợp với quy mô và đặc trưng của dataset trong thư mục `data/`, tránh overfitting và giảm chi phí tính toán.
  - Mỗi chuỗi dữ liệu có **13 mốc thời gian**: chia độ dài chuỗi theo tỉ lệ **Encoder : Decoder = 7 : 6**.
    - **Encoder**: nhận 7 mốc thời gian đầu ($t_0 \dots t_6$), xuất ra hidden state cục bộ $h_{c,i}$.
    - **Decoder**: nhận mốc cuối của Encoder ($x_{i,6}$) cùng vector trạng thái khởi tạo nối từ hidden state cục bộ và node embedding từ server $[h_{c,i}; h_{G,c,i}]$, dự đoán auto-regressive **6 mốc thời gian tiếp theo** ($t_7 \dots t_{12}$).
- **Spatial module trên Server**:
  - Sử dụng **Graph Network (GN) 2 lớp** có residual connections.
  - Các hàm cập nhật edge / node / global trong GNN sử dụng **MLP 2 hidden layers** với kích thước chiều ẩn thu nhỏ phù hợp với dataset trong `data/` (ví dụ `[64, 32]` hoặc `[128, 64]`), nhận đầu vào là tập $\{h_{c,i} \mid i \in \mathcal{V}\}$ và ma trận kề $W$, trả về $\{h_{G,c,i} \mid i \in \mathcal{V}\}$.
- **Cơ chế huấn luyện kết hợp SCAFFOLD + CNFGNN (Alternating Training)**:
  - Áp dụng **SCAFFOLD** (duy trì server control variate $c$ và client control variates $c_i$) cho bước cập nhật mô hình Encoder-Decoder trên các node nhằm giảm client drift khi dữ liệu giữa các node là Non-IID.
  - Thực hiện xen kẽ (Alternating Training):
    1. Cập nhật on-node Encoder-Decoder với SCAFFOLD ($R_c$ local steps, cố định $h_{G,c,i}$).
    2. Cập nhật temporal encoding $h_{c,i}$ gửi lên server.
    3. Split Learning cho GN trên server ($R_s$ server rounds) và truyền gradient $\nabla_{h_{G,c,i}} \ell_i$ về.
    4. Cập nhật lại $h_{G,c,i}$ mới cho các node.

### 2.2. Khả năng mở rộng & tích hợp dataset khác
- Thiết kế `data_loader.py` và `config.py` theo hướng module hóa:
  - Hỗ trợ load dữ liệu từ thư mục `data/` hiện tại (`data_reduce_*_S.json`, `*_T.json`, `*_C.json`).
  - Có interface/adapter rõ ràng (ví dụ `BaseDatasetAdapter` hoặc `DatasetRegistry`) để dễ dàng tích hợp các bộ dataset spatio-temporal khác (CSV, NPZ, H5, PEMS-BAY, METR-LA, v.v.) chỉ bằng cách cấu hình đường dẫn, `seq_len=13`, `enc_len=7`, `dec_len=6`, `in_dim`, và hàm xây dựng đồ thị / ma trận kề $W$.

### 2.3. Huấn luyện 3 model riêng theo khung giờ
- Tách dữ liệu và huấn luyện **3 model độc lập** cho 3 khung giờ:
  1. `sang` (dữ liệu `*_S.json`)
  2. `trua` (dữ liệu `*_T.json`)
  3. `chieu` (dữ liệu `*_C.json`)
- Lưu checkpoint (`saved_models/<khung_gio>/`) và log/kết quả đánh giá (`output/<khung_gio>/`) tách biệt cho từng khung giờ.

---

## 3. Thư mục 2: `STGCN_GRU_GCN/` (Baseline so sánh)

Tạo thư mục mới `STGCN_GRU_GCN/` tại thư mục gốc để xây dựng mô hình **STGCN (kết hợp GRU + GCN)** làm baseline so sánh trực tiếp với `SCAFFOLD_CNFGNN`.

### 3.1. Yêu cầu kiến trúc & dữ liệu
- **Kiến trúc STGCN (GRU + GCN)**:
  - Kết hợp **GCN** (Graph Convolutional Network) để trích xuất đặc trưng không gian trên đồ thị và **GRU** để mô hình hóa chuỗi thời gian.
  - Sử dụng **cùng bộ dữ liệu**, **cùng cách chia chuỗi 7:6** (7 mốc đầu vào $\rightarrow$ 6 mốc dự đoán), và **cùng tập train/val/test** với `SCAFFOLD_CNFGNN` để đảm bảo so sánh công bằng.
- **Huấn luyện 3 model riêng theo khung giờ**:
  - Tạo và huấn luyện 3 model riêng cho `sang`, `trua`, `chieu`.
  - Lưu checkpoint và kết quả đánh giá tách biệt theo từng khung giờ.
- **Đánh giá & So sánh**:
  - Tính toán cùng bộ chỉ số đánh giá (RMSE, MAE, MAPE, thời gian huấn luyện) cho cả 3 khung giờ.

---

## 4. Tổng kết kết quả vào file `.md`

Sau khi hoàn thành toàn bộ quá trình cài đặt, huấn luyện và đánh giá, tạo một file báo cáo tổng kết (ví dụ `SUMMARY_EXPERIMENTS.md` tại thư mục gốc) bao gồm:
1. **Môi trường & Cấu trúc thư mục**: danh sách thư viện chính, cấu trúc `SCAFFOLD_CNFGNN/` và `STGCN_GRU_GCN/`.
2. **Chi tiết cài đặt mô hình**:
   - Cách kết hợp SCAFFOLD vào CNFGNN, cấu hình Encoder:Decoder = 7:6, xác nhận không dùng BiLSTM.
   - Cách thiết kế khả năng mở rộng cho các dataset khác.
   - Cấu trúc STGCN (GRU + GCN).
3. **Bảng so sánh kết quả thực nghiệm** trên 3 khung giờ (`sang`, `trua`, `chieu`) giữa `SCAFFOLD + CNFGNN` và `STGCN (GRU + GCN)` (RMSE, MAE, MAPE, thời gian chạy).
4. **Hướng dẫn chạy lại** (lệnh train, evaluate, predict cho từng khung giờ).
