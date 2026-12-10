# Kế Hoạch Triển Khai: `SCAFFOLD + CNFGNN (Server Attention + GCN)` & So Sánh Với `SCAFFOLD_CNFGNN`

Tài liệu này mô tả kế hoạch chi tiết để xây dựng thư mục thuật toán mới kết hợp **CNFGNN + SCAFFOLD** với khối xử lý không gian trên server sử dụng **Multi-Head Self-Attention + GCN** (thay cho các khối `GNBlock` trong `SCAFFOLD_CNFGNN`), đồng thời bổ sung đo lường thời gian chạy (training & predict) cho cả hai mô hình và lập báo cáo so sánh.

---

## 1. Mục Tiêu & Phạm Vi

1. **Tạo thư mục thuật toán mới**: `SCAFFOLD_CNFGNN_ATTN_GCN/` với cấu trúc file, luồng dữ liệu, cách huấn luyện (Alternating Training + SCAFFOLD) và dự báo (`3:1` theo ngày, dự báo đệ quy đa mốc `5, 15, 30, 60` phút) đồng nhất với `SCAFFOLD_CNFGNN/` và `3trainScaf/`.
2. **Thay đổi kiến trúc Server**: Thay thế `ServerGraphNetwork` (2-layer `GNBlock` với MLP cạnh/nút/toàn cục) bằng `ServerAttnGCN` kết hợp **Multi-Head Self-Attention** và **1-layer Graph Convolutional Network (GCN)**.
3. **Bổ sung đo thời gian chạy**: Thêm cơ chế đo thời gian **training** (`local_train_time_s`, `fl_train_time_s`, `total_train_time_s`) và **predict** (`predict_time_s`) vào cả `SCAFFOLD_CNFGNN/` và `SCAFFOLD_CNFGNN_ATTN_GCN/` (có `torch.cuda.synchronize()` nếu chạy GPU để đo chính xác).
4. **Chạy thực nghiệm & Báo cáo so sánh**:
   - Chạy đầy đủ `SCAFFOLD_CNFGNN` và `SCAFFOLD_CNFGNN_ATTN_GCN` trên 3 khung giờ (`sang`, `trua`, `chieu`) × 2 backbone (`gru`, `lstm`).
   - Chạy thêm thí nghiệm so sánh **Có Dropout (`dropout = 0.1`)** vs **Không có Dropout (`dropout = 0.0`)** cho `SCAFFOLD_CNFGNN_ATTN_GCN` (hỗ trợ tùy chọn `--dropout` trên CLI và tách thư mục lưu để không ghi đè).
   - Tạo file `.md` trong `references/` để so sánh thời gian chạy và độ chính xác giữa `SCAFFOLD_CNFGNN` và `SCAFFOLD_CNFGNN_ATTN_GCN` (cả có Dropout và không Dropout).

---

## 2. Cấu Trúc Thư Mục Đề Xuất (`SCAFFOLD_CNFGNN_ATTN_GCN/`)

Giữ nguyên cấu trúc tương ứng với `SCAFFOLD_CNFGNN/`:

```text
SCAFFOLD_CNFGNN_ATTN_GCN/
├── config.py              # Cấu hình 3:1, siêu tham số FL + Attention/GCN, đường dẫn output/saved_models
├── data_loader.py         # Đồng bộ 100% pipeline đọc JSON, chia 3:1 theo ngày (80/20), Min-Max, ma trận kề W
├── models.py              # TemporalEncoderDecoder (GRU/LSTM) + ServerAttnGCN (Attention + GCN)
├── federated.py           # _train_local_model, CNFGNNClient, ScaffoldAttnGCNServer, run_federated
├── train_evaluate.py      # Điều phối train local + FL, đo thời gian train, lưu/nạp checkpoint & _run_info.json
├── predict.py             # Dự báo đệ quy đa mốc (5, 15, 30, 60 phút), đo thời gian predict, xuất CSV
├── plot_loss.py           # Vẽ biểu đồ Loss & MAE/RMSE theo FL rounds (từng phiên & lưới tổng hợp)
├── compare_all.py         # Chạy toàn bộ GRU/LSTM × 3 phiên, xuất comparison_all_...csv & summary.json
├── run_pipeline.py        # CLI chính (--session, --method, --quick, --force-retrain, --no-verbose)
├── saved_models/          # Lưu model theo <session>/<method>_scaffold_cnfgnn_attngcn_byday/
└── output/                # Lưu kết quả CSV, summary.json, biểu đồ .png và predictions/
```

---

## 3. Thiết Kế Chi Tiết Kiến Trúc & Thuật Toán

### 3.1. On-node Client (`TemporalEncoderDecoder`) — Giữ nguyên
- Hỗ trợ 2 backbone đơn hướng: `gru` và `lstm` (`HIDDEN_SIZE = 32`, `NUM_LAYERS = 1`, `SEQ_LEN = 3 -> DEC_LEN = 1`).
- Encoder nhận chuỗi 3 bước `(B, 3, 1)` $\rightarrow$ `h_c` `(B, 32)`.
- Decoder nhận bước cuối `x[:, -1:, :]` và trạng thái khởi tạo `[h_c; h_g]` `(B, 64)` $\rightarrow$ dự báo `y_hat` `(B, 1, 1)`.

### 3.2. Server-side (`ServerAttnGCN`) — Thay thế `GNBlock`
Nhận tập biểu diễn ẩn từ tất cả $N = 13$ nodes: $H_c \in \mathbb{R}^{B \times N \times H}$ ($H = 32$) và ma trận kề $W \in \mathbb{R}^{N \times N}$:

1. **Chuẩn hóa ma trận kề (GCN)**:
   $$\tilde{A} = W + I_N, \quad \hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$$
2. **Khối Multi-Head Self-Attention (Spatial Attention)**:
   - Dùng `nn.MultiheadAttention(embed_dim=32, num_heads=4, dropout=0.1, batch_first=True)` để học tương quan không gian động giữa mọi cặp đoạn đường (kể cả các đoạn không kề trực tiếp trên đồ thị $W$).
   - Residual connection + LayerNorm:
     $$H_{\text{attn}} = \text{LayerNorm}(H_c + \text{Dropout}(\text{MHA}(H_c, H_c, H_c)))$$
3. **Khối 1-layer GCN** (`GCN_NUM_LAYERS = 1`):
   - Một lớp `GCNLayer`: $H' = \hat{A} H_{\text{attn}} W + b$ (`32 -> 32`).
   - Cấu trúc: `GCN(32 -> 32)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.1)`.
   - Residual connection + LayerNorm (chống over-smoothing):
     $$H_G = \text{LayerNorm}(H_{\text{attn}} + \text{Dropout}(\text{ReLU}(\text{GCN}(H_{\text{attn}}, \hat{A}))))$$
4. **Đầu ra**: $H_G \in \mathbb{R}^{B \times N \times H}$, hoàn toàn tương thích về shape và interface (`forward`, `register_graph`, `save`, `load`) với `ServerGraphNetwork` cũ.

### 3.3. Cơ chế Training & Predict
- **Trước FL (Local)**: Train từng `TemporalEncoderDecoder` cục bộ (`LOCAL_EPOCHS = 30`, `lr = 0.01`, full-batch Adam, $h_G = 0$).
- **Alternating Training (SCAFFOLD + Split Learning)**:
  - Giữ nguyên cấu hình đồng nhất để so sánh công bằng: `FL_ROUNDS = 25`, `FL_LOCAL_EPOCHS = 5`, `FL_SERVER_ROUNDS = 5`, `FL_CLIENT_LR = 0.003`, `FL_SERVER_LR = 0.003`, Cosine LR decay, `GRAD_CLIP = 5.0`, `SCAFFOLD_CLIP = 5.0`.
  - Mỗi vòng FL:
    1. Cập nhật client weights bằng SCAFFOLD (Option I control variate $c_i, c$) và đồng bộ `server_weights`.
    2. `ClientEncode`: các client gửi $h_{c,i}$ lên server.
    3. `Split Learning`: server forward `ServerAttnGCN(h_c_all)` $\rightarrow$ `h_g_all`, client tính gradient $\nabla_{h_{G,i}} \mathcal{L}_i$ gửi ngược về server cập nhật `ServerAttnGCN`.
    4. Cập nhật $h_{G,c,i}$ mới cho các client và đánh giá cuối vòng.
- **Predict**: Dự báo đệ quy đa mốc (`5, 15, 30, 60` phút) trên toàn đồ thị tại `predict.py`, phân loại tình trạng ùn tắc theo `freeFlowSpeed` và xuất CSV.

---

## 4. Kế Hoạch Đo Thời Gian Chạy (Cho Cả 2 Mô Hình)

Bổ sung hàm tiện ích `_sync_time()` (gọi `torch.cuda.synchronize()` nếu dùng CUDA trước `time.perf_counter()`) vào cả `SCAFFOLD_CNFGNN/` và `SCAFFOLD_CNFGNN_ATTN_GCN/`:

1. **Trong `train_evaluate.py`**:
   - Đo `local_train_time_s`: thời gian chạy `train_local_all(...)`.
   - Đo `fl_train_time_s`: thời gian chạy `run_federated(...)`.
   - Tính `total_train_time_s = local_train_time_s + fl_train_time_s`.
   - Lưu các trường thời gian này vào `_run_info.json`, `summary.json`, và bảng `comparison_all_*.csv` (trong `compare_all.py`).
   - Khi nạp từ cache, vẫn đọc lại các trường thời gian đã lưu từ `_run_info.json` để đảm bảo bảng tổng hợp luôn đầy đủ.
2. **Trong `predict.py`**:
   - Đo `predict_time_s`: thời gian thực thi hàm `forecast_multi_graph(...)` (và tổng thời gian dự báo của từng phiên), in ra màn hình console và lưu vào file thống kê thời gian dự báo (`output/predictions/predict_timing_<method>.json` hoặc cột trong `summary`).

---

## 5. Kế Hoạch Vẽ Chart & Báo Cáo So Sánh

1. **Vẽ Chart (`plot_loss.py`)**:
   - Biểu đồ cho từng `(session, method)`: `output/<session>/<method>_scaffold_cnfgnn_attngcn_byday/loss_fl_rounds.png` (gồm Train/Val/Server MSE Loss và MAE/RMSE theo FL rounds).
   - Biểu đồ lưới tổng hợp 3×2: `output/loss_fl_rounds_all_scaffold_cnfgnn_attngcn_byday.png`.
2. **Chạy thực nghiệm**:
   - Chạy lại `SCAFFOLD_CNFGNN/run_pipeline.py --force-retrain` và `SCAFFOLD_CNFGNN/predict.py` (cho cả `gru` và `lstm`) để ghi nhận thời gian chạy chuẩn trên cùng phần cứng.
   - Chạy `SCAFFOLD_CNFGNN_ATTN_GCN/run_pipeline.py --force-retrain` và `SCAFFOLD_CNFGNN_ATTN_GCN/predict.py` với **2 cấu hình**:
     - **Có Dropout** (`--dropout 0.1`, mặc định).
     - **Không có Dropout** (`--dropout 0.0`, lưu riêng tag `_nodrop` để đối chiếu song song).
3. **File báo cáo so sánh trong `references/`**:
   - Tạo `references/COMPARISON_CNFGNN_VS_ATTN_GCN.md` gồm:
     - So sánh kiến trúc & số lượng tham số server (`ServerGraphNetwork` vs `ServerAttnGCN`).
     - Bảng so sánh độ chính xác (`MAE`, `RMSE`, `MAPE` trước & sau FL) theo từng khung giờ (`sang`, `trua`, `chieu`) và backbone (`GRU`, `LSTM`) giữa `SCAFFOLD_CNFGNN` và `SCAFFOLD_CNFGNN_ATTN_GCN` (cả bản có Dropout `0.1` và bản không Dropout `0.0`).
     - Bảng so sánh thời gian chạy (`local_train_time_s`, `fl_train_time_s`, `total_train_time_s`, `predict_time_s`).
     - Phân tích tác động của Dropout (khả năng chống overfitting, chênh lệch `train_loss` vs `val_loss`) và ưu/nhược điểm của từng phương pháp.

---

## 6. Trình Tự Thực Hiện (Sau Khi Được Duyệt)

1. Cập nhật đo thời gian chạy vào `SCAFFOLD_CNFGNN/` (`train_evaluate.py`, `compare_all.py`, `predict.py`).
2. Tạo thư mục `SCAFFOLD_CNFGNN_ATTN_GCN/` với đầy đủ các module và tích hợp đo thời gian + vẽ chart.
3. Chạy thực nghiệm `--force-retrain` và `predict.py` cho `SCAFFOLD_CNFGNN`, `SCAFFOLD_CNFGNN_ATTN_GCN` (có Dropout `0.1`) và `SCAFFOLD_CNFGNN_ATTN_GCN` (không Dropout `0.0`).
4. Tổng hợp kết quả và viết file so sánh `references/COMPARISON_CNFGNN_VS_ATTN_GCN.md`.
