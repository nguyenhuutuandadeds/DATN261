# So sánh thực nghiệm 3 phương pháp: `CNFGNN`, `SCAFFOLD_CNFGNN` và `SCAFFOLD_CNFGNN_ATTN_GCN`

Báo cáo tổng hợp kết quả thực nghiệm dự báo lưu lượng giao thông ngắn hạn trên dữ liệu TomTom (hệ quy chiếu cửa sổ **3:1 theo ngày**, chia **80/20 theo ngày**, 13 đoạn đường / 66 cạnh đồ thị Gaussian kernel, 3 khung giờ: Sáng, Trưa, Chiều × 2 backbone: GRU, LSTM).

---

## 1. Thiết lập thực nghiệm & Kiến trúc 3 phương pháp

Cả 3 phương pháp dùng chung hoàn toàn bộ dữ liệu, pipeline tiền xử lý, chuẩn hóa Min-Max per-node, đồ thị không gian $W$ (`ADJ_THRESHOLD = 0.1`), `RANDOM_SEED = 42`, và siêu tham số huấn luyện (`LOCAL_EPOCHS = 30`, `FL_ROUNDS = 25`, `FL_LOCAL_EPOCHS = 5`, `FL_SERVER_ROUNDS = 5`, `FL_CLIENT_LR = 0.003`, `FL_SERVER_LR = 0.003`, cosine LR decay):

| Thành phần | `CNFGNN` (Thuần) | `SCAFFOLD_CNFGNN` | `SCAFFOLD_CNFGNN_ATTN_GCN` |
| :--- | :--- | :--- | :--- |
| **Thuật toán FL phía Client** | **FedAvg** chuẩn | **SCAFFOLD** (control variates $c_i, c$) | **SCAFFOLD** (control variates $c_i, c$) |
| **Mô hình Client (On-node)** | `TemporalEncoderDecoder` (GRU: 16,289 / LSTM: 21,697 params) | `TemporalEncoderDecoder` (GRU: 16,289 / LSTM: 21,697 params) | `TemporalEncoderDecoder` (GRU: 16,289 / LSTM: 21,697 params) |
| **Mô hình Server (Spatial)** | `ServerGraphNetwork` (2-layer GN + Residual + LayerNorm) | `ServerGraphNetwork` (2-layer GN + Residual + LayerNorm) | `ServerAttnGCN` (4-head Self-Attention + 1-layer GCN, `dropout=0.1`) |
| **Số tham số Server** | **45,984** | **45,984** | **5,408** (nhẹ hơn **8.5×**, giảm **88.2%**) |
| **Thư mục mã nguồn** | [CNFGNN/](file:///e:/Git_code_DATN/DATN261/CNFGNN) | [SCAFFOLD_CNFGNN/](file:///e:/Git_code_DATN/DATN261/SCAFFOLD_CNFGNN) | [SCAFFOLD_CNFGNN_ATTN_GCN/](file:///e:/Git_code_DATN/DATN261/SCAFFOLD_CNFGNN_ATTN_GCN) |

---

## 2. Tổng hợp kết quả toàn cục (Trung bình trên 3 khung giờ)

### 2.1. Trung bình chung (6 cấu hình: 3 khung giờ × 2 backbone)

| Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) | Δ MAE vs Local | Giảm MAE vs Local | FL Time TB (s) | Tổng Time TB (s) | Số lần thắng theo segment (78 cases) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Local (Trước FL, $h_g = 0$) | 2.523 | 3.140 | 17.41% | — | — | — | 1.66 | — |
| `CNFGNN` (FedAvg + GN) | 1.470 | 1.920 | 10.21% | +1.053 | -41.7% | **10.25** | **11.89** | 8 / 78 (10.3%) |
| **`SCAFFOLD_CNFGNN`** | **1.211** | **1.568** | **8.22%** | **+1.312** | **-52.0%** | 12.29 | 14.12 | **53 / 78 (67.9%)** |
| `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.251 | 1.628 | 8.29% | +1.272 | -50.4% | 11.75 | 13.58 | 17 / 78 (21.8%) |

### 2.2. Trung bình theo từng Backbone (GRU vs LSTM)

| Backbone | Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) | Δ MAE vs Local | FL Time TB (s) | Thắng theo segment (39 cases) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRU** | Local (Trước FL) | 2.246 | 2.837 | 15.65% | — | — | — |
| **GRU** | `CNFGNN` | 1.399 | 1.833 | 9.60% | +0.847 | **10.03** | 7 / 39 |
| **GRU** | **`SCAFFOLD_CNFGNN`** | **1.205** | **1.562** | **7.99%** | **+1.042** | 12.02 | **25 / 39** |
| **GRU** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.246 | 1.631 | 8.18% | +1.001 | 11.42 | 7 / 39 |
| **LSTM** | Local (Trước FL) | 2.801 | 3.443 | 19.17% | — | — | — |
| **LSTM** | `CNFGNN` | 1.541 | 2.007 | 10.81% | +1.260 | **10.48** | 1 / 39 |
| **LSTM** | **`SCAFFOLD_CNFGNN`** | **1.218** | **1.573** | 8.44% | **+1.583** | 12.55 | **28 / 39** |
| **LSTM** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.257 | 1.626 | **8.41%** | +1.544 | 12.09 | 10 / 39 |

---

## 3. Kết quả chi tiết theo từng khung giờ

### 3.1. Buổi sáng (6:30–7:30) — 95 file JSON, 1,235 snapshots, 13 nodes

| Backbone | Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) | Δ MAE vs Local | Val Loss (R25) | FL Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRU** | Local | 1.792 | 2.270 | 9.77% | — | — | — |
| **GRU** | `CNFGNN` | 1.394 | 1.769 | 7.50% | +0.398 | 0.014024 | **9.94** |
| **GRU** | **`SCAFFOLD_CNFGNN`** | **1.313** | **1.681** | **7.03%** | **+0.479** | **0.012938** | 12.24 |
| **GRU** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.347 | 1.696 | 7.37% | +0.445 | 0.013955 | 10.81 |
| **LSTM** | Local | 2.279 | 2.734 | 12.25% | — | — | — |
| **LSTM** | `CNFGNN` | 1.385 | 1.755 | 7.47% | +0.894 | 0.013752 | **10.55** |
| **LSTM** | **`SCAFFOLD_CNFGNN`** | **1.305** | **1.663** | **7.01%** | **+0.974** | **0.012780** | 12.63 |
| **LSTM** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.338 | 1.689 | 7.28% | +0.941 | 0.013386 | 11.91 |

### 3.2. Buổi trưa (12:00–13:00) — 95 file JSON, 1,235 snapshots, 13 nodes

| Backbone | Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) | Δ MAE vs Local | Val Loss (R25) | FL Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRU** | Local | 2.224 | 2.823 | 13.90% | — | — | — |
| **GRU** | `CNFGNN` | 1.312 | 1.719 | 8.45% | +0.912 | 0.012685 | **10.03** |
| **GRU** | `SCAFFOLD_CNFGNN` | 1.202 | 1.544 | 7.57% | +1.022 | 0.009073 | 11.90 |
| **GRU** | **`SCAFFOLD_CNFGNN_ATTN_GCN`** | **1.182** | **1.533** | **7.32%** | **+1.042** | **0.009010** | 11.58 |
| **LSTM** | Local | 2.798 | 3.447 | 17.14% | — | — | — |
| **LSTM** | `CNFGNN` | 1.577 | 2.020 | 10.22% | +1.221 | 0.016354 | **10.47** |
| **LSTM** | **`SCAFFOLD_CNFGNN`** | **1.159** | **1.503** | **7.40%** | **+1.639** | **0.008892** | 12.45 |
| **LSTM** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.183 | 1.531 | 7.44% | +1.615 | 0.009697 | 12.15 |

### 3.3. Buổi chiều (17:00–18:00) — 95 file JSON, 1,235 snapshots, 13 nodes

| Backbone | Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) | Δ MAE vs Local | Val Loss (R25) | FL Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRU** | Local | 2.723 | 3.419 | 23.29% | — | — | — |
| **GRU** | `CNFGNN` | 1.491 | 2.010 | 12.85% | +1.232 | 0.018613 | **10.11** |
| **GRU** | **`SCAFFOLD_CNFGNN`** | **1.099** | **1.462** | **9.37%** | **+1.624** | **0.010443** | 11.93 |
| **GRU** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.208 | 1.664 | 9.84% | +1.515 | 0.012166 | 11.87 |
| **LSTM** | Local | 3.325 | 4.147 | 28.12% | — | — | — |
| **LSTM** | `CNFGNN` | 1.661 | 2.246 | 14.74% | +1.664 | 0.022230 | **10.40** |
| **LSTM** | **`SCAFFOLD_CNFGNN`** | **1.189** | **1.553** | 10.92% | **+2.136** | **0.010793** | 12.56 |
| **LSTM** | `SCAFFOLD_CNFGNN_ATTN_GCN` | 1.249 | 1.657 | **10.52%** | +2.076 | 0.011800 | 12.21 |

---

## 4. Phân tích hội tụ theo FL Rounds (MAE trung bình, km/h)

| Phiên / Backbone | Phương pháp | Round 1 | Round 5 | Round 10 | Round 25 (Cuối) | Best MAE (@Round) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Sáng — GRU** | `CNFGNN` | 4.342 | 3.097 | 1.323 | 1.394 | 1.318 (@R9) |
| | `SCAFFOLD_CNFGNN` | 4.342 | 1.768 | 1.345 | **1.313** | **1.270 (@R6)** |
| | `SCAFFOLD_CNFGNN_ATTN_GCN` | 4.279 | **1.324** | 1.654 | 1.347 | 1.324 (@R5) |
| **Sáng — LSTM** | `CNFGNN` | 4.863 | 2.336 | 1.362 | 1.385 | 1.326 (@R15) |
| | `SCAFFOLD_CNFGNN` | 4.863 | **1.551** | 1.742 | **1.305** | **1.276 (@R16)** |
| | `SCAFFOLD_CNFGNN_ATTN_GCN` | 4.855 | 1.605 | **1.351** | 1.338 | 1.288 (@R16) |
| **Trưa — GRU** | `CNFGNN` | 4.443 | 3.858 | 1.303 | 1.312 | 1.277 (@R13) |
| | `SCAFFOLD_CNFGNN` | 4.443 | 2.878 | 1.509 | 1.202 | **1.137 (@R21)** |
| | `SCAFFOLD_CNFGNN_ATTN_GCN` | 4.434 | **2.024** | **1.197** | **1.182** | 1.181 (@R18) |
| **Trưa — LSTM** | `CNFGNN` | 4.494 | 3.237 | 1.470 | 1.577 | 1.334 (@R8) |
| | `SCAFFOLD_CNFGNN` | 4.494 | **2.768** | 1.496 | **1.159** | **1.131 (@R16)** |
| | `SCAFFOLD_CNFGNN_ATTN_GCN` | 4.485 | 2.880 | **1.179** | 1.183 | 1.146 (@R12) |
| **Chiều — GRU** | `CNFGNN` | 5.710 | 4.801 | 1.951 | 1.491 | 1.461 (@R15) |
| | `SCAFFOLD_CNFGNN` | 5.710 | 3.397 | **1.312** | **1.099** | **1.088 (@R17)** |
| | `SCAFFOLD_CNFGNN_ATTN_GCN` | 5.772 | **1.891** | 1.595 | 1.208 | 1.208 (@R25) |
| **Chiều — LSTM** | `CNFGNN` | 4.020 | 4.516 | 1.568 | 1.661 | 1.327 (@R9) |
| | `SCAFFOLD_CNFGNN` | 4.020 | **3.315** | 2.016 | **1.189** | **1.122 (@R18)** |
| | `SCAFFOLD_CNFGNN_ATTN_GCN` | 4.015 | 3.323 | 2.145 | 1.249 | 1.155 (@R18) |

---

## 5. Phân tích & Nhận xét chính

1. **Hiệu quả của SCAFFOLD (So sánh trực tiếp `CNFGNN` vs `SCAFFOLD_CNFGNN`)**:
   - Giữ nguyên kiến trúc mô hình (2-layer GN + Encoder-Decoder), việc thay FedAvg bằng **SCAFFOLD** giúp giảm MAE trung bình từ **1.470 xuống 1.211 km/h** (**-17.6%**), RMSE từ **1.920 xuống 1.568 km/h** (**-18.3%**), và MAPE từ **10.21% xuống 8.22%**.
   - **Chống Client Drift & Overfitting trên dữ liệu Non-IID**: Với `CNFGNN` thuần (FedAvg), ở các khung giờ có biến động lớn (đặc biệt buổi chiều và backbone LSTM), mô hình đạt cực tiểu sớm quanh vòng 8–9 rồi tăng sai số trở lại ở vòng 25 (ví dụ: LSTM chiều từ `1.327 @R9` tăng lên `1.661 @R25`; LSTM trưa từ `1.334 @R8` tăng lên `1.577 @R25`). Ngược lại, `SCAFFOLD_CNFGNN` giữ được đà hội tụ ổn định đến cuối vòng 25 và giảm `val_loss` mạnh ở cả 6/6 cấu hình.
   - **Tác động lớn nhất ở giờ cao điểm chiều**: Buổi chiều có mức phân hóa tốc độ và tắc nghẽn mạnh giữa các đoạn đường; SCAFFOLD giúp giảm tới **-26.3%** MAE trên GRU (1.491 → 1.099 km/h) và **-28.4%** MAE trên LSTM (1.661 → 1.189 km/h).
   - **Chi phí tính toán**: Thời gian FL tăng nhẹ khoảng **+2.0 giây/phiên** (~+19.9%, từ 10.25s lên 12.29s) do thêm bước tính full-batch gradient cập nhật control variates — hoàn toàn chấp nhận được so với mức cải thiện độ chính xác.

2. **Hiệu quả của kiến trúc Server (`SCAFFOLD_CNFGNN` vs `SCAFFOLD_CNFGNN_ATTN_GCN`)**:
   - `SCAFFOLD_CNFGNN` (2-layer GN, 45,984 params) đạt độ chính xác cao nhất tổng thể (**1.211 km/h**, thắng **53/78** trường hợp theo segment), nhờ cập nhật đồng thời biểu diễn cạnh, nút và biến toàn cục (`phi_e`, `phi_v`, `phi_u`).
   - `SCAFFOLD_CNFGNN_ATTN_GCN` (4-head Self-Attention + 1-layer GCN, **5,408 params**) giảm **88.2% số tham số phía server**, chạy nhanh hơn `SCAFFOLD_CNFGNN` (~0.54s/phiên), **hội tụ rất nhanh ở các vòng đầu** (ví dụ Round 5: GRU sáng đạt 1.324 vs 1.768; GRU chiều đạt 1.891 vs 3.397) và vẫn vượt trội rõ rệt so với `CNFGNN` thuần (**1.251 vs 1.470 km/h**, giảm **-14.9%** MAE).
   - Thậm chí tại **Buổi trưa — GRU**, `SCAFFOLD_CNFGNN_ATTN_GCN` đạt kết quả tốt nhất (**MAE = 1.182 km/h, MAPE = 7.32%**). Khoảng cách trung bình với `SCAFFOLD_CNFGNN` chỉ là **+0.040 km/h** MAE.

3. **So sánh Backbone GRU vs LSTM**:
   - **GRU** cho kết quả tốt hơn và ổn định hơn **LSTM** trên cả 3 phương pháp, đồng thời nhẹ hơn ~25% số tham số client (16,289 vs 21,697 params).
   - Với `CNFGNN` thuần, LSTM chịu ảnh hưởng của client drift nặng hơn GRU (1.541 vs 1.399 km/h, chênh 0.142 km/h). Khi bổ sung SCAFFOLD, khoảng cách giữa GRU và LSTM được thu hẹp xuống chỉ còn ~0.01 km/h (`1.205 vs 1.218` và `1.246 vs 1.257`).

---

## 6. Kết luận & Khuyến nghị lựa chọn

- **Ưu tiên độ chính xác tối đa**: Chọn **`SCAFFOLD_CNFGNN` + GRU** (MAE TB **1.205 km/h**, RMSE **1.562 km/h**, MAPE **7.99%**, tổng thể 6 cấu hình đạt **1.211 km/h**).
- **Ưu tiên mô hình server gọn nhẹ, hội tụ sớm**: Chọn **`SCAFFOLD_CNFGNN_ATTN_GCN` + GRU** (MAE TB **1.246 km/h**, chỉ kém 0.041 km/h nhưng giảm **88.2%** tham số server so với 2-layer GN).
- **Baseline đối chứng**: **`CNFGNN` thuần (FedAvg)** đóng vai trò mốc ablation khẳng định cả hai cải tiến (**SCAFFOLD** chống drift và **ServerAttnGCN** tối ưu tham số) đều mang lại lợi ích rõ ràng trên tập dữ liệu giao thông thực tế.

---

### File kết quả gốc tham chiếu
- `CNFGNN`: [comparison_all_cnfgnn_byday.csv](file:///e:/Git_code_DATN/DATN261/CNFGNN/output/comparison_all_cnfgnn_byday.csv) | [loss_fl_rounds_all_cnfgnn_byday.png](file:///e:/Git_code_DATN/DATN261/CNFGNN/output/loss_fl_rounds_all_cnfgnn_byday.png)
- `SCAFFOLD_CNFGNN`: [comparison_all_scaffold_cnfgnn_byday.csv](file:///e:/Git_code_DATN/DATN261/SCAFFOLD_CNFGNN/output/comparison_all_scaffold_cnfgnn_byday.csv) | [loss_fl_rounds_all_scaffold_cnfgnn_byday.png](file:///e:/Git_code_DATN/DATN261/SCAFFOLD_CNFGNN/output/loss_fl_rounds_all_scaffold_cnfgnn_byday.png)
- `SCAFFOLD_CNFGNN_ATTN_GCN`: [comparison_all_scaffold_cnfgnn_attngcn_byday.csv](file:///e:/Git_code_DATN/DATN261/SCAFFOLD_CNFGNN_ATTN_GCN/output/comparison_all_scaffold_cnfgnn_attngcn_byday.csv) | [loss_fl_rounds_all_scaffold_cnfgnn_attngcn_byday.png](file:///e:/Git_code_DATN/DATN261/SCAFFOLD_CNFGNN_ATTN_GCN/output/loss_fl_rounds_all_scaffold_cnfgnn_attngcn_byday.png)
