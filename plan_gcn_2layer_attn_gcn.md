# Kế Hoạch Nâng Cấp Khối GCN 2-Layer Trong `SCAFFOLD_CNFGNN_ATTN_GCN`

Tài liệu này mô tả kế hoạch chi tiết để chuyển đổi khối GCN phía Server (`ServerAttnGCN`) trong `SCAFFOLD_CNFGNN_ATTN_GCN/` từ **1-layer GCN** sang **2-layer GCN**, kèm phương án lưu trữ, chạy thực nghiệm và cập nhật báo cáo so sánh để bạn xem xét trước khi triển khai.

---

## 1. Mục Tiêu

1. Nâng cấp mô-đun GCN trong `ServerAttnGCN` từ **1 lớp** lên **2 lớp** nhằm mở rộng vùng tiếp nhận không gian từ **1-hop** lên **2-hop** trên đồ thị 13 đoạn đường (tương đồng về độ sâu 2 lớp với `ServerGraphNetwork` gồm 2 `GNBlock` trong `SCAFFOLD_CNFGNN`).
2. Giữ nguyên toàn bộ hệ quy chiếu dữ liệu (`3:1` theo ngày, `80/20`), kiến trúc on-node (`TemporalEncoderDecoder` GRU/LSTM), và siêu tham số FL (`FL_ROUNDS = 25`, `FL_LOCAL_EPOCHS = 5`, `FL_SERVER_ROUNDS = 5`, `lr = 0.003`, Cosine decay) để so sánh công bằng.
3. Chạy thực nghiệm đầy đủ (cả `dropout = 0.1` và `dropout = 0.0`) và cập nhật bảng đối chiếu với `SCAFFOLD_CNFGNN` và bản `1-layer GCN` trong `references/COMPARISON_CNFGNN_VS_ATTN_GCN.md`.

---

## 2. Phương Án Thiết Kế Khối GCN 2-Layer

Sau khối Multi-Head Self-Attention:
$$H_{\text{attn}} = \text{LayerNorm}\big(H_c + \text{Dropout}(\text{MHA}(H_c, H_c, H_c))\big)$$

Có 2 phương án thiết kế cho khối GCN 2-layer (với $\hat{A} = \tilde{D}^{-1/2}(W + I_N)\tilde{D}^{-1/2}$):

### Phương án 1 (Đề xuất): Block Residual 2-Layer GCN (Kipf & Welling + Skip Connection)
- **Lớp GCN 1**: $H^{(1)} = \text{Dropout}\big(\text{ReLU}(\text{GCN}_1(H_{\text{attn}}, \hat{A}))\big)$ (`32 → 32`)
- **Lớp GCN 2**: $H^{(2)} = \text{Dropout}\big(\text{GCN}_2(H^{(1)}, \hat{A})\big)$ (`32 → 32`, **không ReLU ở lớp cuối** để đầu ra không bị cắt phần âm)
- **Residual + LayerNorm bọc khối**:
  $$H_G = \text{LayerNorm}(H_{\text{attn}} + H^{(2)})$$
- **Số tham số Server**: `6,464` tham số (tăng `+1,056` so với 1-layer `5,408`; vẫn nhẹ hơn **7.1×** so với `GNBlock` `45,984`).
- **Ưu điểm**:
  - Đúng chuẩn khối GCN 2-layer truyền thống (kết hợp thông tin 2-hop liên tiếp qua 1 phi tuyến ReLU ở giữa).
  - Lớp 2 không bị chặn giá trị âm bởi ReLU giúp vector $H_G$ linh hoạt hơn khi nối `[h_c; h_g]` làm trạng thái khởi tạo cho Decoder GRU/LSTM.
  - Có skip-connection từ $H_{\text{attn}}$ giúp chống over-smoothing trên đồ thị nhỏ $N = 13$.

### Phương án 2 (Thay thế): Per-Layer Residual + LayerNorm (Mở rộng trực tiếp vòng lặp hiện tại)
- **Lớp GCN 1**: $H^{(1)} = \text{LayerNorm}_1\big(H_{\text{attn}} + \text{Dropout}(\text{ReLU}(\text{GCN}_1(H_{\text{attn}}, \hat{A})))\big)$
- **Lớp GCN 2**: $H_G = \text{LayerNorm}_2\big(H^{(1)} + \text{Dropout}(\text{ReLU}(\text{GCN}_2(H^{(1)}, \hat{A})))\big)$
- **Số tham số Server**: `6,528` tham số (tăng `+1,120` so với 1-layer).
- **Ưu điểm**: Chỉ cần đổi `GCN_NUM_LAYERS = 2` trong `config.py`, giữ nguyên hoàn toàn cấu trúc code hiện tại trong `models.py`.
- **Nhược điểm**: Cả 2 lớp đều qua ReLU trước khi cộng residual nên ít linh hoạt hơn Phương án 1 về dấu của biểu diễn cộng thêm.

---

## 3. Các File Dự Kiến Chỉnh Sửa Trong `SCAFFOLD_CNFGNN_ATTN_GCN/`

1. **`config.py`**:
   - Đổi `GCN_NUM_LAYERS = 2` (mặc định).
   - *(Tùy chọn tách lưu trữ — xem mục 4)*: cập nhật `_algo_tag()` nếu muốn lưu tách riêng giữa 1-layer và 2-layer (ví dụ thêm hậu tố `_gcn2` khi `GCN_NUM_LAYERS != 1`), hoặc giữ nguyên tag để thay thế trực tiếp.
2. **`models.py`**:
   - Cập nhật `ServerAttnGCN` theo phương án đã chọn (Phương án 1: tách rõ `gcn1`, `gcn2`, `gcn_norm` bọc khối hoặc xử lý tổng quát cho `gcn_num_layers >= 2` với ReLU ở các lớp ẩn và bỏ ReLU ở lớp cuối + 1 Residual/LayerNorm; hoặc Phương án 2: giữ `ModuleList` hiện tại).
   - Cập nhật docstring mô tả kiến trúc 2-layer GCN.
3. **`train_evaluate.py` & `federated.py`**:
   - Ghi thêm trường `"gcn_num_layers": int(_cfg.GCN_NUM_LAYERS)` vào `_run_info.json` và `summary.json`.
   - Cập nhật log in console hiển thị số lớp GCN (`2-layer GCN`).
4. **`run_pipeline.py`, `predict.py`, `plot_loss.py`, `compare_all.py`**:
   - Cập nhật tiêu đề in console / tiêu đề biểu đồ thành `2-layer GCN` (hoặc hiển thị động `{_cfg.GCN_NUM_LAYERS}-layer GCN`).
   - Bổ sung tham số CLI `--gcn-layers` (mặc định `2`) nếu muốn dễ dàng đối chiếu lại 1-layer và 2-layer từ dòng lệnh.

---

## 4. Phương Án Lưu Trữ Kết Quả (Cần Xác Nhận)

- **Cách 1 (Khuyến nghị — Tách tag `_gcn2` hoặc giữ nguyên 1-layer đã chạy)**:
  - Khi `GCN_NUM_LAYERS == 2`, lưu vào thư mục có tag `_scaffold_cnfgnn_attngcn_gcn2[_nodrop]_byday` (không ghi đè model & kết quả 1-layer cũ).
  - Giúp giữ nguyên toàn bộ checkpoint, biểu đồ và CSV của bản **1-layer** để so sánh 3 chiều: `GNBlock` vs `Attn + 1-layer GCN` vs `Attn + 2-layer GCN`.
- **Cách 2 (Ghi đè trực tiếp)**:
  - Giữ nguyên tên thư mục `_scaffold_cnfgnn_attngcn[_nodrop]_byday`, ghi đè toàn bộ model và output của bản 1-layer bằng bản 2-layer.

---

## 5. Kế Hoạch Chạy Thực Nghiệm & Cập Nhật Báo Cáo

Sau khi sửa code:
1. Chạy huấn luyện & dự báo đầy đủ cho bản **2-layer GCN (có Dropout `0.1`)**:
   - `run_pipeline.py --dropout 0.1 --force-retrain --no-verbose`
   - `predict.py --dropout 0.1 --method gru --quiet`
   - `predict.py --dropout 0.1 --method lstm --quiet`
2. Chạy huấn luyện & dự báo đầy đủ cho bản **2-layer GCN (không Dropout `0.0`)**:
   - `run_pipeline.py --dropout 0.0 --force-retrain --no-verbose`
   - `predict.py --dropout 0.0 --method gru --quiet`
   - `predict.py --dropout 0.0 --method lstm --quiet`
3. Cập nhật báo cáo `references/COMPARISON_CNFGNN_VS_ATTN_GCN.md`:
   - Bổ sung bảng so sánh **1-layer GCN vs 2-layer GCN vs `GNBlock`** về:
     - Số tham số Server (`45,984` vs `5,408` vs `6,464` / `6,528`).
     - Độ chính xác trên tập Test (`MAE`, `RMSE`, `MAPE`) theo 3 khung giờ × 2 backbone.
     - Thời gian huấn luyện (`fl_train_time_s`) và thời gian dự báo (`predict_time_s`).
     - Phân tích xem tăng lên 2 lớp GCN có cải thiện độ chính xác hay xảy ra hiện tượng over-smoothing trên đồ thị 13 nodes.

---

## 6. Điểm Cần Bạn Xác Nhận Trước Khi Thực Hiện

1. **Kiến trúc khối GCN 2-layer**: Chọn **Phương án 1** (Block Residual chuẩn Kipf & Welling, không ReLU ở lớp cuối — đề xuất) hay **Phương án 2** (Per-layer Residual + LayerNorm như vòng lặp hiện tại)?
2. **Lưu trữ model & output**: Chọn **Cách 1** (tách riêng tag `_gcn2` để giữ lại kết quả 1-layer so sánh song song — khuyến nghị) hay **Cách 2** (ghi đè trực tiếp thư mục cũ)?
