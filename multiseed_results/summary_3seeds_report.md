# Tổng hợp kết quả trung bình 3 Random Seed (42, 123, 2024)

Các thước đo đánh giá: **MAE (km/h)**, **RMSE (km/h)**, **MAPE (%)**.
Giá trị trình bày theo định dạng `mean ± std` (độ lệch chuẩn mẫu `ddof=1` trên 3 seed).

## 1. Tổng hợp trung bình cả 3 khung giờ (Giai đoạn chính: Sau FL / Centralized)

| Thuật toán | Phương pháp | Giai đoạn | MAE (km/h) | RMSE (km/h) | MAPE (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 3trainFedAvg | GRU | Sau FL (Federated) | 1.693 ± 0.069 | 2.212 ± 0.048 | 11.212 ± 0.514 |
| 3trainFedAvg | LSTM | Sau FL (Federated) | 1.831 ± 0.074 | 2.375 ± 0.091 | 12.303 ± 0.534 |
| 3trainFedAvg | BiLSTM | Sau FL (Federated) | 1.670 ± 0.083 | 2.166 ± 0.100 | 11.275 ± 0.590 |
| 3trainFedProx | GRU | Sau FL (Federated) | 1.767 ± 0.042 | 2.274 ± 0.020 | 11.799 ± 0.345 |
| 3trainFedProx | LSTM | Sau FL (Federated) | 1.983 ± 0.020 | 2.477 ± 0.027 | 13.745 ± 0.130 |
| 3trainFedProx | BiLSTM | Sau FL (Federated) | 1.917 ± 0.025 | 2.386 ± 0.026 | 13.270 ± 0.189 |
| 3trainScaf | GRU | Sau FL (Federated) | 1.481 ± 0.084 | 1.865 ± 0.085 | 9.615 ± 0.561 |
| 3trainScaf | LSTM | Sau FL (Federated) | 1.617 ± 0.010 | 2.010 ± 0.010 | 10.921 ± 0.052 |
| 3trainScaf | BiLSTM | Sau FL (Federated) | 1.459 ± 0.010 | 1.824 ± 0.012 | 9.782 ± 0.113 |
| CNFGNN | GRU | Sau FL (CNFGNN) | 1.412 ± 0.015 | 1.856 ± 0.024 | 9.719 ± 0.160 |
| CNFGNN | LSTM | Sau FL (CNFGNN) | 1.490 ± 0.047 | 1.952 ± 0.057 | 10.402 ± 0.355 |
| SCAFFOLD_CNFGNN | GRU | Sau FL (SCAFFOLD+CNFGNN) | 1.210 ± 0.009 | 1.568 ± 0.011 | 8.140 ± 0.173 |
| SCAFFOLD_CNFGNN | LSTM | Sau FL (SCAFFOLD+CNFGNN) | 1.217 ± 0.011 | 1.572 ± 0.012 | 8.351 ± 0.146 |
| SCAFFOLD_CNFGNN_ATTN_GCN | GRU | Sau FL (Attn+GCN) | 1.281 ± 0.036 | 1.674 ± 0.051 | 8.349 ± 0.191 |
| SCAFFOLD_CNFGNN_ATTN_GCN | LSTM | Sau FL (Attn+GCN) | 1.223 ± 0.029 | 1.587 ± 0.033 | 8.197 ± 0.193 |
| STGCN_GRU_GCN | STGCN (GCN+GRU) | Centralized (STGCN) | 1.231 ± 0.039 | 1.620 ± 0.063 | 8.402 ± 0.330 |

## 2. Chi tiết theo từng khung giờ (Giai đoạn chính: Sau FL / Centralized)

| Khung giờ | Thuật toán | Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Buổi sáng (6:30–7:30) | STGCN_GRU_GCN | STGCN (GCN+GRU) | 1.286 ± 0.024 | 1.643 ± 0.028 | 7.012 ± 0.130 |
| Buổi sáng (6:30–7:30) | SCAFFOLD_CNFGNN | GRU | 1.307 ± 0.010 | 1.676 ± 0.006 | 7.000 ± 0.082 |
| Buổi sáng (6:30–7:30) | SCAFFOLD_CNFGNN | LSTM | 1.309 ± 0.011 | 1.666 ± 0.009 | 7.040 ± 0.070 |
| Buổi sáng (6:30–7:30) | SCAFFOLD_CNFGNN_ATTN_GCN | LSTM | 1.322 ± 0.025 | 1.673 ± 0.025 | 7.194 ± 0.133 |
| Buổi sáng (6:30–7:30) | SCAFFOLD_CNFGNN_ATTN_GCN | GRU | 1.373 ± 0.057 | 1.732 ± 0.056 | 7.425 ± 0.305 |
| Buổi sáng (6:30–7:30) | CNFGNN | GRU | 1.398 ± 0.004 | 1.774 ± 0.006 | 7.525 ± 0.020 |
| Buổi sáng (6:30–7:30) | CNFGNN | LSTM | 1.415 ± 0.046 | 1.783 ± 0.047 | 7.626 ± 0.234 |
| Buổi sáng (6:30–7:30) | 3trainFedProx | BiLSTM | 1.520 ± 0.007 | 2.007 ± 0.015 | 7.671 ± 0.013 |
| Buổi sáng (6:30–7:30) | 3trainFedProx | GRU | 1.530 ± 0.022 | 2.025 ± 0.033 | 7.732 ± 0.073 |
| Buổi sáng (6:30–7:30) | 3trainFedAvg | BiLSTM | 1.570 ± 0.032 | 2.048 ± 0.043 | 8.041 ± 0.122 |
| Buổi sáng (6:30–7:30) | 3trainScaf | GRU | 1.573 ± 0.018 | 1.991 ± 0.023 | 8.279 ± 0.075 |
| Buổi sáng (6:30–7:30) | 3trainFedProx | LSTM | 1.581 ± 0.016 | 2.095 ± 0.017 | 8.022 ± 0.062 |
| Buổi sáng (6:30–7:30) | 3trainScaf | BiLSTM | 1.604 ± 0.021 | 1.999 ± 0.026 | 8.499 ± 0.104 |
| Buổi sáng (6:30–7:30) | 3trainFedAvg | GRU | 1.614 ± 0.016 | 2.119 ± 0.030 | 8.225 ± 0.039 |
| Buổi sáng (6:30–7:30) | 3trainFedAvg | LSTM | 1.735 ± 0.002 | 2.251 ± 0.008 | 8.919 ± 0.016 |
| Buổi sáng (6:30–7:30) | 3trainScaf | LSTM | 1.789 ± 0.008 | 2.219 ± 0.011 | 9.513 ± 0.046 |
| Buổi trưa (12:00–13:00) | SCAFFOLD_CNFGNN | GRU | 1.169 ± 0.030 | 1.507 ± 0.033 | 7.397 ± 0.189 |
| Buổi trưa (12:00–13:00) | SCAFFOLD_CNFGNN_ATTN_GCN | LSTM | 1.176 ± 0.018 | 1.520 ± 0.020 | 7.418 ± 0.076 |
| Buổi trưa (12:00–13:00) | SCAFFOLD_CNFGNN | LSTM | 1.183 ± 0.044 | 1.526 ± 0.045 | 7.541 ± 0.284 |
| Buổi trưa (12:00–13:00) | STGCN_GRU_GCN | STGCN (GCN+GRU) | 1.211 ± 0.042 | 1.588 ± 0.072 | 7.658 ± 0.256 |
| Buổi trưa (12:00–13:00) | SCAFFOLD_CNFGNN_ATTN_GCN | GRU | 1.242 ± 0.080 | 1.599 ± 0.089 | 7.663 ± 0.453 |
| Buổi trưa (12:00–13:00) | CNFGNN | GRU | 1.354 ± 0.042 | 1.768 ± 0.049 | 8.739 ± 0.274 |
| Buổi trưa (12:00–13:00) | 3trainScaf | BiLSTM | 1.435 ± 0.021 | 1.786 ± 0.021 | 9.202 ± 0.138 |
| Buổi trưa (12:00–13:00) | CNFGNN | LSTM | 1.472 ± 0.094 | 1.914 ± 0.103 | 9.526 ± 0.619 |
| Buổi trưa (12:00–13:00) | 3trainScaf | GRU | 1.543 ± 0.285 | 1.904 ± 0.297 | 9.708 ± 1.765 |
| Buổi trưa (12:00–13:00) | 3trainScaf | LSTM | 1.573 ± 0.027 | 1.957 ± 0.027 | 10.090 ± 0.152 |
| Buổi trưa (12:00–13:00) | 3trainFedAvg | BiLSTM | 1.599 ± 0.085 | 2.073 ± 0.124 | 9.972 ± 0.436 |
| Buổi trưa (12:00–13:00) | 3trainFedAvg | GRU | 1.674 ± 0.244 | 2.118 ± 0.196 | 10.458 ± 1.777 |
| Buổi trưa (12:00–13:00) | 3trainFedAvg | LSTM | 1.780 ± 0.095 | 2.318 ± 0.130 | 10.945 ± 0.518 |
| Buổi trưa (12:00–13:00) | 3trainFedProx | GRU | 1.833 ± 0.180 | 2.265 ± 0.104 | 11.490 ± 1.530 |
| Buổi trưa (12:00–13:00) | 3trainFedProx | BiLSTM | 1.992 ± 0.024 | 2.373 ± 0.027 | 12.741 ± 0.143 |
| Buổi trưa (12:00–13:00) | 3trainFedProx | LSTM | 2.050 ± 0.038 | 2.456 ± 0.042 | 13.155 ± 0.233 |
| Buổi chiều (17:00–18:00) | SCAFFOLD_CNFGNN | GRU | 1.153 ± 0.052 | 1.520 ± 0.057 | 10.022 ± 0.641 |
| Buổi chiều (17:00–18:00) | SCAFFOLD_CNFGNN | LSTM | 1.159 ± 0.027 | 1.523 ± 0.026 | 10.472 ± 0.423 |
| Buổi chiều (17:00–18:00) | SCAFFOLD_CNFGNN_ATTN_GCN | LSTM | 1.171 ± 0.069 | 1.569 ± 0.077 | 9.979 ± 0.505 |
| Buổi chiều (17:00–18:00) | STGCN_GRU_GCN | STGCN (GCN+GRU) | 1.197 ± 0.069 | 1.629 ± 0.111 | 10.537 ± 0.691 |
| Buổi chiều (17:00–18:00) | SCAFFOLD_CNFGNN_ATTN_GCN | GRU | 1.228 ± 0.050 | 1.692 ± 0.085 | 9.958 ± 0.331 |
| Buổi chiều (17:00–18:00) | 3trainScaf | GRU | 1.326 ± 0.020 | 1.702 ± 0.024 | 10.859 ± 0.113 |
| Buổi chiều (17:00–18:00) | 3trainScaf | BiLSTM | 1.338 ± 0.022 | 1.686 ± 0.027 | 11.644 ± 0.329 |
| Buổi chiều (17:00–18:00) | CNFGNN | GRU | 1.483 ± 0.054 | 2.027 ± 0.068 | 12.892 ± 0.489 |
| Buổi chiều (17:00–18:00) | 3trainScaf | LSTM | 1.489 ± 0.011 | 1.854 ± 0.011 | 13.160 ± 0.159 |
| Buổi chiều (17:00–18:00) | CNFGNN | LSTM | 1.584 ± 0.069 | 2.159 ± 0.075 | 14.054 ± 0.662 |
| Buổi chiều (17:00–18:00) | 3trainFedAvg | GRU | 1.793 ± 0.141 | 2.398 ± 0.143 | 14.952 ± 1.137 |
| Buổi chiều (17:00–18:00) | 3trainFedAvg | BiLSTM | 1.841 ± 0.174 | 2.378 ± 0.187 | 15.813 ± 1.418 |
| Buổi chiều (17:00–18:00) | 3trainFedProx | GRU | 1.938 ± 0.069 | 2.532 ± 0.055 | 16.174 ± 0.804 |
| Buổi chiều (17:00–18:00) | 3trainFedAvg | LSTM | 1.977 ± 0.134 | 2.555 ± 0.142 | 17.045 ± 1.196 |
| Buổi chiều (17:00–18:00) | 3trainFedProx | BiLSTM | 2.238 ± 0.057 | 2.778 ± 0.066 | 19.397 ± 0.465 |
| Buổi chiều (17:00–18:00) | 3trainFedProx | LSTM | 2.319 ± 0.032 | 2.880 ± 0.044 | 20.057 ± 0.221 |
