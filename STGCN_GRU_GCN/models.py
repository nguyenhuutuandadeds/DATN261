"""
=============================================================================
models.py — Kiến trúc STGCNModel (2-layer GCN + GRU thuần many-to-one, hệ 3:1)
=============================================================================
Bỏ kiến trúc Encoder-Decoder:
  - Input: (B, 3, N, 1) — 3 bước lịch sử trên N = 13 nodes
  - Spatial block (2-layer GCN):
      A_hat = D_tilde^{-1/2} (W + I) D_tilde^{-1/2}
      Residual connection + LayerNorm tại mỗi bước thời gian -> (B, 3, N, H)
  - Temporal block (GRU thuần, many-to-one):
      nn.GRU(input_size=H, hidden_size=H, num_layers=NUM_LAYERS, batch_first=True)
      -> lấy hidden state bước cuối out[:, -1, :] -> nn.Linear(H, 1)
  - Output: (B, N, 1) — dự đoán trực tiếp 1 bước tương lai cho cả N nodes
=============================================================================
"""

import os
from typing import Dict

import numpy as np

from config import DROPOUT, HIDDEN_SIZE, NUM_LAYERS, RANDOM_SEED

try:
    import torch
    import torch.nn as nn
    torch.manual_seed(RANDOM_SEED)
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[CẢNH BÁO] PyTorch chưa cài -> pip install torch")

np.random.seed(RANDOM_SEED)

METHOD_NAMES: Dict[str, str] = {
    "stgcn": "STGCN (GCN+GRU)",
}


def normalize_adjacency(adj: np.ndarray) -> torch.Tensor:
    """
    Chuẩn hóa đối xứng Kipf & Welling (2017):
        A_tilde = W + I
        A_hat = D_tilde^{-1/2} A_tilde D_tilde^{-1/2}
    """
    n = adj.shape[0]
    a_tilde = adj.astype(np.float32) + np.eye(n, dtype=np.float32)
    deg = np.sum(a_tilde, axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    d_mat = np.diag(deg_inv_sqrt)
    a_hat = d_mat @ a_tilde @ d_mat
    return torch.tensor(a_hat, dtype=torch.float32)


class GCNLayer(nn.Module):
    """1 lớp Graph Convolution: H' = A_hat @ H @ W + b."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_hat: torch.Tensor) -> torch.Tensor:
        support = self.linear(x)
        return torch.einsum("ij,...jd->...id", adj_hat, support)


class STGCNModel(nn.Module):
    """
    STGCN (2-layer GCN + GRU thuần many-to-one, không dùng Encoder-Decoder).
      Input:  x (B, 3, N, 1)
      Output: y_hat (B, N, 1)
    """

    def __init__(
        self,
        adj: np.ndarray,
        in_dim: int = 1,
        out_dim: int = 1,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.register_buffer("adj_hat", normalize_adjacency(adj))

        # Spatial block: 2-layer GCN + skip connection từ input gốc (chống over-smoothing) + LayerNorm
        self.input_proj = nn.Linear(in_dim, hidden_size)
        self.gcn1 = GCNLayer(in_dim, hidden_size)
        self.gcn2 = GCNLayer(hidden_size, hidden_size)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.spatial_norm = nn.LayerNorm(hidden_size)

        # Temporal block: GRU thuần (many-to-one, đơn hướng)
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_size, out_dim)

    def _spatial_encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, N, in_dim) -> (B, T, N, H)"""
        h_self = self.input_proj(x)
        h1 = self.drop(self.act(self.gcn1(x, self.adj_hat)))
        h2 = self.gcn2(h1, self.adj_hat)
        return self.spatial_norm(h_self + h1 + h2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, N, 1)
        returns: (B, N, 1)
        """
        bsz, seq_len, num_nodes, _ = x.shape
        spatial_seq = self._spatial_encode(x)  # (B, 3, N, H)

        gru_in = spatial_seq.permute(0, 2, 1, 3).reshape(
            bsz * num_nodes, seq_len, self.hidden_size
        )
        out, _ = self.gru(gru_in)            # (B*N, 3, H)
        last_h = out[:, -1, :]               # (B*N, H)
        pred = self.fc(last_h)               # (B*N, 1)
        return pred.view(bsz, num_nodes, self.out_dim)

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X: (S, 3, N) hoặc (S, 3, N, 1)
        returns: (S, N) float32
        """
        self.eval()
        device = next(self.parameters()).device
        x_t = torch.tensor(X, dtype=torch.float32, device=device)
        if x_t.ndim == 3:
            x_t = x_t.unsqueeze(-1)
        y_hat = self.forward(x_t)  # (S, N, 1)
        return y_hat[:, :, 0].cpu().numpy()

    def save(self, path: str) -> None:
        fpath = path if path.endswith(".pt") else path + ".pt"
        os.makedirs(os.path.dirname(os.path.abspath(fpath)), exist_ok=True)
        torch.save(self.state_dict(), fpath)

    def load(self, path: str, map_location: str = "cpu") -> None:
        fpath = path if path.endswith(".pt") else path + ".pt"
        state = torch.load(fpath, map_location=map_location, weights_only=True)
        self.load_state_dict(state)


def create_model(adj: np.ndarray, method: str = "stgcn", **kwargs) -> STGCNModel:
    method = method.lower()
    if method != "stgcn":
        raise ValueError(f"Phương pháp không hỗ trợ: {method}. Chọn: stgcn")
    return STGCNModel(adj=adj, **kwargs)
