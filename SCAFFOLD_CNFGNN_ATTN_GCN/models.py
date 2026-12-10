"""
=============================================================================
models.py — Kiến trúc SCAFFOLD + CNFGNN (Server Attention + GCN) trên hệ 3:1
=============================================================================
  1. TemporalEncoderDecoder (On-node / Client):
     - Hỗ trợ GRU hoặc LSTM (đơn hướng, KHÔNG dùng BiLSTM).
     - Encoder nhận 3 mốc lịch sử (B, 3, 1) -> hidden state cục bộ h_{c,i} (B, H).
     - Decoder nhận mốc cuối của Encoder x_{i,2} và trạng thái khởi tạo
       nối [h_{c,i}; h_{G,c,i}] (B, 2H), dự đoán 1 bước tiếp theo t_3 (B, 1).
  2. ServerAttnGCN (On-server):
     - Thay thế 2-layer GNBlock bằng Multi-Head Self-Attention + 1-layer GCN.
     - Chuẩn hóa ma trận kề: A_tilde = W + I_N, A_hat = D_tilde^{-1/2} A_tilde D_tilde^{-1/2}.
     - H_attn = LayerNorm(H_c + Dropout(MHA(H_c, H_c, H_c)))
     - H_G    = LayerNorm(H_attn + Dropout(ReLU(GCN(H_attn, A_hat))))
     - Input:  h_c_all (B, N, H) -> Output: h_g_all (B, N, H).
=============================================================================
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

import config as _cfg
from config import (
    ATTN_NUM_HEADS,
    DEC_LEN,
    GCN_NUM_LAYERS,
    HIDDEN_SIZE,
    NUM_LAYERS,
    RANDOM_SEED,
)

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
    "gru":  "GRU",
    "lstm": "LSTM",
}


class TemporalEncoderDecoder(nn.Module):
    """
    On-node Temporal Encoder-Decoder (GRU hoặc LSTM, đơn hướng — KHÔNG dùng BiLSTM).
    Cửa sổ 3:1 (ENC_LEN = 3 -> DEC_LEN = 1).
    """

    def __init__(
        self,
        rnn_type: str = "gru",
        in_dim: int = 1,
        out_dim: int = 1,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dec_len: int = DEC_LEN,
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        if self.rnn_type not in ("gru", "lstm"):
            raise ValueError(
                f"Chỉ hỗ trợ 'gru' hoặc 'lstm' (không dùng BiLSTM), nhận được: {rnn_type}"
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dec_hidden_size = hidden_size * 2  # concat [h_{c,i}; h_{G,c,i}]
        self.dec_len = dec_len

        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        self.encoder = rnn_cls(
            input_size=in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.decoder = rnn_cls(
            input_size=out_dim,
            hidden_size=self.dec_hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.output_proj = nn.Linear(self.dec_hidden_size, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encoder nhận 3 mốc lịch sử:
          x: (B, 3, in_dim) -> h_c: (B, hidden_size)
        """
        if self.rnn_type == "gru":
            _, h_n = self.encoder(x)
            return h_n[-1]
        _, (h_n, _) = self.encoder(x)
        return h_n[-1]

    def decode(
        self,
        last_input: torch.Tensor,
        h_c: torch.Tensor,
        h_g: torch.Tensor,
        dec_len: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Decoder nhận mốc cuối của Encoder x[:, -1:, :] + trạng thái khởi tạo [h_c; h_g]:
          last_input: (B, 1, out_dim)
          h_c:        (B, hidden_size)
          h_g:        (B, hidden_size)
          returns y_hat: (B, dec_len, out_dim)
        """
        steps = dec_len if dec_len is not None else self.dec_len
        h_cat = torch.cat([h_c, h_g], dim=-1)  # (B, 2*H)
        h_init = h_cat.unsqueeze(0).repeat(self.num_layers, 1, 1)  # (num_layers, B, 2*H)

        if self.rnn_type == "gru":
            state = h_init
        else:
            c_init = torch.zeros_like(h_init)
            state = (h_init, c_init)

        cur_in = last_input
        preds: List[torch.Tensor] = []
        for _ in range(steps):
            out, state = self.decoder(cur_in, state)
            step_pred = self.output_proj(out)  # (B, 1, out_dim)
            preds.append(step_pred)
            cur_in = step_pred

        return torch.cat(preds, dim=1)  # (B, dec_len, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        h_g: Optional[torch.Tensor] = None,
        dec_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, 3, in_dim)
        h_g: (B, hidden_size) hoặc None (mặc định 0 -> chế độ Local trước FL)
        returns: (y_hat (B, dec_len, out_dim), h_c (B, hidden_size))
        """
        h_c = self.encode(x)
        if h_g is None:
            h_g = torch.zeros_like(h_c)
        last_input = x[:, -1:, : self.out_dim]
        y_hat = self.decode(last_input, h_c, h_g, dec_len=dec_len)
        return y_hat, h_c

    @torch.no_grad()
    def predict(self, X: np.ndarray, h_g: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Dự báo 1 bước cho 1 node:
          X: (S, 3) hoặc (S, 3, 1)
          h_g: (S, H) hoặc None
          returns: (S,) float32
        """
        self.eval()
        device = next(self.parameters()).device
        x_t = torch.tensor(X, dtype=torch.float32, device=device)
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(-1)
        h_g_t = (
            torch.tensor(h_g, dtype=torch.float32, device=device)
            if h_g is not None
            else None
        )
        y_hat, _ = self.forward(x_t, h_g_t, dec_len=1)
        return y_hat[:, 0, 0].cpu().numpy()

    def get_weights(self) -> Dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def set_weights(self, d: Dict[str, np.ndarray]) -> None:
        device = next(self.parameters()).device
        self.load_state_dict(
            {k: torch.tensor(v, device=device) for k, v in d.items()}
        )

    def save(self, path: str) -> None:
        fpath = path if path.endswith(".pt") else path + ".pt"
        os.makedirs(os.path.dirname(os.path.abspath(fpath)), exist_ok=True)
        torch.save(self.state_dict(), fpath)

    def load(self, path: str, map_location: str = "cpu") -> None:
        fpath = path if path.endswith(".pt") else path + ".pt"
        state = torch.load(fpath, map_location=map_location, weights_only=True)
        self.load_state_dict(state)


class GCNLayer(nn.Module):
    """1 lớp Graph Convolutional Network: H' = A_hat @ H @ W + b."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor, adj_hat: torch.Tensor) -> torch.Tensor:
        """
        x:       (B, N, in_dim)
        adj_hat: (N, N)
        returns: (B, N, out_dim)
        """
        support = self.linear(x)  # (B, N, out_dim)
        out = torch.matmul(adj_hat, support)  # (B, N, out_dim)
        return out + self.bias


class ServerAttnGCN(nn.Module):
    """
    Server-side Spatial Module: Multi-Head Self-Attention + GCN (mặc định 1 lớp).
      Input:  h_c_all (B, N, H)
      Output: h_g_all (B, N, H)
    Hoàn toàn tương thích về shape và interface với ServerGraphNetwork.
    """

    def __init__(
        self,
        node_dim: int = HIDDEN_SIZE,
        num_heads: int = ATTN_NUM_HEADS,
        gcn_num_layers: int = GCN_NUM_LAYERS,
        dropout: Optional[float] = None,
        adj: Optional[np.ndarray] = None,
    ):
        super().__init__()
        if dropout is None:
            dropout = _cfg.DROPOUT

        self.node_dim = node_dim
        self.num_heads = num_heads
        self.gcn_num_layers = gcn_num_layers
        self.dropout_rate = float(dropout)

        # Khối Multi-Head Self-Attention
        self.mha = nn.MultiheadAttention(
            embed_dim=node_dim,
            num_heads=num_heads,
            dropout=self.dropout_rate,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(self.dropout_rate)
        self.attn_norm = nn.LayerNorm(node_dim)

        # Khối GCN (mặc định 1 lớp) với Residual + LayerNorm
        self.gcn_layers = nn.ModuleList(
            [GCNLayer(node_dim, node_dim) for _ in range(gcn_num_layers)]
        )
        self.gcn_norms = nn.ModuleList(
            [nn.LayerNorm(node_dim) for _ in range(gcn_num_layers)]
        )
        self.gcn_act = nn.ReLU()
        self.gcn_dropout = nn.Dropout(self.dropout_rate)

        if adj is not None:
            self.register_graph(adj)
        else:
            self.register_buffer("adj_hat", torch.empty(0, 0, dtype=torch.float32))

    def register_graph(self, adj) -> None:
        """
        Chuẩn hóa ma trận kề cho GCN:
            A_tilde = W + I_N
            A_hat   = D_tilde^{-1/2} A_tilde D_tilde^{-1/2}
        """
        if not isinstance(adj, torch.Tensor):
            adj_t = torch.tensor(adj, dtype=torch.float32)
        else:
            adj_t = adj.detach().clone().float()

        n = adj_t.shape[0]
        if n == 0:
            self.register_buffer("adj_hat", torch.empty(0, 0, dtype=torch.float32))
            return

        eye = torch.eye(n, dtype=torch.float32, device=adj_t.device)
        a_tilde = adj_t + eye
        deg = a_tilde.sum(dim=1)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-12), -0.5)
        adj_hat = deg_inv_sqrt.unsqueeze(1) * a_tilde * deg_inv_sqrt.unsqueeze(0)
        self.register_buffer("adj_hat", adj_hat)

    def forward(self, h_c_all: torch.Tensor) -> torch.Tensor:
        """
        h_c_all: (B, N, H) -> h_g_all: (B, N, H)
        """
        # 1. Multi-Head Self-Attention + Residual + LayerNorm
        attn_out, _ = self.mha(h_c_all, h_c_all, h_c_all, need_weights=False)
        h = self.attn_norm(h_c_all + self.attn_dropout(attn_out))

        # 2. GCN + ReLU + Dropout + Residual + LayerNorm
        adj_hat = self.adj_hat.to(device=h.device, dtype=h.dtype)
        for gcn, norm in zip(self.gcn_layers, self.gcn_norms):
            gcn_out = gcn(h, adj_hat)
            gcn_out = self.gcn_dropout(self.gcn_act(gcn_out))
            h = norm(h + gcn_out)

        return h

    def save(self, path: str) -> None:
        fpath = path if path.endswith(".pt") else path + ".pt"
        os.makedirs(os.path.dirname(os.path.abspath(fpath)), exist_ok=True)
        torch.save(self.state_dict(), fpath)

    def load(self, path: str, map_location: str = "cpu") -> None:
        fpath = path if path.endswith(".pt") else path + ".pt"
        state = torch.load(fpath, map_location=map_location, weights_only=True)
        self.load_state_dict(state)


def create_model(method: str, **kwargs) -> TemporalEncoderDecoder:
    method = method.lower()
    if method not in ("gru", "lstm"):
        raise ValueError(f"Phương pháp không hỗ trợ: {method}. Chọn: gru | lstm")
    return TemporalEncoderDecoder(rnn_type=method, **kwargs)
