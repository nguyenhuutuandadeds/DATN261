"""
=============================================================================
models.py — Kiến trúc CNFGNN thuần (không dùng SCAFFOLD) trên hệ quy chiếu 3:1
=============================================================================
  1. TemporalEncoderDecoder (On-node / Client):
     - Hỗ trợ GRU hoặc LSTM (đơn hướng, KHÔNG dùng BiLSTM).
     - Encoder nhận 3 mốc lịch sử (B, 3, 1) -> hidden state cục bộ h_{c,i} (B, H).
     - Decoder nhận mốc cuối của Encoder x_{i,2} và trạng thái khởi tạo
       nối [h_{c,i}; h_{G,c,i}] (B, 2H), dự đoán 1 bước tiếp theo t_3 (B, 1).
  2. ServerGraphNetwork (On-server):
     - Graph Network (GN) với residual connections + LayerNorm + MLP.
     - Nhận {h_{c,i}} (B, N, H) + ma trận kề W -> trả về {h_{G,c,i}} (B, N, H).
=============================================================================
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    DEC_LEN,
    GN_EDGE_DIM,
    GN_GLOBAL_DIM,
    GN_MLP_HIDDEN,
    GN_NUM_LAYERS,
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


def _build_mlp(in_dim: int, hidden_dims: Tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU(inplace=True))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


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


class GNBlock(nn.Module):
    """1 lớp Graph Network với residual connections & LayerNorm (CNFGNN Section 3.2.2)."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        global_in_dim: int,
        node_out_dim: int,
        edge_out_dim: int,
        global_out_dim: int,
        mlp_hidden: Tuple[int, ...] = GN_MLP_HIDDEN,
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.node_in_dim = node_in_dim
        self.node_out_dim = node_out_dim
        self.edge_in_dim = edge_in_dim
        self.edge_out_dim = edge_out_dim
        self.global_in_dim = global_in_dim
        self.global_out_dim = global_out_dim

        self.phi_e = _build_mlp(
            edge_in_dim + 2 * node_in_dim + global_in_dim,
            mlp_hidden,
            edge_out_dim,
        )
        self.phi_v = _build_mlp(
            edge_out_dim + node_in_dim + global_in_dim,
            mlp_hidden,
            node_out_dim,
        )
        self.phi_u = _build_mlp(
            edge_out_dim + node_out_dim + global_in_dim,
            mlp_hidden,
            global_out_dim,
        )
        self.node_norm = nn.LayerNorm(node_out_dim)

    def forward(
        self,
        v: torch.Tensor,
        e: torch.Tensor,
        u: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, num_nodes, _ = v.shape
        num_edges = src_idx.shape[0]

        v_src = v[:, src_idx, :]
        v_dst = v[:, dst_idx, :]
        u_e = u.unsqueeze(1).expand(bsz, num_edges, self.global_in_dim)

        e_new = self.phi_e(torch.cat([e, v_dst, v_src, u_e], dim=-1))
        if self.use_residual and self.edge_in_dim == self.edge_out_dim:
            e_new = e_new + e

        e_agg_node = torch.zeros(
            bsz, num_nodes, self.edge_out_dim, device=v.device, dtype=v.dtype
        )
        dst_expand = dst_idx.view(1, num_edges, 1).expand(bsz, num_edges, self.edge_out_dim)
        e_agg_node.scatter_add_(1, dst_expand, e_new)

        u_v = u.unsqueeze(1).expand(bsz, num_nodes, self.global_in_dim)
        v_new = self.phi_v(torch.cat([e_agg_node, v, u_v], dim=-1))
        if self.use_residual and self.node_in_dim == self.node_out_dim:
            v_new = self.node_norm(v_new + v)
        else:
            v_new = self.node_norm(v_new)

        e_agg_u = e_new.mean(dim=1)
        v_agg_u = v_new.mean(dim=1)
        u_new = self.phi_u(torch.cat([e_agg_u, v_agg_u, u], dim=-1))
        if self.use_residual and self.global_in_dim == self.global_out_dim:
            u_new = u_new + u

        return v_new, e_new, u_new


class ServerGraphNetwork(nn.Module):
    """
    Server-side 2-layer Graph Network với residual connections.
      Input:  h_c_all (B, N, H)
      Output: h_g_all (B, N, H)
    """

    def __init__(
        self,
        node_dim: int = HIDDEN_SIZE,
        edge_dim: int = GN_EDGE_DIM,
        global_dim: int = GN_GLOBAL_DIM,
        num_layers: int = GN_NUM_LAYERS,
        mlp_hidden: Tuple[int, ...] = GN_MLP_HIDDEN,
        adj: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.global_dim = global_dim
        self.num_layers = num_layers

        layers: List[GNBlock] = []
        for idx in range(num_layers):
            layers.append(
                GNBlock(
                    node_in_dim=node_dim,
                    edge_in_dim=1 if idx == 0 else edge_dim,
                    global_in_dim=0 if idx == 0 else global_dim,
                    node_out_dim=node_dim,
                    edge_out_dim=edge_dim,
                    global_out_dim=global_dim,
                    mlp_hidden=mlp_hidden,
                    use_residual=True,
                )
            )
        self.layers = nn.ModuleList(layers)

        if adj is not None:
            self.register_graph(adj)
        else:
            self.register_buffer("src_idx", torch.empty(0, dtype=torch.long))
            self.register_buffer("dst_idx", torch.empty(0, dtype=torch.long))
            self.register_buffer("edge_weight", torch.empty(0, 1, dtype=torch.float32))

    def register_graph(self, adj) -> None:
        if not isinstance(adj, torch.Tensor):
            adj = torch.tensor(adj, dtype=torch.float32)
        nz = torch.nonzero(adj > 0, as_tuple=False)
        if nz.numel() == 0:
            n = adj.shape[0]
            src = torch.arange(n, dtype=torch.long)
            dst = torch.arange(n, dtype=torch.long)
            w = torch.ones((n, 1), dtype=torch.float32)
        else:
            src = nz[:, 0].long()
            dst = nz[:, 1].long()
            w = adj[src, dst].float().unsqueeze(-1)
        self.register_buffer("src_idx", src)
        self.register_buffer("dst_idx", dst)
        self.register_buffer("edge_weight", w)

    def forward(self, h_c_all: torch.Tensor) -> torch.Tensor:
        bsz = h_c_all.shape[0]
        v = h_c_all
        e = self.edge_weight.unsqueeze(0).expand(bsz, -1, -1)
        u = torch.empty((bsz, 0), device=h_c_all.device, dtype=h_c_all.dtype)
        for layer in self.layers:
            v, e, u = layer(v, e, u, self.src_idx, self.dst_idx)
        return v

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
