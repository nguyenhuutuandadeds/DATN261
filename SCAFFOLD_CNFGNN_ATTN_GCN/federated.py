"""
=============================================================================
federated.py — Alternating Training + SCAFFOLD cho CNFGNN (ServerAttnGCN)
=============================================================================
Bao gồm:
  - _train_local_model()   : Train cục bộ on-node Encoder-Decoder với h_g = 0
                             (giai đoạn Trước FL / Local)
  - CNFGNNClient           : 1 node (1 segment) lưu model + control variate c_i
                             + graph embedding h_{G,c,i}
  - ScaffoldAttnGCNServer  : Điều phối Alternating Training:
                             (1) SCAFFOLD trên các on-node Encoder-Decoder
                             (2) ClientEncode -> gửi h_{c,i} lên server
                             (3) Split Learning cho ServerAttnGCN
                             (4) Cập nhật h_{G,c,i} mới cho các client
  - run_federated()        : Hàm gọi chính từ train_evaluate.py
=============================================================================
"""

from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import config as _cfg
from config import (
    FL_CLIENT_LR,
    FL_LOCAL_EPOCHS,
    FL_ROUNDS,
    FL_SERVER_LR,
    FL_SERVER_ROUNDS,
    GRAD_CLIP,
    LEARNING_RATE,
    RANDOM_SEED,
    SCAFFOLD_CLIP,
    WEIGHT_DECAY,
)
from data_loader import compute_metrics
from models import ServerAttnGCN, TemporalEncoderDecoder

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def _clone_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _zero_param_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: torch.zeros_like(p.detach())
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def _train_local_model(
    model: TemporalEncoderDecoder,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = None,
    lr: float = None,
    weight_decay: float = WEIGHT_DECAY,
    grad_clip: float = GRAD_CLIP,
) -> None:
    """
    Train cục bộ on-node TemporalEncoderDecoder với h_g = 0 (giai đoạn Trước FL).
    Full-batch Adam giống 3trainScaf & SCAFFOLD_CNFGNN.
    """
    if epochs is None:
        epochs = _cfg.LOCAL_EPOCHS
    if lr is None:
        lr = LEARNING_RATE

    device = next(model.parameters()).device
    x_t = torch.tensor(X_train, dtype=torch.float32, device=device).unsqueeze(-1)  # (S, 3, 1)
    y_t = torch.tensor(y_train, dtype=torch.float32, device=device).view(-1, 1, 1)  # (S, 1, 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        y_hat, _ = model(x_t, h_g=None, dec_len=1)
        loss = criterion(y_hat, y_t)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()


class CNFGNNClient:
    """Đại diện cho 1 node (segment) trong Cross-Node Federated Learning."""

    def __init__(
        self,
        node_idx: int,
        node_id: str,
        model: TemporalEncoderDecoder,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        mn: float,
        mx: float,
        device: torch.device,
    ):
        self.node_idx = node_idx
        self.node_id = node_id
        self.model = model.to(device)
        self.device = device

        # (S_tr, 3, 1) và (S_tr, 1, 1)
        self.x_train = torch.tensor(X_train, dtype=torch.float32, device=device).unsqueeze(-1)
        self.y_train = torch.tensor(y_train, dtype=torch.float32, device=device).view(-1, 1, 1)
        self.last_x_train = self.x_train[:, -1:, :]

        # Lưu bản gốc cho đánh giá
        self.X_test_np = X_test
        self.y_test_np = y_test
        self.x_test = torch.tensor(X_test, dtype=torch.float32, device=device).unsqueeze(-1)
        self.last_x_test = self.x_test[:, -1:, :]

        self.mn = mn
        self.mx = mx
        self.n_train = int(len(X_train))

        # Control variate cục bộ c_i (SCAFFOLD)
        self.c_i: Dict[str, torch.Tensor] = _zero_param_dict(self.model)
        self.c_i_next: Optional[Dict[str, torch.Tensor]] = None

        # Graph embedding h_{G,c,i} hiện tại nhận từ server (khởi tạo = 0)
        self.h_g: torch.Tensor = torch.zeros(
            (self.n_train, model.hidden_size), device=device, dtype=torch.float32
        )
        self.h_c_cache: Optional[torch.Tensor] = None

    def set_weights(self, state: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(state)

    def get_weights(self) -> Dict[str, torch.Tensor]:
        return _clone_state(self.model)

    def set_graph_embedding(self, h_g: torch.Tensor) -> None:
        self.h_g = h_g.detach().clone().to(self.device)

    def compute_full_gradient(self, criterion: nn.Module) -> Dict[str, torch.Tensor]:
        """Tính full-batch gradient ∇L_i(w_global; h_{G,c,i}) cho Option I SCAFFOLD."""
        self.model.train()
        self.model.zero_grad()
        y_hat, _ = self.model(self.x_train, self.h_g, dec_len=1)
        loss = criterion(y_hat, self.y_train)
        loss.backward()
        grads = {
            name: (
                p.grad.detach().clone()
                if p.grad is not None
                else torch.zeros_like(p.detach())
            )
            for name, p in self.model.named_parameters()
            if p.requires_grad
        }
        self.model.zero_grad()
        return grads

    def local_scaffold_update(
        self,
        server_c: Dict[str, torch.Tensor],
        criterion: nn.Module,
        local_epochs: int = FL_LOCAL_EPOCHS,
        lr: float = FL_CLIENT_LR,
        weight_decay: float = WEIGHT_DECAY,
        grad_clip: float = GRAD_CLIP,
        scaffold_clip: float = SCAFFOLD_CLIP,
    ) -> float:
        """Cập nhật Encoder-Decoder cục bộ với gradient hiệu chỉnh SCAFFOLD (cố định h_g)."""
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        correction = {
            name: torch.clamp(server_c[name] - self.c_i[name], -scaffold_clip, scaffold_clip)
            for name in server_c
        }

        last_loss = 0.0
        for _ in range(local_epochs):
            optimizer.zero_grad()
            y_hat, _ = self.model(self.x_train, self.h_g, dec_len=1)
            loss = criterion(y_hat, self.y_train)
            loss.backward()
            for name, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad.add_(correction[name])
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            optimizer.step()
            last_loss = float(loss.item())
        return last_loss

    @torch.no_grad()
    def client_encode(self) -> torch.Tensor:
        """ClientEncode(i) -> h_{c,i} (S_tr, H) gửi lên server."""
        self.model.eval()
        h_c = self.model.encode(self.x_train).detach()
        self.h_c_cache = h_c
        return h_c

    def client_backward(
        self,
        h_g_from_server: torch.Tensor,
        criterion: nn.Module,
    ) -> Tuple[torch.Tensor, float]:
        """Split Learning: cố định Decoder, tính ∂L_i / ∂h_{G,c,i} gửi lại server."""
        self.model.train()
        h_g_var = h_g_from_server.detach().clone().requires_grad_(True)
        h_c = self.h_c_cache.detach()
        y_hat = self.model.decode(self.last_x_train, h_c, h_g_var, dec_len=1)
        loss = criterion(y_hat, self.y_train)
        grad_h_g = torch.autograd.grad(loss, h_g_var, retain_graph=False)[0]
        return grad_h_g.detach(), float(loss.item())


class ScaffoldAttnGCNServer:
    """Điều phối Alternating Training + SCAFFOLD + Split Learning cho ServerAttnGCN."""

    def __init__(
        self,
        clients: List[CNFGNNClient],
        server_gn: ServerAttnGCN,
        device: torch.device,
        client_lr: float = FL_CLIENT_LR,
        server_lr: float = FL_SERVER_LR,
    ):
        self.clients = clients
        self.server_gn = server_gn.to(device)
        self.device = device
        self.client_lr = client_lr
        self.server_lr = server_lr
        self.criterion = nn.MSELoss()

        self.gn_optimizer = torch.optim.Adam(
            self.server_gn.parameters(),
            lr=server_lr,
            weight_decay=WEIGHT_DECAY,
        )
        self.server_c: Dict[str, torch.Tensor] = _zero_param_dict(clients[0].model)
        self.round_log: List[dict] = []

    def aggregate(self) -> Dict[str, torch.Tensor]:
        total_n = float(sum(c.n_train for c in self.clients)) or 1.0
        keys = list(self.clients[0].get_weights().keys())
        agg: Dict[str, torch.Tensor] = {}
        for k in keys:
            acc = None
            for c in self.clients:
                w = c.n_train / total_n
                tensor = c.model.state_dict()[k].detach().float() * w
                acc = tensor if acc is None else acc + tensor
            agg[k] = acc.to(self.clients[0].model.state_dict()[k].dtype)
        return agg

    def broadcast(self, global_w: Dict[str, torch.Tensor]) -> None:
        for c in self.clients:
            c.set_weights(deepcopy(global_w))

    @torch.no_grad()
    def evaluate_all_clients_with_loss(self) -> Tuple[List[Tuple[str, float, float, float]], float]:
        """
        Đánh giá end-to-end trên tập test:
          1. Từng client encode x_test -> h_c_i
          2. ServerAttnGCN tổng hợp không gian -> h_g_all
          3. Từng client decode 1 bước -> tính MAE, RMSE, MAPE (km/h) và MSE loss (chuẩn hóa)
        """
        self.server_gn.eval()
        h_c_list = []
        for c in self.clients:
            c.model.eval()
            h_c_list.append(c.model.encode(c.x_test))
        h_c_all = torch.stack(h_c_list, dim=1)  # (S_te, N, H)
        h_g_all = self.server_gn(h_c_all)       # (S_te, N, H)

        results: List[Tuple[str, float, float, float]] = []
        mse_losses: List[float] = []
        for idx, c in enumerate(self.clients):
            y_hat = c.model.decode(
                c.last_x_test, h_c_all[:, idx, :], h_g_all[:, idx, :], dec_len=1
            )
            pred_n = y_hat[:, 0, 0].cpu().numpy()
            mse_losses.append(float(np.mean((pred_n - c.y_test_np) ** 2)))
            mae, rmse, mape, _, _ = compute_metrics(pred_n, c.y_test_np, c.mn, c.mx)
            results.append((c.node_id, mae, rmse, mape))
        avg_val_loss = float(np.mean(mse_losses)) if mse_losses else 0.0
        return results, avg_val_loss

    def evaluate_all_clients(self) -> List[Tuple[str, float, float, float]]:
        results, _ = self.evaluate_all_clients_with_loss()
        return results

    def run(
        self,
        fl_rounds: int = FL_ROUNDS,
        local_epochs: int = FL_LOCAL_EPOCHS,
        server_rounds: int = FL_SERVER_ROUNDS,
        verbose: bool = True,
    ) -> List[dict]:
        if verbose:
            print(
                f"        [SCAFFOLD + CNFGNN (Attn+GCN, drop={self.server_gn.dropout_rate:g})] "
                f"{len(self.clients)} clients, "
                f"R_g={fl_rounds}, R_c={local_epochs}, R_s={server_rounds}"
            )

        # Warm-start: khởi tạo global_w từ trung bình các model đã train cục bộ
        global_w = self.aggregate()
        self.broadcast(global_w)

        for r in range(1, fl_rounds + 1):
            # Cosine decay cho client_lr và server_lr (đồng nhất SCAFFOLD_CNFGNN)
            progress = (r - 1) / max(1, fl_rounds - 1)
            lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))
            cur_client_lr = self.client_lr * lr_scale
            cur_server_lr = self.server_lr * lr_scale
            for pg in self.gn_optimizer.param_groups:
                pg["lr"] = cur_server_lr

            # (1) SCAFFOLD trên các on-node Encoder-Decoder (cố định h_g)
            for c in self.clients:
                c.c_i_next = c.compute_full_gradient(self.criterion)

            client_losses: List[float] = []
            for c in self.clients:
                c_loss = c.local_scaffold_update(
                    server_c=self.server_c,
                    criterion=self.criterion,
                    local_epochs=local_epochs,
                    lr=cur_client_lr,
                )
                client_losses.append(c_loss)
            train_loss = round(float(np.mean(client_losses)), 6)

            global_w = self.aggregate()
            self.broadcast(global_w)

            total_n = float(sum(c.n_train for c in self.clients)) or 1.0
            for c in self.clients:
                assert c.c_i_next is not None
                c.c_i = c.c_i_next
                c.c_i_next = None
            self.server_c = {
                k: sum((c.n_train / total_n) * c.c_i[k] for c in self.clients)
                for k in self.server_c
            }

            # (2) Temporal encoding update: h_{c,i} <- ClientEncode(i)
            h_c_all = torch.stack([c.client_encode() for c in self.clients], dim=1)

            # (3) Split Learning cho ServerAttnGCN
            self.server_gn.train()
            server_loss = 0.0
            for _ in range(server_rounds):
                self.gn_optimizer.zero_grad()
                h_g_all = self.server_gn(h_c_all)
                grads_list = []
                step_losses = []
                for idx, c in enumerate(self.clients):
                    grad_i, loss_i = c.client_backward(h_g_all[:, idx, :], self.criterion)
                    grads_list.append(grad_i)
                    step_losses.append(loss_i)
                server_loss = float(np.mean(step_losses))
                grad_h_g_all = torch.stack(grads_list, dim=1) / float(len(self.clients))
                h_g_all.backward(grad_h_g_all)
                if GRAD_CLIP > 0:
                    nn.utils.clip_grad_norm_(self.server_gn.parameters(), GRAD_CLIP)
                self.gn_optimizer.step()

            # (4) Cập nhật h_{G,c,i} mới cho các client
            self.server_gn.eval()
            with torch.no_grad():
                updated_h_g = self.server_gn(h_c_all)
            for idx, c in enumerate(self.clients):
                c.set_graph_embedding(updated_h_g[:, idx, :])

            # Đánh giá cuối vòng
            evals, val_loss = self.evaluate_all_clients_with_loss()
            val_loss = round(val_loss, 6)
            server_loss = round(server_loss, 6)
            avg_mae = round(float(np.mean([e[1] for e in evals])), 3)
            avg_rmse = round(float(np.mean([e[2] for e in evals])), 3)
            avg_mape = round(float(np.mean([e[3] for e in evals])), 3)

            self.round_log.append({
                "round":       r,
                "train_loss":  train_loss,
                "val_loss":    val_loss,
                "server_loss": server_loss,
                "avg_MAE":     avg_mae,
                "avg_RMSE":    avg_rmse,
                "avg_MAPE":    avg_mape,
            })

            if verbose and (r == 1 or r % 5 == 0 or r == fl_rounds):
                print(
                    f"        FL Round {r:2d}/{fl_rounds}: "
                    f"train_loss={train_loss:.5f}  val_loss={val_loss:.5f}  "
                    f"MAE={avg_mae:.3f} km/h  "
                    f"RMSE={avg_rmse:.3f}  "
                    f"MAPE={avg_mape:.2f}%"
                )

        return self.round_log


def run_federated(
    method: str,
    node_data: Dict[str, dict],
    adj: np.ndarray,
    fl_rounds: int = None,
    local_epochs: int = None,
    server_rounds: int = None,
    verbose: bool = True,
) -> Tuple[List[dict], List[dict], ServerAttnGCN]:
    """Chạy Alternating Training (SCAFFOLD + ServerAttnGCN) cho 1 session × 1 phương pháp."""
    if fl_rounds is None:
        fl_rounds = _cfg.FL_ROUNDS
    if local_epochs is None:
        local_epochs = _cfg.FL_LOCAL_EPOCHS
    if server_rounds is None:
        server_rounds = _cfg.FL_SERVER_ROUNDS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seg_names = list(node_data.keys())
    clients: List[CNFGNNClient] = []
    for idx, seg in enumerate(seg_names):
        d = node_data[seg]
        clients.append(
            CNFGNNClient(
                node_idx=idx,
                node_id=seg,
                model=d["model"],
                X_train=d["X_tr"],
                y_train=d["y_tr"],
                X_test=d["X_te"],
                y_test=d["y_te"],
                mn=d["mn"],
                mx=d["mx"],
                device=device,
            )
        )

    if not clients:
        return [], [], ServerAttnGCN(adj=adj, dropout=_cfg.DROPOUT)

    torch.manual_seed(RANDOM_SEED)
    server_gn = ServerAttnGCN(
        node_dim=_cfg.HIDDEN_SIZE,
        num_heads=_cfg.ATTN_NUM_HEADS,
        gcn_num_layers=_cfg.GCN_NUM_LAYERS,
        dropout=_cfg.DROPOUT,
        adj=adj,
    )
    server = ScaffoldAttnGCNServer(
        clients=clients,
        server_gn=server_gn,
        device=device,
        client_lr=_cfg.FL_CLIENT_LR,
        server_lr=_cfg.FL_SERVER_LR,
    )
    round_log = server.run(
        fl_rounds=fl_rounds,
        local_epochs=local_epochs,
        server_rounds=server_rounds,
        verbose=verbose,
    )

    final_evals = server.evaluate_all_clients()
    fl_metrics: List[dict] = []
    for seg, mae, rmse, mape in final_evals:
        local_mae = node_data[seg].get("local_mae", 0.0)
        local_rmse = node_data[seg].get("local_rmse", 0.0)
        fl_metrics.append({
            "method":     method,
            "fl_algo":    _cfg.FL_ALGO,
            "dropout":    _cfg.DROPOUT,
            "segment":    seg,
            "MAE_local":  local_mae,
            "RMSE_local": local_rmse,
            "MAE_fl":     mae,
            "RMSE_fl":    rmse,
            "MAPE_fl":    mape,
            "delta_MAE":  round(local_mae - mae, 3),
        })

    return fl_metrics, round_log, server.server_gn
