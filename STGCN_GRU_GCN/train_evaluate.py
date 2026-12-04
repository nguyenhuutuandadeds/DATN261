"""
=============================================================================
train_evaluate.py — Huấn luyện tập trung (Centralized) STGCN + lưu/nạp model
=============================================================================
Lưu trong saved_models/<session>/stgcn_byday/:
  - model.pt       : trọng số STGCNModel
  - _meta.npz      : segs, roads, mns, mxs, adj
  - _run_info.json : kết quả test_results và train_history
=============================================================================
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as _cfg
from config import (
    ADJ_THRESHOLD,
    GRAD_CLIP,
    RANDOM_SEED,
    SEQ_LEN,
    TRAIN_RATIO,
    WEIGHT_DECAY,
    model_save_dir,
)
from data_loader import (
    build_adjacency_from_coords,
    build_aligned_train_test,
    compute_metrics,
    get_aligned_day_runs,
    normalize_per_node,
)
from models import METHOD_NAMES, STGCNModel, create_model

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def save_stgcn_model(
    model: STGCNModel,
    node_names: List[str],
    road_map: Dict[str, str],
    mns: np.ndarray,
    mxs: np.ndarray,
    adj: np.ndarray,
    session_key: str,
    method: str = "stgcn",
    run_info: Optional[dict] = None,
) -> None:
    save_dir = model_save_dir(session_key, method)
    model.save(os.path.join(save_dir, "model.pt"))
    roads = [road_map.get(s, "") for s in node_names]
    np.savez(
        os.path.join(save_dir, "_meta.npz"),
        segs=np.array(node_names),
        roads=np.array(roads),
        mns=mns.astype(np.float32),
        mxs=mxs.astype(np.float32),
        adj=adj.astype(np.float32),
    )
    if run_info is not None:
        with open(os.path.join(save_dir, "_run_info.json"), "w", encoding="utf-8") as f:
            json.dump(run_info, f, ensure_ascii=False, indent=2, default=float)
    print(f"        [SAVE] Đã lưu model.pt + _meta.npz vào {save_dir}/")


def load_run_info(session_key: str, method: str = "stgcn") -> Optional[dict]:
    path = os.path.join(model_save_dir(session_key, method), "_run_info.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_stgcn_model(
    session_key: str,
    records: list,
    method: str = "stgcn",
) -> Optional[Dict[str, Any]]:
    save_dir = model_save_dir(session_key, method)
    model_path = os.path.join(save_dir, "model.pt")
    meta_path = os.path.join(save_dir, "_meta.npz")
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None

    meta = np.load(meta_path, allow_pickle=True)
    segs = meta["segs"].tolist()
    mns = meta["mns"].astype(np.float32)
    mxs = meta["mxs"].astype(np.float32)
    adj = meta["adj"].astype(np.float32)

    node_names, runs, _, road_map = get_aligned_day_runs(records)
    if node_names != segs:
        return None
    built = build_aligned_train_test(runs, seq_len=SEQ_LEN, train_ratio=TRAIN_RATIO)
    if built is None:
        return None
    X_tr, y_tr, X_te, y_te = built

    # Re-normalize theo mns, mxs đã lưu
    X_te_n = np.zeros_like(X_te, dtype=np.float32)
    y_te_n = np.zeros_like(y_te, dtype=np.float32)
    for i in range(len(segs)):
        mn, mx = float(mns[i]), float(mxs[i])
        rng = (mx - mn) if mx != mn else 1.0
        X_te_n[:, :, i] = (X_te[:, :, i] - mn) / rng
        y_te_n[:, i] = (y_te[:, i] - mn) / (mx - mn + 1e-8)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(adj=adj, method=method).to(device)
    model.load(model_path, map_location=str(device))
    model.eval()

    pred_n = model.predict(X_te_n)
    per_node = {}
    for i, seg in enumerate(segs):
        mae, rmse, mape, _, _ = compute_metrics(pred_n[:, i], y_te_n[:, i], float(mns[i]), float(mxs[i]))
        per_node[seg] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

    print(f"        [LOAD] Nạp model.pt từ {save_dir}/")
    return {
        "model":      model,
        "node_names": segs,
        "road_map":   road_map,
        "mns":        mns,
        "mxs":        mxs,
        "adj":        adj,
        "per_node":   per_node,
    }


def _evaluate_model(
    model: STGCNModel,
    X_te_n: np.ndarray,
    y_te_n: np.ndarray,
    node_names: List[str],
    mns: np.ndarray,
    mxs: np.ndarray,
) -> Tuple[float, float, float, List[Tuple[str, float, float, float]]]:
    pred_n = model.predict(X_te_n)  # (S_te, N)
    per_node: List[Tuple[str, float, float, float]] = []
    for i, seg in enumerate(node_names):
        mae, rmse, mape, _, _ = compute_metrics(
            pred_n[:, i], y_te_n[:, i], float(mns[i]), float(mxs[i])
        )
        per_node.append((seg, mae, rmse, mape))
    avg_mae = round(float(np.mean([p[1] for p in per_node])), 3)
    avg_rmse = round(float(np.mean([p[2] for p in per_node])), 3)
    avg_mape = round(float(np.mean([p[3] for p in per_node])), 3)
    return avg_mae, avg_rmse, avg_mape, per_node


def train_stgcn(
    records: list,
    method: str = "stgcn",
    verbose: bool = True,
) -> Optional[Dict[str, Any]]:
    node_names, runs, node_coords, road_map = get_aligned_day_runs(records)
    built = build_aligned_train_test(runs, seq_len=SEQ_LEN, train_ratio=TRAIN_RATIO)
    if built is None:
        return None

    X_tr, y_tr, X_te, y_te = built
    X_tr_n, y_tr_n, X_te_n, y_te_n, mns, mxs = normalize_per_node(X_tr, y_tr, X_te, y_te)
    adj = build_adjacency_from_coords(node_names, node_coords, threshold=ADJ_THRESHOLD)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(adj=adj, method=method).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=_cfg.LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, _cfg.EPOCHS), eta_min=_cfg.LEARNING_RATE * 0.1
    )
    criterion = nn.MSELoss()

    x_tr_t = torch.tensor(X_tr_n, dtype=torch.float32).unsqueeze(-1)  # (S_tr, 3, N, 1)
    y_tr_t = torch.tensor(y_tr_n, dtype=torch.float32).unsqueeze(-1)  # (S_tr, N, 1)
    loader = DataLoader(
        TensorDataset(x_tr_t, y_tr_t),
        batch_size=_cfg.BATCH_SIZE,
        shuffle=True,
    )

    history: List[dict] = []
    num_edges = int(np.count_nonzero(adj))
    if verbose:
        print(
            f"        [STGCN] {len(node_names)} nodes, {num_edges} cạnh, "
            f"train={len(X_tr_n)}, test={len(X_te_n)}, epochs={_cfg.EPOCHS}"
        )

    for epoch in range(1, _cfg.EPOCHS + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            if GRAD_CLIP > 0:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()

        train_mse = round(float(np.mean(losses)), 6)
        avg_mae, avg_rmse, avg_mape, _ = _evaluate_model(
            model, X_te_n, y_te_n, node_names, mns, mxs
        )
        history.append({
            "epoch":     epoch,
            "train_mse": train_mse,
            "avg_MAE":   avg_mae,
            "avg_RMSE":  avg_rmse,
            "avg_MAPE":  avg_mape,
        })

        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == _cfg.EPOCHS):
            print(
                f"        Epoch {epoch:3d}/{_cfg.EPOCHS}: "
                f"train_mse={train_mse:.5f}  "
                f"MAE={avg_mae:.3f} km/h  RMSE={avg_rmse:.3f}  MAPE={avg_mape:.2f}%"
            )

    avg_mae, avg_rmse, avg_mape, per_node = _evaluate_model(
        model, X_te_n, y_te_n, node_names, mns, mxs
    )

    test_metrics = [
        {
            "method":  method,
            "segment": seg,
            "road":    road_map.get(seg, ""),
            "MAE":     mae,
            "RMSE":    rmse,
            "MAPE":    mape,
            "n_train": int(len(X_tr_n)),
            "n_test":  int(len(X_te_n)),
        }
        for seg, mae, rmse, mape in per_node
    ]

    if verbose:
        for row in test_metrics:
            print(
                f"        [STGCN   ] [{row['segment'][:35]:35s}] "
                f"MAE={row['MAE']:5.2f}  RMSE={row['RMSE']:5.2f}  "
                f"MAPE={row['MAPE']:5.1f}%"
            )

    return {
        "model":        model,
        "node_names":   node_names,
        "road_map":     road_map,
        "mns":          mns,
        "mxs":          mxs,
        "adj":          adj,
        "test_metrics": test_metrics,
        "history":      history,
        "avg_MAE":      avg_mae,
        "avg_RMSE":     avg_rmse,
        "avg_MAPE":     avg_mape,
        "epochs":       _cfg.EPOCHS,
    }


def run_one_method(
    method: str,
    session_key: str,
    records: list,
    verbose: bool = True,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    label = METHOD_NAMES.get(method, method.upper())
    print(f"\n    ── {label} ──")

    cached = None
    if not force_retrain:
        cached = load_run_info(session_key, method)
        if cached:
            loaded = load_stgcn_model(session_key, records, method=method)
            if loaded is None:
                cached = None
            else:
                segs = {m["segment"] for m in cached.get("test_metrics", [])}
                if segs != set(loaded["node_names"]):
                    cached = None

    if cached:
        print("    [CACHED] Nạp model + kết quả đã lưu (bỏ qua bước train)")
        test_metrics = cached["test_metrics"]
        history = cached["train_history"]
        epochs_used = cached.get("epochs", len(history))
    else:
        print(f"    [1/1] Huấn luyện tập trung STGCN ({_cfg.EPOCHS} epochs)...")
        trained = train_stgcn(records, method=method, verbose=verbose)
        if trained is None:
            print("    [LỖI] Không đủ dữ liệu để huấn luyện.")
            return {}
        test_metrics = trained["test_metrics"]
        history = trained["history"]
        epochs_used = trained["epochs"]

        run_info = {
            "epochs":        epochs_used,
            "test_metrics":  test_metrics,
            "train_history": history,
        }
        save_stgcn_model(
            model=trained["model"],
            node_names=trained["node_names"],
            road_map=trained["road_map"],
            mns=trained["mns"],
            mxs=trained["mxs"],
            adj=trained["adj"],
            session_key=session_key,
            method=method,
            run_info=run_info,
        )

    avg_mae = round(float(np.mean([m["MAE"] for m in test_metrics])), 3)
    avg_rmse = round(float(np.mean([m["RMSE"] for m in test_metrics])), 3)
    avg_mape = round(float(np.mean([m["MAPE"] for m in test_metrics])), 3)

    print(
        f"    → Test : MAE={avg_mae:.3f} km/h  "
        f"RMSE={avg_rmse:.3f}  MAPE={avg_mape:.2f}%"
    )

    return {
        "method":        method,
        "session":       session_key,
        "num_nodes":     len(test_metrics),
        "epochs":        epochs_used,
        "avg_MAE":       avg_mae,
        "avg_RMSE":      avg_rmse,
        "avg_MAPE":      avg_mape,
        "test_metrics":  test_metrics,
        "train_history": history,
    }
