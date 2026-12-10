"""
=============================================================================
train_evaluate.py — Điều phối train cục bộ + SCAFFOLD CNFGNN (Attn+GCN)
=============================================================================
Cơ chế lưu/nạp model trong saved_models/<session>/<method>_scaffold_cnfgnn_attngcn[_nodrop]_byday/:
  - <segment_hash>.pt       : trọng số TemporalEncoderDecoder của từng node
  - <segment_hash>_meta.npz : metadata chuẩn hóa (mn, mx, seg)
  - _seg_map.npz            : ánh xạ seg -> fname + ma trận kề adj
  - server_attn_gcn.pt      : trọng số ServerAttnGCN
  - _run_info.json          : kết quả local, FL, round_log và thời gian train
=============================================================================
"""

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import config as _cfg
from config import (
    ADJ_THRESHOLD,
    RANDOM_SEED,
    SEQ_LEN,
    TRAIN_RATIO,
    model_save_dir,
)
from data_loader import (
    build_adjacency_from_coords,
    build_aligned_train_test,
    compute_metrics,
    get_aligned_day_runs,
    normalize_per_node,
)
from federated import _train_local_model, run_federated
from models import METHOD_NAMES, ServerAttnGCN, create_model

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def _seg_filename(seg: str) -> str:
    return hashlib.md5(seg.encode("utf-8")).hexdigest()[:12]


def _sync_time() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


# =============================================================================
# 1. LƯU / NẠP MODEL & METADATA
# =============================================================================

def save_node_models(
    node_data: Dict[str, dict],
    server_gn: ServerAttnGCN,
    adj: np.ndarray,
    session_key: str,
    method: str,
    run_info: Optional[dict] = None,
) -> int:
    save_dir = model_save_dir(session_key, method)
    count = 0
    for seg, d in node_data.items():
        fname = _seg_filename(seg)
        path = os.path.join(save_dir, fname)
        d["model"].save(path)
        meta_path = path + "_meta.npz"
        np.savez(
            meta_path,
            mn=np.array([d["mn"]], dtype=np.float32),
            mx=np.array([d["mx"]], dtype=np.float32),
            seg=np.array([seg]),
        )
        count += 1

    segs = list(node_data.keys())
    fnames = [_seg_filename(s) for s in segs]
    np.savez(
        os.path.join(save_dir, "_seg_map.npz"),
        segs=np.array(segs),
        fnames=np.array(fnames),
        adj=adj.astype(np.float32),
    )

    server_gn.save(os.path.join(save_dir, "server_attn_gcn.pt"))

    if run_info is not None:
        with open(os.path.join(save_dir, "_run_info.json"), "w", encoding="utf-8") as f:
            json.dump(run_info, f, ensure_ascii=False, indent=2, default=float)

    print(f"        [SAVE] Đã lưu {count} client model + server_attn_gcn.pt vào {save_dir}/")
    return count


def build_run_info(
    method: str,
    node_data: Dict[str, dict],
    fl_metrics: List[dict],
    round_log: List[dict],
    local_train_time_s: float = 0.0,
    fl_train_time_s: float = 0.0,
    total_train_time_s: float = 0.0,
) -> dict:
    return {
        "fl_rounds":          len(round_log),
        "dropout":            float(_cfg.DROPOUT),
        "local_train_time_s": round(float(local_train_time_s), 4),
        "fl_train_time_s":    round(float(fl_train_time_s), 4),
        "total_train_time_s": round(float(total_train_time_s), 4),
        "local_metrics": [
            {
                "method":     method,
                "segment":    seg,
                "road":       d["road"],
                "MAE_local":  d["local_mae"],
                "RMSE_local": d["local_rmse"],
                "MAPE_local": d["local_mape"],
                "n_train":    d["train_size"],
                "n_test":     d["test_size"],
            }
            for seg, d in node_data.items()
        ],
        "fl_metrics": fl_metrics,
        "round_log":  round_log,
    }


def load_run_info(session_key: str, method: str) -> Optional[dict]:
    path = os.path.join(model_save_dir(session_key, method), "_run_info.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_node_models(
    session_key: str,
    method: str,
    records: list,
) -> Optional[Tuple[Dict[str, dict], ServerAttnGCN, np.ndarray]]:
    """
    Nạp weights của tất cả client + ServerAttnGCN + ma trận kề W.
    Trả về (node_data, server_gn, adj) hoặc None nếu thiếu file.
    """
    save_dir = model_save_dir(session_key, method)
    map_path = os.path.join(save_dir, "_seg_map.npz")
    gn_path = os.path.join(save_dir, "server_attn_gcn.pt")
    if not os.path.exists(map_path) or not os.path.exists(gn_path):
        return None

    data = np.load(map_path, allow_pickle=True)
    segs = data["segs"].tolist()
    fnames = data["fnames"].tolist()
    adj = data["adj"].astype(np.float32)

    node_names, runs, _, road_map = get_aligned_day_runs(records)
    if node_names != segs:
        return None
    built = build_aligned_train_test(runs, seq_len=SEQ_LEN, train_ratio=TRAIN_RATIO)
    if built is None:
        return None
    X_tr, y_tr, X_te, y_te = built
    normalize_per_node(X_tr, y_tr, X_te, y_te)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    server_gn = ServerAttnGCN(
        node_dim=_cfg.HIDDEN_SIZE,
        num_heads=_cfg.ATTN_NUM_HEADS,
        gcn_num_layers=_cfg.GCN_NUM_LAYERS,
        dropout=_cfg.DROPOUT,
        adj=adj,
    ).to(device)
    server_gn.load(gn_path, map_location=str(device))
    server_gn.eval()

    result: Dict[str, dict] = {}
    for idx, (seg, fname) in enumerate(zip(segs, fnames)):
        path = os.path.join(save_dir, fname)
        if not os.path.exists(path + ".pt") or not os.path.exists(path + "_meta.npz"):
            return None
        meta = np.load(path + "_meta.npz", allow_pickle=True)
        mn = float(meta["mn"][0])
        mx = float(meta["mx"][0])

        model = create_model(method).to(device)
        model.load(path, map_location=str(device))
        model.eval()

        rng = (mx - mn) if mx != mn else 1.0
        xtr_i = ((X_tr[:, :, idx] - mn) / rng).astype(np.float32)
        xte_i = ((X_te[:, :, idx] - mn) / rng).astype(np.float32)
        ytr_i = ((y_tr[:, idx] - mn) / (mx - mn + 1e-8)).astype(np.float32)
        yte_i = ((y_te[:, idx] - mn) / (mx - mn + 1e-8)).astype(np.float32)

        result[seg] = {
            "model":         model,
            "X_tr":          xtr_i,
            "y_tr":          ytr_i,
            "X_te":          xte_i,
            "y_te":          yte_i,
            "mn":            mn,
            "mx":            mx,
            "local_mae":     0.0,
            "local_rmse":    0.0,
            "local_mape":    0.0,
            "road":          road_map.get(seg, ""),
            "num_timesteps": int(sum(len(r) for r in runs)),
            "train_size":    int(len(xtr_i)),
            "test_size":     int(len(xte_i)),
        }

    # Đánh giá end-to-end với server_gn để điền chỉ số sau FL khi nạp cache cho predict.py
    with torch.no_grad():
        h_c_list = []
        for seg in segs:
            x_te_t = torch.tensor(result[seg]["X_te"], dtype=torch.float32, device=device).unsqueeze(-1)
            h_c_list.append(result[seg]["model"].encode(x_te_t))
        h_c_all = torch.stack(h_c_list, dim=1)
        h_g_all = server_gn(h_c_all)
        for idx, seg in enumerate(segs):
            d = result[seg]
            x_te_t = torch.tensor(d["X_te"], dtype=torch.float32, device=device).unsqueeze(-1)
            y_hat = d["model"].decode(x_te_t[:, -1:, :], h_c_all[:, idx, :], h_g_all[:, idx, :], dec_len=1)
            pred_n = y_hat[:, 0, 0].cpu().numpy()
            mae, rmse, mape, _, _ = compute_metrics(pred_n, d["y_te"], d["mn"], d["mx"])
            d["local_mae"] = mae
            d["local_rmse"] = rmse
            d["local_mape"] = mape

    print(f"        [LOAD] Nạp {len(result)} client model + server_attn_gcn.pt từ {save_dir}/")
    return result, server_gn, adj


# =============================================================================
# 2. TRAIN CỤC BỘ TẤT CẢ NODE (TRƯỚC FL, h_g = 0)
# =============================================================================

def train_local_all(
    method: str,
    records: list,
    verbose: bool = True,
) -> Tuple[Dict[str, dict], np.ndarray]:
    """
    Bước 1 (Trước FL):
      - Đồng bộ dữ liệu theo ngày & snapshot trên toàn đồ thị 13 nodes
      - Tạo cửa sổ 3:1 trong từng ngày, chia 80/20 theo ngày
      - Chuẩn hóa Min-Max per-node trên tập train
      - Xây ma trận kề W (Gaussian kernel)
      - Train cục bộ từng TemporalEncoderDecoder với h_g = 0
    """
    node_names, runs, node_coords, road_map = get_aligned_day_runs(records)
    built = build_aligned_train_test(runs, seq_len=SEQ_LEN, train_ratio=TRAIN_RATIO)
    if built is None:
        return {}, np.zeros((0, 0), dtype=np.float32)

    X_tr, y_tr, X_te, y_te = built
    X_tr_n, y_tr_n, X_te_n, y_te_n, mns, mxs = normalize_per_node(X_tr, y_tr, X_te, y_te)
    adj = build_adjacency_from_coords(node_names, node_coords, threshold=ADJ_THRESHOLD)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_ts = int(sum(len(r) for r in runs))
    result: Dict[str, dict] = {}

    for idx, seg in enumerate(node_names):
        torch.manual_seed(RANDOM_SEED + idx)
        model = create_model(method).to(device)
        xtr_i = X_tr_n[:, :, idx]
        ytr_i = y_tr_n[:, idx]
        xte_i = X_te_n[:, :, idx]
        yte_i = y_te_n[:, idx]
        mn = float(mns[idx])
        mx = float(mxs[idx])

        _train_local_model(model, xtr_i, ytr_i, epochs=_cfg.LOCAL_EPOCHS)
        pred_n = model.predict(xte_i, h_g=None)
        mae, rmse, mape, _, _ = compute_metrics(pred_n, yte_i, mn, mx)

        if verbose:
            print(
                f"        [{method.upper():8s}] [{seg[:35]:35s}] "
                f"MAE={mae:5.2f}  RMSE={rmse:5.2f}  "
                f"MAPE={mape:5.1f}%  T={total_ts}"
            )

        result[seg] = {
            "model":         model,
            "X_tr":          xtr_i,
            "y_tr":          ytr_i,
            "X_te":          xte_i,
            "y_te":          yte_i,
            "mn":            mn,
            "mx":            mx,
            "local_mae":     mae,
            "local_rmse":    rmse,
            "local_mape":    mape,
            "road":          road_map.get(seg, ""),
            "num_timesteps": total_ts,
            "train_size":    int(len(xtr_i)),
            "test_size":     int(len(xte_i)),
        }

    return result, adj


# =============================================================================
# 3. PIPELINE ĐẦY ĐỦ CHO 1 PHƯƠNG PHÁP × 1 SESSION
# =============================================================================

def run_one_method(
    method: str,
    session_key: str,
    records: list,
    verbose: bool = True,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    label = METHOD_NAMES.get(method, method.upper())
    print(f"\n    ── {label} (SCAFFOLD + CNFGNN Attn+GCN | dropout={_cfg.DROPOUT:g}) ──")

    cached = None
    if not force_retrain:
        cached = load_run_info(session_key, method)
        if cached:
            loaded = load_node_models(session_key, method, records)
            if loaded is None:
                cached = None
            else:
                node_data, _, _ = loaded
                fl_segs = {m["segment"] for m in cached.get("fl_metrics", [])}
                if fl_segs != set(node_data):
                    cached = None

    if cached:
        print("    [CACHED] Nạp model + kết quả đã lưu (bỏ qua train local và FL)")
        local_metric_rows = cached["local_metrics"]
        fl_metrics = cached["fl_metrics"]
        round_log = cached["round_log"]
        fl_rounds_used = cached.get("fl_rounds", len(round_log))
        local_train_time_s = round(float(cached.get("local_train_time_s", 0.0)), 4)
        fl_train_time_s = round(float(cached.get("fl_train_time_s", 0.0)), 4)
        total_train_time_s = round(
            float(cached.get("total_train_time_s", local_train_time_s + fl_train_time_s)), 4
        )
    else:
        print(f"    [1/2] Train cục bộ h_g=0 ({_cfg.LOCAL_EPOCHS} epochs)...")
        t_local_0 = _sync_time()
        node_data, adj = train_local_all(method, records, verbose=verbose)
        local_train_time_s = round(_sync_time() - t_local_0, 4)
        if not node_data:
            print("    [LỖI] Không có node nào đủ dữ liệu.")
            return {}

        num_edges = int(np.count_nonzero(adj))
        print(
            f"    [2/2] Alternating Training SCAFFOLD + ServerAttnGCN (dropout={_cfg.DROPOUT:g}) "
            f"({_cfg.FL_ROUNDS} vòng, R_c={_cfg.FL_LOCAL_EPOCHS}, R_s={_cfg.FL_SERVER_ROUNDS}, "
            f"đồ thị {len(node_data)} nodes / {num_edges} cạnh)..."
        )
        t_fl_0 = _sync_time()
        fl_metrics, round_log, server_gn = run_federated(
            method=method,
            node_data=node_data,
            adj=adj,
            fl_rounds=_cfg.FL_ROUNDS,
            local_epochs=_cfg.FL_LOCAL_EPOCHS,
            server_rounds=_cfg.FL_SERVER_ROUNDS,
            verbose=verbose,
        )
        fl_train_time_s = round(_sync_time() - t_fl_0, 4)
        total_train_time_s = round(local_train_time_s + fl_train_time_s, 4)
        if not fl_metrics:
            return {}

        info = build_run_info(
            method,
            node_data,
            fl_metrics,
            round_log,
            local_train_time_s=local_train_time_s,
            fl_train_time_s=fl_train_time_s,
            total_train_time_s=total_train_time_s,
        )
        local_metric_rows = info["local_metrics"]
        fl_rounds_used = info["fl_rounds"]

        save_node_models(node_data, server_gn, adj, session_key, method, run_info=info)

    avg_mae_local = round(float(np.mean([r["MAE_local"] for r in local_metric_rows])), 3)
    avg_rmse_local = round(float(np.mean([r["RMSE_local"] for r in local_metric_rows])), 3)
    avg_mape_local = round(float(np.mean([r["MAPE_local"] for r in local_metric_rows])), 3)
    avg_mae_fl = round(float(np.mean([m["MAE_fl"] for m in fl_metrics])), 3)
    avg_rmse_fl = round(float(np.mean([m["RMSE_fl"] for m in fl_metrics])), 3)
    avg_mape_fl = round(float(np.mean([m["MAPE_fl"] for m in fl_metrics])), 3)
    improve = round(avg_mae_local - avg_mae_fl, 3)

    print(
        f"    → Local: MAE={avg_mae_local:.3f} km/h  "
        f"RMSE={avg_rmse_local:.3f}  MAPE={avg_mape_local:.2f}%"
    )
    print(
        f"    → FL   : MAE={avg_mae_fl:.3f} km/h  "
        f"RMSE={avg_rmse_fl:.3f}  MAPE={avg_mape_fl:.2f}%  "
        f"Δ MAE={improve:+.3f}"
    )
    print(
        f"    → Time : Local={local_train_time_s:.3f}s  "
        f"FL={fl_train_time_s:.3f}s  Total={total_train_time_s:.3f}s"
    )

    return {
        "method":             method,
        "session":            session_key,
        "dropout":            float(_cfg.DROPOUT),
        "num_nodes":          len(fl_metrics),
        "fl_rounds":          fl_rounds_used,
        "avg_MAE_local":      avg_mae_local,
        "avg_RMSE_local":     avg_rmse_local,
        "avg_MAPE_local":     avg_mape_local,
        "avg_MAE_fl":         avg_mae_fl,
        "avg_RMSE_fl":        avg_rmse_fl,
        "avg_MAPE_fl":        avg_mape_fl,
        "improvement_MAE":    improve,
        "local_train_time_s": local_train_time_s,
        "fl_train_time_s":    fl_train_time_s,
        "total_train_time_s": total_train_time_s,
        "local_metrics":      local_metric_rows,
        "fl_metrics":         fl_metrics,
        "round_log":          round_log,
    }
