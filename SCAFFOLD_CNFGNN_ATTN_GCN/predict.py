import argparse
from datetime import datetime
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as _cfg
from config import (
    DATA_DIR,
    HORIZONS,
    OUTPUT_DIR,
    RANDOM_SEED,
    SEQ_LEN,
    SESSION_LABEL,
    STEP_MINUTES,
)
from data_loader import (
    extract_records,
    get_aligned_day_runs,
    load_all_sessions,
    load_snapshots,
    summary_sessions,
    write_csv,
)
from federated import run_federated
from models import METHOD_NAMES, ServerAttnGCN
from train_evaluate import (
    build_run_info,
    load_node_models,
    save_node_models,
    train_local_all,
)

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def _sync_time() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def classify_congestion(predicted_speed: float, free_flow_speed: float) -> Tuple[str, str]:
    if free_flow_speed <= 0:
        return "KHÔNG RÕ", "❓"
    ratio = predicted_speed / free_flow_speed
    if ratio >= 0.80:
        return "THÔNG THOÁNG", "🟢"
    if ratio >= 0.60:
        return "CHẬM", "🟡"
    if ratio >= 0.40:
        return "KẸT", "🟠"
    return "KẸT NẶNG", "🔴"


def get_freeflow_speeds(records: List[dict]) -> Dict[str, float]:
    seg_ff: Dict[str, List[float]] = {}
    for r in records:
        ff = r.get("freeFlowSpeed", 0)
        if ff > 0:
            seg_ff.setdefault(r["segment"], []).append(ff)
    return {seg: float(np.mean(v)) for seg, v in seg_ff.items()}


def get_road_names(records: List[dict]) -> Dict[str, str]:
    return {r["segment"]: r["road"] for r in records if r.get("road")}


@torch.no_grad()
def forecast_multi_graph(
    segs: List[str],
    node_data: Dict[str, dict],
    server_gn: ServerAttnGCN,
    windows_norm: np.ndarray,
    horizons_min: List[float],
) -> Dict[str, Dict[float, float]]:
    """
    Dự báo đệ quy nhiều mốc thời gian trên toàn đồ thị N nodes:
      windows_norm: (SEQ_LEN, N) đã chuẩn hóa [0, 1] per-node.
    Ở mỗi bước:
      1. Từng node encode cửa sổ hiện tại (1, SEQ_LEN, 1) -> h_c_i
      2. ServerAttnGCN tổng hợp không gian -> h_g_all (1, N, H)
      3. Từng node decode 1 bước -> p_i -> clip [-0.1, 1.1] -> trượt cửa sổ
    """
    device = next(server_gn.parameters()).device
    server_gn.eval()
    for seg in segs:
        node_data[seg]["model"].eval()

    num_nodes = len(segs)
    w = windows_norm.astype(np.float32).copy()  # (SEQ_LEN, N)

    cur_speeds = np.zeros(num_nodes, dtype=np.float32)
    rngs = np.zeros(num_nodes, dtype=np.float32)
    mns = np.zeros(num_nodes, dtype=np.float32)
    for i, seg in enumerate(segs):
        mn, mx = node_data[seg]["mn"], node_data[seg]["mx"]
        rng = (mx - mn) if mx != mn else 1.0
        mns[i] = mn
        rngs[i] = rng
        cur_speeds[i] = w[-1, i] * rng + mn

    max_steps = max(1, math.ceil(max(horizons_min) / STEP_MINUTES))
    paths = np.zeros((max_steps, num_nodes), dtype=np.float32)

    for step in range(max_steps):
        h_c_list = []
        last_inputs = []
        for i, seg in enumerate(segs):
            x_i = torch.tensor(w[:, i], dtype=torch.float32, device=device).view(1, SEQ_LEN, 1)
            h_c_list.append(node_data[seg]["model"].encode(x_i))
            last_inputs.append(x_i[:, -1:, :])
        h_c_all = torch.stack(h_c_list, dim=1)  # (1, N, H)
        h_g_all = server_gn(h_c_all)            # (1, N, H)

        next_row = np.zeros(num_nodes, dtype=np.float32)
        for i, seg in enumerate(segs):
            y_hat = node_data[seg]["model"].decode(
                last_inputs[i], h_c_all[:, i, :], h_g_all[:, i, :], dec_len=1
            )
            p = float(y_hat[0, 0, 0].cpu().item())
            p = min(max(p, -0.1), 1.1)
            next_row[i] = p

        paths[step] = next_row
        w = np.vstack([w[1:], next_row[np.newaxis, :]])

    xs = np.arange(0, max_steps + 1)
    out: Dict[str, Dict[float, float]] = {}
    for i, seg in enumerate(segs):
        speeds_i = paths[:, i] * rngs[i] + mns[i]
        ys = np.concatenate([[cur_speeds[i]], speeds_i])
        out[seg] = {
            h: max(0.0, round(float(np.interp(h / STEP_MINUTES, xs, ys)), 1))
            for h in horizons_min
        }
    return out


def get_trained_nodes(
    session_key: str,
    method: str,
    records: List[dict],
    verbose: bool = True,
    force_retrain: bool = False,
):
    if not force_retrain:
        loaded = load_node_models(session_key, method, records)
        if loaded is not None:
            node_data, server_gn, adj = loaded
            fl_map = {
                seg: {
                    "MAE_fl":  d["local_mae"],
                    "RMSE_fl": d["local_rmse"],
                    "MAPE_fl": d["local_mape"],
                }
                for seg, d in node_data.items()
            }
            return node_data, server_gn, fl_map, True

    t_local_0 = _sync_time()
    node_data, adj = train_local_all(method, records, verbose=verbose)
    local_train_time_s = round(_sync_time() - t_local_0, 4)
    if not node_data:
        return {}, None, {}, False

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
    save_node_models(
        node_data,
        server_gn,
        adj,
        session_key,
        method,
        run_info=build_run_info(
            method,
            node_data,
            fl_metrics,
            round_log,
            local_train_time_s=local_train_time_s,
            fl_train_time_s=fl_train_time_s,
            total_train_time_s=round(local_train_time_s + fl_train_time_s, 4),
        ),
    )
    return node_data, server_gn, {m["segment"]: m for m in fl_metrics}, False


def predict_session(
    session_key: str,
    records: List[dict],
    node_data: dict,
    server_gn: ServerAttnGCN,
    fl_result_map: dict,
    horizons: List[float],
) -> Tuple[List[dict], float]:
    label = SESSION_LABEL[session_key]
    freeflow_map = get_freeflow_speeds(records)
    road_map = get_road_names(records)

    node_names, runs, _, _ = get_aligned_day_runs(records)
    valid_runs = [r for r in runs if len(r) >= SEQ_LEN]
    if not valid_runs:
        return [], 0.0
    last_run = valid_runs[-1]  # (T_last, N)
    window_raw = last_run[-SEQ_LEN:, :]  # (SEQ_LEN, N)

    segs = list(node_data.keys())
    name_to_idx = {n: i for i, n in enumerate(node_names)}
    windows_norm = np.zeros((SEQ_LEN, len(segs)), dtype=np.float32)
    for j, seg in enumerate(segs):
        col = window_raw[:, name_to_idx[seg]]
        mn, mx = node_data[seg]["mn"], node_data[seg]["mx"]
        rng = (mx - mn) if mx != mn else 1.0
        windows_norm[:, j] = (col - mn) / rng

    t_pred_0 = _sync_time()
    preds_all = forecast_multi_graph(segs, node_data, server_gn, windows_norm, horizons)
    predict_time_s = round(_sync_time() - t_pred_0, 6)

    rows: List[dict] = []
    for seg in segs:
        d = node_data[seg]
        cur_speed = round(float(last_run[-1, name_to_idx[seg]]), 1)
        ff_speed = freeflow_map.get(seg, 0.0)
        cur_cong, _ = classify_congestion(cur_speed, ff_speed)
        fl_row = fl_result_map.get(seg, {})
        for h in horizons:
            pred_speed = preds_all[seg][h]
            cong, emoji = classify_congestion(pred_speed, ff_speed)
            ratio = pred_speed / ff_speed if ff_speed > 0 else 0.0
            rows.append({
                "horizon_min":         h,
                "segment":             seg,
                "tuyen_duong":         road_map.get(seg, ""),
                "khung_gio":           label,
                "session":             session_key,
                "toc_do_hien_tai":     cur_speed,
                "toc_do_du_bao":       pred_speed,
                "toc_do_binh_thuong":  round(ff_speed, 1),
                "tile_so_voi_FF":      round(ratio, 3),
                "tinh_trang_hien_tai": cur_cong,
                "du_bao_tinh_trang":   cong,
                "emoji":               emoji,
                "MAE_local_kmh":       d["local_mae"],
                "MAE_fl_kmh":          fl_row.get("MAE_fl", 0),
                "RMSE_fl_kmh":         fl_row.get("RMSE_fl", 0),
                "MAPE_fl_pct":         fl_row.get("MAPE_fl", 0),
                "so_timesteps":        int(len(last_run)),
            })
    return rows, predict_time_s


def run_prediction_session(
    session_key: str,
    json_paths: List[str],
    method: str = "gru",
    verbose: bool = True,
    force_retrain: bool = False,
    horizons: Optional[List[float]] = None,
) -> Tuple[List[dict], dict]:
    t_sess_0 = _sync_time()
    horizons = horizons or [5]
    label = SESSION_LABEL[session_key]
    m_name = METHOD_NAMES.get(method, method.upper())
    print(f"\n{'═'*65}")
    print(f"  KHUNG GIỜ: {label}   |   Horizon: {', '.join(str(int(h) if float(h).is_integer() else h) for h in horizons)} phút")
    print(f"  Số file JSON: {len(json_paths)}")
    print(f"  Mô hình: {m_name} + SCAFFOLD + CNFGNN (Attn+GCN, dropout={_cfg.DROPOUT:g})")
    print(f"{'═'*65}")

    print("\n  [1/3] Đọc & xử lý dữ liệu JSON...")
    snaps = load_snapshots(json_paths)
    records = extract_records(snaps)
    print(f"        Snapshots: {len(snaps)}  |  Bản ghi: {len(records)}")

    print(f"\n  [2/3] Lấy model {m_name} + ServerAttnGCN (ưu tiên nạp từ saved_models/)...")
    node_data, server_gn, fl_map, from_cache = get_trained_nodes(
        session_key, method, records, verbose=verbose, force_retrain=force_retrain
    )
    if not node_data or server_gn is None:
        print("  [LỖI] Không có node nào đủ dữ liệu để train!")
        return [], {}

    fl_maes = [m["MAE_fl"] for m in fl_map.values()]
    print(
        f"        {'[CACHED] Nạp' if from_cache else 'Đã train + FL'} "
        f"{len(node_data)} node  |  MAE 1 bước (5') sau FL: {np.mean(fl_maes):.3f} km/h"
    )

    print("\n  [3/3] Dự báo đệ quy trên đồ thị...")
    rows, predict_time_s = predict_session(session_key, records, node_data, server_gn, fl_map, horizons)
    session_total_time_s = round(_sync_time() - t_sess_0, 4)
    print(
        f"        Thời gian dự báo (forecast_multi_graph): "
        f"{predict_time_s * 1000:.2f} ms ({predict_time_s:.6f}s)  |  Tổng phiên: {session_total_time_s:.3f}s"
    )
    timing_info = {
        "session":              session_key,
        "method":               method,
        "dropout":              float(_cfg.DROPOUT),
        "horizons":             list(horizons),
        "num_nodes":            len(node_data),
        "from_cache":           bool(from_cache),
        "device":               "cuda" if torch.cuda.is_available() else "cpu",
        "predict_time_s":       predict_time_s,
        "predict_time_ms":      round(predict_time_s * 1000.0, 3),
        "session_total_time_s": session_total_time_s,
    }
    return rows, timing_info


def print_predictions(predictions: List[dict], session_key: str, horizon: float, method: str) -> None:
    if not predictions:
        print("  Không có kết quả dự báo.")
        return
    label = SESSION_LABEL[session_key]
    m_name = METHOD_NAMES.get(method, method.upper())
    now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    print(f"\n{'═'*80}")
    print(f"  DỰ BÁO GIAO THÔNG — {label.upper()} — SAU {horizon:g} PHÚT")
    print(f"  Mô hình: {m_name} + SCAFFOLD + CNFGNN (Attn+GCN, dropout={_cfg.DROPOUT:g})")
    print(f"  Thời điểm chạy: {now}")
    if horizon > STEP_MINUTES:
        print(
            f"  Lưu ý: dự báo đệ quy {math.ceil(horizon / STEP_MINUTES)} bước, "
            f"cột MAE là của dự báo 5 phút"
        )
    print(f"{'═'*80}")

    road_groups: Dict[str, List[dict]] = {}
    for p in predictions:
        road_groups.setdefault(p["tuyen_duong"] or "Không rõ", []).append(p)

    for road, rows in sorted(road_groups.items()):
        print(f"\n  📍 {road}")
        print(
            f"  {'Đoạn đường':<38} {'Hiện tại':>10} {'Dự báo':>8} "
            f"{'Bình thường':>12} {'Tình trạng':<16} {'MAE 5p':>7}"
        )
        print(f"  {'─'*95}")
        for p in rows:
            seg_short = p["segment"]
            if len(seg_short) > 36:
                seg_short = seg_short[:33] + "..."
            status = f"{p['emoji']} {p['du_bao_tinh_trang']}"
            print(
                f"  {seg_short:<38} "
                f"{p['toc_do_hien_tai']:>8.1f}   "
                f"{p['toc_do_du_bao']:>6.1f}   "
                f"{p['toc_do_binh_thuong']:>10.1f}   "
                f"{status:<16} "
                f"{p['MAE_fl_kmh']:>5.2f}"
            )

    print(f"\n{'─'*80}")
    print(f"  Tốc độ TB hiện tại : {np.mean([p['toc_do_hien_tai'] for p in predictions]):.1f} km/h")
    print(f"  Tốc độ TB dự báo   : {np.mean([p['toc_do_du_bao'] for p in predictions]):.1f} km/h")
    print(f"{'═'*80}")


def _csv_row(p: dict) -> dict:
    return {
        "horizon_min":             p["horizon_min"],
        "khung_gio":               p["khung_gio"],
        "tuyen_duong":             p["tuyen_duong"],
        "doan_duong":              p["segment"],
        "toc_do_hien_tai_kmh":     p["toc_do_hien_tai"],
        "toc_do_du_bao_kmh":       p["toc_do_du_bao"],
        "toc_do_binh_thuong_kmh":  p["toc_do_binh_thuong"],
        "tile_toc_do_vs_freeflow": p["tile_so_voi_FF"],
        "tinh_trang_hien_tai":     p["tinh_trang_hien_tai"],
        "du_bao_tinh_trang":       p["du_bao_tinh_trang"],
        "MAE_fl_kmh":              p["MAE_fl_kmh"],
        "RMSE_fl_kmh":             p["RMSE_fl_kmh"],
        "MAPE_fl_pct":             p["MAPE_fl_pct"],
    }


def save_predictions(predictions: List[dict], session_key: str, method: str) -> str:
    out_p = os.path.join(OUTPUT_DIR, "predictions")
    os.makedirs(out_p, exist_ok=True)
    suffix = _cfg._dropout_suffix()
    path = os.path.join(out_p, f"prediction_{session_key}_{method}{suffix}.csv")
    write_csv([_csv_row(p) for p in predictions], path)
    return path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dự báo giao thông — SCAFFOLD + CNFGNN (Server Attention + GCN)",
    )
    parser.add_argument("--session", nargs="*", choices=["sang", "trua", "chieu"], default=None)
    parser.add_argument("--method", choices=["gru", "lstm"], default="gru",
                        help="Chọn backbone on-node (mặc định: gru)")
    parser.add_argument("--horizon", nargs="*", type=float, default=None,
                        help="Các mốc dự báo (phút), 5..60. Mặc định: 5 15 30 60")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Tỉ lệ dropout của ServerAttnGCN (mặc định: 0.1; truyền 0.0 cho bản không dropout)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dropout is not None:
        _cfg.DROPOUT = float(args.dropout)

    verbose = not args.quiet
    horizons = args.horizon or list(HORIZONS)
    horizons = [h for h in horizons if 0 < h <= 60]
    if not horizons:
        print("[LỖI] Horizon phải trong khoảng (0, 60] phút.")
        return

    print(f"\n{'═'*65}")
    print(f"  DỰ BÁO GIAO THÔNG NGẮN HẠN — {METHOD_NAMES[args.method]} + SCAFFOLD + CNFGNN (Attn+GCN)")
    print(f"  Dropout: {_cfg.DROPOUT:g}")
    print(f"{'═'*65}")

    session_files = load_all_sessions()
    summary_sessions(session_files)
    if sum(len(v) for v in session_files.values()) == 0:
        print(f"\n[LỖI] Không tìm thấy file JSON trong {os.path.abspath(DATA_DIR)}")
        return

    sessions = args.session or ["sang", "trua", "chieu"]
    t0 = _sync_time()
    all_predictions, saved_paths, timing_records = [], [], []

    for session_key in sessions:
        files = session_files.get(session_key, [])
        if not files:
            print(f"\n  [BỎ QUA] {SESSION_LABEL[session_key]}: không có file JSON")
            continue
        preds, timing_info = run_prediction_session(
            session_key,
            files,
            method=args.method,
            verbose=verbose,
            force_retrain=args.force_retrain,
            horizons=horizons,
        )
        if timing_info:
            timing_records.append(timing_info)
        if preds:
            for h in horizons:
                print_predictions(
                    [p for p in preds if p["horizon_min"] == h],
                    session_key,
                    h,
                    args.method,
                )
            saved_paths.append(save_predictions(preds, session_key, args.method))
            all_predictions.extend(preds)

    out_p = os.path.join(OUTPUT_DIR, "predictions")
    os.makedirs(out_p, exist_ok=True)
    suffix = _cfg._dropout_suffix()
    if len(sessions) > 1 and all_predictions:
        summary_path = os.path.join(out_p, f"prediction_all_sessions_{args.method}{suffix}.csv")
        write_csv([_csv_row(p) for p in all_predictions], summary_path)
        saved_paths.append(summary_path)

    if timing_records:
        timing_path = os.path.join(out_p, f"predict_timing_{args.method}{suffix}.json")
        timing_payload = {
            "algo":                 _cfg.FL_ALGO,
            "method":               args.method,
            "dropout":              float(_cfg.DROPOUT),
            "horizons":             list(horizons),
            "device":               "cuda" if torch.cuda.is_available() else "cpu",
            "avg_predict_time_s":   round(float(np.mean([r["predict_time_s"] for r in timing_records])), 6),
            "total_predict_time_s": round(float(np.sum([r["predict_time_s"] for r in timing_records])), 6),
            "total_wall_time_s":    round(_sync_time() - t0, 4),
            "sessions":             timing_records,
        }
        with open(timing_path, "w", encoding="utf-8") as f:
            json.dump(timing_payload, f, ensure_ascii=False, indent=2)
        saved_paths.append(timing_path)

    print(f"\n  Tổng thời gian: {_sync_time() - t0:.3f}s")
    print("  Kết quả đã lưu:")
    for p in saved_paths:
        print(f"    → {p}")
    print()


if __name__ == "__main__":
    main()
