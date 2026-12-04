import argparse
from datetime import datetime
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
from models import STGCNModel
from train_evaluate import load_stgcn_model, save_stgcn_model, train_stgcn

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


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
def forecast_multi_stgcn(
    model: STGCNModel,
    segs: List[str],
    mns: np.ndarray,
    mxs: np.ndarray,
    windows_norm: np.ndarray,
    horizons_min: List[float],
) -> Dict[str, Dict[float, float]]:
    """
    Dự báo đệ quy nhiều mốc thời gian cho toàn đồ thị bằng STGCNModel:
      windows_norm: (SEQ_LEN, N) đã chuẩn hóa [0, 1] per-node.
    """
    model.eval()
    num_nodes = len(segs)
    w = windows_norm.astype(np.float32).copy()  # (SEQ_LEN, N)

    rngs = np.where(mxs != mns, mxs - mns, 1.0).astype(np.float32)
    cur_speeds = w[-1, :] * rngs + mns

    max_steps = max(1, math.ceil(max(horizons_min) / STEP_MINUTES))
    paths = np.zeros((max_steps, num_nodes), dtype=np.float32)

    for step in range(max_steps):
        pred = model.predict(w[np.newaxis, :, :])[0]  # (N,)
        pred = np.clip(pred, -0.1, 1.1).astype(np.float32)
        paths[step] = pred
        w = np.vstack([w[1:], pred[np.newaxis, :]])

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


def get_trained_stgcn(
    session_key: str,
    records: List[dict],
    verbose: bool = True,
    force_retrain: bool = False,
):
    if not force_retrain:
        loaded = load_stgcn_model(session_key, records, method="stgcn")
        if loaded is not None:
            return loaded, True

    trained = train_stgcn(records, method="stgcn", verbose=verbose)
    if trained is None:
        return None, False

    run_info = {
        "epochs":        trained["epochs"],
        "test_metrics":  trained["test_metrics"],
        "train_history": trained["history"],
    }
    save_stgcn_model(
        model=trained["model"],
        node_names=trained["node_names"],
        road_map=trained["road_map"],
        mns=trained["mns"],
        mxs=trained["mxs"],
        adj=trained["adj"],
        session_key=session_key,
        method="stgcn",
        run_info=run_info,
    )
    per_node = {
        m["segment"]: {"MAE": m["MAE"], "RMSE": m["RMSE"], "MAPE": m["MAPE"]}
        for m in trained["test_metrics"]
    }
    return {
        "model":      trained["model"],
        "node_names": trained["node_names"],
        "road_map":   trained["road_map"],
        "mns":        trained["mns"],
        "mxs":        trained["mxs"],
        "adj":        trained["adj"],
        "per_node":   per_node,
    }, False


def predict_session(
    session_key: str,
    records: List[dict],
    bundle: dict,
    horizons: List[float],
) -> List[dict]:
    label = SESSION_LABEL[session_key]
    freeflow_map = get_freeflow_speeds(records)
    road_map = get_road_names(records)

    node_names, runs, _, _ = get_aligned_day_runs(records)
    valid_runs = [r for r in runs if len(r) >= SEQ_LEN]
    if not valid_runs:
        return []
    last_run = valid_runs[-1]
    window_raw = last_run[-SEQ_LEN:, :]  # (SEQ_LEN, N)

    segs = bundle["node_names"]
    mns = bundle["mns"]
    mxs = bundle["mxs"]
    name_to_idx = {n: i for i, n in enumerate(node_names)}

    windows_norm = np.zeros((SEQ_LEN, len(segs)), dtype=np.float32)
    for j, seg in enumerate(segs):
        col = window_raw[:, name_to_idx[seg]]
        mn, mx = float(mns[j]), float(mxs[j])
        rng = (mx - mn) if mx != mn else 1.0
        windows_norm[:, j] = (col - mn) / rng

    preds_all = forecast_multi_stgcn(bundle["model"], segs, mns, mxs, windows_norm, horizons)

    rows: List[dict] = []
    for seg in segs:
        cur_speed = round(float(last_run[-1, name_to_idx[seg]]), 1)
        ff_speed = freeflow_map.get(seg, 0.0)
        cur_cong, _ = classify_congestion(cur_speed, ff_speed)
        m_row = bundle["per_node"].get(seg, {})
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
                "MAE_kmh":             m_row.get("MAE", 0),
                "RMSE_kmh":            m_row.get("RMSE", 0),
                "MAPE_pct":            m_row.get("MAPE", 0),
                "so_timesteps":        int(len(last_run)),
            })
    return rows


def run_prediction_session(
    session_key: str,
    json_paths: List[str],
    verbose: bool = True,
    force_retrain: bool = False,
    horizons: Optional[List[float]] = None,
) -> List[dict]:
    horizons = horizons or [5]
    label = SESSION_LABEL[session_key]
    print(f"\n{'═'*65}")
    print(f"  KHUNG GIỜ: {label}   |   Horizon: {', '.join(str(int(h) if float(h).is_integer() else h) for h in horizons)} phút")
    print(f"  Số file JSON: {len(json_paths)}")
    print("  Mô hình: STGCN (2-layer GCN + GRU thuần, 3:1)")
    print(f"{'═'*65}")

    print("\n  [1/3] Đọc & xử lý dữ liệu JSON...")
    snaps = load_snapshots(json_paths)
    records = extract_records(snaps)
    print(f"        Snapshots: {len(snaps)}  |  Bản ghi: {len(records)}")

    print("\n  [2/3] Lấy model STGCN (ưu tiên nạp từ saved_models/)...")
    bundle, from_cache = get_trained_stgcn(
        session_key, records, verbose=verbose, force_retrain=force_retrain
    )
    if bundle is None:
        print("  [LỖI] Không đủ dữ liệu để train!")
        return []

    maes = [m["MAE"] for m in bundle["per_node"].values()]
    print(
        f"        {'[CACHED] Nạp' if from_cache else 'Đã train'} "
        f"STGCN ({len(bundle['node_names'])} nodes)  |  MAE 1 bước (5'): {np.mean(maes):.3f} km/h"
    )

    print("\n  [3/3] Dự báo đệ quy trên đồ thị...")
    return predict_session(session_key, records, bundle, horizons)


def print_predictions(predictions: List[dict], session_key: str, horizon: float) -> None:
    if not predictions:
        print("  Không có kết quả dự báo.")
        return
    label = SESSION_LABEL[session_key]
    now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    print(f"\n{'═'*80}")
    print(f"  DỰ BÁO GIAO THÔNG — {label.upper()} — SAU {horizon:g} PHÚT")
    print("  Mô hình: STGCN (2-layer GCN + GRU thuần, 3:1)")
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
                f"{p['MAE_kmh']:>5.2f}"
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
        "MAE_kmh":                 p["MAE_kmh"],
        "RMSE_kmh":                p["RMSE_kmh"],
        "MAPE_pct":                p["MAPE_pct"],
    }


def save_predictions(predictions: List[dict], session_key: str) -> str:
    out_p = os.path.join(OUTPUT_DIR, "predictions")
    os.makedirs(out_p, exist_ok=True)
    path = os.path.join(out_p, f"prediction_{session_key}.csv")
    write_csv([_csv_row(p) for p in predictions], path)
    return path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dự báo giao thông — STGCN (2-layer GCN + GRU thuần, 3:1)",
    )
    parser.add_argument("--session", nargs="*", choices=["sang", "trua", "chieu"], default=None)
    parser.add_argument("--horizon", nargs="*", type=float, default=None,
                        help="Các mốc dự báo (phút), 5..60. Mặc định: 5 15 30 60")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    verbose = not args.quiet
    horizons = args.horizon or list(HORIZONS)
    horizons = [h for h in horizons if 0 < h <= 60]
    if not horizons:
        print("[LỖI] Horizon phải trong khoảng (0, 60] phút.")
        return

    print(f"\n{'═'*65}")
    print("  DỰ BÁO GIAO THÔNG NGẮN HẠN — STGCN (GCN + GRU THUẦN, 3:1)")
    print(f"{'═'*65}")

    session_files = load_all_sessions()
    summary_sessions(session_files)
    if sum(len(v) for v in session_files.values()) == 0:
        print(f"\n[LỖI] Không tìm thấy file JSON trong {os.path.abspath(DATA_DIR)}")
        return

    sessions = args.session or ["sang", "trua", "chieu"]
    t0 = time.time()
    all_predictions, saved_paths = [], []

    for session_key in sessions:
        files = session_files.get(session_key, [])
        if not files:
            print(f"\n  [BỎ QUA] {SESSION_LABEL[session_key]}: không có file JSON")
            continue
        preds = run_prediction_session(
            session_key,
            files,
            verbose=verbose,
            force_retrain=args.force_retrain,
            horizons=horizons,
        )
        if preds:
            for h in horizons:
                print_predictions(
                    [p for p in preds if p["horizon_min"] == h],
                    session_key,
                    h,
                )
            saved_paths.append(save_predictions(preds, session_key))
            all_predictions.extend(preds)

    if len(sessions) > 1 and all_predictions:
        out_p = os.path.join(OUTPUT_DIR, "predictions")
        summary_path = os.path.join(out_p, "prediction_all_sessions.csv")
        write_csv([_csv_row(p) for p in all_predictions], summary_path)
        saved_paths.append(summary_path)

    print(f"\n  Tổng thời gian: {time.time() - t0:.1f}s")
    print("  Kết quả đã lưu:")
    for p in saved_paths:
        print(f"    → {p}")
    print()


if __name__ == "__main__":
    main()
