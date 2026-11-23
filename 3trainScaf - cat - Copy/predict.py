import argparse
import math
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATA_DIR, OUTPUT_DIR, SESSION_LABEL, SEQ_LEN, STEP_MINUTES, HORIZONS,
    FL_ROUNDS, FL_LOCAL_EPOCHS, LOCAL_EPOCHS, RANDOM_SEED,
)
from data_loader import (
    load_all_sessions, load_snapshots, extract_records,
    get_node_day_series, make_sequences, normalize, denormalize,
    compute_metrics, write_csv, summary_sessions,
)
from models import BiLSTMModel, create_model, HAS_TORCH
from federated import run_federated, _train_model, fedavg_weights
from train_evaluate import (
    train_local_all, load_node_models, save_node_models, build_run_info,
)

np.random.seed(RANDOM_SEED)


# =============================================================================
# PHÂN LOẠI TÌNH TRẠNG
# =============================================================================

def classify_congestion(predicted_speed: float,
                        free_flow_speed: float) -> Tuple[str, str]:
    """
    ratio = tốc độ / freeFlowSpeed:
      ≥ 0.80 THÔNG THOÁNG | ≥ 0.60 CHẬM | ≥ 0.40 KẸT | còn lại KẸT NẶNG
    """
    if free_flow_speed <= 0:
        return "KHÔNG RÕ", "❓"
    ratio = predicted_speed / free_flow_speed
    if ratio >= 0.80:
        return "THÔNG THOÁNG", "🟢"
    elif ratio >= 0.60:
        return "CHẬM", "🟡"
    elif ratio >= 0.40:
        return "KẸT", "🟠"
    else:
        return "KẸT NẶNG", "🔴"


def congestion_bar(ratio: float, width: int = 10) -> str:
    filled = int(min(max(ratio, 0), 1.0) * width)
    return "█" * filled + "░" * (width - filled)


def get_freeflow_speeds(records: List[dict]) -> Dict[str, float]:
    seg_ff: Dict[str, List[float]] = {}
    for r in records:
        ff = r.get("freeFlowSpeed", 0)
        if ff > 0:
            seg_ff.setdefault(r["segment"], []).append(ff)
    return {seg: float(np.mean(v)) for seg, v in seg_ff.items()}


def get_road_names(records: List[dict]) -> Dict[str, str]:
    return {r["segment"]: r["road"] for r in records if r.get("road")}


# =============================================================================
# DỰ BÁO NHIỀU MỐC THỜI GIAN (đệ quy)
# =============================================================================

def forecast_multi(model, window_norm: np.ndarray, mn: float, mx: float,
                   horizons_min: List[float]) -> Dict[float, float]:
    """
    Dự báo tốc độ (km/h) tại nhiều mốc thời gian từ 1 cửa sổ SEQ_LEN bước.

    Model được train 1 bước (5 phút). Muốn xa hơn thì đệ quy:
    dự báo bước 1 → đưa vào cuối cửa sổ → dự báo bước 2 → ...
    Mốc không chia hết 5 phút (7, 11, 25...) được nội suy tuyến tính
    giữa 2 bước kề nhau (mốc 0 = tốc độ hiện tại).
    """
    rng = (mx - mn) if mx != mn else 1.0
    w = np.asarray(window_norm, dtype=np.float32).copy()
    cur_speed = float(w[-1]) * rng + mn

    max_steps = max(1, math.ceil(max(horizons_min) / STEP_MINUTES))
    path = []
    for _ in range(max_steps):
        p = float(model.predict(w.reshape(1, -1)).flat[0])
        p = min(max(p, -0.1), 1.1)          # chống trôi khi đệ quy
        path.append(p)
        w = np.append(w[1:], np.float32(p))

    speeds = np.array(path) * rng + mn
    xs = np.arange(0, max_steps + 1)
    ys = np.concatenate([[cur_speed], speeds])

    out = {}
    for h in horizons_min:
        out[h] = max(0.0, round(float(np.interp(h / STEP_MINUTES, xs, ys)), 1))
    return out


# =============================================================================
# LẤY MODEL
# =============================================================================

def get_trained_nodes(session_key: str, records: List[dict],
                      verbose: bool = True, force_retrain: bool = False):
    """
    (node_data, fl_result_map, from_cache).
    Có model đã lưu → nạp ngay (chỉ số là sau FL). Chưa có → train local + FL, lưu.
    """
    if not force_retrain:
        node_data = load_node_models(session_key, "bilstm", records)
        if node_data:
            fl_map = {
                seg: {"MAE_fl": d["local_mae"],
                      "RMSE_fl": d["local_rmse"],
                      "MAPE_fl": d["local_mape"]}
                for seg, d in node_data.items()
            }
            return node_data, fl_map, True

    node_data = train_local_all("bilstm", records, verbose=verbose)
    if not node_data:
        return {}, {}, False

    fl_metrics, round_log = run_federated(
        method="bilstm", node_data=node_data,
        fl_rounds=FL_ROUNDS, local_epochs=FL_LOCAL_EPOCHS, verbose=verbose)
    save_node_models(node_data, session_key, "bilstm",
                     run_info=build_run_info("bilstm", node_data, fl_metrics, round_log))
    return node_data, {m["segment"]: m for m in fl_metrics}, False


def predict_session(session_key: str, records: List[dict], node_data: dict,
                    fl_result_map: dict, horizons: List[float]) -> List[dict]:
    """
    Dự báo cho mọi segment × mọi mốc trong `horizons` (phút).
    Cửa sổ đầu vào = SEQ_LEN snapshot cuối của NGÀY gần nhất (đủ dữ liệu).
    Trả về list dict, mỗi dict = 1 segment × 1 horizon.
    """
    label = SESSION_LABEL[session_key]
    freeflow_map = get_freeflow_speeds(records)
    road_map = get_road_names(records)
    node_runs = get_node_day_series(records)

    rows = []
    for seg, d in node_data.items():
        runs = [r for r in node_runs.get(seg, []) if len(r) >= SEQ_LEN]
        if not runs:
            continue
        speeds = runs[-1]                      # ngày gần nhất
        window = np.array(speeds[-SEQ_LEN:], dtype=np.float32)
        mn, mx = d["mn"], d["mx"]
        rng = (mx - mn) if mx != mn else 1.0
        window_norm = (window - mn) / rng

        preds = forecast_multi(d["model"], window_norm, mn, mx, horizons)

        current_speed = round(float(speeds[-1]), 1)
        ff_speed = freeflow_map.get(seg, 0.0)
        current_cong, _ = classify_congestion(current_speed, ff_speed)
        fl_row = fl_result_map.get(seg, {})

        for h in horizons:
            pred_speed = preds[h]
            cong, emoji = classify_congestion(pred_speed, ff_speed)
            ratio = pred_speed / ff_speed if ff_speed > 0 else 0.0
            rows.append({
                "horizon_min":         h,
                "segment":             seg,
                "tuyen_duong":         road_map.get(seg, ""),
                "khung_gio":           label,
                "session":             session_key,
                "toc_do_hien_tai":     current_speed,
                "toc_do_du_bao":       pred_speed,
                "toc_do_binh_thuong":  round(ff_speed, 1),
                "tile_so_voi_FF":      round(ratio, 3),
                "tinh_trang_hien_tai": current_cong,
                "du_bao_tinh_trang":   cong,
                "emoji":               emoji,
                # MAE/RMSE/MAPE là sai số dự báo 1 BƯỚC (5 phút) trên tập test
                "MAE_local_kmh":       d["local_mae"],
                "MAE_fl_kmh":          fl_row.get("MAE_fl", 0),
                "RMSE_fl_kmh":         fl_row.get("RMSE_fl", 0),
                "MAPE_fl_pct":         fl_row.get("MAPE_fl", 0),
                "so_timesteps":        len(speeds),
            })
    return rows


def run_prediction_session(session_key: str, json_paths: List[str],
                           verbose: bool = True, force_retrain: bool = False,
                           horizons: Optional[List[float]] = None) -> List[dict]:
    horizons = horizons or [5]
    label = SESSION_LABEL[session_key]
    print(f"\n{'═'*65}")
    print(f"  KHUNG GIỜ: {label}   |   Horizon: {', '.join(str(h) for h in horizons)} phút")
    print(f"  Số file JSON: {len(json_paths)}")
    print(f"  Mô hình: BiLSTM + Federated Learning (SCAFFOLD)")
    print(f"{'═'*65}")

    print("\n  [1/3] Đọc & xử lý dữ liệu JSON...")
    snaps = load_snapshots(json_paths)
    records = extract_records(snaps)
    print(f"        Snapshots: {len(snaps)}  |  Bản ghi: {len(records)}")

    print("\n  [2/3] Lấy model BiLSTM (ưu tiên nạp từ saved_models/)...")
    node_data, fl_map, from_cache = get_trained_nodes(
        session_key, records, verbose=verbose, force_retrain=force_retrain)
    if not node_data:
        print("  [LỖI] Không có node nào đủ dữ liệu để train!")
        return []

    fl_maes = [m["MAE_fl"] for m in fl_map.values()]
    print(f"        {'[CACHED] Nạp' if from_cache else 'Đã train + FL'} "
          f"{len(node_data)} node  |  MAE 1 bước (5') sau FL: {np.mean(fl_maes):.2f} km/h")

    print("\n  [3/3] Dự báo...")
    return predict_session(session_key, records, node_data, fl_map, horizons)


# =============================================================================
# IN / LƯU
# =============================================================================

def print_predictions(predictions: List[dict], session_key: str,
                      horizon: float) -> None:
    if not predictions:
        print("  Không có kết quả dự báo.")
        return

    label = SESSION_LABEL[session_key]
    now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    print(f"\n{'═'*80}")
    print(f"  DỰ BÁO GIAO THÔNG — {label.upper()} — SAU {horizon:g} PHÚT")
    print(f"  Mô hình: BiLSTM + Federated Learning (SCAFFOLD)")
    print(f"  Thời điểm chạy: {now}")
    if horizon > STEP_MINUTES:
        print(f"  Lưu ý: dự báo đệ quy {math.ceil(horizon / STEP_MINUTES)} bước, "
              f"càng xa càng kém chắc chắn; cột MAE là của dự báo 5 phút")
    print(f"{'═'*80}")

    road_groups: Dict[str, List[dict]] = {}
    for p in predictions:
        road_groups.setdefault(p["tuyen_duong"] or "Không rõ", []).append(p)

    for road, rows in sorted(road_groups.items()):
        print(f"\n  📍 {road}")
        print(f"  {'Đoạn đường':<38} {'Hiện tại':>10} {'Dự báo':>8} "
              f"{'Bình thường':>12} {'Tình trạng':<16} {'MAE 5p':>7}")
        print(f"  {'─'*95}")
        for p in rows:
            seg_short = p["segment"]
            if len(seg_short) > 36:
                seg_short = seg_short[:33] + "..."
            status = f"{p['emoji']} {p['du_bao_tinh_trang']}"
            print(f"  {seg_short:<38} "
                  f"{p['toc_do_hien_tai']:>8.1f}   "
                  f"{p['toc_do_du_bao']:>6.1f}   "
                  f"{p['toc_do_binh_thuong']:>10.1f}   "
                  f"{status:<16} "
                  f"{p['MAE_fl_kmh']:>5.2f}")

    print(f"\n{'─'*80}")
    total = len(predictions)
    counts: Dict[str, int] = {}
    for p in predictions:
        counts[p["du_bao_tinh_trang"]] = counts.get(p["du_bao_tinh_trang"], 0) + 1
    print(f"  TỔNG KẾT  ({total} đoạn đường):")
    for label_c, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        emoji = next((p["emoji"] for p in predictions
                      if p["du_bao_tinh_trang"] == label_c), "")
        pct = cnt / total * 100
        print(f"    {emoji} {label_c:<15} {cnt:3d} đoạn  ({pct:4.1f}%)  {'█' * int(pct / 5)}")
    print(f"\n  Tốc độ TB hiện tại : {np.mean([p['toc_do_hien_tai'] for p in predictions]):.1f} km/h")
    print(f"  Tốc độ TB dự báo   : {np.mean([p['toc_do_du_bao'] for p in predictions]):.1f} km/h")
    print(f"{'═'*80}")


def _csv_row(p: dict) -> dict:
    return {
        "horizon_min":            p["horizon_min"],
        "khung_gio":              p["khung_gio"],
        "tuyen_duong":            p["tuyen_duong"],
        "doan_duong":             p["segment"],
        "toc_do_hien_tai_kmh":    p["toc_do_hien_tai"],
        "toc_do_du_bao_kmh":      p["toc_do_du_bao"],
        "toc_do_binh_thuong_kmh": p["toc_do_binh_thuong"],
        "tile_toc_do_vs_freeflow": p["tile_so_voi_FF"],
        "tinh_trang_hien_tai":    p["tinh_trang_hien_tai"],
        "du_bao_tinh_trang":      p["du_bao_tinh_trang"],
        "MAE_fl_kmh":             p["MAE_fl_kmh"],
        "RMSE_fl_kmh":            p["RMSE_fl_kmh"],
        "MAPE_fl_pct":            p["MAPE_fl_pct"],
    }


def save_predictions(predictions: List[dict], session_key: str) -> str:
    """CSV chứa mọi horizon, phân biệt bằng cột horizon_min."""
    out_dir = os.path.join(OUTPUT_DIR, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"prediction_{session_key}.csv")
    write_csv([_csv_row(p) for p in predictions], path)
    return path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dự báo giao thông — BiLSTM + Federated Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python predict.py                              # 3 khung giờ, horizon 5/15/30/60 phút
  python predict.py --session sang               # chỉ buổi sáng
  python predict.py --horizon 7 25               # mốc lẻ: 7 phút và 25 phút
  python predict.py --quiet
  python predict.py --force-retrain
        """)
    parser.add_argument("--session", nargs="*", choices=["sang", "trua", "chieu"],
                        default=None)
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
    print("  DỰ BÁO GIAO THÔNG NGẮN HẠN — BiLSTM + Federated Learning")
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

        preds = run_prediction_session(session_key, files, verbose=verbose,
                                       force_retrain=args.force_retrain,
                                       horizons=horizons)
        if preds:
            for h in horizons:
                print_predictions([p for p in preds if p["horizon_min"] == h],
                                  session_key, h)
            saved_paths.append(save_predictions(preds, session_key))
            all_predictions.extend(preds)

    if len(sessions) > 1 and all_predictions:
        out_dir = os.path.join(OUTPUT_DIR, "predictions")
        summary_path = os.path.join(out_dir, "prediction_all_sessions.csv")
        write_csv([_csv_row(p) for p in all_predictions], summary_path)
        saved_paths.append(summary_path)

    print(f"\n  Tổng thời gian: {time.time() - t0:.1f}s")
    print("  Kết quả đã lưu:")
    for p in saved_paths:
        print(f"    → {p}")
    print()


if __name__ == "__main__":
    main()
