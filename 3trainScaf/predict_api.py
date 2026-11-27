import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SESSION_LABEL, SEQ_LEN, HORIZONS
from data_loader import load_all_sessions, load_snapshots, extract_records
from predict import get_trained_nodes, predict_session


def run_prediction_api(sessions=None, horizons=None, verbose=False):
    """
    Dự báo cho các khung giờ (None = cả 3) và các mốc horizons (phút).
    Trả về:
      {"sang": [ {..., "horizon_min": 15, ...}, ... ], "trua": [...], "chieu": [...],
       "summary": {...}}
    Mỗi dict = 1 đoạn đường × 1 horizon.
    """
    if sessions is None:
        sessions = ["sang", "trua", "chieu"]
    if not horizons:
        horizons = list(HORIZONS)
    horizons = [float(h) for h in horizons if 0 < float(h) <= 60]
    if not horizons:
        return {"error": "horizon phải trong khoảng (0, 60] phút"}

    session_files = load_all_sessions()
    if sum(len(v) for v in session_files.values()) == 0:
        return {"error": "Không tìm thấy file JSON (data_reduce_YYYYMMDD_S/T/C.json)"}

    result, all_maes, sessions_run = {}, [], []

    for session_key in sessions:
        files = session_files.get(session_key, [])
        if not files:
            result[session_key] = []
            continue

        snaps = load_snapshots(files)
        records = extract_records(snaps)
        node_data, fl_map, _ = get_trained_nodes(session_key, records, verbose=verbose)
        if not node_data:
            result[session_key] = []
            continue

        raw = predict_session(session_key, records, node_data, fl_map, horizons)
        preds = [{
            "session":          session_key,
            "session_label":    SESSION_LABEL[session_key],
            "horizon_min":      p["horizon_min"],
            "segment":          p["segment"],
            "road":             p["tuyen_duong"] or "Không rõ",
            "current_speed":    p["toc_do_hien_tai"],
            "predicted_speed":  p["toc_do_du_bao"],
            "freeflow_speed":   p["toc_do_binh_thuong"],
            "ratio_vs_ff":      p["tile_so_voi_FF"],
            "current_status":   p["tinh_trang_hien_tai"],
            "predicted_status": p["du_bao_tinh_trang"],
            "emoji":            p["emoji"],
            "MAE_fl_kmh":       round(p["MAE_fl_kmh"], 2),   # sai số dự báo 5 phút
            "RMSE_fl_kmh":      round(p["RMSE_fl_kmh"], 2),
            "MAPE_fl_pct":      round(p["MAPE_fl_pct"], 1),
            "MAE_local_kmh":    round(p["MAE_local_kmh"], 2),
        } for p in raw]

        result[session_key] = preds
        sessions_run.append(session_key)
        all_maes.extend(p["MAE_fl_kmh"] for p in preds if p["MAE_fl_kmh"])

    n_seg = sum(len(result.get(s, [])) for s in sessions_run) // max(1, len(horizons))
    result["summary"] = {
        "sessions_run":   sessions_run,
        "horizons":       horizons,
        "total_segments": n_seg,
        "avg_mae":        round(float(np.mean(all_maes)), 2) if all_maes else 0.0,
        "seq_len":        SEQ_LEN,
        "model":          "BiLSTM + SCAFFOLD",
    }
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="predict_api.py — test trực tiếp")
    parser.add_argument("--session", nargs="*", choices=["sang", "trua", "chieu"], default=None)
    parser.add_argument("--horizon", nargs="*", type=float, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    data = run_prediction_api(sessions=args.session, horizons=args.horizon,
                              verbose=args.verbose)
    print(json.dumps(data, ensure_ascii=False, indent=2 if args.pretty else None))
