import json
import os
import time
from typing import Dict, List

import numpy as np

from config import OUTPUT_DIR, SESSION_LABEL, comparison_csv, out_dir
from data_loader import (
    extract_records,
    load_all_sessions,
    load_snapshots,
    summary_sessions,
    write_csv,
)
from models import METHOD_NAMES
from train_evaluate import run_one_method

METHODS = ["stgcn"]


def run_session_all_methods(
    session_key: str,
    json_paths: List[str],
    verbose: bool = True,
    force_retrain: bool = False,
) -> List[dict]:
    label = SESSION_LABEL[session_key]
    print(f"\n{'═'*70}")
    print(f"  KHUNG GIỜ: {label}  ({len(json_paths)} file JSON)")
    print(f"{'═'*70}")

    snaps = load_snapshots(json_paths)
    records = extract_records(snaps)
    n_nodes = len({r["segment"] for r in records})

    print(f"  Snapshots : {len(snaps)}  |  Bản ghi : {len(records)}  |  Nodes : {n_nodes}")

    base_dir = os.path.join(OUTPUT_DIR, session_key)
    os.makedirs(base_dir, exist_ok=True)
    write_csv(records, os.path.join(base_dir, "traffic_data.csv"))

    results_this_session: List[dict] = []
    for method in METHODS:
        method_out = out_dir(session_key, method)
        res = run_one_method(
            method=method,
            session_key=session_key,
            records=records,
            verbose=verbose,
            force_retrain=force_retrain,
        )
        if not res:
            continue

        write_csv(res["test_metrics"], os.path.join(method_out, "test_results.csv"))
        write_csv(res["train_history"], os.path.join(method_out, "train_history.csv"))

        summary_data = {
            k: v for k, v in res.items()
            if k not in ("test_metrics", "train_history")
        }
        with open(os.path.join(method_out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)

        results_this_session.append(res)

    return results_this_session


def build_comparison_table(all_results: List[dict]) -> List[dict]:
    rows: List[dict] = []
    for res in all_results:
        if not res:
            continue
        label_s = SESSION_LABEL.get(res["session"], res["session"])
        label_m = METHOD_NAMES.get(res["method"], res["method"])
        rows.append({
            "khung_gio":   label_s,
            "phuong_phap": label_m,
            "giai_doan":   "Centralized (STGCN)",
            "MAE_kmh":     res["avg_MAE"],
            "RMSE_kmh":    res["avg_RMSE"],
            "MAPE_pct":    res["avg_MAPE"],
            "so_node":     res["num_nodes"],
            "epochs":      res["epochs"],
        })
    return rows


def print_comparison_table(all_results: List[dict]) -> None:
    def _bar(v: float, max_v: float = 5.0, width: int = 12) -> str:
        filled = int(min(v / max_v, 1.0) * width)
        return "█" * filled + "░" * (width - filled)

    print(f"\n{'═'*80}")
    print("  BẢNG KẾT QUẢ STGCN (GCN + GRU THUẦN) × 3 KHUNG GIỜ (HỆ 3:1)")
    print("  Thang đo: MAE (km/h) | RMSE (km/h) | MAPE (%)")
    print(f"{'═'*80}")
    print(
        f"  {'Khung giờ':<28} {'Phương pháp':<16} "
        f"{'MAE':>8} {'RMSE':>8} {'MAPE%':>7}  Bar (MAE)"
    )
    print(f"  {'─'*76}")

    for session_key in ["sang", "trua", "chieu"]:
        r = next((x for x in all_results if x.get("session") == session_key), None)
        if r is None:
            continue
        print(
            f"  {SESSION_LABEL[session_key]:<28} {METHOD_NAMES[r['method']]:<16} "
            f"{r['avg_MAE']:>7.3f} "
            f"{r['avg_RMSE']:>7.3f} "
            f"{r['avg_MAPE']:>6.2f}%  "
            f"{_bar(r['avg_MAE'])}"
        )

    if all_results:
        avg_mae = float(np.mean([r["avg_MAE"] for r in all_results]))
        avg_rmse = float(np.mean([r["avg_RMSE"] for r in all_results]))
        avg_mape = float(np.mean([r["avg_MAPE"] for r in all_results]))
        print(f"  {'─'*76}")
        print(
            f"  {'TRUNG BÌNH 3 KHUNG GIỜ':<28} {'STGCN (GCN+GRU)':<16} "
            f"{avg_mae:>7.3f} {avg_rmse:>7.3f} {avg_mape:>6.2f}%"
        )
    print(f"{'═'*80}\n")


def run_all(verbose: bool = True, force_retrain: bool = False) -> Dict:
    t0 = time.time()
    print(f"\n{'═'*70}")
    print("  STGCN (2-LAYER GCN + GRU THUẦN, HỆ 3:1) × 3 KHUNG GIỜ")
    print("  Đồ án tốt nghiệp — Dự báo lưu lượng giao thông ngắn hạn")
    print(f"{'═'*70}")

    session_files = load_all_sessions()
    summary_sessions(session_files)
    if sum(len(v) for v in session_files.values()) == 0:
        print("\n[LỖI] Không tìm thấy file JSON!")
        return {}

    all_results: List[dict] = []
    for session_key in ["sang", "trua", "chieu"]:
        files = session_files.get(session_key, [])
        if not files:
            print(f"\n  [SKIP] {SESSION_LABEL[session_key]}: không có file")
            continue
        res = run_session_all_methods(session_key, files, verbose, force_retrain)
        all_results.extend(res)

    comparison_rows = build_comparison_table(all_results)
    write_csv(comparison_rows, comparison_csv())
    print_comparison_table(all_results)

    elapsed = time.time() - t0
    print(f"  Tổng thời gian: {elapsed:.1f}s")
    print(f"  Kết quả: {comparison_csv()}\n")
    return {"all_results": all_results, "elapsed_sec": round(elapsed, 1)}


if __name__ == "__main__":
    run_all(verbose=True)
