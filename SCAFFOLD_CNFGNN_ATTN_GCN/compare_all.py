import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

import config as _cfg
from config import OUTPUT_DIR, SESSION_LABEL, comparison_csv, out_dir
from data_loader import (
    extract_records,
    load_all_sessions,
    load_snapshots,
    summary_sessions,
    write_csv,
)
from models import METHOD_NAMES
from plot_loss import plot_round_loss, plot_summary_grid
from train_evaluate import run_one_method

METHODS = ["gru", "lstm"]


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

        write_csv(res["local_metrics"], os.path.join(method_out, "local_results.csv"))
        write_csv(res["fl_metrics"], os.path.join(method_out, "fl_results.csv"))
        write_csv(res["round_log"], os.path.join(method_out, "fl_rounds.csv"))
        plot_round_loss(
            res["round_log"],
            os.path.join(method_out, "loss_fl_rounds.png"),
            session_key=session_key,
            method=method,
        )

        summary_data = {
            k: v for k, v in res.items()
            if k not in ("local_metrics", "fl_metrics", "round_log")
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
        for phase, mae_key, rmse_key, mape_key, time_key in [
            ("Trước FL (Local)", "avg_MAE_local", "avg_RMSE_local", "avg_MAPE_local", "local_train_time_s"),
            ("Sau FL (Attn+GCN)", "avg_MAE_fl", "avg_RMSE_fl", "avg_MAPE_fl", "fl_train_time_s"),
        ]:
            rows.append({
                "khung_gio":          label_s,
                "phuong_phap":        label_m,
                "dropout":            res.get("dropout", _cfg.DROPOUT),
                "giai_doan":          phase,
                "MAE_kmh":            res[mae_key],
                "RMSE_kmh":           res[rmse_key],
                "MAPE_pct":           res[mape_key],
                "train_time_s":       res.get(time_key, 0.0),
                "total_train_time_s": res.get("total_train_time_s", 0.0),
                "so_node":            res["num_nodes"],
                "fl_rounds":          res["fl_rounds"],
            })
    return rows


def _find_best_method(results: List[dict]) -> Optional[str]:
    method_maes: Dict[str, List[float]] = {m: [] for m in METHODS}
    for r in results:
        if r.get("method") in METHODS and r.get("avg_MAE_fl") is not None:
            method_maes[r["method"]].append(r["avg_MAE_fl"])
    avgs = {m: float(np.mean(v)) for m, v in method_maes.items() if v}
    return min(avgs, key=avgs.get) if avgs else None


def print_comparison_table(all_results: List[dict]) -> None:
    def _bar(v: float, max_v: float = 5.0, width: int = 12) -> str:
        filled = int(min(v / max_v, 1.0) * width)
        return "█" * filled + "░" * (width - filled)

    print(f"\n{'═'*88}")
    print(f"  BẢNG SO SÁNH SCAFFOLD + CNFGNN (Attn+GCN, dropout={_cfg.DROPOUT:g}) × 3 KHUNG GIỜ")
    print("  Thang đo: MAE (km/h) | RMSE (km/h) | MAPE (%) | Time (s)")
    print(f"{'═'*88}")

    for session_key in ["sang", "trua", "chieu"]:
        session_res = [r for r in all_results if r.get("session") == session_key]
        if not session_res:
            continue

        print(f"\n  ▶ {SESSION_LABEL[session_key]}")
        print(
            f"  {'Phương pháp':<12} {'Giai đoạn':<22} "
            f"{'MAE':>8} {'RMSE':>8} {'MAPE%':>7} {'Time(s)':>8}  Bar (MAE)"
        )
        print(f"  {'─'*82}")

        best_s = _find_best_method(session_res)
        for method in METHODS:
            r = next((x for x in session_res if x["method"] == method), None)
            if r is None:
                continue
            label_m = METHOD_NAMES[method]
            print(
                f"  {label_m:<12} {'Trước FL (Local)':<22} "
                f"{r['avg_MAE_local']:>7.3f} "
                f"{r['avg_RMSE_local']:>7.3f} "
                f"{r['avg_MAPE_local']:>6.2f}% "
                f"{r.get('local_train_time_s', 0.0):>7.2f}s  "
                f"{_bar(r['avg_MAE_local'])}"
            )
            star = " ★" if method == best_s else ""
            print(
                f"  {'':<12} {'Sau FL (Attn+GCN)':<22} "
                f"{r['avg_MAE_fl']:>7.3f} "
                f"{r['avg_RMSE_fl']:>7.3f} "
                f"{r['avg_MAPE_fl']:>6.2f}% "
                f"{r.get('fl_train_time_s', 0.0):>7.2f}s  "
                f"{_bar(r['avg_MAE_fl'])}"
                f"  Δ={r['improvement_MAE']:+.3f}{star}"
            )

    print(f"\n{'═'*88}")
    best = _find_best_method(all_results)
    if best:
        print("\n  TỔNG HỢP (MAE sau FL, trung bình các khung giờ):")
        print(f"  {'Phương pháp':<12} {'MAE TB':>10}  {'Xếp hạng'}")
        print(f"  {'─'*35}")
        avgs = {}
        for method in METHODS:
            vals = [r["avg_MAE_fl"] for r in all_results if r.get("method") == method]
            if vals:
                avgs[method] = round(float(np.mean(vals)), 3)
        for rank, (method, mae) in enumerate(sorted(avgs.items(), key=lambda x: x[1]), 1):
            star = " ★ TỐT NHẤT" if rank == 1 else ""
            print(f"  {METHOD_NAMES[method]:<12} {mae:>8.3f} km/h  #{rank}{star}")
    print(f"{'═'*88}\n")


def run_all(verbose: bool = True, force_retrain: bool = False) -> Dict:
    t0 = time.time()
    print(f"\n{'═'*70}")
    print(f"  SCAFFOLD + CNFGNN (ServerAttnGCN, dropout={_cfg.DROPOUT:g}) — GRU / LSTM × 3 KHUNG GIỜ")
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
    if len(all_results) > 1:
        logs_by_key = {
            (r["session"], r["method"]): r.get("round_log", [])
            for r in all_results
            if r.get("round_log")
        }
        plot_summary_grid(
            logs_by_key,
            os.path.join(OUTPUT_DIR, f"loss_fl_rounds_all{_cfg._algo_tag()}.png"),
        )
    print_comparison_table(all_results)

    elapsed = time.time() - t0
    print(f"  Tổng thời gian: {elapsed:.1f}s")
    print(f"  Kết quả: {comparison_csv()}\n")
    return {"all_results": all_results, "elapsed_sec": round(elapsed, 1)}


if __name__ == "__main__":
    run_all(verbose=True)
