import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from config import OUTPUT_DIR, SESSION_LABEL, out_dir, comparison_csv
from data_loader import (
    load_all_sessions, load_snapshots, extract_records,
    write_csv, summary_sessions,
)
from models import METHOD_NAMES
from train_evaluate import run_one_method

METHODS = ["gru", "lstm", "bilstm"]


def run_session_all_methods(session_key: str,
                             json_paths: List[str],
                             verbose: bool = True,
                             force_retrain: bool = False) -> List[dict]:

    label = SESSION_LABEL[session_key]
    print(f"\n{'═'*70}")
    print(f"  KHUNG GIỜ: {label}  ({len(json_paths)} file JSON)")
    print(f"{'═'*70}")

    snaps = load_snapshots(json_paths)
    records = extract_records(snaps)
    n_nodes = len({r["segment"] for r in records})

    print(f"  Snapshots : {len(snaps)}  |  Bản ghi : {len(records)}  |  "
          f"Nodes : {n_nodes}")

    base_dir = os.path.join(OUTPUT_DIR, session_key)
    os.makedirs(base_dir, exist_ok=True)

    write_csv(records, os.path.join(base_dir, "traffic_data.csv"))

    results_this_session = []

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

        write_csv(
            res["local_metrics"],
            os.path.join(method_out, "local_results.csv")
        )

        write_csv(
            res["fl_metrics"],
            os.path.join(method_out, "fl_results.csv")
        )

        write_csv(
            res["round_log"],
            os.path.join(method_out, "fl_rounds.csv")
        )

        summary_data = {
            k: v for k, v in res.items()
            if k not in ("local_metrics", "fl_metrics", "round_log")
        }

        with open(
            os.path.join(method_out, "summary.json"),
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)

        results_this_session.append(res)

    return results_this_session


def build_comparison_table(all_results: List[dict]) -> List[dict]:
    rows = []

    for res in all_results:
        if not res:
            continue

        label_s = SESSION_LABEL.get(res["session"], res["session"])
        label_m = METHOD_NAMES.get(res["method"], res["method"])

        for phase, mae_key, rmse_key, mape_key in [
            ("Trước FL (Local)", "avg_MAE_local", "avg_RMSE_local", "avg_MAPE_local"),
            ("Sau FL (Federated)", "avg_MAE_fl", "avg_RMSE_fl", "avg_MAPE_fl"),
        ]:
            rows.append({
                "khung_gio": label_s,
                "phuong_phap": label_m,
                "giai_doan": phase,
                "MAE_kmh": res[mae_key],
                "RMSE_kmh": res[rmse_key],
                "MAPE_pct": res[mape_key],
                "so_node": res["num_nodes"],
                "fl_rounds": res["fl_rounds"],
            })

    return rows


def print_comparison_table(all_results: List[dict]) -> None:

    def _bar(v: float, max_v: float = 5.0, width: int = 12) -> str:
        filled = int(min(v / max_v, 1.0) * width)
        return "█" * filled + "░" * (width - filled)

    print(f"\n{'═'*80}")
    print("  BẢNG SO SÁNH 3 PHƯƠNG PHÁP × 3 KHUNG GIỜ")
    print("  Thang đo: MAE (km/h) | RMSE (km/h) | MAPE (%)")
    print(f"{'═'*80}")

    for session_key in ["sang", "trua", "chieu"]:

        session_res = [
            r for r in all_results
            if r.get("session") == session_key
        ]

        if not session_res:
            continue

        print(f"\n  ▶ {SESSION_LABEL[session_key]}")
        print(
            f"  {'Phương pháp':<12} {'Giai đoạn':<22} "
            f"{'MAE':>8} {'RMSE':>8} {'MAPE%':>7}  Bar (MAE)"
        )

        print(f"  {'─'*72}")

        for method in METHODS:

            r = next(
                (x for x in session_res if x["method"] == method),
                None
            )

            if r is None:
                continue

            label_m = METHOD_NAMES[method]

            print(
                f"  {label_m:<12} {'Trước FL':<22} "
                f"{r['avg_MAE_local']:>7.2f} "
                f"{r['avg_RMSE_local']:>7.2f} "
                f"{r['avg_MAPE_local']:>6.1f}%  "
                f"{_bar(r['avg_MAE_local'])}"
            )

            star = " ★" if method == _find_best_method(session_res) else ""

            print(
                f"  {'':<12} {'Sau FL':22} "
                f"{r['avg_MAE_fl']:>7.2f} "
                f"{r['avg_RMSE_fl']:>7.2f} "
                f"{r['avg_MAPE_fl']:>6.1f}%  "
                f"{_bar(r['avg_MAE_fl'])}"
                f"  Δ={r['improvement_MAE']:+.2f}{star}"
            )

    print(f"\n{'═'*80}")

    best = _find_best_method(all_results)

    if best:

        print(f"\n  TỔNG HỢP (MAE sau FL, trung bình 3 khung giờ):")
        print(f"  {'Phương pháp':<12} {'MAE TB':>10}  {'Xếp hạng'}")
        print(f"  {'─'*35}")

        avgs = {}

        for method in METHODS:
            vals = [
                r["avg_MAE_fl"]
                for r in all_results
                if r.get("method") == method
            ]

            if vals:
                avgs[method] = round(float(np.mean(vals)), 3)

        ranked = sorted(avgs.items(), key=lambda x: x[1])

        for rank, (method, mae) in enumerate(ranked, 1):

            star = " ★ TỐT NHẤT" if rank == 1 else ""

            print(
                f"  {METHOD_NAMES[method]:<12} "
                f"{mae:>8.3f} km/h  "
                f"#{rank}{star}"
            )

    print(f"{'═'*80}\n")


def _find_best_method(results: List[dict]) -> Optional[str]:

    method_maes: Dict[str, List[float]] = {
        m: [] for m in METHODS
    }

    for r in results:
        if (
            r.get("method") in METHODS and
            r.get("avg_MAE_fl") is not None
        ):
            method_maes[r["method"]].append(r["avg_MAE_fl"])

    avgs = {
        m: float(np.mean(v))
        for m, v in method_maes.items()
        if v
    }

    return min(avgs, key=avgs.get) if avgs else None


def run_all(
    verbose: bool = True,
    force_retrain: bool = False
) -> Dict:

    t0 = time.time()

    print(f"\n{'═'*70}")
    print("  NODE-AGENT FEDERATED LEARNING — SO SÁNH 3 PHƯƠNG PHÁP")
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
            print(
                f"\n  [SKIP] "
                f"{SESSION_LABEL[session_key]}: không có file"
            )
            continue

        res = run_session_all_methods(
            session_key,
            files,
            verbose,
            force_retrain
        )

        all_results.extend(res)

    comparison_rows = build_comparison_table(all_results)

    write_csv(
        comparison_rows,
        comparison_csv()
    )

    print_comparison_table(all_results)

    elapsed = time.time() - t0

    print(f"  Tổng thời gian: {elapsed:.1f}s")
    print(f"  Kết quả: {comparison_csv()}\n")

    return {
        "all_results": all_results,
        "elapsed_sec": round(elapsed, 1)
    }


if __name__ == "__main__":
    run_all(verbose=True)