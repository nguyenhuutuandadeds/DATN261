"""
Chạy lại tất cả 7 giải thuật trong dự án trên toàn bộ 5 random seeds
(42, 123, 999, 2024, 2025) và tổng hợp trung bình 5 seeds trên các thước đo MAE, RMSE, MAPE.
"""

import argparse
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "multiseed_results")

ALL_SEEDS = [42, 123, 999, 2024, 2025]

ALGORITHMS: List[Tuple[str, str]] = [
    ("3trainFedAvg", "comparison_all_fedavg_byday.csv"),
    ("3trainFedProx", "comparison_all_fedprox_byday.csv"),
    ("3trainScaf", "comparison_all_scaffold_byday.csv"),
    ("CNFGNN", "comparison_all_cnfgnn_byday.csv"),
    ("SCAFFOLD_CNFGNN", "comparison_all_scaffold_cnfgnn_byday.csv"),
    ("SCAFFOLD_CNFGNN_ATTN_GCN", "comparison_all_scaffold_cnfgnn_attngcn_byday.csv"),
    ("STGCN_GRU_GCN", "comparison_all_stgcn_byday.csv"),
]

SESSION_ORDER = {
    "Buổi sáng (6:30–7:30)": 0,
    "Buổi trưa (12:00–13:00)": 1,
    "Buổi chiều (17:00–18:00)": 2,
}

METHOD_ORDER = {
    "GRU": 0,
    "LSTM": 1,
    "BiLSTM": 2,
    "STGCN (GCN+GRU)": 3,
}

METRICS = ["MAE_kmh", "RMSE_kmh", "MAPE_pct"]


def get_csv_path(algo: str, csv_name: str, seed: int) -> str:
    return os.path.join(RESULTS_ROOT, f"seed_{seed}", algo, "output", csv_name)


def run_algorithm_for_seed(
    algo: str,
    csv_name: str,
    seed: int,
    run_idx: int,
    total_runs: int,
    rerun: bool = True,
) -> None:
    csv_path = get_csv_path(algo, csv_name, seed)
    if os.path.exists(csv_path) and not rerun:
        print(f"[SKIP {run_idx}/{total_runs}] {algo} (seed={seed}) đã có tại {csv_path}", flush=True)
        return

    algo_dir = os.path.join(PROJECT_ROOT, algo)
    out_dir = os.path.join(RESULTS_ROOT, f"seed_{seed}", algo, "output")
    model_dir = os.path.join(RESULTS_ROOT, f"seed_{seed}", algo, "saved_models")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    env = os.environ.copy()
    env["DATN_SEED"] = str(seed)
    env["DATN_DATA_DIR"] = DATA_DIR
    env["DATN_OUTPUT_DIR"] = out_dir
    env["DATN_MODEL_DIR"] = model_dir
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [sys.executable, "run_pipeline.py", "--force-retrain", "--no-verbose"]
    print(f"\n{'='*72}", flush=True)
    print(f"[RUN {run_idx}/{total_runs}] {algo} | seed={seed}", flush=True)
    print(f"{'='*72}", flush=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=algo_dir, env=env, check=False)
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(f"Thất bại khi chạy {algo} (seed={seed}), returncode={proc.returncode}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Chạy xong nhưng không tìm thấy file kết quả: {csv_path}")

    print(f"[DONE {run_idx}/{total_runs}] {algo} | seed={seed} | {elapsed:.1f}s -> {csv_path}", flush=True)


def is_final_stage(stage: str) -> bool:
    s = str(stage).lower()
    return s.startswith("sau fl") or s.startswith("centralized")


def aggregate_results() -> None:
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    n_seeds = len(ALL_SEEDS)
    seed_str = ", ".join(str(s) for s in ALL_SEEDS)
    prefix = f"summary_{n_seeds}seeds"

    frames: List[pd.DataFrame] = []
    for algo, csv_name in ALGORITHMS:
        for seed in ALL_SEEDS:
            csv_path = get_csv_path(algo, csv_name, seed)
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"Thiếu file kết quả: {csv_path}")
            df = pd.read_csv(csv_path)
            df["thuat_toan"] = algo
            df["seed"] = seed
            frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)

    # 1. Tổng hợp chi tiết theo (thuat_toan, khung_gio, phuong_phap, giai_doan)
    group_cols = ["thuat_toan", "khung_gio", "phuong_phap", "giai_doan"]
    algo_rank = {name: i for i, (name, _) in enumerate(ALGORITHMS)}

    detailed_rows: List[Dict] = []
    for keys, grp in all_df.groupby(group_cols, sort=False):
        algo, session, method, stage = keys
        row: Dict = {
            "thuat_toan": algo,
            "khung_gio": session,
            "phuong_phap": method,
            "giai_doan": stage,
            "so_seed": len(grp),
        }
        grp_by_seed = grp.set_index("seed")
        for m in METRICS:
            vals = [float(grp_by_seed.loc[s, m]) for s in ALL_SEEDS]
            for s, v in zip(ALL_SEEDS, vals):
                row[f"{m}_seed{s}"] = round(v, 4)
            row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4)
        detailed_rows.append(row)

    detailed_df = pd.DataFrame(detailed_rows)
    detailed_df["_a"] = detailed_df["thuat_toan"].map(algo_rank)
    detailed_df["_s"] = detailed_df["khung_gio"].map(SESSION_ORDER).fillna(99)
    detailed_df["_m"] = detailed_df["phuong_phap"].map(METHOD_ORDER).fillna(99)
    detailed_df["_g"] = detailed_df["giai_doan"].apply(lambda x: 1 if is_final_stage(x) else 0)
    detailed_df = detailed_df.sort_values(["_a", "_s", "_m", "_g"]).drop(columns=["_a", "_s", "_m", "_g"])

    detailed_path = os.path.join(RESULTS_ROOT, f"{prefix}_by_session.csv")
    detailed_df.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    # 2. Chỉ lọc giai đoạn cuối (Sau FL / Centralized) theo từng khung giờ
    final_session_df = detailed_df[detailed_df["giai_doan"].apply(is_final_stage)].copy()
    final_session_path = os.path.join(RESULTS_ROOT, f"{prefix}_final_by_session.csv")
    final_session_df.to_csv(final_session_path, index=False, encoding="utf-8-sig")

    # 3. Tổng hợp trung bình 3 khung giờ × 5 seeds cho từng (thuat_toan, phuong_phap, giai_doan)
    per_seed_overall = (
        all_df.groupby(["thuat_toan", "phuong_phap", "giai_doan", "seed"], as_index=False)[METRICS]
        .mean()
    )

    overall_rows: List[Dict] = []
    for keys, grp in per_seed_overall.groupby(["thuat_toan", "phuong_phap", "giai_doan"], sort=False):
        algo, method, stage = keys
        row = {
            "thuat_toan": algo,
            "phuong_phap": method,
            "giai_doan": stage,
            "so_seed": len(grp),
        }
        grp_by_seed = grp.set_index("seed")
        for m in METRICS:
            vals = [float(grp_by_seed.loc[s, m]) for s in ALL_SEEDS]
            for s, v in zip(ALL_SEEDS, vals):
                row[f"{m}_seed{s}"] = round(v, 4)
            row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{m}_std"] = round(float(np.std(vals, ddof=1)), 4)
        overall_rows.append(row)

    overall_df = pd.DataFrame(overall_rows)
    overall_df["_a"] = overall_df["thuat_toan"].map(algo_rank)
    overall_df["_m"] = overall_df["phuong_phap"].map(METHOD_ORDER).fillna(99)
    overall_df["_g"] = overall_df["giai_doan"].apply(lambda x: 1 if is_final_stage(x) else 0)
    overall_df = overall_df.sort_values(["_a", "_m", "_g"]).drop(columns=["_a", "_m", "_g"])

    overall_path = os.path.join(RESULTS_ROOT, f"{prefix}_overall_by_model.csv")
    overall_df.to_csv(overall_path, index=False, encoding="utf-8-sig")

    # 4. Bảng tổng hợp cuối cùng (chỉ Sau FL / Centralized)
    final_overall_df = overall_df[overall_df["giai_doan"].apply(is_final_stage)].copy()
    final_overall_path = os.path.join(RESULTS_ROOT, f"{prefix}_final_overall.csv")
    final_overall_df.to_csv(final_overall_path, index=False, encoding="utf-8-sig")

    # 5. Xuất báo cáo Markdown
    md_lines: List[str] = [
        f"# Tổng hợp kết quả trung bình {n_seeds} Random Seeds ({seed_str})",
        "",
        "Các thước đo đánh giá: **MAE (km/h)**, **RMSE (km/h)**, **MAPE (%)**.",
        f"Giá trị trình bày theo định dạng `mean ± std` (độ lệch chuẩn mẫu `ddof=1` trên {n_seeds} seeds).",
        "",
        "## 1. Tổng hợp trung bình cả 3 khung giờ (Giai đoạn chính: Sau FL / Centralized)",
        "",
        "| Thuật toán | Phương pháp | Giai đoạn | MAE (km/h) | RMSE (km/h) | MAPE (%) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for _, r in final_overall_df.sort_values("MAE_kmh_mean").iterrows():
        md_lines.append(
            f"| {r['thuat_toan']} | {r['phuong_phap']} | {r['giai_doan']} "
            f"| {r['MAE_kmh_mean']:.3f} ± {r['MAE_kmh_std']:.3f} "
            f"| {r['RMSE_kmh_mean']:.3f} ± {r['RMSE_kmh_std']:.3f} "
            f"| {r['MAPE_pct_mean']:.3f} ± {r['MAPE_pct_std']:.3f} |"
        )

    md_lines += [
        "",
        "## 2. Chi tiết theo từng khung giờ (Giai đoạn chính: Sau FL / Centralized)",
        "",
        "| Khung giờ | Thuật toán | Phương pháp | MAE (km/h) | RMSE (km/h) | MAPE (%) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for _, r in final_session_df.sort_values(
        by=["khung_gio", "MAE_kmh_mean"],
        key=lambda col: col.map(SESSION_ORDER) if col.name == "khung_gio" else col,
    ).iterrows():
        md_lines.append(
            f"| {r['khung_gio']} | {r['thuat_toan']} | {r['phuong_phap']} "
            f"| {r['MAE_kmh_mean']:.3f} ± {r['MAE_kmh_std']:.3f} "
            f"| {r['RMSE_kmh_mean']:.3f} ± {r['RMSE_kmh_std']:.3f} "
            f"| {r['MAPE_pct_mean']:.3f} ± {r['MAPE_pct_std']:.3f} |"
        )

    md_path = os.path.join(RESULTS_ROOT, f"{prefix}_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 72)
    print(f"ĐÃ TỔNG HỢP XONG KẾT QUẢ {n_seeds} SEEDS ({seed_str}):")
    print(f"  - {detailed_path}")
    print(f"  - {final_session_path}")
    print(f"  - {overall_path}")
    print(f"  - {final_overall_path}")
    print(f"  - {md_path}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy lại tất cả 7 giải thuật trên 5 seeds và tổng hợp trung bình.")
    parser.add_argument("--skip-existing", action="store_true", help="Bỏ qua nếu file CSV của seed đó đã tồn tại.")
    parser.add_argument("--aggregate-only", action="store_true", help="Chỉ tổng hợp từ các file CSV hiện có.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if not args.aggregate_only:
        total_runs = len(ALL_SEEDS) * len(ALGORITHMS)
        run_idx = 0
        for seed in ALL_SEEDS:
            for algo, csv_name in ALGORITHMS:
                run_idx += 1
                run_algorithm_for_seed(
                    algo=algo,
                    csv_name=csv_name,
                    seed=seed,
                    run_idx=run_idx,
                    total_runs=total_runs,
                    rerun=not args.skip_existing,
                )

    aggregate_results()
    print(f"\nTổng thời gian thực hiện: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
