import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as _cfg
from config import DATA_DIR, OUTPUT_DIR, RANDOM_SEED, SESSION_LABEL, comparison_csv, out_dir
from compare_all import (
    METHODS,
    build_comparison_table,
    print_comparison_table,
    run_all,
)
from data_loader import (
    extract_records,
    load_all_sessions,
    load_snapshots,
    write_csv,
)
from models import HAS_TORCH
from plot_loss import plot_round_loss, plot_summary_grid
from train_evaluate import run_one_method

np.random.seed(RANDOM_SEED)


def check_environment() -> bool:
    ok = True
    print("\n  Kiểm tra môi trường:")
    if HAS_TORCH:
        import torch
        print(f"    ✓ PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})")
    else:
        print("    ✗ PyTorch chưa cài -> pip install torch")
        ok = False

    print(f"    ✓ NumPy {np.__version__}")

    session_files = load_all_sessions()
    total = sum(len(v) for v in session_files.values())
    if total == 0:
        print(f"    ✗ Không có file JSON trong {os.path.abspath(DATA_DIR)}/")
        ok = False
    else:
        print(f"    ✓ Tìm thấy {total} file JSON trong {os.path.abspath(DATA_DIR)}")
        for key in ["sang", "trua", "chieu"]:
            n = len(session_files.get(key, []))
            mark = "✓" if n > 0 else "·"
            print(f"      {mark} {SESSION_LABEL[key]}: {n} file")
    return ok


def parse_args():
    parser = argparse.ArgumentParser(
        description="SCAFFOLD + CNFGNN (Server Attention + GCN, 3:1) — Traffic Flow Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python run_pipeline.py                          # chạy đầy đủ (dropout=0.1, GRU + LSTM × 3 phiên)
  python run_pipeline.py --dropout 0.0            # chạy bản không dropout (lưu riêng _nodrop)
  python run_pipeline.py --session sang           # chỉ buổi sáng
  python run_pipeline.py --method gru             # chỉ GRU, cả 3 phiên
  python run_pipeline.py --quick                  # chế độ nhanh
  python run_pipeline.py --force-retrain          # train lại từ đầu
  python run_pipeline.py --no-verbose             # tắt log chi tiết
        """,
    )
    parser.add_argument(
        "--session", nargs="*", choices=["sang", "trua", "chieu"],
        help="Chọn khung giờ (mặc định: cả 3)",
    )
    parser.add_argument(
        "--method", nargs="*", choices=["gru", "lstm"],
        help="Chọn phương pháp (mặc định: gru lstm)",
    )
    parser.add_argument(
        "--dropout", type=float, default=None,
        help="Tỉ lệ dropout cho ServerAttnGCN (mặc định: 0.1; truyền 0.0 cho bản không dropout)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Chế độ nhanh: giảm epochs và FL rounds",
    )
    parser.add_argument(
        "--force-retrain", action="store_true",
        help="Bỏ qua model đã lưu, train + FL lại từ đầu rồi lưu đè",
    )
    parser.add_argument(
        "--no-verbose", action="store_true",
        help="Tắt log chi tiết từng node",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    verbose = not args.no_verbose

    if args.dropout is not None:
        _cfg.DROPOUT = float(args.dropout)

    print(f"  [FL] Thuật toán: {_cfg.FL_ALGO.upper()} (3:1 theo ngày | dropout={_cfg.DROPOUT:g})")
    print(f"\n{'═'*70}")
    print("  SCAFFOLD + CNFGNN (SERVER MULTI-HEAD ATTENTION + 1-LAYER GCN)")
    print("  Dự báo lưu lượng giao thông ngắn hạn — Hệ quy chiếu 3:1")
    print(f"{'═'*70}")

    if not check_environment():
        print("\n[Dừng] Thiếu dữ liệu hoặc môi trường chưa đủ.")
        return

    if args.quick:
        _cfg.LOCAL_EPOCHS = 5
        _cfg.FL_ROUNDS = 3
        _cfg.FL_LOCAL_EPOCHS = 2
        _cfg.FL_SERVER_ROUNDS = 2
        _cfg.MODEL_DIR = _cfg.MODEL_DIR.rstrip("/\\") + "_quick"
        print(
            "  [QUICK MODE] LOCAL_EPOCHS=5, FL_ROUNDS=3, FL_LOCAL_EPOCHS=2, FL_SERVER_ROUNDS=2 "
            f"(model lưu ở {_cfg.MODEL_DIR})"
        )

    if args.session is None and args.method is None:
        run_all(verbose=verbose, force_retrain=args.force_retrain)
        return

    session_files = load_all_sessions()
    sessions = args.session or ["sang", "trua", "chieu"]
    methods = args.method or list(METHODS)

    all_results = []
    t0 = time.time()

    for session_key in sessions:
        files = session_files.get(session_key, [])
        if not files:
            print(f"\n  [SKIP] {SESSION_LABEL[session_key]}: không có file")
            continue

        snaps = load_snapshots(files)
        records = extract_records(snaps)

        base_dir = os.path.join(OUTPUT_DIR, session_key)
        os.makedirs(base_dir, exist_ok=True)
        write_csv(records, os.path.join(base_dir, "traffic_data.csv"))

        print(f"\n{'═'*70}")
        print(f"  {SESSION_LABEL[session_key]}  ({len(files)} file)")
        print(f"{'═'*70}")

        for method in methods:
            res = run_one_method(
                method=method,
                session_key=session_key,
                records=records,
                verbose=verbose,
                force_retrain=args.force_retrain,
            )
            if res:
                m_out = out_dir(session_key, method)
                write_csv(res["local_metrics"], os.path.join(m_out, "local_results.csv"))
                write_csv(res["fl_metrics"], os.path.join(m_out, "fl_results.csv"))
                write_csv(res["round_log"], os.path.join(m_out, "fl_rounds.csv"))
                plot_round_loss(
                    res["round_log"],
                    os.path.join(m_out, "loss_fl_rounds.png"),
                    session_key=session_key,
                    method=method,
                )
                summary_data = {
                    k: v for k, v in res.items()
                    if k not in ("local_metrics", "fl_metrics", "round_log")
                }
                with open(os.path.join(m_out, "summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary_data, f, ensure_ascii=False, indent=2)
                all_results.append(res)

    if all_results:
        comp = build_comparison_table(all_results)
        write_csv(comp, comparison_csv())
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

    print(f"  Tổng thời gian: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
