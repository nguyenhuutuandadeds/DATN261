import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATA_DIR, OUTPUT_DIR, SESSION_LABEL, RANDOM_SEED,
    LOCAL_EPOCHS, FL_ROUNDS, FL_LOCAL_EPOCHS,
)
from data_loader import (
    load_all_sessions, load_snapshots, extract_records,
    write_csv, summary_sessions,
)
from models import METHOD_NAMES, HAS_TORCH
from train_evaluate import run_one_method
from compare_all import run_all, run_session_all_methods, print_comparison_table

np.random.seed(RANDOM_SEED)


def check_environment() -> bool:
    ok = True
    print("\n  Kiểm tra môi trường:")

    if HAS_TORCH:
        import torch
        print(f"    ✓ PyTorch {torch.__version__}")
    else:
        print("    ✗ PyTorch chưa cài → pip install torch")
        print("      (Sẽ dùng numpy fallback, kết quả kém hơn)")

    print(f"    ✓ NumPy {np.__version__}")

    session_files = load_all_sessions()
    total = sum(len(v) for v in session_files.values())
    if total == 0:
        print(f"    ✗ Không có file JSON trong {os.path.abspath(DATA_DIR)}/")
        print("      Cần: data_reduce_YYYYMMDD_S/T/C.json")
        ok = False
    else:
        print(f"    ✓ Tìm thấy {total} file JSON")
        for key in ["sang", "trua", "chieu"]:
            n = len(session_files.get(key, []))
            mark = "✓" if n > 0 else "·"
            print(f"      {mark} {SESSION_LABEL[key]}: {n} file")

    return ok


def parse_args():
    parser = argparse.ArgumentParser(
        description="Node-Agent Federated Learning — Traffic Flow Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python run_pipeline.py                     # chạy đầy đủ
  python run_pipeline.py --session sang      # chỉ buổi sáng
  python run_pipeline.py --method gru        # chỉ GRU, cả 3 phiên
  python run_pipeline.py --method gru lstm   # GRU + LSTM
  python run_pipeline.py --quick             # nhanh hơn (ít epoch)
  python run_pipeline.py --force-retrain     # train lại, bỏ qua model đã lưu
  python run_pipeline.py --no-verbose        # tắt log chi tiết
        """
    )
    parser.add_argument(
        "--session", nargs="*",
        choices=["sang", "trua", "chieu"],
        help="Chọn khung giờ (mặc định: cả 3)"
    )
    parser.add_argument(
        "--method", nargs="*",
        choices=["gru", "lstm", "bilstm"],
        help="Chọn phương pháp (mặc định: cả 3)"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Chế độ nhanh: giảm epochs và FL rounds"
    )
    parser.add_argument(
        "--force-retrain", action="store_true",
        help="Bỏ qua model đã lưu, train + FL lại từ đầu rồi lưu đè"
    )
    parser.add_argument(
        "--no-verbose", action="store_true",
        help="Tắt log chi tiết từng node"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    verbose = not args.no_verbose
    import config as _c
    print(f"  [FL] Thuật toán: {_c.FL_ALGO.upper()}")

    print(f"\n{'═'*70}")
    print("  NODE-AGENT FEDERATED LEARNING")
    print("  Dự báo lưu lượng giao thông ngắn hạn — Đồ án tốt nghiệp")
    print(f"{'═'*70}")

    if not check_environment():
        print("\n[Dừng] Thiếu dữ liệu hoặc môi trường chưa đủ.")
        return

    if args.quick:
        import config as cfg
        cfg.LOCAL_EPOCHS    = 5
        cfg.FL_ROUNDS       = 3
        cfg.FL_LOCAL_EPOCHS = 2
        # Model quick lưu thư mục riêng để không bị nạp nhầm
        cfg.MODEL_DIR       = cfg.MODEL_DIR.rstrip("/\\") + "_quick"
        print("  [QUICK MODE] LOCAL_EPOCHS=5, FL_ROUNDS=3, FL_LOCAL_EPOCHS=2 "
              f"(model lưu ở {cfg.MODEL_DIR})")

    if args.session is None and args.method is None:
        run_all(verbose=verbose, force_retrain=args.force_retrain)
        return

    session_files = load_all_sessions()
    sessions  = args.session  or ["sang", "trua", "chieu"]
    methods   = args.method   or ["gru", "lstm", "bilstm"]

    all_results = []
    t0 = time.time()

    for session_key in sessions:
        files = session_files.get(session_key, [])
        if not files:
            print(f"\n  [SKIP] {SESSION_LABEL[session_key]}: không có file")
            continue

        from data_loader import load_snapshots, extract_records
        snaps      = load_snapshots(files)
        records    = extract_records(snaps)

        base_dir = os.path.join(OUTPUT_DIR, session_key)
        os.makedirs(base_dir, exist_ok=True)
        write_csv(records,    os.path.join(base_dir, "traffic_data.csv"))

        print(f"\n{'═'*70}")
        print(f"  {SESSION_LABEL[session_key]}  ({len(files)} file)")
        print(f"{'═'*70}")

        import json
        from config import out_dir
        for method in methods:
            res = run_one_method(
                method=method, session_key=session_key,
                records=records, verbose=verbose,
                force_retrain=args.force_retrain,
            )
            if res:
                from compare_all import METHODS
                write_csv(res["local_metrics"],
                          os.path.join(out_dir(session_key, method), "local_results.csv"))
                write_csv(res["fl_metrics"],
                          os.path.join(out_dir(session_key, method), "fl_results.csv"))
                write_csv(res["round_log"],
                          os.path.join(out_dir(session_key, method), "fl_rounds.csv"))
                summary_data = {k: v for k, v in res.items()
                                if k not in ("local_metrics","fl_metrics","round_log")}
                with open(os.path.join(out_dir(session_key, method), "summary.json"),
                          "w", encoding="utf-8") as f:
                    json.dump(summary_data, f, ensure_ascii=False, indent=2)
                all_results.append(res)

    if all_results:
        from compare_all import build_comparison_table
        comp = build_comparison_table(all_results)
        from config import comparison_csv
        write_csv(comp, comparison_csv())
        print_comparison_table(all_results)

    print(f"  Tổng thời gian: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
