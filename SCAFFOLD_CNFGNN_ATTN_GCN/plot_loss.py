"""
plot_loss.py  —  Vẽ biểu đồ Loss / FL Rounds cho SCAFFOLD + CNFGNN (Attn+GCN).

Có thể gọi hàm trực tiếp từ pipeline hoặc chạy độc lập:
  python plot_loss.py
  python plot_loss.py --session sang --method gru
  python plot_loss.py --dropout 0.0
"""

import argparse
import csv
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as _cfg
from config import OUTPUT_DIR, SESSION_LABEL, SESSIONS


METHOD_DISPLAY: Dict[str, str] = {
    "gru":  "GRU + Attn-GCN",
    "lstm": "LSTM + Attn-GCN",
}


def load_round_log_csv(csv_path: str) -> List[dict]:
    """Đọc file fl_rounds.csv thành list[dict] với giá trị số."""
    rows: List[dict] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: dict = {}
            for k, v in raw.items():
                if v is None or v == "":
                    continue
                row[k] = int(v) if k == "round" else float(v)
            if "round" in row:
                rows.append(row)
    return rows


def plot_round_loss(
    round_log: List[dict],
    save_path: str,
    session_key: str = "",
    method: str = "",
) -> Optional[str]:
    """
    Vẽ biểu đồ Loss (Train / Val / Server MSE) và Error (MAE / RMSE) theo FL Rounds.
    Trả về đường dẫn file ảnh đã lưu, hoặc None nếu round_log rỗng.
    """
    if not round_log:
        return None

    rounds = [r["round"] for r in round_log]
    has_loss = any("train_loss" in r or "val_loss" in r for r in round_log)

    fig, axes = plt.subplots(1, 2 if has_loss else 1, figsize=(12 if has_loss else 6.5, 4.6))
    if not has_loss:
        axes = [axes]

    s_label = SESSION_LABEL.get(session_key, session_key)
    m_label = METHOD_DISPLAY.get(method, method.upper())
    drop_label = f"drop={_cfg.DROPOUT:g}"
    title_prefix = " — ".join(p for p in [m_label, drop_label, s_label] if p)

    if has_loss:
        ax_loss = axes[0]
        if all("train_loss" in r for r in round_log):
            ax_loss.plot(
                rounds,
                [r["train_loss"] for r in round_log],
                marker="o",
                markersize=4,
                linewidth=2,
                label="Train Loss (Client MSE)",
            )
        if all("val_loss" in r for r in round_log):
            ax_loss.plot(
                rounds,
                [r["val_loss"] for r in round_log],
                marker="s",
                markersize=4,
                linewidth=2,
                label="Val/Test Loss (End-to-End MSE)",
            )
        if all("server_loss" in r for r in round_log):
            ax_loss.plot(
                rounds,
                [r["server_loss"] for r in round_log],
                linestyle="--",
                linewidth=1.5,
                alpha=0.85,
                label="Server Attn+GCN Loss (MSE)",
            )
        ax_loss.set_title("Loss theo FL Rounds" + (f"\n({title_prefix})" if title_prefix else ""))
        ax_loss.set_xlabel("FL Round")
        ax_loss.set_ylabel("MSE Loss (Normalized)")
        ax_loss.grid(True, linestyle="--", alpha=0.4)
        ax_loss.legend()
        ax_metric = axes[1]
    else:
        ax_metric = axes[0]

    if all("avg_MAE" in r for r in round_log):
        ax_metric.plot(
            rounds,
            [r["avg_MAE"] for r in round_log],
            marker="o",
            markersize=4,
            linewidth=2,
            label="Avg MAE (km/h)",
        )
    if all("avg_RMSE" in r for r in round_log):
        ax_metric.plot(
            rounds,
            [r["avg_RMSE"] for r in round_log],
            marker="^",
            markersize=4,
            linewidth=2,
            label="Avg RMSE (km/h)",
        )
    ax_metric.set_title("MAE / RMSE theo FL Rounds" + (f"\n({title_prefix})" if title_prefix else ""))
    ax_metric.set_xlabel("FL Round")
    ax_metric.set_ylabel("Sai số (km/h)")
    ax_metric.grid(True, linestyle="--", alpha=0.4)
    ax_metric.legend()

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_summary_grid(
    logs_by_key: Dict[tuple, List[dict]],
    save_path: str,
) -> Optional[str]:
    """Vẽ biểu đồ tổng hợp Loss / FL Rounds cho tất cả (session, method) có dữ liệu."""
    valid = {k: v for k, v in logs_by_key.items() if v}
    if not valid:
        return None

    sessions = [s for s in SESSIONS if any(s == k[0] for k in valid)]
    methods = sorted({k[1] for k in valid})

    nrows = len(sessions)
    ncols = len(methods)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5.8 * ncols, 4.0 * nrows),
        squeeze=False,
    )

    for i, sk in enumerate(sessions):
        for j, m in enumerate(methods):
            ax = axes[i][j]
            rows = valid.get((sk, m), [])
            if not rows:
                ax.set_visible(False)
                continue
            rounds = [r["round"] for r in rows]
            if all("train_loss" in r for r in rows):
                ax.plot(rounds, [r["train_loss"] for r in rows], marker="o", markersize=3.5, linewidth=1.8, label="Train Loss")
            if all("val_loss" in r for r in rows):
                ax.plot(rounds, [r["val_loss"] for r in rows], marker="s", markersize=3.5, linewidth=1.8, label="Val/Test Loss")
            if not any("train_loss" in r or "val_loss" in r for r in rows) and all("avg_MAE" in r for r in rows):
                ax.plot(rounds, [r["avg_MAE"] for r in rows], marker="o", markersize=3.5, linewidth=1.8, label="Avg MAE")

            ax.set_title(f"{METHOD_DISPLAY.get(m, m.upper())} — {SESSION_LABEL.get(sk, sk)}")
            ax.set_xlabel("FL Round")
            ax.set_ylabel("MSE Loss")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8)

    fig.suptitle(
        f"SCAFFOLD + CNFGNN (Attn+GCN, dropout={_cfg.DROPOUT:g}): Loss theo FL Rounds",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_all_from_output(
    sessions: Optional[List[str]] = None,
    methods: Optional[List[str]] = None,
) -> List[str]:
    """Quét các file fl_rounds.csv trong output/ và vẽ biểu đồ tương ứng."""
    target_sessions = sessions or list(SESSIONS)
    target_methods = methods or ["gru", "lstm"]
    saved_paths: List[str] = []
    logs_by_key: Dict[tuple, List[dict]] = {}

    tag = _cfg._algo_tag()
    for sk in target_sessions:
        for m in target_methods:
            m_out = os.path.join(OUTPUT_DIR, sk, m + tag)
            csv_path = os.path.join(m_out, "fl_rounds.csv")
            if not os.path.isfile(csv_path):
                continue
            rows = load_round_log_csv(csv_path)
            if not rows:
                continue
            logs_by_key[(sk, m)] = rows
            png_path = os.path.join(m_out, "loss_fl_rounds.png")
            if plot_round_loss(rows, png_path, session_key=sk, method=m):
                saved_paths.append(png_path)
                print(f"  [PLOT] Đã lưu biểu đồ: {png_path}")

    if len(logs_by_key) > 1:
        summary_png = os.path.join(OUTPUT_DIR, f"loss_fl_rounds_all{tag}.png")
        if plot_summary_grid(logs_by_key, summary_png):
            saved_paths.append(summary_png)
            print(f"  [PLOT] Đã lưu biểu đồ tổng hợp: {summary_png}")

    if not saved_paths:
        print("  [PLOT] Không tìm thấy file fl_rounds.csv nào trong output/ để vẽ.")
    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ Loss / FL Rounds cho SCAFFOLD + CNFGNN (Attn+GCN)"
    )
    parser.add_argument("--session", nargs="*", choices=["sang", "trua", "chieu"], help="Khung giờ cần vẽ")
    parser.add_argument("--method", nargs="*", choices=["gru", "lstm"], help="Phương pháp cần vẽ")
    parser.add_argument("--dropout", type=float, default=None, help="Tỉ lệ dropout (0.1 hoặc 0.0)")
    args = parser.parse_args()
    if args.dropout is not None:
        _cfg.DROPOUT = float(args.dropout)
    plot_all_from_output(sessions=args.session, methods=args.method)


if __name__ == "__main__":
    main()
