"""
=============================================================================
data_loader.py — Đọc & xử lý dữ liệu JSON TomTom (đồng bộ 3:1 theo ngày)
                 + Giao diện mở rộng DatasetRegistry (tomtom, npz, csv)
=============================================================================
Đồng bộ hoàn toàn hệ quy chiếu với 3trainScaf/data_loader.py và SCAFFOLD_CNFGNN:
  - Cửa sổ trượt 3:1 (SEQ_LEN = 3 -> dự báo 1 bước tiếp theo)
  - Tách chuỗi theo ngày & lỗ hổng > 7.5 phút (không vắt qua ranh giới ngày)
  - Đồng bộ snapshot trên toàn đồ thị 13 nodes để xây dựng ma trận kề W
  - Chia Train / Test theo ngày: 80% ngày đầu train, 20% ngày cuối test
  - Chuẩn hóa Min-Max per-node về [0, 1] tính trên tập Train
  - Đánh giá MAE, RMSE, MAPE trên đơn vị gốc (km/h)
=============================================================================
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import csv
import glob
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np

from config import (
    ADJ_THRESHOLD,
    DATA_DIR,
    MAX_GAP_MIN,
    RANDOM_SEED,
    SEQ_LEN,
    SESSION_LABEL,
    SESSION_MAP,
    SESSION_TO_SUFFIX,
    TRAIN_RATIO,
)

np.random.seed(RANDOM_SEED)


def load_all_sessions(data_dir: str = DATA_DIR) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {"sang": [], "trua": [], "chieu": []}
    pattern = os.path.join(data_dir, "data_reduce_*.json")
    for path in sorted(glob.glob(pattern)):
        basename = os.path.basename(path)
        suffix = basename.replace(".json", "").split("_")[-1].upper()
        if suffix in SESSION_MAP:
            result[SESSION_MAP[suffix]].append(path)
    return result


def load_snapshots(paths: List[str]) -> List[dict]:
    snaps: List[dict] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            snaps.extend(raw)
        else:
            snaps.append(raw)
    return snaps


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2.0) ** 2
    )
    return r * 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def build_gaussian_adjacency(
    dist_matrix: np.ndarray,
    threshold: float = ADJ_THRESHOLD,
    include_self_loop: bool = False,
) -> np.ndarray:
    n = dist_matrix.shape[0]
    off_diag = dist_matrix[~np.eye(n, dtype=bool)]
    sigma = float(np.std(off_diag)) if off_diag.size > 0 else 1.0
    if sigma < 1e-6:
        sigma = 1.0
    w = np.exp(-(dist_matrix ** 2) / (sigma ** 2)).astype(np.float32)
    w[w < threshold] = 0.0
    if include_self_loop:
        np.fill_diagonal(w, 1.0)
    else:
        np.fill_diagonal(w, 0.0)
    return w


def build_adjacency_from_coords(
    node_names: List[str],
    node_coords: Dict[str, Tuple[float, float]],
    threshold: float = ADJ_THRESHOLD,
    include_self_loop: bool = False,
) -> np.ndarray:
    n = len(node_names)
    dist_mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        lat_i, lon_i = node_coords[node_names[i]]
        for j in range(n):
            if i == j:
                continue
            lat_j, lon_j = node_coords[node_names[j]]
            dist_mat[i, j] = _haversine_km(lat_i, lon_i, lat_j, lon_j)
    return build_gaussian_adjacency(
        dist_mat, threshold=threshold, include_self_loop=include_self_loop
    )


def extract_records(snapshots: List[dict]) -> List[dict]:
    records: List[dict] = []
    for snap in snapshots:
        ts_str = snap["snapshot_timestamp"]
        try:
            ts = datetime.strptime(ts_str, "%d/%m/%Y %H:%M:%S")
        except ValueError:
            ts = datetime.strptime(ts_str, "%d/%m/%Y %H:%M")

        for road, rd in snap["flow_data"].items():
            direction = rd.get("direction", "")
            for seg, sd in rd["flow_data"].items():
                fsd = sd["flowSegmentData"]
                coords = fsd["coordinates"]["coordinate"]

                cur_speed = float(fsd["currentSpeed"])
                free_speed = float(fsd["freeFlowSpeed"])
                congestion = cur_speed / free_speed if free_speed > 0 else 0.0
                length_km = _haversine_km(
                    coords[0]["latitude"],
                    coords[0]["longitude"],
                    coords[-1]["latitude"],
                    coords[-1]["longitude"],
                )
                mid_lat = sum(c["latitude"] for c in coords) / len(coords)
                mid_lon = sum(c["longitude"] for c in coords) / len(coords)

                records.append({
                    "timestamp":          ts_str,
                    "timestamp_dt":       ts.isoformat(),
                    "date":               ts.strftime("%d/%m/%Y"),
                    "hour":               ts.hour,
                    "minute":             ts.minute,
                    "road":               road,
                    "segment":            seg,
                    "direction":          direction,
                    "frc":                fsd["frc"],
                    "currentSpeed":       cur_speed,
                    "freeFlowSpeed":      free_speed,
                    "currentTravelTime":  fsd["currentTravelTime"],
                    "freeFlowTravelTime": fsd["freeFlowTravelTime"],
                    "congestion_ratio":   round(congestion, 4),
                    "delay_sec":          fsd["currentTravelTime"] - fsd["freeFlowTravelTime"],
                    "roadClosure":        int(fsd["roadClosure"]),
                    "length_km":          round(length_km, 4),
                    "start_lat":          coords[0]["latitude"],
                    "start_lon":          coords[0]["longitude"],
                    "end_lat":            coords[-1]["latitude"],
                    "end_lon":            coords[-1]["longitude"],
                    "mid_lat":            mid_lat,
                    "mid_lon":            mid_lon,
                })

    records.sort(key=lambda r: (r["timestamp_dt"], r["road"], r["segment"]))
    return records


def get_aligned_day_runs(
    records: List[dict],
    max_gap_min: float = MAX_GAP_MIN,
) -> Tuple[List[str], List[np.ndarray], Dict[str, Tuple[float, float]], Dict[str, str]]:
    node_coords: Dict[str, Tuple[float, float]] = {}
    road_map: Dict[str, str] = {}
    by_ts: Dict[str, Dict[str, float]] = defaultdict(dict)

    for r in records:
        seg = r["segment"]
        by_ts[r["timestamp_dt"]][seg] = float(r["currentSpeed"])
        if seg not in node_coords:
            lat = r.get("mid_lat", (r["start_lat"] + r["end_lat"]) / 2.0)
            lon = r.get("mid_lon", (r["start_lon"] + r["end_lon"]) / 2.0)
            node_coords[seg] = (float(lat), float(lon))
        if seg not in road_map and r.get("road"):
            road_map[seg] = r["road"]

    node_names = sorted(node_coords.keys())
    num_nodes = len(node_names)

    runs_list: List[List[np.ndarray]] = []
    last_ts: Optional[datetime] = None

    for ts_iso in sorted(by_ts.keys()):
        seg_speeds = by_ts[ts_iso]
        if len(seg_speeds) != num_nodes:
            continue
        ts = datetime.fromisoformat(ts_iso)
        vec = np.array([seg_speeds[s] for s in node_names], dtype=np.float32)

        if (
            last_ts is None
            or ts.date() != last_ts.date()
            or (ts - last_ts).total_seconds() / 60.0 > max_gap_min
        ):
            runs_list.append([])
        runs_list[-1].append(vec)
        last_ts = ts

    runs = [np.stack(r, axis=0) for r in runs_list if r]
    return node_names, runs, node_coords, road_map


def build_aligned_train_test(
    runs: List[np.ndarray],
    seq_len: int = SEQ_LEN,
    train_ratio: float = TRAIN_RATIO,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    valid_runs = [r for r in runs if len(r) > seq_len]
    if len(valid_runs) < 2:
        return None
    k = min(max(1, int(len(valid_runs) * train_ratio)), len(valid_runs) - 1)

    def _stack(rs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for arr in rs:
            for i in range(len(arr) - seq_len):
                Xs.append(arr[i: i + seq_len])
                ys.append(arr[i + seq_len])
        return (
            np.stack(Xs, axis=0).astype(np.float32),
            np.stack(ys, axis=0).astype(np.float32),
        )

    X_tr, y_tr = _stack(valid_runs[:k])
    X_te, y_te = _stack(valid_runs[k:])
    if len(X_tr) < 4 or len(X_te) < 1:
        return None
    return X_tr, y_tr, X_te, y_te


def normalize(
    train: np.ndarray,
    test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], float, float]:
    mn, mx = float(train.min()), float(train.max())
    rng = mx - mn if mx != mn else 1.0
    train_n = ((train - mn) / rng).astype(np.float32)
    test_n = ((test - mn) / rng).astype(np.float32) if test is not None else None
    return train_n, test_n, mn, mx


def normalize_per_node(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_nodes = X_tr.shape[2]
    X_tr_n = np.zeros_like(X_tr, dtype=np.float32)
    y_tr_n = np.zeros_like(y_tr, dtype=np.float32)
    X_te_n = np.zeros_like(X_te, dtype=np.float32)
    y_te_n = np.zeros_like(y_te, dtype=np.float32)
    mns = np.zeros(num_nodes, dtype=np.float32)
    mxs = np.zeros(num_nodes, dtype=np.float32)

    for i in range(num_nodes):
        xtr_i, xte_i, mn, mx = normalize(X_tr[:, :, i], X_te[:, :, i])
        denom = (mx - mn) + 1e-8
        X_tr_n[:, :, i] = xtr_i
        X_te_n[:, :, i] = xte_i
        y_tr_n[:, i] = ((y_tr[:, i] - mn) / denom).astype(np.float32)
        y_te_n[:, i] = ((y_te[:, i] - mn) / denom).astype(np.float32)
        mns[i] = mn
        mxs[i] = mx

    return X_tr_n, y_tr_n, X_te_n, y_te_n, mns, mxs


def denormalize(arr_norm: np.ndarray, mn: float, mx: float) -> np.ndarray:
    return arr_norm * (mx - mn) + mn


def compute_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    mn: float,
    mx: float,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    y_pred_r = denormalize(y_pred, mn, mx)
    y_true_r = denormalize(y_true, mn, mx)
    diff = y_pred_r - y_true_r
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mask = y_true_r != 0
    mape = float(np.mean(np.abs(diff[mask] / y_true_r[mask])) * 100.0) if mask.any() else 0.0
    return round(mae, 3), round(rmse, 3), round(mape, 3), y_pred_r, y_true_r


def write_csv(rows: List[dict], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summary_sessions(session_files: Dict[str, List[str]]) -> None:
    print("\n  Dữ liệu TomTom tìm thấy:")
    for key in ["sang", "trua", "chieu"]:
        files = session_files.get(key, [])
        if not files:
            print(f"    {SESSION_LABEL[key]}: KHÔNG CÓ FILE")
            continue
        dates = sorted({os.path.basename(f).split("_")[2] for f in files})
        print(
            f"    {SESSION_LABEL[key]:35s}: "
            f"{len(files):2d} file  (ngày: {dates[0]} .. {dates[-1]})"
        )


# =============================================================================
# ADAPTER + REGISTRY CHO DATASET NGOÀI (tomtom, npz, csv)
# =============================================================================

@dataclass
class SpatioTemporalDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    mns: np.ndarray
    mxs: np.ndarray
    adj: np.ndarray
    node_names: List[str]
    road_map: Dict[str, str]
    metadata: Dict[str, Any]


class BaseDatasetAdapter(ABC):
    @abstractmethod
    def load(
        self,
        data_dir: str,
        session: Optional[str] = None,
        seq_len: int = SEQ_LEN,
        train_ratio: float = TRAIN_RATIO,
        adj_threshold: float = ADJ_THRESHOLD,
        **kwargs: Any,
    ) -> SpatioTemporalDataset:
        pass


class DatasetRegistry:
    _adapters: Dict[str, Type[BaseDatasetAdapter]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseDatasetAdapter]], Type[BaseDatasetAdapter]]:
        def decorator(adapter_cls: Type[BaseDatasetAdapter]) -> Type[BaseDatasetAdapter]:
            cls._adapters[name.lower()] = adapter_cls
            return adapter_cls
        return decorator

    @classmethod
    def create(cls, name: str) -> BaseDatasetAdapter:
        key = name.lower()
        if key not in cls._adapters:
            raise KeyError(
                f"Dataset adapter '{name}' chưa được đăng ký. Hiện có: {list(cls._adapters.keys())}"
            )
        return cls._adapters[key]()

    @classmethod
    def available(cls) -> List[str]:
        return sorted(cls._adapters.keys())


@DatasetRegistry.register("tomtom")
class TomTomTrafficAdapter(BaseDatasetAdapter):
    def load(
        self,
        data_dir: str = DATA_DIR,
        session: Optional[str] = "sang",
        seq_len: int = SEQ_LEN,
        train_ratio: float = TRAIN_RATIO,
        adj_threshold: float = ADJ_THRESHOLD,
        **kwargs: Any,
    ) -> SpatioTemporalDataset:
        if session not in SESSION_TO_SUFFIX:
            raise ValueError(f"session phải thuộc {list(SESSION_TO_SUFFIX.keys())}")
        session_files = load_all_sessions(data_dir)
        files = session_files.get(session, [])
        if not files:
            raise FileNotFoundError(f"Không tìm thấy file JSON cho session '{session}' trong {data_dir}")
        snaps = load_snapshots(files)
        records = extract_records(snaps)
        node_names, runs, node_coords, road_map = get_aligned_day_runs(records)
        built = build_aligned_train_test(runs, seq_len=seq_len, train_ratio=train_ratio)
        if built is None:
            raise ValueError("Không đủ dữ liệu để tạo train/test 3:1.")
        X_tr, y_tr, X_te, y_te = built
        X_tr_n, y_tr_n, X_te_n, y_te_n, mns, mxs = normalize_per_node(X_tr, y_tr, X_te, y_te)
        adj = build_adjacency_from_coords(node_names, node_coords, threshold=adj_threshold)
        return SpatioTemporalDataset(
            X_train=X_tr_n, y_train=y_tr_n, X_test=X_te_n, y_test=y_te_n,
            mns=mns, mxs=mxs, adj=adj, node_names=node_names, road_map=road_map,
            metadata={"dataset": "tomtom", "session": session, "num_days": len(runs)},
        )


@DatasetRegistry.register("npz")
class NPZMatrixAdapter(BaseDatasetAdapter):
    def load(
        self,
        data_dir: str,
        session: Optional[str] = None,
        seq_len: int = SEQ_LEN,
        train_ratio: float = TRAIN_RATIO,
        adj_threshold: float = ADJ_THRESHOLD,
        **kwargs: Any,
    ) -> SpatioTemporalDataset:
        npz_path = kwargs.get("npz_path", data_dir)
        raw = np.load(npz_path, allow_pickle=True)
        arr = raw["data"].astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        total_t, num_nodes = arr.shape
        Xs, ys = [], []
        for i in range(total_t - seq_len):
            Xs.append(arr[i: i + seq_len])
            ys.append(arr[i + seq_len])
        X_all = np.stack(Xs, axis=0)
        y_all = np.stack(ys, axis=0)
        k = min(max(1, int(len(X_all) * train_ratio)), len(X_all) - 1)
        X_tr_n, y_tr_n, X_te_n, y_te_n, mns, mxs = normalize_per_node(
            X_all[:k], y_all[:k], X_all[k:], y_all[k:]
        )
        if "adj" in raw:
            adj = raw["adj"].astype(np.float32)
        elif "dist" in raw:
            adj = build_gaussian_adjacency(raw["dist"].astype(np.float32), threshold=adj_threshold)
        else:
            adj = np.ones((num_nodes, num_nodes), dtype=np.float32)
            np.fill_diagonal(adj, 0.0)
        node_names = (
            [str(x) for x in raw["node_names"].tolist()]
            if "node_names" in raw
            else [f"node_{i}" for i in range(num_nodes)]
        )
        return SpatioTemporalDataset(
            X_train=X_tr_n, y_train=y_tr_n, X_test=X_te_n, y_test=y_te_n,
            mns=mns, mxs=mxs, adj=adj, node_names=node_names, road_map={},
            metadata={"dataset": "npz", "source": npz_path},
        )


@DatasetRegistry.register("csv")
class CSVTimeSeriesAdapter(BaseDatasetAdapter):
    def load(
        self,
        data_dir: str,
        session: Optional[str] = None,
        seq_len: int = SEQ_LEN,
        train_ratio: float = TRAIN_RATIO,
        adj_threshold: float = ADJ_THRESHOLD,
        **kwargs: Any,
    ) -> SpatioTemporalDataset:
        import pandas as pd
        csv_path = kwargs.get("csv_path", data_dir)
        df = pd.read_csv(csv_path)
        num_df = df.select_dtypes(include=[np.number])
        node_names = list(num_df.columns)
        arr = num_df.to_numpy(dtype=np.float32)
        total_t, num_nodes = arr.shape
        Xs, ys = [], []
        for i in range(total_t - seq_len):
            Xs.append(arr[i: i + seq_len])
            ys.append(arr[i + seq_len])
        X_all = np.stack(Xs, axis=0)
        y_all = np.stack(ys, axis=0)
        k = min(max(1, int(len(X_all) * train_ratio)), len(X_all) - 1)
        X_tr_n, y_tr_n, X_te_n, y_te_n, mns, mxs = normalize_per_node(
            X_all[:k], y_all[:k], X_all[k:], y_all[k:]
        )
        adj_csv_path = kwargs.get("adj_csv_path")
        if adj_csv_path and os.path.exists(adj_csv_path):
            adj = pd.read_csv(adj_csv_path, header=None).to_numpy(dtype=np.float32)
        else:
            corr = np.abs(np.corrcoef(arr[: int(total_t * train_ratio)].T))
            corr = np.nan_to_num(corr, nan=0.0).astype(np.float32)
            corr[corr < adj_threshold] = 0.0
            np.fill_diagonal(corr, 0.0)
            adj = corr
        return SpatioTemporalDataset(
            X_train=X_tr_n, y_train=y_tr_n, X_test=X_te_n, y_test=y_te_n,
            mns=mns, mxs=mxs, adj=adj, node_names=node_names, road_map={},
            metadata={"dataset": "csv", "source": csv_path},
        )


def load_dataset(
    dataset_name: str,
    data_dir: str = DATA_DIR,
    session: Optional[str] = "sang",
    seq_len: int = SEQ_LEN,
    train_ratio: float = TRAIN_RATIO,
    adj_threshold: float = ADJ_THRESHOLD,
    **kwargs: Any,
) -> SpatioTemporalDataset:
    adapter = DatasetRegistry.create(dataset_name)
    return adapter.load(
        data_dir=data_dir,
        session=session,
        seq_len=seq_len,
        train_ratio=train_ratio,
        adj_threshold=adj_threshold,
        **kwargs,
    )
