import os, sys, csv, logging
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SEQ_LEN

app = FastAPI()
app.add_middleware(CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(BASE_DIR, "output", "predictions")

SESSION_MAP = {
    "sang":  "Buổi sáng (6h–9h)",
    "trua":  "Buổi trưa (11h–13h)",
    "chieu": "Buổi chiều (17h–20h)",
}

# Cache theo horizon: {15.0: {...}, 30.0: {...}}
_cache: dict = {}


def normalise_status(raw: str) -> str:
    raw = (raw or "").strip().upper()
    if "NẶNG" in raw or "NANG" in raw:
        return "KẸT NẶNG"
    if "KẸT" in raw or "KET" in raw:
        return "KẸT"
    if "CHẬM" in raw or "CHAM" in raw:
        return "CHẬM"
    return "THÔNG"


def status_css(s: str) -> str:
    if "NẶNG" in s or "KẸT" in s:
        return "KET"
    if "CHẬM" in s:
        return "CHAM"
    return "THONG"


def _f(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_from_csv(horizon: float) -> dict:
    """Đọc output/predictions/prediction_<session>.csv, lọc đúng horizon_min."""
    result, all_maes = {}, []

    for key, label in SESSION_MAP.items():
        csv_path = os.path.join(PRED_DIR, f"prediction_{key}.csv")
        if not os.path.exists(csv_path):
            continue

        rows = []
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if abs(_f(r.get("horizon_min"), 5.0) - horizon) > 1e-6:
                    continue
                status = normalise_status(r.get("du_bao_tinh_trang", ""))
                mae = _f(r.get("MAE_fl_kmh"))
                rows.append({
                    "road":       r.get("tuyen_duong") or r.get("doan_duong", ""),
                    "segment":    r.get("doan_duong", ""),
                    "current":    round(_f(r.get("toc_do_hien_tai_kmh")), 1),
                    "predicted":  round(_f(r.get("toc_do_du_bao_kmh")), 1),
                    "freeflow":   round(_f(r.get("toc_do_binh_thuong_kmh")), 1),
                    "ratio":      round(_f(r.get("tile_toc_do_vs_freeflow")), 3),
                    "status":     status,
                    "status_css": status_css(status),
                    "mae":        round(mae, 2),
                    "rmse":       round(_f(r.get("RMSE_fl_kmh")), 2),
                    "mape":       round(_f(r.get("MAPE_fl_pct")), 1),
                })
                all_maes.append(mae)
        if rows:
            result[label] = rows

    result["__summary__"] = {
        "total_segments": sum(len(v) for k, v in result.items() if k != "__summary__"),
        "avg_mae":        round(sum(all_maes) / len(all_maes), 2) if all_maes else 0,
        "seq_len":        SEQ_LEN,
        "horizon_min":    horizon,
        "model":          "BiLSTM + SCAFFOLD",
        "source":         "csv",
    }
    return result


def run_predict_fallback(horizon: float) -> dict:
    """Không có CSV cho horizon này → gọi thẳng predict_api (nạp model đã lưu)."""
    try:
        from predict_api import run_prediction_api
        raw = run_prediction_api(horizons=[horizon])
        if "error" in raw:
            return {"error": raw["error"], "__summary__": {}}

        result, all_maes = {}, []
        for key, label in SESSION_MAP.items():
            rows_raw = raw.get(key, [])
            if not rows_raw:
                continue
            rows = []
            for r in rows_raw:
                status = normalise_status(r.get("predicted_status", ""))
                mae = _f(r.get("MAE_fl_kmh"))
                rows.append({
                    "road":       r.get("road", ""),
                    "segment":    r.get("segment", ""),
                    "current":    r.get("current_speed", 0),
                    "predicted":  r.get("predicted_speed", 0),
                    "freeflow":   r.get("freeflow_speed", 0),
                    "ratio":      r.get("ratio_vs_ff", 0),
                    "status":     status,
                    "status_css": status_css(status),
                    "mae":        round(mae, 2),
                    "rmse":       round(_f(r.get("RMSE_fl_kmh")), 2),
                    "mape":       round(_f(r.get("MAPE_fl_pct")), 1),
                })
                all_maes.append(mae)
            result[label] = rows

        s = raw.get("summary", {})
        result["__summary__"] = {
            "total_segments": s.get("total_segments", 0),
            "avg_mae":        s.get("avg_mae", 0),
            "seq_len":        s.get("seq_len", SEQ_LEN),
            "horizon_min":    horizon,
            "model":          "BiLSTM + SCAFFOLD",
            "source":         "live",
        }
        return result
    except Exception as e:
        logging.exception("Lỗi predict fallback")
        return {"error": str(e), "__summary__": {}}


@app.get("/predict")
def predict(horizon: float = Query(5, ge=1, le=60,
                                    description="Số phút dự báo tới (1–60)")):
    """Ví dụ: /predict?horizon=15  → tốc độ dự báo sau 15 phút."""
    if horizon in _cache:
        return JSONResponse(content=_cache[horizon])

    data = load_from_csv(horizon)
    if not any(k != "__summary__" for k in data):
        data = run_predict_fallback(horizon)

    if "error" not in data:
        _cache[horizon] = data
    return JSONResponse(content=data)


@app.get("/predict/status")
def status():
    out = {}
    for key in SESSION_MAP:
        p = os.path.join(PRED_DIR, f"prediction_{key}.csv")
        out[key] = {"exists": os.path.exists(p), "path": p}
    out["cached_horizons"] = sorted(_cache.keys())
    return out


@app.post("/predict/reset")
def reset():
    _cache.clear()
    return {"message": "Cache đã xoá. Lần tiếp theo đọc lại CSV."}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
