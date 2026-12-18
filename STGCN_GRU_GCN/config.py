import os
from typing import Dict, List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

DATA_DIR = os.environ.get("DATN_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
OUTPUT_DIR = os.environ.get("DATN_OUTPUT_DIR", os.path.join(BASE_DIR, "output"))
MODEL_DIR = os.environ.get("DATN_MODEL_DIR", os.path.join(BASE_DIR, "saved_models"))

SESSION_MAP: Dict[str, str] = {"S": "sang", "T": "trua", "C": "chieu"}
SESSION_TO_SUFFIX: Dict[str, str] = {"sang": "S", "trua": "T", "chieu": "C"}
SESSIONS: List[str] = ["sang", "trua", "chieu"]

SESSION_LABEL: Dict[str, str] = {
    "sang": "Buổi sáng (6:30–7:30)",
    "trua": "Buổi trưa (12:00–13:00)",
    "chieu": "Buổi chiều (17:00–18:00)",
}

# Hệ quy chiếu dữ liệu đồng bộ với 3trainScaf (3:1 theo ngày, 80/20)
SEQ_LEN = 3
ENC_LEN = 3
DEC_LEN = 1
STEP_MINUTES = 5
HORIZONS = [5, 15, 30, 60]
TRAIN_RATIO = 0.8
MAX_GAP_MIN = 7.5
ADJ_THRESHOLD = 0.1

# Kiến trúc STGCN (2-layer GCN + GRU thuần many-to-one, bỏ Encoder-Decoder)
HIDDEN_SIZE = 32
NUM_LAYERS = 1
DROPOUT = 0.1

# Siêu tham số huấn luyện tập trung (Centralized)
EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.003
WEIGHT_DECAY = 5e-4
GRAD_CLIP = 5.0

METRICS = ["MAE", "RMSE", "MAPE"]
RANDOM_SEED = int(os.environ.get("DATN_SEED", 42))


def _algo_tag() -> str:
    return "_byday"


def comparison_csv() -> str:
    return os.path.join(OUTPUT_DIR, f"comparison_all_stgcn{_algo_tag()}.csv")


def out_dir(session_key: str, method: str = "stgcn") -> str:
    path = os.path.join(OUTPUT_DIR, session_key, method + _algo_tag())
    os.makedirs(path, exist_ok=True)
    return path


def session_out_dir(session_key: str) -> str:
    path = os.path.join(OUTPUT_DIR, session_key)
    os.makedirs(path, exist_ok=True)
    return path


def model_save_dir(session_key: str, method: str = "stgcn") -> str:
    path = os.path.join(MODEL_DIR, session_key, method + _algo_tag())
    os.makedirs(path, exist_ok=True)
    return path
