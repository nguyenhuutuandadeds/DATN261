import os
from typing import Dict, List, Tuple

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

# Hệ quy chiếu dữ liệu đồng bộ với SCAFFOLD_CNFGNN & SCAFFOLD_CNFGNN_ATTN_GCN (3:1 theo ngày, 80/20)
SEQ_LEN = 3
ENC_LEN = 3
DEC_LEN = 1
STEP_MINUTES = 5
HORIZONS = [5, 15, 30, 60]
TRAIN_RATIO = 0.8
MAX_GAP_MIN = 7.5

# Kiến trúc mô hình (On-node Encoder-Decoder 3:1 + Server-side 2-layer GN)
HIDDEN_SIZE = 32
NUM_LAYERS = 1
GN_NUM_LAYERS = 2
GN_EDGE_DIM = 16
GN_GLOBAL_DIM = 32
GN_MLP_HIDDEN: Tuple[int, ...] = (64, 32)
ADJ_THRESHOLD = 0.1

# Siêu tham số huấn luyện
LEARNING_RATE = 0.01       # lr cho bước train cục bộ ban đầu (đồng bộ với SCAFFOLD_CNFGNN)
LOCAL_EPOCHS = 30
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0

# Siêu tham số Alternating Training (CNFGNN thuần — FedAvg + Split Learning, không dùng SCAFFOLD)
FL_ROUNDS = 25
FL_LOCAL_EPOCHS = 5
FL_SERVER_ROUNDS = 5
FL_CLIENT_LR = 0.003
FL_SERVER_LR = 0.003

FL_ALGO = "cnfgnn"
METRICS = ["MAE", "RMSE", "MAPE"]
RANDOM_SEED = int(os.environ.get("DATN_SEED", 42))


def _algo_tag() -> str:
    return f"_{FL_ALGO}_byday"


def comparison_csv() -> str:
    return os.path.join(OUTPUT_DIR, f"comparison_all{_algo_tag()}.csv")


def out_dir(session_key: str, method: str) -> str:
    path = os.path.join(OUTPUT_DIR, session_key, method + _algo_tag())
    os.makedirs(path, exist_ok=True)
    return path


def session_out_dir(session_key: str) -> str:
    path = os.path.join(OUTPUT_DIR, session_key)
    os.makedirs(path, exist_ok=True)
    return path


def model_save_dir(session_key: str, method: str) -> str:
    path = os.path.join(MODEL_DIR, session_key, method + _algo_tag())
    os.makedirs(path, exist_ok=True)
    return path
