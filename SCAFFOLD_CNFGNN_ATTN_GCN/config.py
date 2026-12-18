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

# Hệ quy chiếu dữ liệu đồng bộ với 3trainScaf & SCAFFOLD_CNFGNN (3:1 theo ngày, 80/20)
SEQ_LEN = 3
ENC_LEN = 3
DEC_LEN = 1
STEP_MINUTES = 5
HORIZONS = [5, 15, 30, 60]
TRAIN_RATIO = 0.8
MAX_GAP_MIN = 7.5

# Kiến trúc mô hình (On-node Encoder-Decoder 3:1 + Server-side Multi-Head Attention + 1-layer GCN)
HIDDEN_SIZE = 32
NUM_LAYERS = 1
ATTN_NUM_HEADS = 4
GCN_NUM_LAYERS = 1
DROPOUT = 0.1
ADJ_THRESHOLD = 0.1

# Siêu tham số huấn luyện
LEARNING_RATE = 0.01       # lr cho bước train cục bộ ban đầu (giống 3trainScaf & SCAFFOLD_CNFGNN)
LOCAL_EPOCHS = 30
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
SCAFFOLD_CLIP = 5.0

# Siêu tham số Alternating Training (SCAFFOLD + CNFGNN ServerAttnGCN)
FL_ROUNDS = 25
FL_LOCAL_EPOCHS = 5
FL_SERVER_ROUNDS = 5
FL_CLIENT_LR = 0.003
FL_SERVER_LR = 0.003

FL_ALGO = "scaffold_cnfgnn_attngcn"
METRICS = ["MAE", "RMSE", "MAPE"]
RANDOM_SEED = int(os.environ.get("DATN_SEED", 42))


def _dropout_suffix() -> str:
    if DROPOUT == 0.0:
        return "_nodrop"
    if abs(DROPOUT - 0.1) < 1e-9:
        return ""
    return f"_drop{str(DROPOUT).replace('.', '')}"


def _algo_tag() -> str:
    return f"_{FL_ALGO}{_dropout_suffix()}_byday"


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
