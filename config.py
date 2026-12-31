# pythonProject/config.py
import os
from pathlib import Path


def get_project_root() -> Path:
    """從目前檔案往上遍歷，找到包含 .git 或特定資料夾的專案根目錄"""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / ".git").exists() or (parent / "pythonProject").exists():
            return parent
    return current.parent


def _resolve_drive_root() -> Path:
    """跨平台解析 Google Drive 資料根目錄（支援環境變數 REELS_DRIVE_ROOT 覆寫）。"""
    env_override = os.environ.get("REELS_DRIVE_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    if os.name == "nt":
        return Path(r"G:\My Drive\IG reels samples")
    for cand in (
        Path("/content/drive/MyDrive/IG reels samples"),
        Path("/content/drive/My Drive/IG reels samples"),
    ):
        if cand.exists():
            return cand
    return Path("/content/drive/MyDrive/IG reels samples")


# 1. 專案根目錄 (例如 C:\...\Reels-Analyzer 或 /content/Reels-Analyzer)
ROOT_DIR = get_project_root()

# 2. 定義各子資料夾目錄 (Path 物件)
ACCOUNT_DATA_DIR = ROOT_DIR / "accountsData"
REELS_DATA_DIR = ROOT_DIR / "reelsData"
ACCOUNT_PROC_DIR = ROOT_DIR / "accountsProcessing"
VIDEO_PROC_DIR = ROOT_DIR / "videoProcessing"
AUDIO_PROC_DIR = ROOT_DIR / "audioProcessing"
DATA_PROC_DIR = ROOT_DIR / "dataProcessing"
CROSS_MODAL_PROC_DIR = ROOT_DIR / "crossModalAnalysis"
TRANSFORMER_DIR = ROOT_DIR / "crossModalTransformer"
DATA_CURATOR_DIR = ROOT_DIR / "dataCurator"

# 3. 常用檔案路徑常數
DRIVE_ROOT = _resolve_drive_root()
DEFAULT_REELS_DIR = DRIVE_ROOT / "NewReels"
NEW_REELS_DIR = DRIVE_ROOT / "NewReels"
NEW_REELS_DATA_DIR = DRIVE_ROOT / "reelsData"
HF_MODELS_DIR = DRIVE_ROOT / "hf_models"
DEFAULT_REELS_CLASS_JSON = DATA_PROC_DIR / "reels_classification_summary.json"
MODEL_FILE_NAME = VIDEO_PROC_DIR / "face_landmarker.task"
CANONICAL_TRIANGLES_FILE = VIDEO_PROC_DIR / "canonical_face_triangles.npy"
