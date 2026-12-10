"""Shared constants. Training and the app both read these, so they always agree."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
CHECKPOINT_PATH = MODELS_DIR / "xray_densenet121.pt"
METRICS_PATH = MODELS_DIR / "metrics.json"
HISTORY_PATH = MODELS_DIR / "history.csv"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"

# Folder names in the dataset, in label-index order.
CLASSES = ["COVID19", "NORMAL", "PNEUMONIA"]
DISPLAY_NAMES = {"COVID19": "COVID-19", "NORMAL": "Normal", "PNEUMONIA": "Pneumonia"}

IMAGE_SIZE = 224
# torchxrayvision models expect single-channel images scaled to [-1024, 1024].
XRV_MAX = 1024.0
PRETRAINED_WEIGHTS = "densenet121-res224-all"  # pretrained on 7 public chest X-ray datasets

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
