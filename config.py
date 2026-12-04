import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = ROOT / "uploaded_data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

HEAD_EPOCHS = 5
FT_EPOCHS = 15
FT_LAYERS = 40
HEAD_LR = 1e-3
FT_LR = 1e-4

LAST_CONV_LAYER = "top_activation"
# "imagenet" for real use. Set env HEAL_WEIGHTS=none only for offline smoke tests.
WEIGHTS = None if os.environ.get("HEAL_WEIGHTS", "imagenet").lower() == "none" else "imagenet"
