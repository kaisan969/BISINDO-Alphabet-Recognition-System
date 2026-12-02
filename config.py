
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

CAMERA_INDEX = 0

# Pengaturan deteksi
CONFIDENCE_THRESHOLD = 0.40
STABLE_FRAMES = 2
BUFFER_SIZE = 3

# Pengaturan penyusunan kata
STABLE_DURATION = 0.10
ADD_COOLDOWN = 0.30
RELEASE_DURATION = 0.30

# Ukuran dashboard
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800

# Warna BGR
BLACK = (18, 18, 18)
DARK = (30, 30, 30)
PANEL = (42, 42, 42)
ORANGE = (40, 145, 255)
PINK = (205, 175, 245)
WHITE = (245, 245, 245)
GRAY = (155, 155, 155)
GREEN = (100, 220, 130)
RED = (80, 80, 240)
