from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_SEEDS = {"racer_full": (42, 123, 2026), "equal": (42,)}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_TEXT_LENGTH = 4000
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
DEVICE = os.environ.get("RACER_DEVICE", "cpu")
