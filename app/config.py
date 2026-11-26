import os
from pathlib import Path
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()

# --- Base paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"
DATASET_DIR = BASE_DIR / "dataset_sentiment_ecommerce"

# --- API and OCR settings ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
if not TESSERACT_CMD:
    default_win_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if default_win_tesseract.exists():
        TESSERACT_CMD = str(default_win_tesseract)

# --- File validation limits ---
MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024       # 5 MB
MAX_AUDIO_SIZE_BYTES = 10 * 1024 * 1024     # 10 MB

ALLOWED_IMAGE_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
}

ALLOWED_AUDIO_TYPES = {
    "audio/mpeg",
    "audio/mp3",
    "audio/wav",
    "audio/x-wav",
    "audio/mp4",
    "audio/ogg",
    "audio/webm",
}
