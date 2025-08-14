import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

for directory in [DATA_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

DATABASE_PATH = DATA_DIR / "facial_recognition.db"

CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "0")

FACE_RECOGNITION_THRESHOLD = float(os.getenv("FACE_RECOGNITION_THRESHOLD", "0.45"))
DETECTION_SCALE = float(os.getenv("DETECTION_SCALE", "0.25"))
SKIP_FRAMES = int(os.getenv("SKIP_FRAMES", "2"))

URL_TEMPLATE = os.getenv("URL_TEMPLATE", "https://example.com/?face_encoding={encoding}")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
LOG_FILE = LOGS_DIR / "facial_recognition.log"

CACHE_DURATION = int(os.getenv("CACHE_DURATION", "600"))
