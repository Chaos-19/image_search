import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Telegram Bot Settings
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
if not BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN not found in environment variables!")

# Telegram API Credentials (for Telethon/Userbot)
API_ID = os.getenv("TELEGRAM_API_ID", "")
API_HASH = os.getenv("TELEGRAM_API_HASH", "")
SESSION_STRING = os.getenv("TELEGRAM_SESSION_STRING", "")


# Optional: Whitelist of allowed chat IDs (comma-separated)
ALLOWED_CHATS = os.getenv("ALLOWED_CHATS", "")
ALLOWED_CHAT_IDS = [
    int(x.strip()) for x in ALLOWED_CHATS.split(",") if x.strip().isdigit()
]

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
TEMP_DIR = DATA_DIR / "temp"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

# Face Recognition Settings
MODEL_NAME = "ArcFace"  # Or "Facenet512" for faster processing
DETECTOR_BACKEND = "retinaface"  # Or "opencv" for speed
SIMILARITY_THRESHOLD = 0.4  # Lower = stricter matching

# Indexing Settings
MAX_IMAGES_PER_INDEX = 3000  # Maximum images to index per command (prevent abuse)
BATCH_SIZE = 25  # Process N images at a time (reduce memory usage)
MAX_FILE_SIZE_MB = 20  # Maximum image file size to download

# Search Settings
MAX_SEARCH_RESULTS = None  # 5  # Number of top matches to return
MIN_CONFIDENCE = 0  # 0.6  # Minimum confidence to show results

# Bot Behavior
AUTO_INDEX_NEW_PHOTOS = False  # Auto-index photos as they're posted (can be heavy)
DELETE_TEMP_FILES = True  # Clean up temp files after processing

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Advanced
ENABLE_GENERIC_IMAGE_SEARCH = True  # Enable CLIP-based general image search
USE_FAISS = False  # Use FAISS for faster searching (requires large datasets)

# Vector DB Settings
# Options: 'local' (file-based .npz), 'qdrant' (Vector DB), 'postgres' (pgvector - future)
VECTOR_DB_TYPE = os.getenv("VECTOR_DB_TYPE", "local")
