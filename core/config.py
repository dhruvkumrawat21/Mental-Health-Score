import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/wellness_intelligence.db")

# Model configuration
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "Mental_Health_Model.pkl"))

# GenAI configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Security configuration
API_KEY = os.getenv("APP_API_KEY", "wellness-ai-access-key-2026")
RATE_LIMIT_STRING = os.getenv("RATE_LIMIT_STRING", "20/minute")

# CORS Configuration
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:5500",
    "*"  # Allows local file opening via file:// or live server
]
