import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Environment mode
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/wellness_intelligence.db")

# Model configuration
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "Mental_Health_Model.pkl"))

# GenAI configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip()

# Security configuration (never ship a hardcoded default key)
API_KEY = os.getenv("APP_API_KEY", "").strip()
if APP_ENV == "production" and not API_KEY:
    raise RuntimeError("APP_API_KEY environment variable must be set when APP_ENV=production.")

RATE_LIMIT_STRING = os.getenv("RATE_LIMIT_STRING", "20/minute")

# CORS configuration (explicit origins only; never '*' with credentials)
_default_origins = (
    "http://localhost:3000,"
    "http://localhost:8000,"
    "http://127.0.0.1:8000,"
    "http://127.0.0.1:5500"
)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip() and origin.strip() != "*"
]
