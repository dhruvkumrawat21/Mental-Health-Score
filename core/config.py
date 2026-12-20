import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Environment mode
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()

# Database configuration
_raw_db_url = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/wellness_intelligence.db").strip()
if _raw_db_url.startswith("postgres://"):
    _raw_db_url = _raw_db_url.replace("postgres://", "postgresql+psycopg://", 1)
elif _raw_db_url.startswith("postgresql://"):
    _raw_db_url = _raw_db_url.replace("postgresql://", "postgresql+psycopg://", 1)
DATABASE_URL = _raw_db_url
CHECKPOINT_DB_PATH = os.getenv("CHECKPOINT_DB_PATH", str(BASE_DIR / "agent_checkpoints.db")).strip()

# Session & demo configuration
SESSION_COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "wellness_session")
SESSION_TTL_DAYS = int(os.getenv("SESSION_TTL_DAYS", "14"))
DEMO_MODE = os.getenv("DEMO_MODE", "false").strip().lower() == "true"
DEMO_EMAIL = os.getenv("DEMO_EMAIL", "demo@student.local").strip().lower()
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "").strip()

# Model configuration
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "Mental_Health_Model.pkl"))

# GenAI configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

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

# Public address of this app. Render sets RENDER_EXTERNAL_URL by itself.
APP_BASE_URL = (
    os.getenv("APP_BASE_URL") or os.getenv("RENDER_EXTERNAL_URL") or "http://127.0.0.1:8000"
).strip().rstrip("/")
if APP_BASE_URL not in ALLOWED_ORIGINS:
    ALLOWED_ORIGINS.append(APP_BASE_URL)

# Simulation model: used only to compare habit changes, never for the displayed score
SIMULATION_MODEL_PATH = os.getenv("SIMULATION_MODEL_PATH", str(BASE_DIR / "Simulation_Model.pkl"))

# Background jobs and email reminders (Phase 5)
CRON_SECRET = os.getenv("CRON_SECRET", "").strip()
EMAIL_PROVIDER = os.getenv("EMAIL_PROVIDER", "local").strip().lower()
RESEND_API_KEY = os.getenv("RESEND_API_KEY", "").strip()
# EMAIL_PROVIDER=gmail: a small Google Apps Script sends from your own Gmail (docs/gmail_sender.gs)
GMAIL_SCRIPT_URL = os.getenv("GMAIL_SCRIPT_URL", "").strip()
GMAIL_SCRIPT_SECRET = os.getenv("GMAIL_SCRIPT_SECRET", "").strip()
EMAIL_FROM = os.getenv("EMAIL_FROM", "Wellness App <onboarding@resend.dev>").strip()
UNSUBSCRIBE_SECRET = os.getenv("UNSUBSCRIBE_SECRET", "").strip()
