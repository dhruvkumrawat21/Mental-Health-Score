"""
Demo mode: the real app with a clock you can move, so a week takes a minute.

Run:   python scripts/demo_server.py
Open:  http://127.0.0.1:8001

It uses a new temporary database and a sample student, and sends no email. It never opens your real database.
For local use only: it is not part of the deployed app.
"""

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

PORT = 8001
_TMP = Path(tempfile.mkdtemp(prefix="wellness_demo_"))
os.environ.update(
    DATABASE_URL=f"sqlite:///{(_TMP / 'demo.db').as_posix()}",
    CHECKPOINT_DB_PATH=str(_TMP / "demo_checkpoints.db"),
    APP_ENV="development",
    APP_BASE_URL=f"http://127.0.0.1:{PORT}",
    SESSION_COOKIE_NAME="wellness_demo_session",
    SESSION_TTL_DAYS="400",
    EMAIL_PROVIDER="local",
)

import uvicorn  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402

from core.clock import set_clock  # noqa: E402
from core.database import SessionLocal, run_migrations  # noqa: E402
from main import app  # noqa: E402
from models.schemas import StudentData  # noqa: E402
from services.account_service import update_user_consent  # noqa: E402
from services.assessment_service import run_and_save_assessment  # noqa: E402
from services.auth_service import create_user_session, register_user  # noqa: E402

SAMPLE_DAY = {
    "age": 21, "gender": "Female", "country": "India", "academic_level": "Undergraduate",
    "most_used_platform": "Instagram", "purpose_of_use": "Entertainment", "avg_daily_usage_hours": 7.5,
    "daily_unlocks": 215, "study_hours": 4.0, "physical_activity_hours": 0.5,
    "sleep_hours_per_night": 4.5, "stress_level": "High",
}

_days = 0
_token = ""

BAR = """
<div style="position:fixed;left:16px;bottom:16px;z-index:9999;display:flex;gap:12px;align-items:center;
  padding:10px 16px;border-radius:999px;background:#fff8ec;color:#14213d;font:600 14px system-ui;
  box-shadow:0 6px 24px rgba(0,0,0,.35)">
  <span>Demo: __DATE__</span>
  <button type="button" onclick="fetch('/demo/next-day',{method:'POST'}).then(()=>location.reload())"
    style="border:0;border-radius:999px;padding:8px 16px;background:#14213d;color:#fff;font:inherit;cursor:pointer">
    Next day</button>
</div>
"""


def _now() -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=_days)


def _prepare() -> None:
    global _token
    set_clock(_now)
    run_migrations()
    with SessionLocal() as db:
        user = register_user(db, email="demo@student.local", password="DemoPassword123!", is_18_plus=True)
        uid = int(user.id)  # type: ignore[arg-type]
        update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True, version="1.0")
        run_and_save_assessment(db, StudentData.model_validate(SAMPLE_DAY), user_id=uid)
        _, _token = create_user_session(db, uid)


@app.post("/demo/next-day", include_in_schema=False)
def next_day():
    global _days
    _days += 1
    return {"days": _days}


@app.middleware("http")
async def demo_home(request: Request, call_next):
    if request.url.path != "/":
        return await call_next(request)
    local = _now() + timedelta(hours=5, minutes=30)
    bar = BAR.replace("__DATE__", local.strftime("%a, %d %b"))
    html = (ROOT / "index.html").read_text(encoding="utf-8").replace("</body>", bar + "</body>")
    response = HTMLResponse(html, headers={"Cache-Control": "no-store"})
    response.set_cookie(os.environ["SESSION_COOKIE_NAME"], _token, httponly=True, samesite="lax")
    return response


if __name__ == "__main__":
    _prepare()
    print(f"\nDemo is ready: http://127.0.0.1:{PORT}   (Ctrl+C to stop)\n")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
