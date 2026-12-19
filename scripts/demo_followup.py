"""
Live Gemini demo for Phase 5 using ONLY the real HTTP API paths:
three missed days -> question appears by itself -> student answers "place_or_people"
with preferred_time "01:15" -> proposal v2 -> rejection -> week 2 review ->
GET /api/today, GET /api/progress/summary, and queued email jobs with their times.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP_DIR = Path(tempfile.mkdtemp(prefix="phase5_demo_"))
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DIR / 'demo_followup.db'}"
os.environ["CHECKPOINT_DB_PATH"] = str(_TMP_DIR / "demo_checkpoints.db")
os.environ["APP_ENV"] = "test"
os.environ["APP_API_KEY"] = "demo-test-key"
os.environ["CRON_SECRET"] = "demo-cron-secret"

from core.clock import set_clock  # noqa: E402
from core.database import SessionLocal, run_migrations  # noqa: E402
from main import app  # noqa: E402
from models.db_models import Plan, ScheduledJob  # noqa: E402

ORIGIN = {"Origin": "http://127.0.0.1:8000"}


def _print_plans(uid: int, label: str) -> None:
    with SessionLocal() as db:
        plans = db.query(Plan).filter(Plan.user_id == uid).order_by(Plan.version.asc()).all()
        print(f"    [{label}] Plans: {[(p.id, f'v{p.version}', p.status, p.reason) for p in plans]}")


def main() -> None:
    run_migrations(os.environ["DATABASE_URL"])
    client = TestClient(app)

    set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
    reg = client.post(
        "/api/auth/register",
        json={
            "email": "demo_followup@student.local",
            "password": "StrongPassword123!",
            "timezone": "Asia/Kolkata",
            "is_18_plus": True,
        },
        headers=ORIGIN,
    )
    reg.raise_for_status()
    uid = reg.json()["id"]

    client.put("/api/me/consents", json={"type": "ai_processing", "granted": True, "version": "1.0"}, headers=ORIGIN)
    client.put("/api/me/consents", json={"type": "email_reminders", "granted": True, "version": "1.0"}, headers=ORIGIN)
    client.put(
        "/api/reminders/preferences",
        json={"enabled": True, "preferred_time": "21:00", "quiet_start": "22:00", "quiet_end": "08:00"},
        headers=ORIGIN,
    )

    client.post(
        "/api/assessments",
        json={
            "age": 20,
            "gender": "Male",
            "country": "India",
            "academic_level": "Undergraduate",
            "most_used_platform": "Instagram",
            "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 7.5,
            "daily_unlocks": 215,
            "study_hours": 4.0,
            "physical_activity_hours": 0.5,
            "sleep_hours_per_night": 4.5,
            "stress_level": "High",
        },
        headers=ORIGIN,
    ).raise_for_status()

    draft = client.post(
        "/api/plans/draft",
        json={"target_score": 6.0, "locked_habits": [], "option_id": "A"},
        headers=ORIGIN,
    ).json()
    approved = client.post(
        f"/api/plans/{draft['id']}/approve",
        json={"plan_version": draft["version"]},
        headers=ORIGIN,
    ).json()
    plan_id = approved["plan"]["id"]
    task_id = approved["plan"]["tasks"][0]["id"]
    print(f"[1] Started plan v1 (id={plan_id}), task={approved['plan']['tasks'][0]['title']}")
    _print_plans(uid, "Step 1")

    # 2. Three missed days -> waiting_question appears by itself on the 3rd check-in
    set_clock(lambda: datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc))
    for d in ("2026-12-01", "2026-12-02"):
        client.post(f"/api/tasks/{task_id}/checkins", json={"date": d, "status": "missed"}, headers=ORIGIN)
    chk_res = client.post(
        f"/api/tasks/{task_id}/checkins", json={"date": "2026-12-03", "status": "missed"}, headers=ORIGIN
    ).json()
    print("\n[2] 3rd missed check-in response:")
    print(json.dumps(chk_res, indent=2))

    wq = chk_res["waiting_question"]
    ans_res = client.post(
        f"/api/reviews/{wq['review_id']}/answer",
        json={"obstacle": "place_or_people", "preferred_time": "01:15"},
        headers=ORIGIN,
    ).json()
    print("\n[3] Answer review ('place_or_people', preferred_time='01:15'):")
    print(json.dumps(ans_res, indent=2))
    _print_plans(uid, "Step 3")

    # 4. Reject proposal v2
    prop_id = ans_res["review"]["proposed_plan_id"]
    client.post(f"/api/plans/{prop_id}/reject", json={"plan_version": 2}, headers=ORIGIN).raise_for_status()
    print(f"\n[4] Rejected v2 (id={prop_id})")
    _print_plans(uid, "Step 4")

    # 5. Week 2: advance past end_date 18:00 IST and run due jobs via cron endpoint
    set_clock(lambda: datetime(2026, 12, 8, 13, 0, 0, tzinfo=timezone.utc))
    cron_res = client.post("/internal/jobs/run-due", headers={"X-Cron-Secret": "demo-cron-secret"}).json()
    print(f"\n[5] Week 2 cron run: {cron_res}")

    today_json = client.get("/api/today").json()
    progress_json = client.get("/api/progress/summary").json()
    print("\n[6] GET /api/today:")
    print(json.dumps(today_json, indent=2))
    print("\n[7] GET /api/progress/summary:")
    print(json.dumps(progress_json, indent=2))

    with SessionLocal() as db:
        jobs = db.query(ScheduledJob).filter(ScheduledJob.user_id == uid).order_by(ScheduledJob.id.asc()).all()
        print("\n[8] Scheduled jobs (including email jobs with due_at UTC):")
        for j in jobs:
            print(f"    id={j.id} type={j.type} status={j.status} due_at={j.due_at}")

    set_clock(None)


if __name__ == "__main__":
    main()
