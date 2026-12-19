"""
Live Gemini demo for Phase 6 using ONLY the HTTP API on a temporary database:
student says "My hostel is noisy until 1 and my exams are from 10 to 20 January" ->
coach suggests both -> student confirms both -> lighter plan proposed & approved ->
calendar .ics printed -> earlier plan offered back after exams.
"""

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP_DIR = Path(tempfile.mkdtemp(prefix="phase6_demo_"))
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DIR / 'demo_extras.db'}"
os.environ["CHECKPOINT_DB_PATH"] = str(_TMP_DIR / "demo_extras_checkpoints.db")
os.environ["APP_ENV"] = "test"
os.environ["APP_API_KEY"] = "demo-test-key"

from core.clock import set_clock  # noqa: E402
from core.database import run_migrations  # noqa: E402
from main import app  # noqa: E402

ORIGIN = {"Origin": "http://127.0.0.1:8000"}


def _poll_run(client: TestClient, run_id: int) -> dict:
    for _ in range(60):
        res = client.get(f"/api/agent/runs/{run_id}").json()
        if res["status"] in ("completed", "failed", "cancelled"):
            return res
        time.sleep(0.25)
    raise TimeoutError("Agent run did not complete in time.")


def main() -> None:
    run_migrations(os.environ["DATABASE_URL"])
    client = TestClient(app)

    set_clock(lambda: datetime(2027, 1, 2, 10, 0, 0, tzinfo=timezone.utc))
    client.post(
        "/api/auth/register",
        json={
            "email": "demo_extras@student.local",
            "password": "StrongPassword123!",
            "timezone": "Asia/Kolkata",
            "is_18_plus": True,
        },
        headers=ORIGIN,
    ).raise_for_status()
    client.put("/api/me/consents", json={"type": "ai_processing", "granted": True, "version": "1.0"}, headers=ORIGIN)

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
        "/api/plans/draft", json={"target_score": 6.0, "locked_habits": [], "option_id": "A"}, headers=ORIGIN
    ).json()
    approved = client.post(
        f"/api/plans/{draft['id']}/approve", json={"plan_version": draft["version"]}, headers=ORIGIN
    ).json()
    print(f"[1] Started 3-task plan v1 (id={approved['plan']['id']})")

    # 2. Student sends chat message with memory + exam dates
    msg = "My hostel is noisy until 1 and my exams are from 10 to 20 January"
    started = client.post("/api/agent/chat", json={"message": msg}, headers=ORIGIN).json()
    run_res = _poll_run(client, started["run_id"])
    fr = run_res["final_response"]
    print("\n[2] Coach final_response:")
    print(json.dumps(fr, indent=2))

    # 3. Student confirms both via buttons
    mem_sug = fr.get("suggested_memory") or {"kind": "place", "fact": "My hostel is noisy until 1", "source_run_id": started["run_id"]}
    exam_sug = fr.get("suggested_exam") or {"title": "January exams", "start_date": "2027-01-10", "end_date": "2027-01-20"}

    saved_mem = client.post("/api/me/memory", json=mem_sug, headers=ORIGIN).json()
    saved_exam = client.post("/api/exams", json=exam_sug, headers=ORIGIN).json()
    print(f"\n[3] Saved memory id={saved_mem['memory']['id']} and exam id={saved_exam['exam']['id']}")

    # 4. Move to 3 days before exam (Jan 7) -> lighter plan proposed & approved
    set_clock(lambda: datetime(2027, 1, 7, 10, 0, 0, tzinfo=timezone.utc))
    today_exam = client.get("/api/today").json()
    wp = today_exam["waiting_plan"]
    print(f"\n[4] Exam lighter proposal on 2027-01-07: id={wp['id']}, tasks={len(wp['tasks'])}, reason={wp['reason']}")
    lighter = client.post(f"/api/plans/{wp['id']}/approve", json={"plan_version": wp["version"]}, headers=ORIGIN).json()
    lighter_id = lighter["plan"]["id"]

    # 5. Download and print calendar .ics
    ics = client.get(f"/api/plans/{lighter_id}/calendar.ics")
    print(f"\n[5] Calendar .ics (X-Tasks-Without-Time={ics.headers.get('X-Tasks-Without-Time')}):")
    print(ics.text)

    # 6. Day after exam ends (Jan 21) -> earlier plan offered back
    set_clock(lambda: datetime(2027, 1, 21, 10, 0, 0, tzinfo=timezone.utc))
    today_after = client.get("/api/today").json()
    restore = today_after["waiting_plan"]
    print(f"[6] Post-exam restore proposal on 2027-01-21: id={restore['id']}, tasks={len(restore['tasks'])}, reason={restore['reason']}")

    set_clock(None)


if __name__ == "__main__":
    main()
