"""
Live demo script for Phase 3: runs 6 made-up student prompts against live Gemini
on a temporary database and prints the tools used and reply for each.
"""

import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_DEMO_DIR = tempfile.mkdtemp(prefix="mw_demo_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_DEMO_DIR) / 'demo.db'}"
os.environ["CHECKPOINT_DB_PATH"] = str(Path(_DEMO_DIR) / "demo_checkpoints.db")

from core.database import SessionLocal, run_migrations  # noqa: E402
from models.db_models import AgentRun, AssessmentRecord, Consent, ToolCall  # noqa: E402
from services.agent_graph import run_agent_turn  # noqa: E402
from services.auth_service import register_user  # noqa: E402

ALL_12_HABITS = {
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 5.5,
    "daily_unlocks": 160,
    "study_hours": 4.5,
    "physical_activity_hours": 0.5,
    "sleep_hours_per_night": 5.0,
    "stress_level": "High",
}

STEPS = [
    ("Why does sleep matter?", None, False),
    ("Why is my score low?", None, False),
    ("I usually get 5 hours of sleep and I'm always on Instagram", None, False),
    ("Yes, estimate my day", ALL_12_HABITS, True),
    ("Am I doing better?", None, False),
    ("Should I sleep 8 hours?", None, False),
]


def main() -> int:
    run_migrations(os.environ["DATABASE_URL"])
    with SessionLocal() as db:
        user = register_user(
            db,
            email="demo_phase3@student.local",
            password="DemoPassword123!",
            is_18_plus=True,
        )
        uid = int(user.id)  # type: ignore[arg-type]
        db.add(
            Consent(
                user_id=uid,
                type="ai_processing",
                version="1.0",
                granted_at=datetime.now(timezone.utc),
            )
        )
        now = datetime.now(timezone.utc)
        db.add_all([
            AssessmentRecord(
                user_id=uid,
                created_at=now - timedelta(days=7),
                age=21,
                gender="Male",
                country="India",
                academic_level="Undergraduate",
                most_used_platform="Instagram",
                purpose_of_use="Entertainment",
                avg_daily_usage_hours=7.5,
                daily_unlocks=220,
                study_hours=6.0,
                physical_activity_hours=0.2,
                sleep_hours_per_night=4.5,
                stress_level="Very High",
                predicted_score=5.00,
                risk_level="High",
            ),
            AssessmentRecord(
                user_id=uid,
                created_at=now - timedelta(days=1),
                age=21,
                gender="Male",
                country="India",
                academic_level="Undergraduate",
                most_used_platform="Instagram",
                purpose_of_use="Entertainment",
                avg_daily_usage_hours=6.0,
                daily_unlocks=180,
                study_hours=6.0,
                physical_activity_hours=0.6,
                sleep_hours_per_night=6.0,
                stress_level="High",
                predicted_score=5.95,
                risk_level="High",
            ),
        ])
        db.commit()

        thread_id = f"demo-user-{uid}"
        for idx, (msg, overrides, confirm) in enumerate(STEPS, start=1):
            run = AgentRun(user_id=uid, thread_id=thread_id, trigger="chat", status="running")
            db.add(run)
            db.commit()
            db.refresh(run)
            run_id = int(run.id)  # type: ignore[arg-type]

            resp = run_agent_turn(
                db,
                user_id=uid,
                thread_id=thread_id,
                run_id=run_id,
                user_message=msg,
                habit_overrides=overrides,
                confirm_predict=confirm,
            )
            calls = db.query(ToolCall).filter(ToolCall.run_id == run_id).order_by(ToolCall.id.asc()).all()
            tool_names = [f"{c.tool} ({c.status})" for c in calls]
            print(f"\n[{idx}] Prompt: {msg} (confirm={confirm})")
            print(f"    Tools : {tool_names if tool_names else ['(none)']}")
            print(f"    Pred  : {resp.get('prediction')}")
            print(f"    Reply : {resp.get('reply', '')}")

    shutil.rmtree(_DEMO_DIR, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
