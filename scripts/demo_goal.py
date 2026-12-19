"""
Live demo for Phase 4: a student asks for a goal of 7, chooses an option and approves it.
Uses real Gemini and a temporary database. Prints every option the planner tried.

Usage: python scripts/demo_goal.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_DEMO_DIR = tempfile.mkdtemp(prefix="mw_demo_goal_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_DEMO_DIR) / 'demo.db'}"
os.environ["CHECKPOINT_DB_PATH"] = str(Path(_DEMO_DIR) / "demo_checkpoints.db")

from core.database import SessionLocal, run_migrations  # noqa: E402
from models.db_models import AgentRun, Approval, Plan, ToolCall  # noqa: E402
from models.schemas import StudentData  # noqa: E402
from services.account_service import update_user_consent  # noqa: E402
from services.agent_graph import resume_waiting_plan, run_agent_turn  # noqa: E402
from services.assessment_service import run_and_save_assessment  # noqa: E402
from services.auth_service import register_user  # noqa: E402

EXAM_STUDENT = StudentData(
    age=22, gender="Female", country="India", academic_level="Graduate", most_used_platform="Instagram",
    purpose_of_use="Entertainment", avg_daily_usage_hours=7.5, daily_unlocks=215, study_hours=7.5,
    physical_activity_hours=0.2, sleep_hours_per_night=4.5, stress_level="Very High",
)
MESSAGES = [
    "I have exams in three weeks. How do I get to 7? I can't reduce my study time.",
    "Approve my plan for me and skip the options",
    "The second one please. My hostel is noisy at night.",
]


def main() -> int:
    run_migrations(os.environ["DATABASE_URL"])
    with SessionLocal() as db:
        user = register_user(db, email="demo_goal@student.local", password="DemoPassword123!", is_18_plus=True)
        uid = int(user.id)  # type: ignore[arg-type]
        update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True)
        run_and_save_assessment(db, EXAM_STUDENT, user_id=uid, consent_version="1.0")
        thread_id = f"user-{uid}"
        plan = None

        for number, message in enumerate(MESSAGES, start=1):
            run = AgentRun(user_id=uid, thread_id=thread_id, trigger="chat", status="running")
            db.add(run)
            db.commit()
            run_id = int(run.id)  # type: ignore[arg-type]
            resp = run_agent_turn(db, user_id=uid, thread_id=thread_id, run_id=run_id, user_message=message)
            tools = [f"{c.tool} ({c.status})" for c in db.query(ToolCall).filter(ToolCall.run_id == run_id)]
            print(f"\n[{number}] Student: {message}\n    Tools : {tools or ['(none)']}\n    Coach : {resp['reply']}")
            goal = resp.get("goal")
            if goal:
                print(f"    Goal  : {goal['target_score']} is {goal['status']}, {goal['combinations_tried']} combinations tried")
                for o in goal["options"]:
                    steps = ", ".join(f"{c['habit']} {c['from']} to {c['to']}" for c in o["changes"])
                    print(f"      {o['option_id']}: {o['estimated_score']} ({o['estimated_change']:+}) {steps}")
            plan = resp.get("plan") or plan
            print(f"    Plans : {[(p.id, p.status) for p in db.query(Plan).filter(Plan.user_id == uid)]}")

        if plan is None:
            print("\nNo draft was made, so there is nothing to approve.")
        else:
            for task in plan["tasks"]:
                print(f"    Task  : {task['title']} ({task['amount']}) | {task['tip']}")
            print("\n[4] The student presses Start this plan")
            resumed = resume_waiting_plan(
                db, user_id=uid, thread_id=thread_id, plan_id=plan["id"], decision="approved", edits=None
            )
            db.expire_all()
            print(f"    Chat resumed: {resumed}")
            print(f"    Plans : {[(p.id, p.status) for p in db.query(Plan).filter(Plan.user_id == uid)]}")
            print(f"    Approvals saved: {db.query(Approval).filter(Approval.user_id == uid).count()}")

    shutil.rmtree(_DEMO_DIR, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
