"""Follow-up coach tools: read progress and log a check-in when explicitly stated."""

from datetime import timedelta
import logging
from typing import Any, Dict, List, Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.clock import student_today_for_user
from models.db_models import Plan, PlanTask, WeeklyReview
from services.adherence_service import evaluate_adherence
from services.agent_tools_read import _tool_result
from services.checkin_service import MAX_NOTE_LENGTH, record_checkin_with_safety
from services.review_service import review_to_dict

logger = logging.getLogger(__name__)


class _ReadProgressInput(BaseModel):
    reason: str = Field(default="Read honest plan progress and latest review.")


class _LogCheckinInput(BaseModel):
    status: Literal["done", "partly", "missed"] = Field(description="Whether the task was done, partly done, or missed.")
    task_id: Optional[int] = Field(default=None, description="ID of the active plan task, if known.")
    habit: Optional[str] = Field(
        default=None,
        description="Habit name (sleep_hours_per_night, avg_daily_usage_hours, daily_unlocks, physical_activity_hours).",
    )
    obstacle: Optional[Literal["no_time", "forgot", "too_hard", "place_or_people", "not_motivated", "unwell"]] = Field(
        default=None,
        description="Obstacle when status is partly or missed.",
    )
    note: Optional[str] = Field(default=None, max_length=MAX_NOTE_LENGTH, description="Optional short note.")
    days_ago: int = Field(default=0, ge=0, le=7, description="0 for today, 1 for yesterday, up to 7 days ago.")
    reason: str = Field(default="Log a check-in that the student clearly reported.")


def build_followup_tools(db: Session, user_id: int) -> List[StructuredTool]:
    def _read_progress(reason: str = "") -> Dict[str, Any]:
        plan = (
            db.query(Plan)
            .filter(Plan.user_id == user_id, Plan.status.in_(["active", "paused"]))
            .order_by(Plan.version.desc())
            .first()
        )
        if plan is None:
            return _tool_result("not_found", message="No active or paused plan found.")
        adh = evaluate_adherence(db, user_id=user_id, plan_id=int(plan.id))  # type: ignore[arg-type]
        latest_review = (
            db.query(WeeklyReview)
            .filter(WeeklyReview.user_id == user_id, WeeklyReview.plan_id == plan.id)
            .order_by(WeeklyReview.id.desc())
            .first()
        )
        return _tool_result(
            "success",
            data={
                "plan_id": plan.id,
                "plan_status": plan.status,
                "adherence": adh,
                "latest_review": review_to_dict(latest_review) if latest_review is not None else None,
            },
            message="Loaded honest progress numbers and latest review.",
        )

    def _log_checkin(
        status: Literal["done", "partly", "missed"],
        task_id: Optional[int] = None,
        habit: Optional[str] = None,
        obstacle: Optional[str] = None,
        note: Optional[str] = None,
        days_ago: int = 0,
        reason: str = "",
    ) -> Dict[str, Any]:
        plan = db.query(Plan).filter(Plan.user_id == user_id, Plan.status == "active").first()
        if plan is None:
            return _tool_result("not_found", message="No active plan found to log a check-in for.")
        tasks = (
            db.query(PlanTask)
            .filter(PlanTask.plan_id == plan.id, PlanTask.status == "active")
            .order_by(PlanTask.id.asc())
            .all()
        )
        if not tasks:
            return _tool_result("not_found", message="Your active plan has no active tasks.")

        resolved_task_id = task_id
        if resolved_task_id is None and habit:
            match = next((t for t in tasks if t.habit == habit), None)
            if match is not None:
                resolved_task_id = int(match.id)  # type: ignore[arg-type]
        if resolved_task_id is None and len(tasks) == 1:
            resolved_task_id = int(tasks[0].id)  # type: ignore[arg-type]
        if resolved_task_id is None:
            return _tool_result(
                "validation_error",
                message="Please specify which task or habit you are checking in for.",
            )

        effective_date = student_today_for_user(db, user_id) - timedelta(days=int(days_ago))
        try:
            checkin, safety = record_checkin_with_safety(
                db,
                user_id=user_id,
                task_id=resolved_task_id,
                checkin_date=effective_date,
                status=status,
                obstacle=obstacle,
                note=note,
            )
        except Exception as exc:
            logger.warning("log_checkin rejected: %s", type(exc).__name__)
            return _tool_result(
                "validation_error",
                message="Could not save check-in. Check that the date, status, and obstacle are valid for this plan.",
            )

        return _tool_result(
            "success",
            data={
                "checkin_id": checkin.id,
                "task_id": checkin.task_id,
                "date": checkin.date.isoformat() if checkin.date else None,
                "status": checkin.status,
                "obstacle": checkin.obstacle,
                "safety_status": safety["safety_status"],
                "note_saved": safety["note_saved"],
            },
            message=safety.get("support_message") or "Check-in saved.",
        )

    return [
        StructuredTool.from_function(
            func=_read_progress,
            name="read_progress",
            description="Read the student's honest plan progress numbers and latest weekly review.",
            args_schema=_ReadProgressInput,
        ),
        StructuredTool.from_function(
            func=_log_checkin,
            name="log_checkin",
            description=(
                "Log a check-in ONLY when the student clearly states in this message that they did, "
                "partly did, or missed a plan task. Never approve, pause, schedule, or send anything."
            ),
            args_schema=_LogCheckinInput,
        ),
    ]
