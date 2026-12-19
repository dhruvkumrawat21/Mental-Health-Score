"""Exam mode: study_events CRUD, lighter exam-week drafts, and post-exam restore drafts."""

import json
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from core.clock import student_today_for_user, utc_now
from core.planner_config import FIRST_WEEK_LIMITS
from models.db_models import Plan, StudyEvent
from services.plan_service import NotFoundError
from services.review_service import _create_revised_draft, _existing_task_meta
from services.safety_gate import SafetyStoppedError, run_safety_gate

MAX_UPCOMING_EXAMS = 10
MAX_EXAM_DAYS = 45
MAX_EXAM_TITLE_LEN = 80
EXAM_LEAD_DAYS = 3

LIGHTER_REASON = "Your exams start soon, so this keeps only what matters most."
RESTORE_REASON = "Your exams are over. Here is your earlier plan again."


def exam_to_dict(exam: StudyEvent, today: date) -> Dict[str, Any]:
    days_left = max(0, (exam.start_date - today).days)  # type: ignore[operator]
    return {
        "id": exam.id,
        "title": exam.title,
        "start_date": exam.start_date.isoformat(),
        "end_date": exam.end_date.isoformat(),
        "days_left": days_left,
        "lighter_status": exam.lighter_status,
        "lighter_offered_plan_id": exam.lighter_offered_plan_id,
        "restore_offered": bool(exam.restore_offered),
    }


def list_exams(db: Session, user_id: int) -> List[StudyEvent]:
    return (
        db.query(StudyEvent)
        .filter(StudyEvent.user_id == user_id)
        .order_by(StudyEvent.start_date.asc(), StudyEvent.id.asc())
        .all()
    )


def get_active_or_next_exam(db: Session, user_id: int, today: Optional[date] = None) -> Optional[StudyEvent]:
    ref_today = today or student_today_for_user(db, user_id)
    return (
        db.query(StudyEvent)
        .filter(StudyEvent.user_id == user_id, StudyEvent.end_date >= ref_today)  # type: ignore[arg-type]
        .order_by(StudyEvent.start_date.asc(), StudyEvent.id.asc())
        .first()
    )


def is_in_exam_window(db: Session, user_id: int, today: Optional[date] = None) -> bool:
    ref_today = today or student_today_for_user(db, user_id)
    exams = (
        db.query(StudyEvent)
        .filter(StudyEvent.user_id == user_id, StudyEvent.end_date >= ref_today)  # type: ignore[arg-type]
        .all()
    )
    return any(
        (ex.start_date - timedelta(days=EXAM_LEAD_DAYS)) <= ref_today <= ex.end_date  # type: ignore[operator]
        for ex in exams
    )


def create_exam(
    db: Session,
    *,
    user_id: int,
    title: str,
    start_date: date,
    end_date: date,
    safety_llm_client: Any = None,
) -> StudyEvent:
    clean_title = " ".join((title or "").split())
    if not clean_title or len(clean_title) > MAX_EXAM_TITLE_LEN:
        raise ValueError(f"Exam title must be between 1 and {MAX_EXAM_TITLE_LEN} characters.")

    today = student_today_for_user(db, user_id)
    if end_date < start_date:
        raise ValueError("Exam end date cannot be before start date.")
    if end_date < today:
        raise ValueError("Exam cannot be in the past.")
    if (end_date - start_date).days > MAX_EXAM_DAYS:
        raise ValueError(f"Exam period cannot exceed {MAX_EXAM_DAYS} days.")

    upcoming_count = (
        db.query(StudyEvent)
        .filter(StudyEvent.user_id == user_id, StudyEvent.end_date >= today)  # type: ignore[arg-type]
        .count()
    )
    if upcoming_count >= MAX_UPCOMING_EXAMS:
        raise ValueError(f"At most {MAX_UPCOMING_EXAMS} upcoming exams are allowed.")

    gate = run_safety_gate(clean_title, llm_client=safety_llm_client)
    if gate.verdict != "ok":
        raise SafetyStoppedError(gate.support_message or "Could not save exam title safely.")

    exam = StudyEvent(
        user_id=user_id,
        title=clean_title,
        start_date=start_date,
        end_date=end_date,
        restore_offered=False,
        created_at=utc_now(),
    )
    db.add(exam)
    db.commit()
    db.refresh(exam)
    return exam


def delete_exam(db: Session, user_id: int, exam_id: int) -> None:
    exam = db.query(StudyEvent).filter(StudyEvent.id == exam_id, StudyEvent.user_id == user_id).first()
    if exam is None:
        raise NotFoundError("Exam not found.")
    db.delete(exam)
    db.commit()


def _has_waiting_draft(db: Session, user_id: int) -> bool:
    return (
        db.query(Plan)
        .filter(Plan.user_id == user_id, Plan.status.in_(["draft", "pending_approval"]))
        .first()
        is not None
    )


def process_exam_transitions(db: Session, *, user_id: int) -> Optional[Plan]:
    """
    Idempotently checks active exam windows and post-exam restore windows.
    Never replaces an already-waiting draft. Never modifies study time or makes steps bigger.
    """
    today = student_today_for_user(db, user_id)
    running = db.query(Plan).filter(Plan.user_id == user_id, Plan.status == "active").first()
    if running is None or _has_waiting_draft(db, user_id):
        return None

    # 1. Lighter plan during [start_date - 3 days .. end_date]
    exams = list_exams(db, user_id)
    for exam in exams:
        window_start = exam.start_date - timedelta(days=EXAM_LEAD_DAYS)  # type: ignore[operator]
        if window_start <= today <= exam.end_date and exam.lighter_status is None:
            goal = json.loads(str(running.goal_json))
            changes: List[Dict[str, Any]] = [dict(c) for c in goal.get("changes", [])]
            if len(changes) <= 2:
                return None

            sleep_change = next((c for c in changes if c["habit"] == "sleep_hours_per_night"), None)
            others = [c for c in changes if c["habit"] != "sleep_hours_per_night"]
            others.sort(
                key=lambda c: abs(float(c["to"]) - float(c["from"])) / max(FIRST_WEEK_LIMITS.get(c["habit"], 1.0), 1e-6)
            )
            kept: List[Dict[str, Any]] = []
            if sleep_change is not None:
                kept.append(sleep_change)
            if others and len(kept) < 2:
                kept.append(others[0])
            if len(kept) < 2 and len(others) > 1:
                kept.append(others[1])

            draft = _create_revised_draft(
                db,
                user_id=user_id,
                parent_plan=running,
                new_changes=kept[:2],
                reason=LIGHTER_REASON,
            )
            if draft is not None:
                exam.lighter_offered_plan_id = draft.id  # type: ignore[assignment]
                exam.lighter_status = "offered"  # type: ignore[assignment]
                db.commit()
                return draft

    # 2. Post-exam restore on day after exam.end_date if lighter plan was accepted and is still running
    for exam in exams:
        if (
            today > exam.end_date
            and exam.lighter_status == "accepted"
            and not exam.restore_offered
            and exam.lighter_offered_plan_id == running.id
            and running.parent_plan_id is not None
        ):
            parent = db.get(Plan, int(running.parent_plan_id))  # type: ignore[arg-type]
            if parent is None:
                continue
            parent_changes = [dict(c) for c in json.loads(str(parent.goal_json)).get("changes", [])]
            if not parent_changes:
                continue
            tips, times = _existing_task_meta(db, int(parent.id))  # type: ignore[arg-type]
            for change in parent_changes:
                change["preferred_time"] = times.get(str(change["habit"]))
            draft = _create_revised_draft(
                db,
                user_id=user_id,
                parent_plan=running,
                new_changes=parent_changes,
                reason=RESTORE_REASON,
                tip_overrides=tips,
            )
            if draft is not None:
                exam.restore_offered = True  # type: ignore[assignment]
                db.commit()
                return draft

    return None
