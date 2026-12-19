from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.clock import student_today_for_user
from models.db_models import Checkin, Plan
from services.approval_service import get_task_for_user
from services.safety_gate import run_safety_gate

VALID_CHECKIN_STATUSES = ("done", "partly", "missed")
VALID_OBSTACLES = (
    "no_time",
    "forgot",
    "too_hard",
    "place_or_people",
    "not_motivated",
    "unwell",
)
MAX_NOTE_LENGTH = 300
MAX_BACKDATE_DAYS = 7


def record_checkin(
    db: Session,
    *,
    user_id: int,
    task_id: int,
    checkin_date: Optional[date] = None,
    status: str,
    obstacle: Optional[str] = None,
    note: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> Checkin:
    if status not in VALID_CHECKIN_STATUSES:
        raise ValueError(f"Invalid check-in status '{status}'.")

    clean_obstacle = obstacle.strip() if isinstance(obstacle, str) and obstacle.strip() else None
    if clean_obstacle is not None:
        if status == "done":
            raise ValueError("Obstacles can only be recorded when status is 'partly' or 'missed'.")
        if clean_obstacle not in VALID_OBSTACLES:
            raise ValueError(f"Invalid obstacle '{clean_obstacle}'.")

    clean_note = note.strip() if isinstance(note, str) and note.strip() else None
    if clean_note is not None and len(clean_note) > MAX_NOTE_LENGTH:
        raise ValueError(f"Note cannot exceed {MAX_NOTE_LENGTH} characters.")

    today = student_today_for_user(db, user_id)
    effective_date = checkin_date if checkin_date is not None else today

    if effective_date > today:
        raise ValueError("Check-in date cannot be in the future.")
    if effective_date < today - timedelta(days=MAX_BACKDATE_DAYS):
        raise ValueError(f"Check-in date cannot be more than {MAX_BACKDATE_DAYS} days in the past.")

    if idempotency_key:
        existing_idem = (
            db.query(Checkin)
            .filter(Checkin.user_id == user_id, Checkin.idempotency_key == idempotency_key)
            .first()
        )
        if existing_idem is not None:
            return existing_idem

    # Ownership check: raises NotFoundError if task belongs to another student
    task = get_task_for_user(db, user_id, task_id)
    plan = db.query(Plan).filter(Plan.id == task.plan_id, Plan.user_id == user_id).first()
    if plan is None or plan.status != "active" or task.status != "active":
        raise ValueError("Check-ins are only allowed for tasks in an active plan.")

    if plan.start_date is not None and effective_date < plan.start_date:
        raise ValueError("Check-in date cannot be before the plan start date.")

    existing = (
        db.query(Checkin)
        .filter(Checkin.task_id == task_id, Checkin.date == effective_date)
        .first()
    )
    if existing is not None:
        existing.status = status  # type: ignore[assignment]
        existing.obstacle = clean_obstacle  # type: ignore[assignment]
        existing.note = clean_note  # type: ignore[assignment]
        db.commit()
        db.refresh(existing)
        return existing

    checkin = Checkin(
        user_id=user_id,
        task_id=task_id,
        date=effective_date,
        status=status,
        obstacle=clean_obstacle,
        note=clean_note,
        idempotency_key=idempotency_key,
    )
    db.add(checkin)
    try:
        db.commit()
        db.refresh(checkin)
        return checkin
    except IntegrityError:
        db.rollback()
        raced = (
            db.query(Checkin)
            .filter(Checkin.task_id == task_id, Checkin.date == effective_date)
            .first()
        )
        if raced is None:
            raise
        raced.status = status  # type: ignore[assignment]
        raced.obstacle = clean_obstacle  # type: ignore[assignment]
        raced.note = clean_note  # type: ignore[assignment]
        db.commit()
        db.refresh(raced)
        return raced


def record_checkin_with_safety(
    db: Session,
    *,
    user_id: int,
    task_id: int,
    checkin_date: Optional[date] = None,
    status: str,
    obstacle: Optional[str] = None,
    note: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    safety_llm_client: Any = None,
) -> Tuple[Checkin, Dict[str, Any]]:
    """
    Runs the safety gate on any non-empty check-in note before saving.
    For risk/unsure/unchecked, saves the check-in status without storing the note.
    """
    clean_note = note.strip() if isinstance(note, str) and note.strip() else None
    if clean_note is not None and len(clean_note) > MAX_NOTE_LENGTH:
        raise ValueError(f"Note cannot exceed {MAX_NOTE_LENGTH} characters.")

    safety_info: Dict[str, Any] = {
        "safety_status": "ok",
        "note_saved": clean_note is not None,
        "support_message": None,
    }
    note_to_save = clean_note

    if clean_note is not None:
        gate = run_safety_gate(clean_note, llm_client=safety_llm_client)
        verdict = gate.verdict
        if verdict != "ok":
            note_to_save = None
            safety_info = {
                "safety_status": verdict,
                "note_saved": False,
                "support_message": gate.support_message,
            }

    checkin = record_checkin(
        db,
        user_id=user_id,
        task_id=task_id,
        checkin_date=checkin_date,
        status=status,
        obstacle=obstacle,
        note=note_to_save,
        idempotency_key=idempotency_key,
    )
    return checkin, safety_info


def list_checkins_for_task(db: Session, user_id: int, task_id: int) -> List[Checkin]:
    get_task_for_user(db, user_id, task_id)
    return (
        db.query(Checkin)
        .filter(Checkin.task_id == task_id, Checkin.user_id == user_id)
        .order_by(Checkin.date.desc())
        .all()
    )
