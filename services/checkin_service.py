from datetime import date
from typing import List, Optional

from sqlalchemy.orm import Session

from models.db_models import Checkin, Plan
from services.approval_service import get_task_for_user

VALID_CHECKIN_STATUSES = ("done", "partly", "missed")


def record_checkin(
    db: Session,
    *,
    user_id: int,
    task_id: int,
    checkin_date: date,
    status: str,
    obstacle: Optional[str] = None,
    note: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> Checkin:
    if status not in VALID_CHECKIN_STATUSES:
        raise ValueError(f"Invalid check-in status '{status}'.")

    if checkin_date > date.today():
        raise ValueError("Check-in date cannot be in the future.")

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

    existing = (
        db.query(Checkin)
        .filter(Checkin.task_id == task_id, Checkin.date == checkin_date)
        .first()
    )
    if existing is not None:
        existing.status = status  # type: ignore[assignment]
        existing.obstacle = obstacle  # type: ignore[assignment]
        existing.note = note  # type: ignore[assignment]
        db.commit()
        db.refresh(existing)
        return existing

    checkin = Checkin(
        user_id=user_id,
        task_id=task_id,
        date=checkin_date,
        status=status,
        obstacle=obstacle,
        note=note,
        idempotency_key=idempotency_key,
    )
    db.add(checkin)
    db.commit()
    db.refresh(checkin)
    return checkin


def list_checkins_for_task(db: Session, user_id: int, task_id: int) -> List[Checkin]:
    get_task_for_user(db, user_id, task_id)
    return (
        db.query(Checkin)
        .filter(Checkin.task_id == task_id, Checkin.user_id == user_id)
        .order_by(Checkin.date.desc())
        .all()
    )
